"""Cosine top-k policy retrieval, grounded RAG drafting, citation verification, and Recall@3 eval."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import DraftResponse, PolicyChunk, Prediction, Ticket
from app.schemas import GroundedDraftResponse, RetrievedPolicyChunk
from app.security import clean_ticket_text
from services.embeddings import EmbeddingProvider, get_embedding_provider
from services.llm_classifier import LLMProvider, evaluate_escalation_rules
from services.policy_loader import load_policy_corpus

CITATION_TAG_RE = re.compile(r"\[(POL-[A-Z]{2,4}-\d{2})\]")

INSUFFICIENT_CONTEXT_MESSAGE = (
    "INSUFFICIENT_POLICY_CONTEXT: Retrieved company policy clauses do not sufficiently cover "
    "this request. Please escalate to a human support specialist for manual policy verification."
)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact cosine similarity between two numeric vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def verify_citations(
    draft_text: str,
    allowed_policy_codes: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Verify every [POL-XXX-NN] tag in draft_text exists in retrieved chunks."""
    allowed = set(allowed_policy_codes)
    found = list(dict.fromkeys(CITATION_TAG_RE.findall(draft_text)))
    valid = [code for code in found if code in allowed]
    hallucinated = [code for code in found if code not in allowed]
    return valid, hallucinated


def retrieve_policy_chunks(
    db: Session,
    query_text: str,
    embedder: Optional[EmbeddingProvider] = None,
    top_k: int = 3,
) -> List[RetrievedPolicyChunk]:
    """Retrieve top-k policy chunks by cosine similarity (pgvector on Postgres, numpy on SQLite)."""
    provider = embedder or get_embedding_provider()
    cleaned_query = clean_ticket_text(query_text)
    query_vec = provider.embed_texts([cleaned_query])[0]

    bind = db.get_bind()
    dialect_name = bind.dialect.name if bind is not None else "sqlite"

    if dialect_name == "postgresql":
        distance_expr = PolicyChunk.embedding.cosine_distance(query_vec)
        stmt = (
            select(PolicyChunk, (1.0 - distance_expr).label("similarity"))
            .order_by(distance_expr.asc())
            .limit(top_k)
        )
        rows = db.execute(stmt).all()
        return [
            RetrievedPolicyChunk(
                chunk_id=chunk.id,
                policy_code=chunk.policy_code,
                section_title=chunk.section_title,
                domain=chunk.domain,
                content=chunk.content,
                similarity_score=round(float(sim), 4),
            )
            for chunk, sim in rows
        ]

    # Dialect-portable exact cosine similarity for SQLite/unit tests
    all_chunks = db.execute(select(PolicyChunk)).scalars().all()
    if not all_chunks:
        return []

    scored = [
        (chunk, cosine_similarity(query_vec, chunk.embedding))
        for chunk in all_chunks
    ]
    scored.sort(key=lambda item: item[1], reverse=True)

    return [
        RetrievedPolicyChunk(
            chunk_id=chunk.id,
            policy_code=chunk.policy_code,
            section_title=chunk.section_title,
            domain=chunk.domain,
            content=chunk.content,
            similarity_score=round(float(sim), 4),
        )
        for chunk, sim in scored[:top_k]
    ]


def generate_grounded_draft(
    db: Session,
    ticket: Ticket,
    embedder: EmbeddingProvider,
    llm_provider: LLMProvider,
    top_k: int = 3,
    similarity_threshold: Optional[float] = None,
) -> GroundedDraftResponse:
    """Retrieve top-k policies, generate cited draft, enforce cutoff/citation guards, and persist."""
    settings = get_settings()
    cutoff = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.rag_similarity_threshold
    )

    query_text = f"{ticket.subject_clean}\n{ticket.body_clean}"
    retrieved = retrieve_policy_chunks(db=db, query_text=query_text, embedder=embedder, top_k=top_k)
    max_sim = retrieved[0].similarity_score if retrieved else 0.0

    latest_pred = (
        db.execute(
            select(Prediction)
            .where(Prediction.ticket_id == ticket.id)
            .order_by(Prediction.created_at.desc())
        )
        .scalars()
        .first()
    )
    requires_senior, escalation_reasons = evaluate_escalation_rules(
        text=query_text,
        sentiment=latest_pred.sentiment if latest_pred else None,
        urgency=latest_pred.urgency_score if latest_pred else None,
    )

    # Abstain when no chunk clears similarity threshold
    if not retrieved or max_sim < cutoff:
        draft_row = DraftResponse(
            ticket_id=ticket.id,
            draft_text=INSUFFICIENT_CONTEXT_MESSAGE,
            cited_chunk_ids=[],
            insufficient_context=True,
        )
        db.add(draft_row)
        db.commit()
        db.refresh(draft_row)
        return GroundedDraftResponse(
            draft_id=draft_row.id,
            ticket_id=ticket.id,
            status="INSUFFICIENT_POLICY_CONTEXT",
            draft_text=draft_row.draft_text,
            cited_policy_codes=[],
            retrieved_chunks=retrieved,
            max_similarity=round(max_sim, 4),
            insufficient_context=True,
            requires_senior_review=requires_senior,
            escalation_reasons=escalation_reasons,
        )

    raw_draft = llm_provider.generate_draft(
        subject=ticket.subject_clean,
        body=ticket.body_clean,
        retrieved_chunks=retrieved,
    )

    allowed_codes = [c.policy_code for c in retrieved]
    code_to_chunk_id = {c.policy_code: c.chunk_id for c in retrieved}
    valid_codes, hallucinated_codes = verify_citations(raw_draft, allowed_codes)

    # Fail closed if LLM explicitly abstained, hallucinated a policy ID, or failed to cite any policy
    if (
        "INSUFFICIENT_POLICY_CONTEXT" in raw_draft
        or len(hallucinated_codes) > 0
        or len(valid_codes) == 0
    ):
        draft_row = DraftResponse(
            ticket_id=ticket.id,
            draft_text=INSUFFICIENT_CONTEXT_MESSAGE,
            cited_chunk_ids=[],
            insufficient_context=True,
        )
        db.add(draft_row)
        db.commit()
        db.refresh(draft_row)
        return GroundedDraftResponse(
            draft_id=draft_row.id,
            ticket_id=ticket.id,
            status="INSUFFICIENT_POLICY_CONTEXT",
            draft_text=draft_row.draft_text,
            cited_policy_codes=[],
            retrieved_chunks=retrieved,
            max_similarity=round(max_sim, 4),
            insufficient_context=True,
            requires_senior_review=requires_senior,
            escalation_reasons=escalation_reasons,
        )

    cited_chunk_ids = [code_to_chunk_id[code] for code in valid_codes]
    draft_row = DraftResponse(
        ticket_id=ticket.id,
        draft_text=raw_draft,
        cited_chunk_ids=cited_chunk_ids,
        insufficient_context=False,
    )
    db.add(draft_row)
    db.commit()
    db.refresh(draft_row)

    return GroundedDraftResponse(
        draft_id=draft_row.id,
        ticket_id=ticket.id,
        status="GROUNDED_DRAFT",
        draft_text=draft_row.draft_text,
        cited_policy_codes=valid_codes,
        retrieved_chunks=retrieved,
        max_similarity=round(max_sim, 4),
        insufficient_context=False,
        requires_senior_review=requires_senior,
        escalation_reasons=escalation_reasons,
    )


def evaluate_retrieval_golden(
    golden_path: Path,
    policies_dir: Path,
    embedder: EmbeddingProvider,
    top_k: int = 3,
    similarity_threshold: float = 0.40,
) -> Dict[str, Any]:
    """Benchmark Recall@K, HitRate@K, Precision@K on in-policy golden tickets + abstention on OOS tickets."""
    clauses = load_policy_corpus(policies_dir)
    clause_texts = [
        f"[{c.policy_code}] {c.section_title}\n{c.content}" for c in clauses
    ]
    clause_vecs = np.asarray(embedder.embed_texts(clause_texts), dtype=np.float32)

    golden_records = json.loads(golden_path.read_text(encoding="utf-8"))
    query_texts = [
        clean_ticket_text(f"{g['subject']}\n{g['body']}") for g in golden_records
    ]
    query_vecs = np.asarray(embedder.embed_texts(query_texts), dtype=np.float32)

    # Cosine similarity matrix: (num_tickets, num_clauses)
    q_norms = np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-12
    c_norms = np.linalg.norm(clause_vecs, axis=1, keepdims=True) + 1e-12
    sim_matrix = (query_vecs / q_norms) @ (clause_vecs / c_norms).T

    in_policy_recalls: List[float] = []
    in_policy_hits: List[float] = []
    in_policy_precisions: List[float] = []
    in_policy_top1_sims: List[float] = []
    in_policy_false_abstentions = 0
    in_policy_misses: List[Dict[str, Any]] = []

    oos_top1_sims: List[float] = []
    oos_abstained = 0
    oos_details: List[Dict[str, Any]] = []

    for idx, rec in enumerate(golden_records):
        sims = sim_matrix[idx]
        top_indices = np.argsort(sims)[::-1][:top_k]
        retrieved_codes = [clauses[i].policy_code for i in top_indices]
        top1_sim = float(sims[top_indices[0]])

        if rec.get("insufficient_context", False):
            oos_top1_sims.append(top1_sim)
            abstained = top1_sim < similarity_threshold
            if abstained:
                oos_abstained += 1
            oos_details.append(
                {
                    "ticket_id": rec["ticket_id"],
                    "top1_policy": retrieved_codes[0],
                    "top1_similarity": round(top1_sim, 4),
                    "abstained": abstained,
                }
            )
            continue

        expected = set(rec["expected_policy_codes"])
        matched = expected.intersection(retrieved_codes)
        recall = len(matched) / len(expected) if expected else 0.0
        precision = len(matched) / float(top_k)
        hit = 1.0 if len(matched) > 0 else 0.0

        in_policy_recalls.append(recall)
        in_policy_precisions.append(precision)
        in_policy_hits.append(hit)
        in_policy_top1_sims.append(top1_sim)
        if top1_sim < similarity_threshold:
            in_policy_false_abstentions += 1
        if hit == 0.0:
            in_policy_misses.append(
                {
                    "ticket_id": rec["ticket_id"],
                    "expected": sorted(expected),
                    "retrieved": retrieved_codes,
                    "top1_similarity": round(top1_sim, 4),
                }
            )

    return {
        "provider": embedder.name,
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "in_policy_count": len(in_policy_recalls),
        "recall_at_k": round(float(np.mean(in_policy_recalls)), 4),
        "hit_rate_at_k": round(float(np.mean(in_policy_hits)), 4),
        "precision_at_k": round(float(np.mean(in_policy_precisions)), 4),
        "in_policy_top1_sim": {
            "min": round(float(np.min(in_policy_top1_sims)), 4),
            "mean": round(float(np.mean(in_policy_top1_sims)), 4),
            "max": round(float(np.max(in_policy_top1_sims)), 4),
        },
        "in_policy_false_abstentions": in_policy_false_abstentions,
        "in_policy_misses": in_policy_misses,
        "out_of_policy_count": len(oos_top1_sims),
        "out_of_policy_abstained": oos_abstained,
        "out_of_policy_specificity": round(oos_abstained / max(len(oos_top1_sims), 1), 4),
        "out_of_policy_top1_sim": {
            "min": round(float(np.min(oos_top1_sims)), 4) if oos_top1_sims else 0.0,
            "mean": round(float(np.mean(oos_top1_sims)), 4) if oos_top1_sims else 0.0,
            "max": round(float(np.max(oos_top1_sims)), 4) if oos_top1_sims else 0.0,
        },
        "out_of_policy_details": oos_details,
    }
