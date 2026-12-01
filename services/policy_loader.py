"""Markdown policy loader, `##` clause parser, and PostgreSQL/pgvector policy seeding."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import PolicyChunk
from app.schemas import PolicyChunkResponse, PolicyClause, PolicyIngestResponse
from services.embeddings import EmbeddingProvider, get_embedding_provider

CLAUSE_HEADER_RE = re.compile(r"^##\s+\[(POL-[A-Z]{2,4}-\d{2})\]\s+(.+?)\s*$")
META_LINE_RE = re.compile(r"^\*\*([A-Za-z ]+):\*\*\s*(.+?)\s*$")


def parse_policy_file(path: Path) -> List[PolicyClause]:
    """Parse a single policy markdown file into self-contained PolicyClause records."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    document_title = path.stem
    metadata: Dict[str, str] = {}
    clauses: List[PolicyClause] = []

    current_code: str | None = None
    current_title: str | None = None
    current_body: List[str] = []

    def _flush() -> None:
        if current_code is None or current_title is None:
            return
        body = "\n".join(current_body).strip()
        clauses.append(
            PolicyClause(
                policy_code=current_code,
                section_title=current_title,
                document_title=document_title,
                source_file=path.name,
                domain=metadata.get("Domain", "General"),
                effective_date=metadata.get("Effective Date", "2026-01-01"),
                content=body,
            )
        )

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and current_code is None:
            document_title = stripped[2:].strip()
            continue

        if current_code is None:
            meta_match = META_LINE_RE.match(stripped)
            if meta_match:
                metadata[meta_match.group(1).strip()] = meta_match.group(2).strip()
                continue

        header_match = CLAUSE_HEADER_RE.match(stripped)
        if header_match:
            _flush()
            current_code = header_match.group(1)
            current_title = header_match.group(2)
            current_body = []
        elif current_code is not None:
            current_body.append(line)

    _flush()
    return clauses


def load_policy_corpus(policies_dir: Path) -> List[PolicyClause]:
    """Load all markdown policy files in sorted order and enforce unique policy codes."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    md_files = sorted(policies_dir.glob("*.md"))
    if not md_files:
        raise ValueError(f"No markdown policy files found in: {policies_dir}")

    all_clauses: List[PolicyClause] = []
    seen_codes: Dict[str, str] = {}

    for md_path in md_files:
        file_clauses = parse_policy_file(md_path)
        if not file_clauses:
            raise ValueError(f"Policy file contains no valid `## [POL-XXX-NN]` clauses: {md_path.name}")
        for clause in file_clauses:
            if clause.policy_code in seen_codes:
                raise ValueError(
                    f"Duplicate policy code {clause.policy_code} in {md_path.name} "
                    f"(already defined in {seen_codes[clause.policy_code]})"
                )
            seen_codes[clause.policy_code] = md_path.name
            all_clauses.append(clause)

    return all_clauses


def seed_policy_chunks(
    db: Session,
    policies_dir: Path,
    embedder: Optional[EmbeddingProvider] = None,
) -> PolicyIngestResponse:
    """Parse all policy markdown clauses, compute embeddings, and upsert into policy_chunks."""
    clauses = load_policy_corpus(policies_dir)
    provider = embedder or get_embedding_provider()

    texts_to_embed = [
        f"[{clause.policy_code}] {clause.section_title}\n{clause.content}"
        for clause in clauses
    ]
    vectors = provider.embed_texts(texts_to_embed)

    existing_rows = {
        row.policy_code: row
        for row in db.execute(select(PolicyChunk)).scalars().all()
    }

    inserted = 0
    updated = 0
    for clause, vector in zip(clauses, vectors):
        existing = existing_rows.get(clause.policy_code)
        if existing is not None:
            existing.section_title = clause.section_title
            existing.document_title = clause.document_title
            existing.source_file = clause.source_file
            existing.domain = clause.domain
            existing.content = clause.content
            existing.embedding = vector
            existing.effective_date = clause.effective_date
            updated += 1
        else:
            db.add(
                PolicyChunk(
                    policy_code=clause.policy_code,
                    section_title=clause.section_title,
                    document_title=clause.document_title,
                    source_file=clause.source_file,
                    domain=clause.domain,
                    content=clause.content,
                    embedding=vector,
                    effective_date=clause.effective_date,
                )
            )
            inserted += 1

    db.commit()
    return PolicyIngestResponse(
        total_clauses=len(clauses),
        inserted_count=inserted,
        updated_count=updated,
        embedding_dim=provider.dim,
        provider=provider.name,
    )


def list_policy_chunks(
    db: Session,
    domain: Optional[str] = None,
) -> List[PolicyChunkResponse]:
    """Return persisted policy chunks ordered by policy_code."""
    stmt = select(PolicyChunk).order_by(PolicyChunk.policy_code.asc())
    if domain:
        stmt = stmt.where(PolicyChunk.domain == domain)
    rows = db.execute(stmt).scalars().all()
    return [
        PolicyChunkResponse(
            id=row.id,
            policy_code=row.policy_code,
            section_title=row.section_title,
            document_title=row.document_title,
            domain=row.domain,
            effective_date=row.effective_date,
            content=row.content,
            embedding_dim=len(row.embedding) if row.embedding else 0,
        )
        for row in rows
    ]
