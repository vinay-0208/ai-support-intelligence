"""Milestone 3 benchmark runner: all-MiniLM-L6-v2 Retrieval + Track A vs Track B vs Hybrid Cascade."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from app.config import TICKET_CATEGORIES, get_settings
from services.embeddings import (
    LocalHashEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from services.llm_classifier import (
    LLMProvider,
    MockLLMProvider,
    OllamaLLMProvider,
)
from services.ml_classifier import BaselineTicketClassifier
from services.rag_engine import evaluate_retrieval_golden


def _detect_ollama_model(base_url: str) -> Optional[str]:
    """Return preferred pulled Ollama model if local server is reachable."""
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{base_url.rstrip('/')}/api/tags")
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return None
    for preferred in ("qwen3:4b", "qwen3:1.7b", "llama3.2:3b", "llama3.2:1b"):
        if preferred in models:
            return preferred
    return models[0] if models else None


def benchmark_triage_cascade(
    golden_path: Path,
    classifier: BaselineTicketClassifier,
    llm_provider: LLMProvider,
    confidence_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Evaluate Track A, Track B, and Hybrid Cascade side-by-side on golden_eval.json."""
    records = json.loads(golden_path.read_text(encoding="utf-8"))
    y_true: List[str] = []
    track_a_preds: List[str] = []
    track_b_preds: List[str] = []
    hybrid_preds: List[str] = []

    track_a_latencies: List[float] = []
    track_b_latencies: List[float] = []
    hybrid_latencies: List[float] = []
    escalated_count = 0
    urgency_exact = 0
    urgency_within_1 = 0
    sentiment_exact = 0

    for idx, rec in enumerate(records, start=1):
        y_true.append(rec["category"])
        ml_pred = classifier.predict_one(rec["subject"], rec["body"])
        track_a_preds.append(ml_pred.category)
        track_a_latencies.append(ml_pred.latency_ms)

        llm_res, llm_ms = llm_provider.classify_ticket(rec["subject"], rec["body"])
        track_b_preds.append(llm_res.category)
        track_b_latencies.append(llm_ms)

        if llm_res.urgency == rec["urgency_score"]:
            urgency_exact += 1
        if abs(llm_res.urgency - rec["urgency_score"]) <= 1:
            urgency_within_1 += 1
        if llm_res.sentiment == rec["sentiment"]:
            sentiment_exact += 1

        if ml_pred.confidence >= confidence_threshold:
            hybrid_preds.append(ml_pred.category)
            hybrid_latencies.append(ml_pred.latency_ms)
        else:
            escalated_count += 1
            hybrid_preds.append(llm_res.category)
            hybrid_latencies.append(ml_pred.latency_ms + llm_ms)

        if idx % 10 == 0 and llm_provider.name.startswith("ollama"):
            print(f"   ... processed {idx}/{len(records)} tickets ({llm_provider.name})", flush=True)

    # Also compute threshold=0.50 cascade sweep using the same cached Track A / Track B outputs
    hybrid_050_preds: List[str] = []
    hybrid_050_latencies: List[float] = []
    escalated_050 = 0
    for rec, ta_p, tb_p, ta_ms, tb_ms in zip(
        records, track_a_preds, track_b_preds, track_a_latencies, track_b_latencies
    ):
        conf = classifier.predict_one(rec["subject"], rec["body"]).confidence
        if conf >= 0.50:
            hybrid_050_preds.append(ta_p)
            hybrid_050_latencies.append(ta_ms)
        else:
            escalated_050 += 1
            hybrid_050_preds.append(tb_p)
            hybrid_050_latencies.append(ta_ms + tb_ms)

    def _summarize(preds: List[str], latencies: List[float]) -> Dict[str, Any]:
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, preds, labels=list(TICKET_CATEGORIES), average="macro", zero_division=0
        )
        return {
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f1), 4),
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        }

    return {
        "llm_provider": llm_provider.name,
        "num_tickets": len(records),
        "confidence_threshold": confidence_threshold,
        "escalated_to_llm_count": escalated_count,
        "escalated_to_llm_rate": round(escalated_count / len(records), 4),
        "track_a_ml": _summarize(track_a_preds, track_a_latencies),
        "track_b_llm": {
            **_summarize(track_b_preds, track_b_latencies),
            "sentiment_accuracy": round(sentiment_exact / len(records), 4),
            "urgency_exact_accuracy": round(urgency_exact / len(records), 4),
            "urgency_within_1_accuracy": round(urgency_within_1 / len(records), 4),
        },
        "hybrid_cascade": _summarize(hybrid_preds, hybrid_latencies),
        "hybrid_cascade_threshold_050": {
            "escalated_to_llm_count": escalated_050,
            "escalated_to_llm_rate": round(escalated_050 / len(records), 4),
            **_summarize(hybrid_050_preds, hybrid_050_latencies),
        },
    }


def main() -> None:
    settings = get_settings()
    golden_path = settings.golden_eval_path
    policies_dir = settings.policies_dir
    classifier = BaselineTicketClassifier.load(settings.ml_model_path)

    print("1) Running Semantic Retrieval Benchmark (all-MiniLM-L6-v2 vs local_hash_384)...")
    st_embedder = SentenceTransformerEmbeddingProvider()
    local_embedder = LocalHashEmbeddingProvider()

    # Evaluate similarity cutoff sensitivity on MiniLM so cutoff is empirically grounded
    st_eval = evaluate_retrieval_golden(
        golden_path=golden_path,
        policies_dir=policies_dir,
        embedder=st_embedder,
        top_k=3,
        similarity_threshold=settings.rag_similarity_threshold,
    )
    local_eval = evaluate_retrieval_golden(
        golden_path=golden_path,
        policies_dir=policies_dir,
        embedder=local_embedder,
        top_k=3,
        similarity_threshold=0.20,
    )

    print(
        f"   all-MiniLM-L6-v2 -> Recall@3={st_eval['recall_at_k']:.4f}, "
        f"HitRate@3={st_eval['hit_rate_at_k']:.4f}, Precision@3={st_eval['precision_at_k']:.4f} | "
        f"In-policy top1 min/mean={st_eval['in_policy_top1_sim']['min']}/{st_eval['in_policy_top1_sim']['mean']} | "
        f"OOS top1 min/max={st_eval['out_of_policy_top1_sim']['min']}/{st_eval['out_of_policy_top1_sim']['max']} | "
        f"OOS abstained={st_eval['out_of_policy_abstained']}/{st_eval['out_of_policy_count']}"
    )
    print(f"   OOS details: {st_eval['out_of_policy_details']}")

    print("\n2) Running Hybrid Cascade Benchmark with MockLLMProvider...")
    mock_cascade = benchmark_triage_cascade(
        golden_path=golden_path,
        classifier=classifier,
        llm_provider=MockLLMProvider(),
        confidence_threshold=settings.ml_confidence_threshold,
    )
    print(json.dumps(mock_cascade, indent=2))

    ollama_cascade: Optional[Dict[str, Any]] = None
    skip_ollama = "--no-ollama" in sys.argv
    if not skip_ollama:
        pulled_model = _detect_ollama_model(settings.ollama_base_url)
        if pulled_model:
            print(f"\n3) Detected local Ollama model '{pulled_model}' — running 60-ticket golden benchmark...")
            ollama_provider = OllamaLLMProvider(
                base_url=settings.ollama_base_url,
                model=pulled_model,
                timeout_seconds=120.0,
            )
            ollama_cascade = benchmark_triage_cascade(
                golden_path=golden_path,
                classifier=classifier,
                llm_provider=ollama_provider,
                confidence_threshold=settings.ml_confidence_threshold,
            )
            print(json.dumps(ollama_cascade, indent=2))
        else:
            print("\n3) Local Ollama daemon not reachable or no models pulled; skipping live Ollama benchmark.")

    output = {
        "retrieval_minilm": st_eval,
        "retrieval_local_hash": local_eval,
        "cascade_mock": mock_cascade,
        "cascade_ollama": ollama_cascade,
    }
    out_path = Path("data/milestone3_metrics.json")
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved Milestone 3 benchmark report to {out_path}")


if __name__ == "__main__":
    main()
