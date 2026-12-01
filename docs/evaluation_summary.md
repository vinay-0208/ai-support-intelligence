# Evaluation & Citation Faithfulness Summary

**Generated:** `2026-12-01T06:31:25.331533+00:00`  
**Dataset:** Locked 60-ticket golden evaluation set (`data/golden_eval.json`: 55 in-policy + 5 out-of-policy, 10 per category)

## 1. Dual-Track Triage & Hybrid Confidence Cascade (`threshold = 0.80`)

| Pipeline | Accuracy | Macro F1 | ECE | Mean Latency (ms) | p95 Latency (ms) | LLM Escalation Rate |
|---|---:|---:|---:|---:|---:|---:|
| Track A — Calibrated TF-IDF + LR (`T=0.35`) | 0.9333 | 0.9331 | 0.1117 | 1.16 | 2.63 | 0.0% |
| Track B — Live Local Ollama (`ollama:qwen3:4b`) | 0.8167 | 0.8099 | N/A | 5646.91 | 6387.77 | 100.0% |
| Hybrid Cascade (Live Ollama, 45% escalated) | 0.9000 | 0.8997 | N/A | 2500.64 | 5968.32 | 45.0% |
| Track B — Offline `MockLLMProvider` | 1.0000 | 1.0000 | N/A | 0.31 | 0.44 | 100.0% |
| Hybrid Cascade (Calibrated Track A `t=0.80` → Mock) | 1.0000 | 1.0000 | N/A | 1.24 | 2.96 | 30.0% |

- **Post-Hoc Calibration Impact:** Uncalibrated ECE `0.4543` → Calibrated ECE `0.1117` (`-75.4%`). At `t = 0.80`, **42/60 (70.0%)** fast-track via Track A at **100.0% precision**.

## 2. Semantic Policy RAG Retrieval (`top_k = 3`, `cutoff = 0.49`)

| Embedding Provider | Recall@3 (55 In-Policy) | HitRate@3 (55 In-Policy) | Precision@3 | Out-of-Policy Abstention (5 OOS) |
|---|---:|---:|---:|---:|
| `sentence-transformers/all-MiniLM-L6-v2` | 0.8636 | 0.8909 | 0.3333 | 5/5 (100.0%) |

## 3. Citation Faithfulness & Senior-Review Escalation Audit

| Audit Check | Result |
|---|---|
| Total golden tickets audited | 60 |
| Grounded drafts generated | 43 |
| `INSUFFICIENT_POLICY_CONTEXT` abstentions | 17 (including 5/5 out-of-policy) |
| Hallucinated `[POL-XXX-NN]` citations | **0** |
| Programmatic citation validity rate | **100.0%** |
| Tickets flagged `requires_senior_review` | 26 |
| Urgency 5 critical tickets flagged for senior review | **5/5 (100.0%)** |
