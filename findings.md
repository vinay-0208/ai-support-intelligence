# Findings & Decisions

## Source Documents Reviewed
- `docs/AI Customer Support Intelligence System - Implementation Plan.pdf` (6 pages, read in full on 2026-12-01)
- `.gitignore` and `.githooks/pre-commit` (secret leak protection & model artifact ignores)

## Core Architecture & Requirements (from Implementation Plan)
- **Positioning**: Auditable decision-support system for e-commerce customer support triage, policy-grounded RAG drafting, and human-in-the-loop review (never an autonomous customer-facing chatbot).
- **Six Core Ticket Categories**:
  1. `Refund Request`
  2. `Delivery Delay`
  3. `Payment Failure`
  4. `Damaged Product`
  5. `Order Cancellation`
  6. `Account / Other`
- **Dual-Track Triage Engine**:
  - **Track A (Classical ML)**: `TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)` + class-balanced `LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")`. Target: calibrated `predict_proba()` in <2 ms at zero API cost.
  - **Track B (LLM Structured Triage)**: Strict JSON schema via Pydantic extracting `category`, `sentiment` (`Negative`/`Neutral`/`Positive`), `urgency` (`1`–`5`, triggered by legal threats, chargebacks, or perishable goods), and key order entities.
  - **Hybrid Confidence Cascade**: Fast-track ML when `ml_confidence >= 0.80` and urgency is non-critical; escalate low-confidence or high-urgency tickets to LLM.
- **Policy Corpus & Grounded RAG**:
  - 15–20 realistic markdown policy documents covering Return Windows, Damaged-in-Transit Claims, Carrier SLA Delays, Failed/Duplicate Charges, Pre-Shipment Cancellations, and Account / General policies with deliberate edge cases.
  - Split by `##` headers into self-contained clauses with unique IDs (e.g., `[POL-RET-01]`, `[POL-DMG-01]`, `[POL-SHP-01]`, `[POL-PAY-01]`, `[POL-CAN-01]`, `[POL-ACC-01]`).
  - Embeddings via `all-MiniLM-L6-v2` (384-dim) or embedding API, cosine search (`<=>`) in PostgreSQL `pgvector`, top-3 chunk retrieval.
  - Citation enforcement: regex check verifying 100% of cited `[POL-XXX-NN]` tags exist in retrieved chunks; structured `insufficient_context: true` fallback when no policy covers the complaint.
- **Database Schema (PostgreSQL 16 + pgvector)**:
  - `tickets`: `id`, `external_id`, `customer_email`, `order_id`, `subject`, `body`, `source`, `status`, `created_at`
  - `predictions`: `id`, `ticket_id`, `ml_category`, `ml_confidence`, `ml_latency_ms`, `llm_category`, `llm_confidence`, `llm_latency_ms`, `sentiment`, `urgency_score`, `routed_source`
  - `policy_chunks`: `id`, `policy_code`, `section_title`, `content`, `embedding`, `effective_date`
  - `draft_responses`: `id`, `ticket_id`, `draft_text`, `cited_chunk_ids`, `insufficient_context`, `created_at`
  - `agent_reviews`: `id`, `ticket_id`, `draft_id`, `decision`, `final_text`, `edit_distance_ratio`, `review_seconds`, `agent_notes`
- **FastAPI Endpoints (Milestones 2–4)**:
  - `POST /api/tickets`, `POST /api/tickets/upload`, `GET /api/tickets`, `POST /api/tickets/{id}/review`, `GET /api/analytics/overview`, `GET /api/analytics/evaluation`
- **Anomaly Spike Detection**:
  - Rolling 14-day window daily ticket counts per category via Pandas; flag spike when 24h volume has `Z-score > 2.0` and `count >= 5`.
- **Evaluation & Validation Methodology**:
  - Per-class & macro Precision/Recall/F1 + 6x6 confusion matrix + latency (ms) + estimated cost per 1,000 tickets.
  - Retrieval Precision@3 & Recall@3 against ground-truth policy clause IDs.
  - 100% programmatic citation verification + binary faithfulness audit.
  - Estimated Agent Time Saved explicitly labeled as: `"Estimated Time Saved (Benchmark Simulation vs. 4.0-min Manual Baseline — Pending Live Production Study)"`.

## Security & Governance Guardrails
- Never commit secrets, API keys, `.env`, `.pem`, or `.key` files (enforced by `.gitignore` and `.githooks/pre-commit`).
- Strip PII/HTML artifacts during ticket ingestion (`POST /api/tickets` and CSV upload).
- Treat customer ticket text and external inputs as untrusted data (prompt-injection defense in LLM triage/RAG prompts).
- Zero-hallucination citation guardrail: regex-verify every `[POL-XXX-NN]` citation against retrieved chunk IDs; return `insufficient_context: true` rather than fabricating policy exceptions.
- Mandatory human-in-the-loop approval before any customer dispatch.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Use root-level modular directories (`app/`, `services/`, `routers/`, `models/`, `data/`, `tests/`, `notebooks/`) | Directly requested by user for Milestone 1 and matches `.gitignore` (`models/*.joblib`, `models/*.pkl`). |
| Generate 18 policy markdown docs under `data/policies/` with unique `[POL-<DOMAIN>-<NN>]` clause headers | Fits the 15–20 range in both the plan and user request, covers all 6 domains plus deliberate edge cases for RAG/citation testing. |
| Author a 60-ticket hand-crafted `data/golden_eval.json` (10 per class, with ground-truth category, urgency, sentiment, policy_clause_ids, and `insufficient_context` cases) | Matches user's Milestone 1 specification while preserving a leak-free locked evaluation set for future ML vs. LLM and RAG benchmarks. |
| Generate a reproducible synthetic dataset (`data/tickets_synthetic.csv`, 1,500 tickets) for 80/20 stratified train/test benchmarking, AND evaluate out-of-sample on `data/golden_eval.json` | Avoids data leakage on the golden set, matches the PDF's 1,500-ticket training corpus spec, and provides statistically robust held-out stratified test metrics (300 test tickets, 50/class) alongside golden set metrics (60 tickets, 10/class). |
| Keep `.env.example` free of any token-like strings that could trigger `.githooks/pre-commit` | Prevents false-positive pre-commit blocks while documenting every required env var. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| PowerShell double-quote escaping broke inline Python package probe | Used PowerShell here-string piped to `python -`. |

## Milestone 1 Empirical Findings
- **Policy Corpus**: 18 markdown files under `data/policies/` parsed into 53 unique `[POL-XXX-NN]` clauses spanning all 6 ticket categories with multi-clause interactions (e.g., Velora Plus perks vs. Final Sale / Electronics windows, DOA waiving opened-electronics restocking fee, severe weather waiving shipping SLA refunds, active chargeback freeze).
- **Golden Eval Integrity**: 60 hand-crafted tickets (`GOLD-001`..`GOLD-060`, 10/class), 5 deliberate `insufficient_context: true` out-of-policy queries, 100% referential integrity to `data/policies/`.
- **Classical ML Baseline**:
  - Stratified 80/20 synthetic split (1,200 train / 300 test): `1.0000` Macro F1 (expected ceiling on compositional synthetic phrasing; mean latency `0.453 ms`).
  - Unseen 60-ticket Golden Eval (zero leakage): `0.9333` Accuracy / `0.9331` Macro F1 / `0.442 ms` mean latency (`p95 = 0.487 ms`, well under the `< 2 ms` Track A target).
  - **Confidence Calibration Insight**: All 4/60 misclassified golden tickets (`GOLD-016`, `GOLD-028`, `GOLD-059`, `GOLD-060`) scored `ml_confidence` between `0.229` and `0.291` — well below the `0.80` Hybrid Confidence Cascade threshold, confirming that low-confidence escalation to Track B LLM in Milestone 3 will catch these boundary cases cleanly.

## Resources
- `docs/AI Customer Support Intelligence System - Implementation Plan.pdf`
- `.githooks/pre-commit`
- `.gitignore`
