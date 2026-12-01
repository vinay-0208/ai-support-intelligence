# Task Plan: AI Customer Support Intelligence System

## Goal
Build an auditable e-commerce customer support decision-support platform featuring dual-track ticket triage (TF-IDF + Logistic Regression vs. structured LLM), pgvector policy RAG with strict citation enforcement, anomaly spike detection, and a human-in-the-loop review workspace.

## Next Step
All 6 phases complete — ready for final user review, git commit, and optional live Docker PostgreSQL + pgvector launch.

## Current Phase
Complete (All 6 Phases Done)

## Security & Governance Guardrails (All Milestones)
- **Zero Secrets in Repo**: Never commit `.env`, `env/secrets.json`, `*.pem`, `*.key`, or real API keys (enforced by `.gitignore` and `.githooks/pre-commit`). Only `.env.example` with safe placeholder values may be committed.
- **Input Sanitization & PII Hygiene**: Strip HTML/script artifacts and scrub raw PII patterns during ticket ingestion (`POST /api/tickets` and CSV batch upload); validate all request/CSV payloads strictly via Pydantic/Pandas schemas.
- **Prompt-Injection Defense**: Delimit untrusted customer ticket text and external policy content strictly as data in LLM triage and RAG drafting prompts; enforce Pydantic JSON output schemas.
- **Zero-Hallucination Citation Enforcement**: Every `[POL-XXX-NN]` tag in a generated draft MUST match a retrieved `policy_chunks` ID via programmatic regex validation; return `insufficient_context: true` when no policy covers the complaint.
- **Mandatory Human-in-the-Loop**: Drafts are never auto-sent to customers; every dispatch requires an explicit `approved` or `edited` record in `agent_reviews` with logged dwell time and edit distance.
- **Honest KPI Labeling**: Time-saved metrics must carry the exact label `"Estimated Time Saved (Benchmark Simulation vs. 4.0-min Manual Baseline — Pending Live Production Study)"`.

## Phases

### Phase 1: Milestone 1 — Foundation, Synthetic Data, Policy Corpus & Classical ML Baseline
- [x] Scaffold modular directory layout (`app/`, `services/`, `routers/`, `models/`, `data/`, `tests/`, `notebooks/`), `requirements.txt`, and `.env.example`
- [x] Author 18 realistic e-commerce policy markdown documents under `data/policies/` covering Returns/Refunds, Damaged-in-Transit Claims, Carrier Shipping SLAs, Payment Failures/Duplicate Charges, Pre-Shipment Cancellations, and Account/Other with deliberate edge cases and unique `[POL-XXX-NN]` clause headers
- [x] Create locked 60-ticket manually labeled golden evaluation dataset under `data/golden_eval.json` (balanced across 6 categories, with ground-truth category, sentiment, urgency, policy clause IDs, and `insufficient_context` edge cases)
- [x] Generate reproducible 1,500-ticket synthetic training/test dataset (`data/tickets_synthetic.csv`) for leak-free stratified evaluation
- [x] Build TF-IDF (`ngram_range=(1, 2)`, `max_features=10000`, `sublinear_tf=True`) + class-balanced Logistic Regression (`C=1.0`, `max_iter=1000`) pipeline in `services/ml_classifier.py` with `.joblib` serialization under `models/`
- [x] Benchmark classifier on stratified 80/20 split (plus out-of-sample evaluation on `data/golden_eval.json`), logging per-class/macro Precision, Recall, F1-score, 6x6 confusion matrix, and inference latency (ms)
- [x] Write and run `pytest` Milestone 1 verification suite, log exact metrics and commands in `progress.md`, and STOP for user review before Milestone 2
- **Verification Gate**: All Milestone 1 `pytest` checks pass (`10 passed in 1.52s`); 18 valid policy markdown docs with 53 unique `[POL-XXX-NN]` IDs; 60-ticket valid `data/golden_eval.json`; baseline Precision/Recall/F1, confusion matrix, and latency (`0.442 ms` mean) logged in `progress.md`.
- **Status:** complete

### Phase 2: Milestone 2 — PostgreSQL (pgvector) Infrastructure & FastAPI Ingestion API
- [x] Create `docker-compose.yml` with `pgvector/pgvector:pg16` and least-privilege role init SQL (`docker/init-db.sql`)
- [x] Implement SQLAlchemy ORM models in `app/database.py` (`tickets`, `predictions`, `policy_chunks` with 384-dim vector embeddings, `draft_responses`, `agent_reviews`)
- [x] Implement `app/security.py` (PII redaction, 5 MB CSV size/MIME/formula-injection guards, JWT `customer` vs `agent` role separation) and enforce `ConfigDict(extra="forbid")` + max lengths in `app/schemas.py`
- [x] Implement thin FastAPI endpoints `POST /tickets`, `POST /tickets/upload`, `GET /tickets` (`routers/tickets.py`) persisting raw & cleaned tickets with automatic Track A TF-IDF + LR inference
- [x] Implement pluggable 384-dim local vectorizer (`services/embeddings.py`) and policy chunk ingestion (`services/policy_loader.py`, `routers/policies.py`) seeding all 53 `[POL-XXX-NN]` clauses into `policy_chunks`
- [x] Write and run `tests/test_milestone2.py` via `pytest -v`, update `task_plan.md` and `progress.md`, and STOP for user review before Milestone 3
- **Verification Gate**: `pytest -v` passes all 33 tests (10 Milestone 1 + 23 Milestone 2) in 8.66s; `docker compose config --quiet` exits 0; 200-ticket CSV batch upload and 53-clause policy seeding verified end-to-end.
- **Status:** complete

### Phase 3: Milestone 3 — Semantic RAG Retrieval, Track B LLM Triage, Hybrid Cascade, Grounded Drafting & Spike Engine
- [x] Add `SentenceTransformerEmbeddingProvider` (`all-MiniLM-L6-v2`, 384-dim) alongside `LocalHashEmbeddingProvider` in `services/embeddings.py` and cosine top-k (`k=3`) retrieval in `services/rag_engine.py`; benchmark Recall@3 and Precision@3 on 55 in-policy golden tickets
- [x] Implement `services/llm_classifier.py` (pluggable local Ollama + deterministic mock provider, `<customer_ticket>` XML isolation + prompt-injection defenses, strict Pydantic `LLMTriageResult`) and Hybrid Confidence Cascade (`>= 0.80` accept Track A; `< 0.80` escalate to Track B) in `routers/triage.py`
- [x] Implement grounded RAG drafting with `[POL-XXX-NN]` citation validation, similarity cutoff + `INSUFFICIENT_POLICY_CONTEXT` fallback (verified on 5 out-of-policy golden tickets), and mandatory senior-agent escalation rules in `services/rag_engine.py` & `routers/drafting.py`
- [x] Implement rolling 7-day baseline Pandas Z-score (`Z > 2.0`) spike detection per complaint category in `services/anomaly_detector.py` and expose via `routers/analytics.py`
- [x] Benchmark Track A vs. Track B vs. Hybrid Cascade on `data/golden_eval.json` (including local Ollama `qwen3:4b`), write `tests/test_milestone3.py`, run `pytest -v`, update `task_plan.md`, `progress.md`, and `findings.md`, and STOP for review before Milestone 4
- **Verification Gate**: `pytest -v` passes all 45 tests (10 M1 + 23 M2 + 12 M3) in 22.30s; `all-MiniLM-L6-v2` Recall@3 = `0.8636`, HitRate@3 = `0.8909`, Precision@3 = `0.3333`; 5/5 out-of-policy golden tickets trigger `INSUFFICIENT_POLICY_CONTEXT`; zero hallucinated `[POL-XXX-NN]` citations; live Ollama `qwen3:4b` 60-ticket benchmark logged in `progress.md`.
- **Status:** complete

### Phase 4: Milestone 4 — HITL Review Audit Workflow, Operational Analytics & Track A Calibration
- [x] Implement `services/review_service.py` and `routers/reviews.py` (`POST /reviews/{ticket_id}`, `GET /reviews/{ticket_id}`) supporting `approved_as_is`, `approved_with_edits`, and `rejected` (mandatory `rejection_reason`), exact normalized Levenshtein edit distance ratio (`0.0–1.0`), dwell time (`review_duration_seconds`), ticket status updates, and `senior_agent` sign-off enforcement for `requires_senior_review` tickets
- [x] Extend `services/anomaly_detector.py` and `routers/analytics.py` (`GET /analytics/overview`) with per-category HITL approval/edit/rejection rates, mean edit ratio (weak-policy flagging), and explicitly labeled Estimated Agent Time Saved against configurable manual baseline (default `300s`)
- [x] Add post-hoc temperature-scaling probability calibration for Track A TF-IDF + LR (`services/ml_classifier.py`, `services/train_baseline.py`) and verify calibrated confidence routing (`>= 0.80`) on `data/golden_eval.json`
- [x] Write `tests/test_milestone4.py`, run `pytest -v` across all milestones, update `task_plan.md`, `progress.md`, and `findings.md`, and STOP for review before Phase 5 (Frontend UI)
- **Verification Gate**: `pytest -v` passes all 52 tests (10 M1 + 23 M2 + 12 M3 + 7 M4) in 21.39s; exact Levenshtein edit-ratio math verified; senior-agent sign-off guardrail verified; Track A temperature scaling (`T=0.35`) cuts golden ECE `0.4543 -> 0.1117` and fast-tracks `42/60 (70%)` at `100%` precision under `threshold=0.80`.
- **Status:** complete

### Phase 5: Milestone 5 — Decoupled Streamlit Frontend UI (Customer Portal, HITL Queue & Operations Dashboard)
- [x] Build typed HTTP API client (`frontend/api_client.py`) communicating exclusively with FastAPI via JWT role tokens (`customer`, `agent`, `senior_agent`) with structured error parsing and demo workspace seeding
- [x] Build Streamlit operational interface (`frontend/app.py` + `.streamlit/config.toml`) with sidebar Role & Session Switcher, one-click Seed Demo Data & Policies trigger, and three core views: Customer Portal, Agent Triage & HITL Review Queue (Track A vs. Track B badges, `[POL-XXX-NN]` clauses, escalation banners, editable draft with live dwell-time tracking, Approve As-Is / Approve With Edits / Reject), and Operations & Evaluation Dashboard (7-day Z-score spike alerts, HITL rates & weak-policy flags, labeled Estimated Time Saved, ML-vs-LLM-vs-Hybrid benchmarks & 6x6 confusion matrix)
- [x] Write `tests/test_milestone5.py` testing `frontend/api_client.py` end-to-end against FastAPI (`create_app()`) for role-based access, ticket intake, triage + draft rendering, HITL review submission, and analytics parsing
- [x] Run `pytest -v` across all milestones, update `task_plan.md` and `progress.md`, and STOP for review before Phase 6 (Final Integration & Portfolio Polish)
- **Verification Gate**: `pytest -v` passes all 55 tests (10 M1 + 23 M2 + 12 M3 + 7 M4 + 3 M5) in 23.15s; `py_compile` verifies `frontend/app.py` & `frontend/api_client.py` cleanly; AST check confirms zero direct backend DB/service imports in `frontend/`.
- **Status:** complete

### Phase 6: Milestone 6 — Final Integration, Evaluation Harness & Portfolio Polish
- [x] Implement reproducible evaluation harness in `services/evaluation.py` outputting `data/evaluation_report.json` and `docs/evaluation_summary.md` (calibrated Track A vs. Track B vs. Hybrid Cascade, RAG Recall@3/HitRate@3/OOS abstention, 100% `[POL-XXX-NN]` citation faithfulness audit, and senior-review escalation audit)
- [x] Write `tests/test_milestone6.py` covering evaluation report generation, citation faithfulness invariants, zero secret leaks across tracked files, Docker Compose / init SQL validation, and full end-to-end FastAPI + API client workflow smoke test
- [x] Add MIT `LICENSE` and rewrite `README.md` with problem statement, Mermaid architecture diagram, verified benchmark tables, security/governance summary, and reproducible local quickstart commands
- [x] Run `python -m services.evaluation`, full `pytest -v`, update `task_plan.md`, `progress.md`, and `findings.md`, and verify 100% completion with `check-complete.ps1`
- **Verification Gate**: `pytest -v` passes all 60 tests (10 M1 + 23 M2 + 12 M3 + 7 M4 + 3 M5 + 5 M6) in 25.23s; `data/evaluation_report.json` & `docs/evaluation_summary.md` verified with 0 hallucinated citations (`100.0%` validity), 5/5 OOS abstention, 5/5 Urgency 5 escalation recall, and 0 secret leaks; `check-complete.ps1` confirms all 6 phases complete.
- **Status:** complete

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Root-level modular layout (`app/`, `services/`, `routers/`, `models/`, `data/`, `tests/`, `notebooks/`) | Matches Milestone 1 user prompt and `.gitignore` (`models/*.joblib`, `models/*.pkl`). |
| 18 markdown policy docs (`data/policies/`) + 60-ticket locked `data/golden_eval.json` + 1,500-ticket `data/tickets_synthetic.csv` | Satisfies both Milestone 1 prompt (15–20 policies, 60-ticket golden set) and PDF plan (1,500-ticket corpus, leak-free golden benchmark). |
| Keep Milestone 1 runnable with currently installed Python packages (no unapproved `pip install`) | `scikit-learn 1.6.1`, `pandas 2.2.3`, `numpy 2.1.3`, `joblib 1.4.2`, `pydantic 2.10.3`, `pytest 8.3.4` are already installed; FastAPI/pgvector packages are pinned in `requirements.txt` for Milestone 2. |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| PowerShell double-quote escaping error in inline Python probe | 1 | Used PowerShell here-string piped to `python -`. |
