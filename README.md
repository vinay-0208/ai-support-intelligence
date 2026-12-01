# AI Customer Support Intelligence System

An auditable, production-style e-commerce customer support decision-support platform combining **dual-track ticket triage (calibrated TF-IDF + Logistic Regression vs. structured LLM)**, **pgvector semantic policy RAG with zero-hallucination citation enforcement**, **rolling 7-day Z-score anomaly spike detection**, and a **human-in-the-loop (HITL) review & senior-signoff audit workspace**.

> **Engineering Positioning:** Engineered as an auditable decision-support system rather than an autonomous customer-facing chatbot. Every draft is grounded strictly in versioned `[POL-XXX-NN]` policy clauses and requires explicit human verification before customer dispatch.

---

## System Architecture

```mermaid
flowchart LR
    C["Customer / Batch CSV Intake"] --> SEC["Security Boundary (PII Redaction, 5 MB & Formula Guard, JWT RBAC)"]
    SEC --> DB[("PostgreSQL 16 + pgvector (Least-Privilege Role)")]
    SEC --> TA["Track A: Calibrated TF-IDF + LR (T=0.35, <2 ms)"]
    TA -->|"conf >= 0.80 (70% fast-track)"| QUEUE["Agent Triage & HITL Queue"]
    TA -->|"conf < 0.80 (escalate)"| XML["XML Isolation (<customer_ticket>)"]
    XML --> TB["Track B: Structured LLM (Ollama / Mock, Strict JSON)"]
    TB --> QUEUE
    QUEUE --> RAG["Semantic Policy RAG (all-MiniLM-L6-v2, Top-3 Cosine)"]
    RAG --> CITE{"Citation & Cutoff Guard (sim >= 0.49, 0 Hallucinations)"}
    CITE -->|"Valid [POL-XXX-NN]"| HITL["HITL Review (Approve / Edit / Reject + Levenshtein Diff)"]
    CITE -->|"Below Cutoff / Invalid"| ABS["INSUFFICIENT_POLICY_CONTEXT (Senior Escalation)"]
    ABS --> HITL
    HITL -->|"Urgency 5 / Legal / Chargeback"| SEN["Senior Agent Sign-Off Gate (403 Without Sign-Off)"]
    SEN --> DB
    HITL --> DB
    DB --> OPS["Operations Dashboard (7-Day Z-Score Spikes, HITL Rates, Est. Time Saved)"]
```

---

## Verified Empirical Benchmarks

All metrics below are reproduced from the locked 60-ticket hand-crafted golden evaluation dataset ([data/golden_eval.json](data/golden_eval.json): 55 in-policy + 5 out-of-policy tickets, 10 per category, zero training leakage) and exported to [data/baseline_metrics.json](data/baseline_metrics.json), [data/milestone3_metrics.json](data/milestone3_metrics.json), [data/evaluation_report.json](data/evaluation_report.json), and [docs/evaluation_summary.md](docs/evaluation_summary.md).

### 1. Dual-Track Triage & Hybrid Confidence Cascade

| Pipeline | Accuracy | Macro F1 | ECE | Mean Latency (ms) | p95 Latency (ms) | LLM Escalation Rate |
|---|---:|---:|---:|---:|---:|---:|
| **Track A — Calibrated TF-IDF + LR (`T=0.35`)** | **0.9333** | **0.9331** | **0.1117** | **1.16** | **2.63** | **0.0%** |
| Track B — Live Local Ollama (`ollama:qwen3:4b`) | 0.8167 | 0.8099 | N/A | 5,646.91 | 6,387.77 | 100.0% |
| **Hybrid Cascade (Live `ollama:qwen3:4b`, 45% escalated)** | **0.9000** | **0.8997** | N/A | **2,500.64** | **5,968.32** | **45.0%** |
| Hybrid Cascade (Calibrated Track A `t=0.80` → Offline Mock) | 1.0000 | 1.0000 | N/A | 1.24 | 2.96 | 30.0% |

- **Post-Hoc Temperature Scaling Impact:** Fitting temperature `T = 0.35` strictly on a 15% synthetic calibration split reduced unseen golden ECE by **75.4%** (`0.4543 → 0.1117`). At the `0.80` cascade threshold, Track A fast-tracking rose from `0/60 (0%)` to **`42/60 (70.0%)` at `100.0%` precision**, while all 4 Track A misclassifications remained below `0.80` and automatically escalated to Track B.
- **Live Ollama `qwen3:4b` Secondary Signals:** `60/60` valid strict Pydantic JSON outputs, `65.0%` sentiment accuracy, and **`96.7%` (58/60) urgency accuracy within ±1**.

### 2. Semantic Policy RAG Retrieval (`top_k = 3`, 53 Policy Clauses)

| Embedding Provider | Recall@3 (55 In-Policy) | HitRate@3 (55 In-Policy) | Precision@3 | Out-of-Policy Abstention (5 OOS) |
|---|---:|---:|---:|---:|
| `local_hash_384` (Offline Hashing) | 0.4727 | 0.5091 | 0.2000 | 4/5 (80.0%) |
| **`sentence-transformers/all-MiniLM-L6-v2`** | **0.8636** | **0.8909** (49/55) | **0.3333** | **5/5 (100.0%)** |

### 3. Citation Faithfulness & Escalation Audit

| Audit Invariant | Verified Result |
|---|---|
| Total golden tickets audited | 60 (55 in-policy + 5 out-of-policy) |
| Hallucinated `[POL-XXX-NN]` policy citations | **0** |
| Programmatic citation validity rate | **100.0%** |
| Out-of-policy abstention (`INSUFFICIENT_POLICY_CONTEXT`) | **5/5 (100.0%)** |
| Urgency 5 critical tickets flagged `requires_senior_review` | **5/5 (100.0%)** |

> **Honest KPI Labeling:** Dashboard time-saved metrics compare tracked HITL dwell time against a configurable manual baseline (default `300s`) and are explicitly labeled as *"Estimated Time Saved (Benchmark Simulation vs. 5.0-min Manual Baseline — Pending Live Production Study)"*.

---

## Security & Governance Guardrails

- **PII Redaction & HTML Stripping (`app/security.py`):** Strips `<script>`/`<style>`/HTML tags and masks emails (`[REDACTED_EMAIL]`), phone numbers (`[REDACTED_PHONE]`), 13–19 digit card numbers (`[REDACTED_CARD]`), and bank/account/SSN numbers (`[REDACTED_ACCOUNT]`) prior to any external LLM call while preserving non-PII order IDs.
- **CSV Upload Hardening (`app/security.py`):** Enforces `.csv` extension, allowed MIME types, 5 MB max file size (`413`), required schema columns (`subject`, `body`, `created_at`), and spreadsheet formula-injection rejection (`400`, `CSV_FORMULA_INJECTION`) for cells beginning with `=`, `+`, `-`, or `@`.
- **Prompt-Injection Isolation (`services/llm_classifier.py`):** Escapes embedded boundary tags and wraps untrusted customer text strictly inside `<customer_ticket>...</customer_ticket>` XML delimiters with system-level data-only instructions and strict Pydantic JSON validation.
- **Strict Boundary Schemas (`app/schemas.py`):** Enforces `ConfigDict(extra="forbid")` and explicit length/range bounds across all API request payloads with a uniform error envelope (`{"error": {"code", "message", "details"}}`).
- **JWT RBAC & Senior Sign-Off (`app/security.py`, `services/review_service.py`):** HS256 JWT separation across `customer`, `agent`, and `senior_agent` roles; tickets flagged `requires_senior_review` fail closed with `403 SENIOR_REVIEW_REQUIRED` unless closed by a `senior_agent` with explicit `senior_signoff=true`.
- **Least-Privilege Database Role (`docker/init-db.sql`):** Revokes `PUBLIC` schema creation and provisions `support_app` (`NOSUPERUSER NOCREATEDB NOCREATEROLE`) with DML-only table/sequence grants.
- **Zero Secrets in Git:** Enforced via `.gitignore`, `.githooks/pre-commit`, and automated repository secret scanning in `tests/test_milestone6.py`.

---

## Local Quickstart

### 1. Environment Setup
```powershell
Copy-Item .env.example .env
pip install -r requirements.txt
```

### 2. Start PostgreSQL 16 + `pgvector` (Docker)
```powershell
docker compose up -d
docker compose ps
```

### 3. Train Calibrated Track A Baseline & Run Evaluation Harness
```powershell
python -m services.train_baseline
python -m services.evaluation
```

### 4. Start FastAPI Backend
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 5. Start Decoupled Streamlit Operations Console
```powershell
streamlit run frontend/app.py
```
Use the sidebar **Role & Session Switcher** (`Customer`, `Support Agent`, `Senior Agent`) and click **Seed demo data and policies** to populate all 53 policy clauses and a curated multi-day demo ticket set with an active Z-score spike.

### 6. Run Full Test Suite
```powershell
pytest -v
```

---

## Repository Structure

```text
ai-support-intelligence/
├── app/                     # FastAPI entrypoint, config, SQLAlchemy/pgvector ORM, schemas, security
├── routers/                 # Thin REST endpoints (tickets, triage, policies, drafting, reviews, analytics)
├── services/                # ML classifier, LLM cascade, embeddings, RAG engine, HITL reviews, anomaly & eval
├── frontend/                # Decoupled Streamlit UI & typed HTTP API client (zero backend imports)
├── data/
│   ├── policies/            # 18 realistic e-commerce policy markdown docs (53 unique [POL-XXX-NN] clauses)
│   ├── golden_eval.json     # Locked 60-ticket hand-crafted evaluation dataset
│   ├── tickets_synthetic.csv# Reproducible 1,500-ticket training/test corpus
│   └── *_metrics.json       # Exported baseline, Milestone 3, and Milestone 6 evaluation reports
├── docker/init-db.sql       # pgvector extension + least-privilege support_app role bootstrap
├── docker-compose.yml       # PostgreSQL 16 + pgvector container definition
├── docs/                    # Implementation plan PDF & generated evaluation_summary.md
├── models/                  # Serialized .joblib artifacts (gitignored)
└── tests/                   # 6-milestone pytest verification suite
```

## License

Released under the [MIT License](LICENSE).
