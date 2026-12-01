"""Milestone 6 verification suite: evaluation harness, citation faithfulness, secret hygiene & E2E smoke test."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db_session
from app.main import create_app
from frontend.api_client import APIError, SupportAPIClient, build_demo_seed_csv, issue_demo_jwt
from routers.drafting import get_draft_llm_provider, get_rag_embedder
from routers.policies import get_policy_embedder
from routers.triage import get_triage_llm_provider
from services.embeddings import LocalHashEmbeddingProvider
from services.evaluation import run_evaluation_report
from services.llm_classifier import MockLLMProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_JSON_PATH = REPO_ROOT / "data" / "evaluation_report.json"
EVAL_MD_PATH = REPO_ROOT / "docs" / "evaluation_summary.md"

SECRET_SCAN_RE = re.compile(
    r"(ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,}|sk-[A-Za-z0-9]{20,}"
    r"|sk-ant-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)


@pytest.fixture()
def db_session() -> Session:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def http_client(db_session: Session) -> TestClient:
    app = create_app()
    local_embedder = LocalHashEmbeddingProvider()
    mock_llm = MockLLMProvider()

    def _override_db():
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_triage_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_draft_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_rag_embedder] = lambda: local_embedder
    app.dependency_overrides[get_policy_embedder] = lambda: local_embedder
    return TestClient(app)


class TestEvaluationHarnessAndFaithfulness:
    def test_generated_evaluation_artifacts_meet_faithfulness_and_retrieval_gates(self) -> None:
        assert EVAL_JSON_PATH.is_file(), "data/evaluation_report.json must exist"
        assert EVAL_MD_PATH.is_file(), "docs/evaluation_summary.md must exist"

        report = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))
        assert report["golden_eval_count"] == 60

        ta = report["triage_comparison"]["track_a_calibrated_ml"]
        assert ta["ece"] < ta["uncalibrated_ece"]
        assert ta["fast_tracked_precision"] == 1.0
        assert ta["fast_tracked_rate"] >= 0.65

        ret = report["rag_retrieval"]
        assert ret["recall_at_k"] >= 0.80
        assert ret["hit_rate_at_k"] >= 0.85
        assert ret["out_of_policy_abstained"] == 5
        assert ret["out_of_policy_count"] == 5

        audit = report["citation_and_escalation_audit"]
        assert audit["total_tickets_audited"] == 60
        assert audit["hallucinated_citation_count"] == 0
        assert audit["citation_validity_rate"] == 1.0
        assert audit["out_of_policy_abstained"] == 5
        assert audit["urgency_5_escalation_recall"] == 1.0

        md_text = EVAL_MD_PATH.read_text(encoding="utf-8")
        assert "Hallucinated `[POL-XXX-NN]` citations" in md_text
        assert "100.0%" in md_text

    def test_evaluation_report_generator_is_reproducible_in_tmp_dir(self, tmp_path: Path) -> None:
        out_json = tmp_path / "eval.json"
        out_md = tmp_path / "eval.md"
        report = run_evaluation_report(
            embedder=LocalHashEmbeddingProvider(),
            llm_provider=MockLLMProvider(),
            json_output=out_json,
            md_output=out_md,
        )
        assert out_json.is_file()
        assert out_md.is_file()
        assert report["citation_and_escalation_audit"]["hallucinated_citation_count"] == 0
        assert report["citation_and_escalation_audit"]["citation_validity_rate"] == 1.0


class TestSecurityAndPortfolioHygiene:
    def test_zero_secret_leaks_across_repository_files(self) -> None:
        assert not (REPO_ROOT / ".env").exists(), ".env must not exist in tracked workspace"
        assert not (REPO_ROOT / "env" / "secrets.json").exists()

        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "models"}
        text_exts = {".py", ".md", ".yml", ".yaml", ".sql", ".json", ".txt", ".ini", ".toml", ".example", ".csv"}

        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in skip_dirs for part in path.parts):
                continue
            if path.suffix.lower() not in text_exts and path.name not in ("LICENSE", ".gitignore"):
                continue
            # Skip pre-commit hook and test files that deliberately contain regex definitions
            if path.name in ("pre-commit", "test_milestone1.py", "test_milestone6.py"):
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert not SECRET_SCAN_RE.search(content), f"Potential secret detected in {path}"

    def test_portfolio_files_exist(self) -> None:
        assert (REPO_ROOT / "LICENSE").is_file()
        assert "MIT License" in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "```mermaid" in readme
        assert "Estimated Time Saved" in readme
        assert "pytest" in readme


class TestFullEndToEndIntegrationSmoke:
    def test_full_pipeline_policy_intake_triage_draft_senior_review_analytics(
        self, http_client: TestClient
    ) -> None:
        customer = SupportAPIClient(
            base_url="http://testserver",
            token=issue_demo_jwt("smoke-cust", "customer"),
            http_client=http_client,
        )
        agent = SupportAPIClient(
            base_url="http://testserver",
            token=issue_demo_jwt("smoke-agent", "agent"),
            http_client=http_client,
        )
        senior = SupportAPIClient(
            base_url="http://testserver",
            token=issue_demo_jwt("smoke-senior", "senior_agent"),
            http_client=http_client,
        )

        # 1. Seed all 53 policies
        pol_res = agent.ingest_policies()
        assert pol_res.total_clauses == 53

        # 2. Customer submits high-risk chargeback + attorney complaint with PII
        created = customer.create_ticket(
            subject="Chargeback filed with Visa and contacting my attorney",
            body=(
                "Reach me at legal.customer@example.com or 555-888-9999. "
                "My card 4532-1111-2222-3333 was billed twice and I filed a chargeback dispute."
            ),
            order_id="ORD-2026-88001",
        )
        assert "[REDACTED_EMAIL]" in created.body_clean
        assert "[REDACTED_PHONE]" in created.body_clean
        assert "[REDACTED_CARD]" in created.body_clean

        # 3. Hybrid triage flags senior review
        triage = agent.triage_ticket(created.id, force_llm=True)
        assert triage.requires_senior_review is True
        assert triage.urgency == 5

        # 4. Grounded draft returns verified [POL-XXX-NN] citations
        draft = agent.generate_draft(created.id, top_k=3, similarity_threshold=0.05)
        assert draft.status == "GROUNDED_DRAFT"
        assert len(draft.cited_policy_codes) >= 1

        # 5. Standard agent blocked from closing; senior agent resolves with explicit sign-off
        with pytest.raises(APIError) as exc_403:
            agent.submit_review(
                created.id,
                disposition="approved_as_is",
                draft_id=draft.draft_id,
                review_duration_seconds=50,
                senior_signoff=True,
            )
        assert exc_403.value.status_code == 403
        assert exc_403.value.code == "SENIOR_REVIEW_REQUIRED"

        review = senior.submit_review(
            created.id,
            disposition="approved_as_is",
            draft_id=draft.draft_id,
            review_duration_seconds=65,
            senior_signoff=True,
        )
        assert review.ticket_status == "resolved"
        assert review.senior_signoff is True

        # 6. Upload multi-day demo CSV and verify analytics overview & active spike
        batch = agent.upload_tickets_csv("smoke_spike.csv", build_demo_seed_csv())
        assert batch.ingested_count == 31

        overview = agent.get_analytics_overview(manual_baseline_seconds=300)
        assert overview.total_tickets == 32
        assert overview.hitl_metrics.total_reviews == 1
        assert overview.time_saved_estimate.total_estimated_seconds_saved == 235.0
        assert any(s.category == "Delivery Delay" and s.is_spike for s in overview.active_spikes)
