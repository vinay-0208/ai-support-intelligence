"""Milestone 5 verification suite: decoupled frontend API client end-to-end against FastAPI."""

from __future__ import annotations

import ast
import py_compile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db_session
from app.main import create_app
from frontend.api_client import (
    APIError,
    AnalyticsOverviewItem,
    SupportAPIClient,
    issue_demo_jwt,
)
from routers.drafting import get_draft_llm_provider, get_rag_embedder
from routers.policies import get_policy_embedder
from routers.triage import get_triage_llm_provider
from services.embeddings import LocalHashEmbeddingProvider
from services.llm_classifier import MockLLMProvider

REPO_ROOT = Path(__file__).resolve().parent.parent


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
def test_http_client(db_session: Session) -> TestClient:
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


def _client_for_role(http_client: TestClient, role: str | None) -> SupportAPIClient:
    token = issue_demo_jwt(subject=f"test-{role}", role=role) if role else None  # type: ignore[arg-type]
    return SupportAPIClient(base_url="http://testserver", token=token, http_client=http_client)


class TestFrontendDecouplingAndSyntax:
    def test_frontend_has_no_direct_backend_imports_and_compiles(self) -> None:
        forbidden_roots = {"app", "services", "routers", "sqlalchemy", "fastapi"}
        for rel in ("frontend/api_client.py", "frontend/app.py"):
            path = REPO_ROOT / rel
            assert path.is_file()
            py_compile.compile(str(path), doraise=True)

            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        assert root not in forbidden_roots, f"{rel} must not import {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    assert root not in forbidden_roots, f"{rel} must not import from {node.module}"


class TestFrontendAPIClientRoleAccess:
    def test_role_enforcement_across_customer_agent_and_unauthenticated(
        self, test_http_client: TestClient
    ) -> None:
        anon = _client_for_role(test_http_client, None)
        customer = _client_for_role(test_http_client, "customer")

        # Health endpoint is public
        health = anon.health()
        assert health.status == "ok"

        # Unauthenticated fails closed with 401
        with pytest.raises(APIError) as exc_401:
            anon.list_tickets()
        assert exc_401.value.status_code == 401
        assert exc_401.value.code == "MISSING_TOKEN"

        # Customer can submit a ticket
        created = customer.create_ticket(
            subject="Return unworn jacket within 30 days",
            body="Contact me at shopper@example.com. Jacket is unworn with tags attached.",
            order_id="ORD-2026-77001",
        )
        assert created.ml_category == "Refund Request"
        assert "shopper@example.com" not in created.body_clean
        assert "[REDACTED_EMAIL]" in created.body_clean

        # Customer is blocked with 403 on agent endpoints
        for fn in (
            lambda: customer.list_tickets(),
            lambda: customer.ingest_policies(),
            lambda: customer.get_analytics_overview(),
            lambda: customer.upload_tickets_csv("b.csv", b"subject,body,created_at\nHi,Complaint text here,2026-12-01T10:00:00Z\n"),
            lambda: customer.submit_review(created.id, disposition="approved_as_is", review_duration_seconds=30),
        ):
            with pytest.raises(APIError) as exc_403:
                fn()
            assert exc_403.value.status_code == 403
            assert exc_403.value.code == "INSUFFICIENT_ROLE"


class TestFrontendEndToEndWorkflow:
    def test_seed_demo_triage_draft_review_and_analytics_end_to_end(
        self, test_http_client: TestClient
    ) -> None:
        agent = _client_for_role(test_http_client, "agent")
        senior = _client_for_role(test_http_client, "senior_agent")

        # 1. One-click demo seed populates 53 policies + curated multi-day demo tickets
        seed = agent.seed_demo_workspace()
        assert seed.policies_seeded == 53
        assert seed.tickets_ingested == 31
        assert seed.tickets_duplicated == 0

        # Idempotent re-seed skips duplicates cleanly
        seed2 = agent.seed_demo_workspace()
        assert seed2.tickets_ingested == 0
        assert seed2.tickets_duplicated == 31

        # 2. Verify rolling 7-day spike alert fires on the seeded Delivery Delay burst
        spikes = agent.get_analytics_spikes()
        assert any(s.category == "Delivery Delay" and s.is_spike for s in spikes)

        # 3. Inspect queue, run dual-track triage + grounded draft + HITL approved_with_edits
        refund_tickets = agent.list_tickets(category="Refund Request", limit=10)
        assert len(refund_tickets) >= 1
        target = next(t for t in refund_tickets if "jacket" in t.subject_clean.lower())

        triage = agent.triage_ticket(target.id, force_llm=True)
        assert triage.llm_category == "Refund Request"
        assert triage.sentiment is not None
        assert triage.urgency is not None

        # Verify model-disagreement correction on the out-of-policy MacBook trade-in ticket
        trade_in = next(t for t in agent.list_tickets(limit=50) if "trade-in" in t.subject_clean.lower())
        trade_in_triage = agent.triage_ticket(trade_in.id, force_llm=True)
        assert trade_in_triage.llm_category == "Account / Other"

        draft = agent.generate_draft(target.id, top_k=3, similarity_threshold=0.05)
        assert draft.status == "GROUNDED_DRAFT"
        assert len(draft.cited_policy_codes) >= 1
        assert len(draft.retrieved_chunks) == 3

        edited_reply = draft.draft_text + "\nWarm regards, Velora Support."
        review = agent.submit_review(
            target.id,
            disposition="approved_with_edits",
            draft_id=draft.draft_id,
            final_text=edited_reply,
            review_duration_seconds=75,
            agent_notes="Added warm sign-off.",
        )
        assert review.disposition == "approved_with_edits"
        assert 0.0 < review.edit_distance_ratio < 1.0
        assert review.ticket_status == "resolved"

        audit_log = agent.list_reviews(target.id)
        assert len(audit_log) == 1
        assert audit_log[0].review_id == review.review_id

        # 4. Senior-agent guardrail enforced end-to-end on seeded chargeback + attorney ticket
        all_tickets = agent.list_tickets(limit=50)
        flagged = next(t for t in all_tickets if "chargeback" in t.subject_clean.lower())
        flagged_triage = agent.triage_ticket(flagged.id, force_llm=True)
        assert flagged_triage.requires_senior_review is True
        flagged_draft = agent.generate_draft(flagged.id, top_k=3, similarity_threshold=0.05)

        with pytest.raises(APIError) as exc_senior:
            agent.submit_review(
                flagged.id,
                disposition="approved_as_is",
                draft_id=flagged_draft.draft_id,
                review_duration_seconds=60,
                senior_signoff=True,
            )
        assert exc_senior.value.status_code == 403
        assert exc_senior.value.code == "SENIOR_REVIEW_REQUIRED"

        senior_review = senior.submit_review(
            flagged.id,
            disposition="approved_as_is",
            draft_id=flagged_draft.draft_id,
            review_duration_seconds=90,
            senior_signoff=True,
            agent_notes="Senior compliance sign-off completed.",
        )
        assert senior_review.senior_signoff is True
        assert senior_review.ticket_status == "resolved"

        # 5. Analytics overview parses HITL rates + explicitly labeled Estimated Time Saved
        overview = agent.get_analytics_overview(manual_baseline_seconds=300)
        assert isinstance(overview, AnalyticsOverviewItem)
        assert overview.total_tickets == 31
        assert overview.hitl_metrics.total_reviews == 2
        assert overview.hitl_metrics.overall_approval_rate == 1.0
        assert overview.time_saved_estimate.is_estimate is True
        assert "Estimated Time Saved" in overview.time_saved_estimate.disclaimer_label
        assert overview.time_saved_estimate.approved_review_count == 2
        # Saved = (300 - 75) + (300 - 90) = 225 + 210 = 435s
        assert overview.time_saved_estimate.total_estimated_seconds_saved == 435.0
