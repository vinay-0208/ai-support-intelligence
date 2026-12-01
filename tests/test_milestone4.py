"""Milestone 4 verification suite: HITL review audit workflow, senior guardrails, analytics & Track A calibration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import AgentReview, Base, DraftResponse, Prediction, Ticket, get_db_session
from app.main import create_app
from app.security import create_access_token
from routers.drafting import get_draft_llm_provider, get_rag_embedder
from routers.policies import get_policy_embedder
from routers.triage import get_triage_llm_provider
from services.embeddings import LocalHashEmbeddingProvider
from services.llm_classifier import MockLLMProvider
from services.ml_classifier import BaselineTicketClassifier, combine_ticket_text
from services.review_service import levenshtein_distance, normalized_edit_distance

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_EVAL_PATH = REPO_ROOT / "data" / "golden_eval.json"
MODEL_ARTIFACT_PATH = REPO_ROOT / "models" / "baseline_tfidf_lr.joblib"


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
def client(db_session: Session) -> TestClient:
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


@pytest.fixture()
def customer_headers() -> dict:
    return {"Authorization": f"Bearer {create_access_token('cust-m4', 'customer')}"}


@pytest.fixture()
def agent_headers() -> dict:
    return {"Authorization": f"Bearer {create_access_token('agent-m4', 'agent')}"}


@pytest.fixture()
def senior_headers() -> dict:
    return {"Authorization": f"Bearer {create_access_token('senior-m4', 'senior_agent')}"}


def _seed_ticket_with_draft(
    db: Session,
    key: str,
    category: str,
    subject: str,
    body: str,
    draft_text: str,
    *,
    sentiment: str = "Neutral",
    urgency: int = 2,
    insufficient_context: bool = False,
) -> tuple[Ticket, DraftResponse]:
    ticket = Ticket(
        content_hash=f"{key:0<64}"[:64],
        subject_raw=subject,
        body_raw=body,
        subject_clean=subject,
        body_clean=body,
        source="form",
        status="triaged",
        created_at=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
    )
    db.add(ticket)
    db.flush()

    db.add(
        Prediction(
            ticket_id=ticket.id,
            ml_category=category,
            ml_confidence=0.91,
            ml_latency_ms=0.5,
            sentiment=sentiment,
            urgency_score=urgency,
            routed_source="ml",
        )
    )
    draft = DraftResponse(
        ticket_id=ticket.id,
        draft_text=draft_text,
        cited_chunk_ids=[] if insufficient_context else ["chunk-1"],
        insufficient_context=insufficient_context,
    )
    db.add(draft)
    db.commit()
    db.refresh(ticket)
    db.refresh(draft)
    return ticket, draft


class TestLevenshteinMath:
    def test_exact_levenshtein_and_normalized_edit_ratio(self) -> None:
        assert levenshtein_distance("hello", "hello") == 0
        assert normalized_edit_distance("hello", "hello") == 0.0

        # 2 character substitutions in a 10-character string -> 2 / 10 = 0.2
        assert levenshtein_distance("0123456789", "01234567XX") == 2
        assert normalized_edit_distance("0123456789", "01234567XX") == 0.2

        # 1 insertion ("hello" -> "hellos") -> 1 / 6 = 0.1667
        assert levenshtein_distance("hello", "hellos") == 1
        assert normalized_edit_distance("hello", "hellos") == round(1 / 6, 4)

        # Completely distinct equal-length strings -> 1.0
        assert normalized_edit_distance("abcd", "wxyz") == 1.0
        assert normalized_edit_distance("nonempty", "") == 1.0
        assert normalized_edit_distance("", "") == 0.0


class TestHITLReviewWorkflow:
    def test_approved_as_is_persists_zero_edit_ratio_and_resolves_ticket(
        self, client: TestClient, db_session: Session, agent_headers: dict, customer_headers: dict
    ) -> None:
        draft_txt = "Your unworn jacket is eligible for return within 30 days under [POL-RET-01]."
        ticket, draft = _seed_ticket_with_draft(
            db_session,
            key="asis-1",
            category="Refund Request",
            subject="Return jacket within 30 days",
            body="Unworn jacket with tags attached, delivered 10 days ago.",
            draft_text=draft_txt,
        )

        # Customer role forbidden from submitting reviews
        assert (
            client.post(
                f"/reviews/{ticket.id}",
                headers=customer_headers,
                json={"disposition": "approved_as_is", "review_duration_seconds": 30},
            ).status_code
            == 403
        )

        # Submitting modified text under approved_as_is must fail validation
        bad_resp = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "approved_as_is",
                "final_text": "Modified text should fail approved_as_is",
                "review_duration_seconds": 30,
            },
        )
        assert bad_resp.status_code == 422
        assert bad_resp.json()["error"]["code"] == "APPROVED_AS_IS_MODIFIED"

        # Valid approved_as_is
        resp = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "approved_as_is",
                "draft_id": draft.id,
                "review_duration_seconds": 42,
                "agent_notes": "Verified [POL-RET-01].",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["disposition"] == "approved_as_is"
        assert data["edit_distance_ratio"] == 0.0
        assert data["review_duration_seconds"] == 42
        assert data["final_text"] == draft_txt
        assert data["ticket_status"] == "resolved"
        assert data["reviewer_id"] == "agent-m4"

        # Audit trail retrievable via GET /reviews/{ticket_id}
        hist = client.get(f"/reviews/{ticket.id}", headers=agent_headers)
        assert hist.status_code == 200
        assert len(hist.json()) == 1

    def test_approved_with_edits_computes_exact_edit_ratio(
        self, client: TestClient, db_session: Session, agent_headers: dict
    ) -> None:
        draft_txt = "01234567890123456789"  # 20 chars
        edited_txt = "0123456789012345XXXX"  # 4 substitutions -> 4 / 20 = 0.2
        ticket, _ = _seed_ticket_with_draft(
            db_session,
            key="edit-1",
            category="Delivery Delay",
            subject="Check shipment status",
            body="Package has been in transit for 4 days.",
            draft_text=draft_txt,
        )

        # Identical text rejected under approved_with_edits
        same_resp = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "approved_with_edits",
                "final_text": draft_txt,
                "review_duration_seconds": 55,
            },
        )
        assert same_resp.status_code == 422
        assert same_resp.json()["error"]["code"] == "NO_EDITS_DETECTED"

        resp = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "approved_with_edits",
                "final_text": edited_txt,
                "review_duration_seconds": 65,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["disposition"] == "approved_with_edits"
        assert body["edit_distance_ratio"] == 0.2
        assert body["review_duration_seconds"] == 65
        assert body["ticket_status"] == "resolved"

    def test_rejected_draft_requires_reason_and_updates_status(
        self, client: TestClient, db_session: Session, agent_headers: dict
    ) -> None:
        ticket, _ = _seed_ticket_with_draft(
            db_session,
            key="rej-1",
            category="Order Cancellation",
            subject="Cancel order placed 10 minutes ago",
            body="Please cancel my order while still in processing.",
            draft_text="Initial draft missing order confirmation details [POL-CAN-01].",
        )

        # Missing rejection_reason must fail closed with 422
        missing_reason = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "rejected",
                "review_duration_seconds": 40,
            },
        )
        assert missing_reason.status_code == 422
        assert missing_reason.json()["error"]["code"] == "MISSING_REJECTION_REASON"

        # Valid rejection updates status to needs_rework and sets edit_distance_ratio == 1.0
        resp = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "rejected",
                "review_duration_seconds": 40,
                "rejection_reason": "Draft failed to address free-shipping threshold recalculation [POL-CAN-06].",
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["disposition"] == "rejected"
        assert body["edit_distance_ratio"] == 1.0
        assert body["ticket_status"] == "needs_rework"
        assert "POL-CAN-06" in body["rejection_reason"]


class TestSeniorReviewGuardrail:
    def test_flagged_ticket_blocked_from_auto_close_until_senior_signoff(
        self,
        client: TestClient,
        db_session: Session,
        agent_headers: dict,
        senior_headers: dict,
    ) -> None:
        draft_txt = "Your dispute has been escalated to Billing Compliance per [POL-PAY-07]."
        ticket, _ = _seed_ticket_with_draft(
            db_session,
            key="sen-1",
            category="Payment Failure",
            subject="Filed a Visa chargeback - refund me directly",
            body="I already filed a chargeback with my bank and spoke with my attorney.",
            draft_text=draft_txt,
            sentiment="Negative",
            urgency=5,
        )

        # 1. Standard agent attempting to approve & close is blocked with 403
        blocked_agent = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "approved_as_is",
                "review_duration_seconds": 50,
                "senior_signoff": True,
            },
        )
        assert blocked_agent.status_code == 403
        assert blocked_agent.json()["error"]["code"] == "SENIOR_REVIEW_REQUIRED"

        # 2. Senior agent without explicit senior_signoff=True is ALSO blocked
        blocked_no_flag = client.post(
            f"/reviews/{ticket.id}",
            headers=senior_headers,
            json={
                "disposition": "approved_as_is",
                "review_duration_seconds": 50,
                "senior_signoff": False,
            },
        )
        assert blocked_no_flag.status_code == 403
        assert blocked_no_flag.json()["error"]["code"] == "SENIOR_REVIEW_REQUIRED"

        # Confirm ticket was NOT resolved
        db_session.refresh(ticket)
        assert ticket.status != "resolved"

        # 3. Standard agent CAN reject and escalate flagged ticket to senior queue
        rej_resp = client.post(
            f"/reviews/{ticket.id}",
            headers=agent_headers,
            json={
                "disposition": "rejected",
                "review_duration_seconds": 35,
                "rejection_reason": "Escalating active chargeback + attorney threat to senior compliance.",
            },
        )
        assert rej_resp.status_code == 201
        assert rej_resp.json()["ticket_status"] == "escalated_senior_review"

        # 4. Senior agent with explicit senior_signoff=True resolves cleanly
        signed_resp = client.post(
            f"/reviews/{ticket.id}",
            headers=senior_headers,
            json={
                "disposition": "approved_as_is",
                "review_duration_seconds": 80,
                "senior_signoff": True,
                "agent_notes": "Compliance verified no double-refund issued.",
            },
        )
        assert signed_resp.status_code == 201
        body = signed_resp.json()
        assert body["senior_signoff"] is True
        assert body["reviewer_role"] == "senior_agent"
        assert body["ticket_status"] == "resolved"
        assert body["requires_senior_review"] is True


class TestOperationalAnalyticsAndCalibration:
    def test_overview_hitl_rates_weak_policy_flag_and_time_saved_estimate(
        self, client: TestClient, db_session: Session, agent_headers: dict
    ) -> None:
        # Category 1: Refund Request -> 2 approved_as_is (dwell 60s, 90s; edit 0.0) -> strong policy
        t1, _ = _seed_ticket_with_draft(
            db_session, "an-1", "Refund Request", "Return 1", "Return jacket within 30 days.", "Draft A [POL-RET-01]."
        )
        t2, _ = _seed_ticket_with_draft(
            db_session, "an-2", "Refund Request", "Return 2", "Return coat within 30 days.", "Draft B [POL-RET-01]."
        )
        # Category 2: Delivery Delay -> 1 approved_with_edits (dwell 120s; edit 0.5) + 1 rejected (dwell 45s; edit 1.0) -> weak policy
        t3, _ = _seed_ticket_with_draft(
            db_session, "an-3", "Delivery Delay", "Late 1", "Shipment delayed.", "0123456789"
        )
        t4, _ = _seed_ticket_with_draft(
            db_session, "an-4", "Delivery Delay", "Late 2", "Parcel stalled.", "Draft D [POL-SHP-04]."
        )

        assert client.post(
            f"/reviews/{t1.id}", headers=agent_headers, json={"disposition": "approved_as_is", "review_duration_seconds": 60}
        ).status_code == 201
        assert client.post(
            f"/reviews/{t2.id}", headers=agent_headers, json={"disposition": "approved_as_is", "review_duration_seconds": 90}
        ).status_code == 201
        assert client.post(
            f"/reviews/{t3.id}",
            headers=agent_headers,
            json={"disposition": "approved_with_edits", "final_text": "01234XXXXX", "review_duration_seconds": 120},
        ).status_code == 201
        assert client.post(
            f"/reviews/{t4.id}",
            headers=agent_headers,
            json={"disposition": "rejected", "review_duration_seconds": 45, "rejection_reason": "Missing carrier trace clause."},
        ).status_code == 201

        resp = client.get("/analytics/overview?manual_baseline_seconds=300", headers=agent_headers)
        assert resp.status_code == 200
        data = resp.json()

        hitl = data["hitl_metrics"]
        assert hitl["total_reviews"] == 4
        assert hitl["approved_as_is_rate"] == 0.5
        assert hitl["approved_with_edits_rate"] == 0.25
        assert hitl["rejection_rate"] == 0.25
        assert hitl["overall_approval_rate"] == 0.75
        # Mean edit ratio across 4 reviews: (0.0 + 0.0 + 0.5 + 1.0) / 4 = 0.375
        assert hitl["mean_edit_distance_ratio"] == 0.375

        by_cat = {row["category"]: row for row in hitl["by_category"]}
        assert by_cat["Refund Request"]["weak_policy_flag"] is False
        assert by_cat["Delivery Delay"]["weak_policy_flag"] is True
        assert by_cat["Delivery Delay"]["mean_edit_distance_ratio"] == 0.75

        ts = data["time_saved_estimate"]
        assert ts["is_estimate"] is True
        assert "Estimated Time Saved" in ts["disclaimer_label"]
        assert "Pending Live Production Study" in ts["disclaimer_label"]
        assert ts["manual_baseline_seconds"] == 300
        # Only 3 approved reviews (60s, 90s, 120s -> mean 90s) count toward time saved
        assert ts["approved_review_count"] == 3
        assert ts["mean_review_duration_seconds"] == 90.0
        # Total saved = (300-60) + (300-90) + (300-120) = 240 + 210 + 180 = 630s
        assert ts["mean_seconds_saved_per_ticket"] == 210.0
        assert ts["total_estimated_seconds_saved"] == 630.0
        assert ts["total_estimated_hours_saved"] == round(630.0 / 3600.0, 4)

    def test_calibrated_track_a_improves_ece_and_fast_tracks_at_080(self) -> None:
        clf = BaselineTicketClassifier.load(MODEL_ARTIFACT_PATH)
        assert clf.calibration_temperature < 1.0

        golden = json.loads(GOLDEN_EVAL_PATH.read_text(encoding="utf-8"))
        texts = [combine_ticket_text(g["subject"], g["body"]) for g in golden]
        labels = [g["category"] for g in golden]

        cal_eval = clf.evaluate(texts, labels)
        saved_temp = clf.calibration_temperature
        clf.calibration_temperature = 1.0
        uncal_eval = clf.evaluate(texts, labels)
        clf.calibration_temperature = saved_temp

        assert cal_eval["ece"] < uncal_eval["ece"], "Temperature calibration must reduce ECE"
        assert cal_eval["ece"] < 0.20

        # Verify >= 0.80 fast-track precision aligns cleanly with empirical accuracy
        preds = [clf.predict_one(g["subject"], g["body"]) for g in golden]
        fast_tracked = [(p, lbl) for p, lbl in zip(preds, labels) if p.confidence >= 0.80]
        assert len(fast_tracked) >= 30, f"Expected >=50% fast-tracked at 0.80, got {len(fast_tracked)}/60"
        fast_precision = sum(1 for p, lbl in fast_tracked if p.category == lbl) / len(fast_tracked)
        assert fast_precision >= 0.95, f"Fast-track precision too low: {fast_precision}"
