"""Regression tests verifying fixes from the full project security and correctness audit."""

from __future__ import annotations

from typing import Generator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.database import Base, DraftResponse, PolicyChunk, Prediction, Ticket, get_db_session
from app.main import create_app
from app.security import create_access_token, detect_formula_injection, redact_pii
from services.llm_classifier import OllamaLLMProvider


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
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

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    return TestClient(app)


@pytest.fixture()
def agent_headers() -> dict:
    token = create_access_token(subject="agent-audit", role="agent")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def customer_headers() -> dict:
    token = create_access_token(subject="cust-audit", role="customer")
    return {"Authorization": f"Bearer {token}"}


def test_policy_ingest_rejects_path_traversal(client: TestClient, agent_headers: dict) -> None:
    resp = client.post(
        "/policies/ingest",
        headers=agent_headers,
        json={"policies_dir": "../"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_POLICIES_DIR"


def test_production_settings_fail_closed_on_default_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        Settings(app_env="production")


def test_redact_pii_preserves_non_luhn_tracking_number() -> None:
    text = "Tracking 794644790138013 is delayed; card 4111 1111 1111 1111 was charged."
    cleaned = redact_pii(text)
    assert "794644790138013" in cleaned
    assert "[REDACTED_CARD]" in cleaned
    assert "4111" not in cleaned


def test_csv_formula_detection_allows_benign_text_and_blocks_formulas() -> None:
    assert detect_formula_injection("- item arrived cracked") is False
    assert detect_formula_injection("@support please check") is False
    assert detect_formula_injection("+1 555-867-5309") is False
    assert detect_formula_injection("=CMD|' /C calc'!A0") is True
    assert detect_formula_injection("+1+1") is True
    assert detect_formula_injection("@SUM(A1:A2)") is True


def test_html_only_ticket_payload_is_rejected(client: TestClient, customer_headers: dict) -> None:
    resp = client.post(
        "/tickets",
        headers=customer_headers,
        json={
            "subject": "<b>   </b>",
            "body": "<script>alert(1)</script><p>   </p>",
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "EMPTY_CLEAN_TEXT"


def test_list_tickets_category_filter_uses_effective_llm_category(
    client: TestClient, agent_headers: dict, db_session: Session
) -> None:
    ticket = Ticket(
        content_hash="audit-hash-1",
        subject_raw="Package missing",
        body_raw="Carrier never delivered my parcel.",
        subject_clean="Package missing",
        body_clean="Carrier never delivered my parcel.",
        source="form",
        status="triaged",
    )
    db_session.add(ticket)
    db_session.flush()
    db_session.add(
        Prediction(
            ticket_id=ticket.id,
            ml_category="Account / Other",
            ml_confidence=0.55,
            ml_latency_ms=1.0,
            llm_category="Delivery Delay",
            llm_confidence=0.92,
            llm_latency_ms=120.0,
            sentiment="Negative",
            urgency_score=3,
            routed_source="llm",
        )
    )
    db_session.commit()

    resp_llm = client.get("/tickets?category=Delivery%20Delay", headers=agent_headers)
    assert resp_llm.status_code == 200
    assert len(resp_llm.json()) == 1

    resp_ml = client.get("/tickets?category=Account%20%2F%20Other", headers=agent_headers)
    assert resp_ml.status_code == 200
    assert len(resp_ml.json()) == 0


def test_prediction_ticket_id_is_unique(db_session: Session) -> None:
    ticket = Ticket(
        content_hash="audit-hash-uniq",
        subject_raw="Test subject",
        body_raw="Test body with enough characters.",
        subject_clean="Test subject",
        body_clean="Test body with enough characters.",
        source="form",
        status="triaged",
    )
    db_session.add(ticket)
    db_session.flush()
    db_session.add(
        Prediction(
            ticket_id=ticket.id,
            ml_category="Refund Request",
            ml_confidence=0.9,
            ml_latency_ms=1.0,
            routed_source="ml",
        )
    )
    db_session.commit()

    db_session.add(
        Prediction(
            ticket_id=ticket.id,
            ml_category="Delivery Delay",
            ml_confidence=0.8,
            ml_latency_ms=1.0,
            routed_source="ml",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_ollama_classify_does_not_multiply_chat_retries() -> None:
    provider = OllamaLLMProvider(max_retries=3)
    with patch.object(provider, "_chat", side_effect=RuntimeError("Ollama down")) as mock_chat:
        with pytest.raises(RuntimeError, match="Ollama down"):
            provider.classify_ticket("Refund", "Please refund my order.")
    assert mock_chat.call_count == 1


def test_hitl_blocks_insufficient_context_approve_as_is_and_resolved_rereview(
    client: TestClient, agent_headers: dict, db_session: Session
) -> None:
    ticket = Ticket(
        content_hash="audit-hash-hitl",
        subject_raw="Custom warranty request",
        body_raw="Do you cover Mars rover shipping damage?",
        subject_clean="Custom warranty request",
        body_clean="Do you cover Mars rover shipping damage?",
        source="form",
        status="triaged",
    )
    db_session.add(ticket)
    db_session.flush()
    db_session.add(
        Prediction(
            ticket_id=ticket.id,
            ml_category="Account / Other",
            ml_confidence=0.85,
            ml_latency_ms=1.0,
            routed_source="ml",
        )
    )
    draft = DraftResponse(
        ticket_id=ticket.id,
        draft_text="INSUFFICIENT_POLICY_CONTEXT: No relevant policy.",
        cited_chunk_ids=[],
        insufficient_context=True,
    )
    db_session.add(draft)
    db_session.commit()

    bad_as_is = client.post(
        f"/reviews/{ticket.id}",
        headers=agent_headers,
        json={
            "disposition": "approved_as_is",
            "review_duration_seconds": 15,
            "senior_signoff": False,
        },
    )
    assert bad_as_is.status_code == 403
    assert bad_as_is.json()["error"]["code"] == "SENIOR_REVIEW_REQUIRED"

    # Mark resolved directly and verify duplicate review is blocked with 409
    ticket.status = "resolved"
    db_session.commit()

    dup_review = client.post(
        f"/reviews/{ticket.id}",
        headers=agent_headers,
        json={
            "disposition": "approved_with_edits",
            "final_text": "We do not cover this.",
            "review_duration_seconds": 20,
        },
    )
    assert dup_review.status_code == 409
    assert dup_review.json()["error"]["code"] == "TICKET_ALREADY_RESOLVED"


def test_policy_chunk_registers_hnsw_postgresql_ddl() -> None:
    listeners = PolicyChunk.__table__.dispatch.after_create
    assert len(listeners) >= 1
