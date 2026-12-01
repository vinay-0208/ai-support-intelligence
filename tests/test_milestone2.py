"""Milestone 2 verification suite: infra, ORM, security hardening, JWT RBAC, ingestion & policy seeding."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, func, inspect, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import AgentReview, Base, PolicyChunk, Prediction, Ticket, get_db_session
from app.main import create_app
from app.schemas import AgentReviewCreate, TicketCreate
from app.security import (
    clean_ticket_text,
    create_access_token,
    detect_formula_injection,
    redact_pii,
    sanitize_formula_cell,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_CSV_PATH = REPO_ROOT / "data" / "tickets_synthetic.csv"


@pytest.fixture()
def db_session() -> Session:
    """Isolated in-memory SQLite database with StaticPool for fast API integration tests."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def client(db_session: Session) -> TestClient:
    """FastAPI TestClient wired to the isolated test DB session."""
    app = create_app()

    def _override_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db_session] = _override_db
    return TestClient(app)


@pytest.fixture()
def customer_headers() -> dict:
    token = create_access_token(subject="cust-101", role="customer")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def agent_headers() -> dict:
    token = create_access_token(subject="agent-202", role="agent")
    return {"Authorization": f"Bearer {token}"}


class TestInfrastructureAndORM:
    def test_docker_compose_and_least_privilege_init_sql(self) -> None:
        compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        assert "pgvector/pgvector:pg16" in compose
        assert "init-db.sql" in compose
        assert "pg_isready" in compose

        init_sql = (REPO_ROOT / "docker" / "init-db.sql").read_text(encoding="utf-8")
        assert "CREATE EXTENSION IF NOT EXISTS vector" in init_sql
        assert "NOSUPERUSER" in init_sql
        assert "NOCREATEDB" in init_sql
        assert "NOCREATEROLE" in init_sql
        assert "REVOKE CREATE ON SCHEMA public FROM PUBLIC" in init_sql

    def test_orm_tables_and_embedding_dim_guard(self, db_session: Session) -> None:
        inspector = inspect(db_session.get_bind())
        tables = set(inspector.get_table_names())
        assert {"tickets", "predictions", "policy_chunks", "draft_responses", "agent_reviews"}.issubset(tables)

        # Wrong embedding dimension must fail cleanly at bind time
        bad_chunk = PolicyChunk(
            policy_code="POL-TST-99",
            section_title="Bad Vector Test",
            document_title="Test Doc",
            source_file="test.md",
            domain="Refund Request",
            content="Invalid vector dimension test content exceeding twenty chars.",
            embedding=[0.1, 0.2, 0.3],
            effective_date="2026-01-01",
        )
        db_session.add(bad_chunk)
        with pytest.raises(Exception, match="Expected embedding dimension 384"):
            db_session.commit()
        db_session.rollback()

    def test_agent_review_orm_persistence(self, db_session: Session) -> None:
        ticket = Ticket(
            content_hash="a" * 64,
            subject_raw="Test subject",
            body_raw="Test body content for agent review",
            subject_clean="Test subject",
            body_clean="Test body content for agent review",
            source="form",
            status="triaged",
        )
        db_session.add(ticket)
        db_session.flush()

        review = AgentReview(
            ticket_id=ticket.id,
            decision="approved",
            final_text="Approved policy-grounded draft response.",
            edit_distance_ratio=0.05,
            review_seconds=42,
            agent_notes="Verified [POL-RET-01].",
        )
        db_session.add(review)
        db_session.commit()
        assert db_session.execute(select(func.count(AgentReview.id))).scalar_one() == 1


class TestSchemaConstraints:
    def test_extra_fields_forbidden_on_request_schemas(self) -> None:
        with pytest.raises(ValidationError):
            TicketCreate(
                subject="Valid subject line",
                body="Valid complaint body text with enough characters.",
                unexpected_field="should_be_rejected",  # type: ignore[call-arg]
            )

        with pytest.raises(ValidationError):
            AgentReviewCreate(
                decision="approved",
                final_text="Looks good",
                review_seconds=30,
                rogue_flag=True,  # type: ignore[call-arg]
            )

    def test_max_length_bounds_enforced_via_api(self, client: TestClient, customer_headers: dict) -> None:
        resp = client.post(
            "/tickets",
            headers=customer_headers,
            json={
                "subject": "S" * 301,
                "body": "Valid body text with sufficient length for validation.",
            },
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"]["code"] == "VALIDATION_ERROR"

        extra_resp = client.post(
            "/tickets",
            headers=customer_headers,
            json={
                "subject": "Valid subject",
                "body": "Valid body text with sufficient length for validation.",
                "admin_override": True,
            },
        )
        assert extra_resp.status_code == 422
        assert extra_resp.json()["error"]["code"] == "VALIDATION_ERROR"


class TestPIIRedaction:
    def test_masks_email_phone_card_account_and_strips_html(self) -> None:
        raw = (
            "<script>alert(1)</script><p>Contact me at jane.doe@example.com or "
            "+1 (555) 234-5678 regarding order ORD-2026-41001. "
            "My Visa 4532-0151-1283-0366 and Account #9876543210 (SSN 123-45-6789) were billed.</p>"
        )
        cleaned = clean_ticket_text(raw)
        assert "alert(1)" not in cleaned
        assert "<p>" not in cleaned
        assert "jane.doe@example.com" not in cleaned
        assert "555" not in cleaned
        assert "4532" not in cleaned
        assert "9876543210" not in cleaned
        assert "123-45-6789" not in cleaned
        assert "[REDACTED_EMAIL]" in cleaned
        assert "[REDACTED_PHONE]" in cleaned
        assert "[REDACTED_CARD]" in cleaned
        assert "[REDACTED_ACCOUNT]" in cleaned
        # Non-PII order reference must remain intact for triage/support
        assert "ORD-2026-41001" in cleaned

    def test_redact_pii_direct_helper(self) -> None:
        masked = redact_pii("Email bob@corp.io, call 555-867-5309, card 4111 1111 1111 1111")
        assert masked == "Email [REDACTED_EMAIL], call [REDACTED_PHONE], card [REDACTED_CARD]"


class TestCSVSecurity:
    @pytest.mark.parametrize(
        "payload,expected_clean",
        [
            ("=CMD|' /C calc'!A0", "CMD|' /C calc'!A0"),
            ("+1+1", "1+1"),
            ("-2+3", "2+3"),
            ("@SUM(A1:A2)", "SUM(A1:A2)"),
            ("  \t=HYPERLINK(\"http://evil.test\")", "HYPERLINK(\"http://evil.test\")"),
        ],
    )
    def test_formula_injection_detection_and_sanitization(self, payload: str, expected_clean: str) -> None:
        assert detect_formula_injection(payload) is True
        sanitized = sanitize_formula_cell(payload)
        assert sanitized == expected_clean
        assert detect_formula_injection(sanitized) is False

    def test_csv_upload_rejects_oversized_file_over_5mb(self, client: TestClient, agent_headers: dict) -> None:
        oversized = b"subject,body,created_at\n" + (b"a" * (5 * 1024 * 1024 + 64))
        resp = client.post(
            "/tickets/upload",
            headers=agent_headers,
            files={"file": ("huge.csv", oversized, "text/csv")},
        )
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "CSV_FILE_TOO_LARGE"

    @pytest.mark.parametrize("bad_subject", ["=CMD|' /C calc'!A0", "+SUM(1,2)", "-1+2", "@IMPORTXML()"])
    def test_csv_upload_rejects_formula_injection(
        self, client: TestClient, agent_headers: dict, bad_subject: str
    ) -> None:
        csv_text = f"subject,body,created_at\n\"{bad_subject}\",\"My order arrived damaged yesterday.\",2026-12-01T10:00:00Z\n"
        resp = client.post(
            "/tickets/upload",
            headers=agent_headers,
            files={"file": ("attack.csv", csv_text.encode("utf-8"), "text/csv")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "CSV_FORMULA_INJECTION"

    def test_csv_upload_rejects_invalid_mime_and_missing_columns(
        self, client: TestClient, agent_headers: dict
    ) -> None:
        bad_mime = client.post(
            "/tickets/upload",
            headers=agent_headers,
            files={"file": ("tickets.csv", b"subject,body,created_at\n", "application/json")},
        )
        assert bad_mime.status_code == 400
        assert bad_mime.json()["error"]["code"] == "INVALID_MIME_TYPE"

        missing_cols = client.post(
            "/tickets/upload",
            headers=agent_headers,
            files={"file": ("tickets.csv", b"subject,body\nHello,World complaint text here\n", "text/csv")},
        )
        assert missing_cols.status_code == 400
        assert missing_cols.json()["error"]["code"] == "CSV_MISSING_COLUMNS"


class TestJWTRoleEnforcement:
    def test_unauthenticated_and_expired_tokens_rejected(self, client: TestClient) -> None:
        resp_missing = client.get("/tickets")
        assert resp_missing.status_code == 401
        assert resp_missing.json()["error"]["code"] == "MISSING_TOKEN"

        expired_token = create_access_token(subject="agent-old", role="agent", expires_minutes=-5)
        resp_expired = client.get("/tickets", headers={"Authorization": f"Bearer {expired_token}"})
        assert resp_expired.status_code == 401
        assert resp_expired.json()["error"]["code"] == "TOKEN_EXPIRED"

    def test_customer_role_blocked_from_agent_endpoints(
        self, client: TestClient, customer_headers: dict
    ) -> None:
        assert client.get("/tickets", headers=customer_headers).status_code == 403
        assert client.post("/policies/ingest", headers=customer_headers).status_code == 403
        assert client.get("/policies", headers=customer_headers).status_code == 403

        csv_bytes = b"subject,body,created_at\nReturn item,I want to return my jacket please.,2026-12-01T10:00:00Z\n"
        upload_resp = client.post(
            "/tickets/upload",
            headers=customer_headers,
            files={"file": ("batch.csv", csv_bytes, "text/csv")},
        )
        assert upload_resp.status_code == 403
        assert upload_resp.json()["error"]["code"] == "INSUFFICIENT_ROLE"


class TestTicketIngestionAPI:
    def test_single_ticket_ingestion_persists_raw_clean_and_ml_prediction(
        self, client: TestClient, customer_headers: dict, db_session: Session
    ) -> None:
        payload = {
            "external_id": "EXT-M2-001",
            "customer_email": "buyer@example.com",
            "order_id": "ORD-2026-99001",
            "subject": "Shattered ceramic plates in crushed UPS box",
            "body": (
                "<b>Urgent!</b> My plates arrived broken. Email me at buyer@example.com "
                "or call 555-321-9876; I paid with 4111-2222-3333-4444."
            ),
        }
        resp = client.post("/tickets", headers=customer_headers, json=payload)
        assert resp.status_code == 201
        data = resp.json()

        assert data["ml_category"] == "Damaged Product"
        assert 0.0 < data["ml_confidence"] <= 1.0
        assert data["ml_latency_ms"] >= 0.0
        assert "<b>" in data["body_raw"]
        assert "<b>" not in data["body_clean"]
        assert "buyer@example.com" not in data["body_clean"]
        assert "555-321-9876" not in data["body_clean"]
        assert "4111-2222-3333-4444" not in data["body_clean"]
        assert "[REDACTED_EMAIL]" in data["body_clean"]
        assert "[REDACTED_PHONE]" in data["body_clean"]
        assert "[REDACTED_CARD]" in data["body_clean"]

        # Verify persisted in DB
        assert db_session.execute(select(func.count(Ticket.id))).scalar_one() == 1
        assert db_session.execute(select(func.count(Prediction.id))).scalar_one() == 1

        # Duplicate submission rejected with 409
        dup_resp = client.post("/tickets", headers=customer_headers, json=payload)
        assert dup_resp.status_code == 409
        assert dup_resp.json()["error"]["code"] == "DUPLICATE_TICKET"

    def test_batch_csv_upload_processes_200_tickets_and_deduplicates(
        self, client: TestClient, agent_headers: dict, db_session: Session
    ) -> None:
        df_200 = pd.read_csv(SYNTHETIC_CSV_PATH).head(200)
        buf = io.StringIO()
        df_200.to_csv(buf, index=False)
        csv_bytes = buf.getvalue().encode("utf-8")

        resp = client.post(
            "/tickets/upload",
            headers=agent_headers,
            files={"file": ("batch_200.csv", csv_bytes, "text/csv")},
        )
        assert resp.status_code == 201
        summary = resp.json()
        assert summary["total_rows"] == 200
        assert summary["ingested_count"] == 200
        assert summary["duplicate_count"] == 0
        assert summary["mean_ml_latency_ms"] < 5.0
        assert len(summary["ticket_ids"]) == 200

        assert db_session.execute(select(func.count(Ticket.id))).scalar_one() == 200
        assert db_session.execute(select(func.count(Prediction.id))).scalar_one() == 200

        # Re-uploading same CSV deduplicates all 200 rows cleanly
        resp_dup = client.post(
            "/tickets/upload",
            headers=agent_headers,
            files={"file": ("batch_200.csv", csv_bytes, "text/csv")},
        )
        assert resp_dup.status_code == 201
        assert resp_dup.json()["ingested_count"] == 0
        assert resp_dup.json()["duplicate_count"] == 200

        # Agent queue listing filter works
        list_resp = client.get("/tickets?category=Refund+Request&limit=20", headers=agent_headers)
        assert list_resp.status_code == 200
        items = list_resp.json()
        assert len(items) > 0
        assert all(item["ml_category"] == "Refund Request" for item in items)


class TestPolicySeedingAPI:
    def test_policy_ingest_seeds_all_53_clauses_idempotently(
        self, client: TestClient, agent_headers: dict, db_session: Session
    ) -> None:
        resp = client.post("/policies/ingest", headers=agent_headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_clauses"] == 53
        assert body["inserted_count"] == 53
        assert body["updated_count"] == 0
        assert body["embedding_dim"] == 384
        assert body["provider"] == "local_hash_384"

        assert db_session.execute(select(func.count(PolicyChunk.id))).scalar_one() == 53

        # Second ingest is idempotent (updates existing 53 rows, inserts 0)
        resp2 = client.post("/policies/ingest", headers=agent_headers)
        assert resp2.status_code == 200
        assert resp2.json()["inserted_count"] == 0
        assert resp2.json()["updated_count"] == 53

        # Listing with domain filter returns embedded clauses
        list_resp = client.get("/policies?domain=Damaged+Product", headers=agent_headers)
        assert list_resp.status_code == 200
        clauses = list_resp.json()
        assert len(clauses) == 9
        assert all(c["domain"] == "Damaged Product" and c["embedding_dim"] == 384 for c in clauses)
