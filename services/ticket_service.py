"""Ticket ingestion service: validation, PII cleaning, deduplication, persistence, and Track A ML triage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from fastapi import status
from pydantic import ValidationError
from sqlalchemy import and_, case, or_, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import Prediction, Ticket
from app.schemas import BatchUploadResponse, TicketCreate, TicketResponse
from app.security import (
    AppError,
    clean_ticket_text,
    compute_content_hash,
    parse_and_validate_csv,
)
from services.llm_classifier import evaluate_escalation_rules
from services.ml_classifier import BaselineTicketClassifier

_cached_classifier: Optional[BaselineTicketClassifier] = None


def get_ml_classifier() -> BaselineTicketClassifier:
    """Lazily load the serialized Track A TF-IDF + Logistic Regression model."""
    global _cached_classifier
    if _cached_classifier is None:
        settings = get_settings()
        _cached_classifier = BaselineTicketClassifier.load(settings.ml_model_path)
    return _cached_classifier


def _to_ticket_response(ticket: Ticket, prediction: Prediction) -> TicketResponse:
    requires_senior, escalation_reasons = evaluate_escalation_rules(
        text=f"{ticket.subject_clean} {ticket.body_clean}",
        sentiment=prediction.sentiment,
        urgency=prediction.urgency_score,
    )
    if ticket.status == "escalated_senior_review" and "escalated_senior_review" not in escalation_reasons:
        requires_senior = True
        escalation_reasons.append("escalated_senior_review")

    return TicketResponse(
        id=ticket.id,
        external_id=ticket.external_id,
        order_id=ticket.order_id,
        subject_raw=ticket.subject_raw,
        body_raw=ticket.body_raw,
        subject_clean=ticket.subject_clean,
        body_clean=ticket.body_clean,
        source=ticket.source,
        status=ticket.status,
        created_at=ticket.created_at,
        ml_category=prediction.ml_category,
        ml_confidence=prediction.ml_confidence,
        ml_latency_ms=prediction.ml_latency_ms,
        llm_category=prediction.llm_category,
        llm_confidence=prediction.llm_confidence,
        llm_latency_ms=prediction.llm_latency_ms,
        sentiment=prediction.sentiment,
        urgency_score=prediction.urgency_score,
        routed_source=prediction.routed_source,
        requires_senior_review=requires_senior,
        escalation_reasons=escalation_reasons,
    )


def _parse_timestamp(raw_ts: Optional[str]) -> datetime:
    if not raw_ts or not raw_ts.strip():
        return datetime.now(timezone.utc)
    normalized = raw_ts.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def ingest_single_ticket(
    db: Session,
    payload: TicketCreate,
    classifier: Optional[BaselineTicketClassifier] = None,
) -> TicketResponse:
    """Clean, deduplicate, persist raw+cleaned ticket, and run Track A ML inference."""
    model = classifier or get_ml_classifier()

    subject_clean = clean_ticket_text(payload.subject)
    body_clean = clean_ticket_text(payload.body)
    if not subject_clean or not body_clean:
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="EMPTY_CLEAN_TEXT",
            message="Ticket subject and body must contain readable text after HTML stripping.",
        )
    content_hash = compute_content_hash(subject_clean, body_clean)

    # Deduplication check on external_id or content_hash
    dup_conditions = [Ticket.content_hash == content_hash]
    if payload.external_id:
        dup_conditions.append(Ticket.external_id == payload.external_id)
    existing = db.execute(select(Ticket).where(or_(*dup_conditions))).scalars().first()
    if existing is not None:
        raise AppError(
            status_code=status.HTTP_409_CONFLICT,
            code="DUPLICATE_TICKET",
            message="A ticket with the same external_id or content already exists.",
        )

    ml_pred = model.predict_one(subject_clean, body_clean)
    created_at = payload.created_at or datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)

    ticket = Ticket(
        external_id=payload.external_id,
        content_hash=content_hash,
        customer_email=payload.customer_email,
        order_id=payload.order_id,
        subject_raw=payload.subject,
        body_raw=payload.body,
        subject_clean=subject_clean,
        body_clean=body_clean,
        source=payload.source,
        status="triaged",
        created_at=created_at,
    )
    db.add(ticket)
    db.flush()

    prediction = Prediction(
        ticket_id=ticket.id,
        ml_category=ml_pred.category,
        ml_confidence=ml_pred.confidence,
        ml_latency_ms=ml_pred.latency_ms,
        routed_source="ml",
    )
    db.add(prediction)
    db.commit()
    db.refresh(ticket)
    db.refresh(prediction)

    return _to_ticket_response(ticket, prediction)


def ingest_csv_batch(
    db: Session,
    filename: Optional[str],
    content_type: Optional[str],
    raw_bytes: bytes,
    classifier: Optional[BaselineTicketClassifier] = None,
) -> BatchUploadResponse:
    """Validate CSV upload, clean/deduplicate tickets, run Track A ML inference, and persist."""
    df = parse_and_validate_csv(filename=filename, content_type=content_type, raw_bytes=raw_bytes)
    model = classifier or get_ml_classifier()

    existing_hashes = set(db.execute(select(Ticket.content_hash)).scalars().all())
    existing_ext_ids = {
        ext for ext in db.execute(select(Ticket.external_id)).scalars().all() if ext
    }

    ingested_ids: List[str] = []
    latencies: List[float] = []
    duplicate_count = 0

    for row_idx, row in df.iterrows():
        raw_subject = str(row["subject"]).strip()
        raw_body = str(row["body"]).strip()
        raw_created_at = str(row["created_at"]).strip()
        raw_ext_id = str(row["external_id"]).strip() if "external_id" in df.columns and str(row["external_id"]).strip() else None
        raw_order_id = str(row["order_id"]).strip() if "order_id" in df.columns and str(row["order_id"]).strip() else None
        raw_email = str(row["customer_email"]).strip() if "customer_email" in df.columns and str(row["customer_email"]).strip() else None

        try:
            created_at = _parse_timestamp(raw_created_at)
            validated = TicketCreate(
                external_id=raw_ext_id,
                customer_email=raw_email,
                order_id=raw_order_id,
                subject=raw_subject,
                body=raw_body,
                source="csv",
                created_at=created_at,
            )
        except (ValueError, ValidationError) as exc:
            raise AppError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="CSV_ROW_VALIDATION_ERROR",
                message=f"Invalid ticket data at CSV row {int(row_idx) + 1}.",
                details=[str(exc)],
            ) from exc

        subject_clean = clean_ticket_text(validated.subject)
        body_clean = clean_ticket_text(validated.body)
        if not subject_clean or not body_clean:
            raise AppError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="EMPTY_CLEAN_TEXT",
                message=f"CSV row {int(row_idx) + 1} has empty text after HTML stripping.",
            )
        content_hash = compute_content_hash(subject_clean, body_clean)

        if content_hash in existing_hashes or (validated.external_id and validated.external_id in existing_ext_ids):
            duplicate_count += 1
            continue

        ml_pred = model.predict_one(subject_clean, body_clean)

        ticket = Ticket(
            external_id=validated.external_id,
            content_hash=content_hash,
            customer_email=validated.customer_email,
            order_id=validated.order_id,
            subject_raw=validated.subject,
            body_raw=validated.body,
            subject_clean=subject_clean,
            body_clean=body_clean,
            source="csv",
            status="triaged",
            created_at=created_at,
        )
        db.add(ticket)
        db.flush()

        prediction = Prediction(
            ticket_id=ticket.id,
            ml_category=ml_pred.category,
            ml_confidence=ml_pred.confidence,
            ml_latency_ms=ml_pred.latency_ms,
            routed_source="ml",
        )
        db.add(prediction)

        existing_hashes.add(content_hash)
        if validated.external_id:
            existing_ext_ids.add(validated.external_id)
        ingested_ids.append(ticket.id)
        latencies.append(ml_pred.latency_ms)

    db.commit()
    mean_latency = round(sum(latencies) / len(latencies), 4) if latencies else 0.0

    return BatchUploadResponse(
        total_rows=len(df),
        ingested_count=len(ingested_ids),
        duplicate_count=duplicate_count,
        mean_ml_latency_ms=mean_latency,
        ticket_ids=ingested_ids,
    )


def list_tickets(
    db: Session,
    status_filter: Optional[str] = None,
    category_filter: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[TicketResponse]:
    """List persisted tickets with their latest Track A ML prediction."""
    stmt = (
        select(Ticket, Prediction)
        .join(Prediction, Prediction.ticket_id == Ticket.id)
        .order_by(Ticket.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    if status_filter:
        stmt = stmt.where(Ticket.status == status_filter)
    if category_filter:
        effective_category = case(
            (and_(Prediction.routed_source == "llm", Prediction.llm_category.is_not(None)), Prediction.llm_category),
            else_=Prediction.ml_category,
        )
        stmt = stmt.where(effective_category == category_filter)

    rows = db.execute(stmt).all()
    return [_to_ticket_response(ticket, pred) for ticket, pred in rows]
