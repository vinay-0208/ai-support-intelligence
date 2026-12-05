"""Thin FastAPI routes for single ticket intake, CSV batch upload, and agent queue listing."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db_session
from app.schemas import BatchUploadResponse, TicketCreate, TicketResponse
from app.security import AppError, Principal, require_roles
from services.ml_classifier import BaselineTicketClassifier
from services.ticket_service import (
    get_ml_classifier,
    ingest_csv_batch,
    ingest_single_ticket,
    list_tickets,
)

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.post("", response_model=TicketResponse, status_code=status.HTTP_201_CREATED)
def create_ticket(
    payload: TicketCreate,
    _principal: Principal = Depends(require_roles("customer", "agent")),
    db: Session = Depends(get_db_session),
    classifier: BaselineTicketClassifier = Depends(get_ml_classifier),
) -> TicketResponse:
    """Ingest a single customer support ticket, redact PII, and run Track A ML triage."""
    return ingest_single_ticket(db=db, payload=payload, classifier=classifier)


@router.post("/upload", response_model=BatchUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_tickets_csv(
    file: UploadFile = File(...),
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
    classifier: BaselineTicketClassifier = Depends(get_ml_classifier),
) -> BatchUploadResponse:
    """Validate and batch-ingest tickets from a CSV upload (agent role only, max 5 MB)."""
    limit = get_settings().csv_max_bytes
    raw_bytes = await file.read(limit + 1)
    if len(raw_bytes) > limit:
        raise AppError(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            code="CSV_FILE_TOO_LARGE",
            message=f"CSV upload exceeds maximum allowed size of {limit} bytes (5 MB).",
        )
    return ingest_csv_batch(
        db=db,
        filename=file.filename,
        content_type=file.content_type,
        raw_bytes=raw_bytes,
        classifier=classifier,
    )


@router.get("", response_model=List[TicketResponse])
def get_tickets(
    status_filter: Optional[str] = Query(default=None, alias="status", max_length=24),
    category_filter: Optional[str] = Query(default=None, alias="category", max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
) -> List[TicketResponse]:
    """List ingested tickets with ML predictions (agent role only)."""
    return list_tickets(
        db=db,
        status_filter=status_filter,
        category_filter=category_filter,
        limit=limit,
        offset=offset,
    )
