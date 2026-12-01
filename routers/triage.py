"""Thin FastAPI routes for dual-track Hybrid Confidence Cascade triage (agent role only)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import Ticket, get_db_session
from app.schemas import HybridTriageResponse, TriageRequest
from app.security import AppError, Principal, require_roles
from services.llm_classifier import LLMProvider, get_llm_provider, run_hybrid_triage
from services.ml_classifier import BaselineTicketClassifier
from services.ticket_service import get_ml_classifier

router = APIRouter(prefix="/triage", tags=["triage"])


def get_triage_llm_provider() -> LLMProvider:
    """FastAPI dependency returning the configured Track B LLM provider."""
    return get_llm_provider()


@router.post("/{ticket_id}", response_model=HybridTriageResponse)
def triage_ticket(
    ticket_id: str,
    payload: Optional[TriageRequest] = None,
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
    classifier: BaselineTicketClassifier = Depends(get_ml_classifier),
    llm_provider: LLMProvider = Depends(get_triage_llm_provider),
) -> HybridTriageResponse:
    """Run Track A ML -> Track B LLM Hybrid Confidence Cascade on a persisted ticket."""
    ticket = db.execute(select(Ticket).where(Ticket.id == ticket_id)).scalars().first()
    if ticket is None:
        raise AppError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="TICKET_NOT_FOUND",
            message=f"Ticket '{ticket_id}' was not found.",
        )

    req = payload or TriageRequest()
    return run_hybrid_triage(
        db=db,
        ticket=ticket,
        classifier=classifier,
        llm_provider=llm_provider,
        confidence_threshold=req.confidence_threshold,
        force_llm=req.force_llm,
    )
