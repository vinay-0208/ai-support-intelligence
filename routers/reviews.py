"""Thin FastAPI routes for human-in-the-loop agent draft reviews and audit history."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import Ticket, get_db_session
from app.schemas import ReviewResponse, ReviewSubmitRequest
from app.security import AppError, Principal, require_roles
from services.review_service import list_ticket_reviews, submit_agent_review

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.post("/{ticket_id}", response_model=ReviewResponse, status_code=status.HTTP_201_CREATED)
def create_review(
    ticket_id: str,
    payload: ReviewSubmitRequest,
    principal: Principal = Depends(require_roles("agent", "senior_agent")),
    db: Session = Depends(get_db_session),
) -> ReviewResponse:
    """Submit a HITL review disposition (approved_as_is, approved_with_edits, rejected)."""
    ticket = db.execute(select(Ticket).where(Ticket.id == ticket_id)).scalars().first()
    if ticket is None:
        raise AppError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="TICKET_NOT_FOUND",
            message=f"Ticket '{ticket_id}' was not found.",
        )
    return submit_agent_review(db=db, ticket=ticket, payload=payload, principal=principal)


@router.get("/{ticket_id}", response_model=List[ReviewResponse])
def get_reviews(
    ticket_id: str,
    _principal: Principal = Depends(require_roles("agent", "senior_agent")),
    db: Session = Depends(get_db_session),
) -> List[ReviewResponse]:
    """Retrieve the HITL review audit trail for a specific ticket."""
    ticket = db.execute(select(Ticket).where(Ticket.id == ticket_id)).scalars().first()
    if ticket is None:
        raise AppError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="TICKET_NOT_FOUND",
            message=f"Ticket '{ticket_id}' was not found.",
        )
    return list_ticket_reviews(db=db, ticket=ticket)
