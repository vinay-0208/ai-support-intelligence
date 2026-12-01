"""Thin FastAPI routes for policy-grounded RAG drafting and citation verification."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import Ticket, get_db_session
from app.schemas import DraftRequest, GroundedDraftResponse
from app.security import AppError, Principal, require_roles
from services.embeddings import EmbeddingProvider, get_embedding_provider
from services.llm_classifier import LLMProvider, get_llm_provider
from services.rag_engine import generate_grounded_draft

router = APIRouter(prefix="/drafts", tags=["drafting"])


def get_rag_embedder() -> EmbeddingProvider:
    """FastAPI dependency returning the configured embedding provider."""
    return get_embedding_provider()


def get_draft_llm_provider() -> LLMProvider:
    """FastAPI dependency returning the configured LLM provider for drafting."""
    return get_llm_provider()


@router.post("/{ticket_id}", response_model=GroundedDraftResponse, status_code=status.HTTP_201_CREATED)
def create_grounded_draft(
    ticket_id: str,
    payload: Optional[DraftRequest] = None,
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
    embedder: EmbeddingProvider = Depends(get_rag_embedder),
    llm_provider: LLMProvider = Depends(get_draft_llm_provider),
) -> GroundedDraftResponse:
    """Generate a policy-grounded customer draft with strict [POL-XXX-NN] citation validation."""
    ticket = db.execute(select(Ticket).where(Ticket.id == ticket_id)).scalars().first()
    if ticket is None:
        raise AppError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="TICKET_NOT_FOUND",
            message=f"Ticket '{ticket_id}' was not found.",
        )

    req = payload or DraftRequest()
    return generate_grounded_draft(
        db=db,
        ticket=ticket,
        embedder=embedder,
        llm_provider=llm_provider,
        top_k=req.top_k,
        similarity_threshold=req.similarity_threshold,
    )
