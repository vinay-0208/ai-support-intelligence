"""Thin FastAPI routes for policy markdown chunk ingestion, listing, and semantic search."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db_session
from app.schemas import (
    PolicyChunkResponse,
    PolicyIngestRequest,
    PolicyIngestResponse,
    RetrievedPolicyChunk,
)
from app.security import AppError, Principal, require_roles
from services.embeddings import EmbeddingProvider, get_embedding_provider
from services.policy_loader import list_policy_chunks, seed_policy_chunks
from services.rag_engine import retrieve_policy_chunks

router = APIRouter(prefix="/policies", tags=["policies"])


def get_policy_embedder() -> EmbeddingProvider:
    """FastAPI dependency returning the configured embedding provider."""
    return get_embedding_provider()


@router.post("/ingest", response_model=PolicyIngestResponse, status_code=status.HTTP_200_OK)
def ingest_policies(
    payload: Optional[PolicyIngestRequest] = None,
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
    embedder: EmbeddingProvider = Depends(get_policy_embedder),
) -> PolicyIngestResponse:
    """Parse markdown policy corpus and seed all [POL-XXX-NN] chunks with embeddings."""
    settings = get_settings()
    base_dir = settings.policies_dir.resolve()
    if payload and payload.policies_dir:
        requested_dir = Path(payload.policies_dir).resolve()
        if not requested_dir.is_relative_to(base_dir):
            raise AppError(
                status_code=status.HTTP_400_BAD_REQUEST,
                code="INVALID_POLICIES_DIR",
                message="policies_dir must reside within the configured policies directory.",
            )
        policies_dir = requested_dir
    else:
        policies_dir = base_dir
    provider = (
        get_embedding_provider(payload.embedding_provider)
        if (payload and payload.embedding_provider)
        else embedder
    )
    try:
        return seed_policy_chunks(db=db, policies_dir=policies_dir, embedder=provider)
    except (FileNotFoundError, ValueError) as exc:
        raise AppError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="POLICY_INGEST_ERROR",
            message=str(exc),
        ) from exc


@router.get("", response_model=List[PolicyChunkResponse])
def get_policies(
    domain: Optional[str] = Query(default=None, max_length=64),
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
) -> List[PolicyChunkResponse]:
    """List seeded policy chunks (agent role only)."""
    return list_policy_chunks(db=db, domain=domain)


@router.get("/search", response_model=List[RetrievedPolicyChunk])
def search_policies(
    q: str = Query(..., min_length=3, max_length=1000),
    top_k: int = Query(default=3, ge=1, le=10),
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
    embedder: EmbeddingProvider = Depends(get_policy_embedder),
) -> List[RetrievedPolicyChunk]:
    """Retrieve top-k policy chunks by cosine similarity."""
    return retrieve_policy_chunks(db=db, query_text=q, embedder=embedder, top_k=top_k)
