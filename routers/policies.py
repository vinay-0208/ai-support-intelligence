"""Thin FastAPI routes for policy markdown chunk ingestion and listing (agent role only)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db_session
from app.schemas import PolicyChunkResponse, PolicyIngestRequest, PolicyIngestResponse
from app.security import AppError, Principal, require_roles
from services.policy_loader import list_policy_chunks, seed_policy_chunks

router = APIRouter(prefix="/policies", tags=["policies"])


@router.post("/ingest", response_model=PolicyIngestResponse, status_code=status.HTTP_200_OK)
def ingest_policies(
    payload: Optional[PolicyIngestRequest] = None,
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
) -> PolicyIngestResponse:
    """Parse markdown policy corpus and seed all [POL-XXX-NN] chunks with embeddings."""
    settings = get_settings()
    policies_dir = Path(payload.policies_dir) if (payload and payload.policies_dir) else settings.policies_dir
    try:
        return seed_policy_chunks(db=db, policies_dir=policies_dir)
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
