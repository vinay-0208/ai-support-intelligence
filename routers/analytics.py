"""Thin FastAPI routes for operational analytics and rolling Z-score spike alerts."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db_session
from app.schemas import AnalyticsOverviewResponse, CategorySpikeMetric
from app.security import Principal, require_roles
from services.anomaly_detector import get_analytics_overview

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/overview", response_model=AnalyticsOverviewResponse)
def analytics_overview(
    window_days: Optional[int] = Query(default=None, ge=2, le=30),
    zscore_threshold: Optional[float] = Query(default=None, ge=0.5, le=10.0),
    min_count: Optional[int] = Query(default=None, ge=1, le=100),
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
) -> AnalyticsOverviewResponse:
    """Return category ticket volumes and rolling 7-day Z-score spike alerts."""
    return get_analytics_overview(
        db=db,
        window_days=window_days,
        zscore_threshold=zscore_threshold,
        min_count=min_count,
    )


@router.get("/spikes", response_model=List[CategorySpikeMetric])
def analytics_spikes(
    window_days: Optional[int] = Query(default=None, ge=2, le=30),
    zscore_threshold: Optional[float] = Query(default=None, ge=0.5, le=10.0),
    min_count: Optional[int] = Query(default=None, ge=1, le=100),
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
) -> List[CategorySpikeMetric]:
    """Return only active Z-score complaint spikes."""
    overview = get_analytics_overview(
        db=db,
        window_days=window_days,
        zscore_threshold=zscore_threshold,
        min_count=min_count,
    )
    return overview.active_spikes
