"""Thin FastAPI routes for operational analytics, HITL metrics, time-saved estimates, and spike alerts."""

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
    manual_baseline_seconds: Optional[int] = Query(default=None, ge=30, le=3600),
    _principal: Principal = Depends(require_roles("agent")),
    db: Session = Depends(get_db_session),
) -> AnalyticsOverviewResponse:
    """Return category volumes, rolling Z-score spikes, HITL approval/edit rates, and estimated time saved."""
    return get_analytics_overview(
        db=db,
        window_days=window_days,
        zscore_threshold=zscore_threshold,
        min_count=min_count,
        manual_baseline_seconds=manual_baseline_seconds,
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
