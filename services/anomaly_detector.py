"""Rolling 7-day Pandas Z-score anomaly spike detection per complaint category."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import TICKET_CATEGORIES, get_settings
from app.database import Prediction, Ticket
from app.schemas import AnalyticsOverviewResponse, CategorySpikeMetric


def detect_category_spikes(
    df: pd.DataFrame,
    window_days: int = 7,
    zscore_threshold: float = 2.0,
    min_count: int = 5,
) -> List[CategorySpikeMetric]:
    """Compute rolling N-day baseline mean/std per category and flag spikes where Z > threshold."""
    if df.empty or "created_at" not in df.columns or "category" not in df.columns:
        return []

    work = df[["created_at", "category"]].copy()
    work["created_at"] = pd.to_datetime(work["created_at"], utc=True)
    work["date"] = work["created_at"].dt.floor("D")

    min_date = work["date"].min()
    max_date = work["date"].max()
    full_date_range = pd.date_range(start=min_date, end=max_date, freq="D", tz="UTC")
    latest_date_str = max_date.strftime("%Y-%m-%d")

    metrics: List[CategorySpikeMetric] = []
    categories = [c for c in TICKET_CATEGORIES if c in set(work["category"].unique())]
    for extra in sorted(set(work["category"].unique()) - set(categories)):
        categories.append(extra)

    for category in categories:
        cat_counts = (
            work.loc[work["category"] == category]
            .groupby("date")
            .size()
            .reindex(full_date_range, fill_value=0)
            .astype(float)
        )

        # Shift by 1 day so the current day's spike never contaminates its own rolling baseline
        baseline_series = cat_counts.shift(1)
        rolling_mean_series = baseline_series.rolling(window=window_days, min_periods=1).mean()
        rolling_std_series = baseline_series.rolling(window=window_days, min_periods=1).std(ddof=0)

        current_count = int(cat_counts.iloc[-1])
        prior_mean = rolling_mean_series.iloc[-1]
        prior_std = rolling_std_series.iloc[-1]

        if pd.isna(prior_mean):
            rolling_mean = 0.0
            rolling_std = 0.0
            z_score = 0.0
            is_spike = False
        else:
            rolling_mean = float(prior_mean)
            rolling_std = float(prior_std) if not pd.isna(prior_std) else 0.0
            # Use a 1.0 std floor only when baseline variance is strictly 0 to avoid inf/NaN
            denom = rolling_std if rolling_std > 0.0 else 1.0
            z_score = (current_count - rolling_mean) / denom
            is_spike = bool(z_score > zscore_threshold and current_count >= min_count)

        metrics.append(
            CategorySpikeMetric(
                category=category,
                latest_date=latest_date_str,
                current_count=current_count,
                rolling_mean=round(rolling_mean, 4),
                rolling_std=round(rolling_std, 4),
                z_score=round(z_score, 4),
                is_spike=is_spike,
                window_days=window_days,
            )
        )

    return metrics


def get_analytics_overview(
    db: Session,
    window_days: Optional[int] = None,
    zscore_threshold: Optional[float] = None,
    min_count: Optional[int] = None,
) -> AnalyticsOverviewResponse:
    """Aggregate persisted tickets & predictions and compute rolling Z-score spike alerts."""
    settings = get_settings()
    win = window_days if window_days is not None else settings.anomaly_window_days
    z_thresh = zscore_threshold if zscore_threshold is not None else settings.anomaly_zscore_threshold
    min_cnt = min_count if min_count is not None else settings.anomaly_min_count

    stmt = select(Ticket.created_at, Prediction.ml_category, Prediction.llm_category, Prediction.routed_source).join(
        Prediction, Prediction.ticket_id == Ticket.id
    )
    rows = db.execute(stmt).all()

    records = []
    category_counts: Dict[str, int] = {}
    for created_at, ml_cat, llm_cat, routed_source in rows:
        effective_cat = llm_cat if (routed_source == "llm" and llm_cat) else ml_cat
        records.append({"created_at": created_at, "category": effective_cat})
        category_counts[effective_cat] = category_counts.get(effective_cat, 0) + 1

    df = pd.DataFrame(records) if records else pd.DataFrame(columns=["created_at", "category"])
    all_metrics = detect_category_spikes(
        df=df,
        window_days=win,
        zscore_threshold=z_thresh,
        min_count=min_cnt,
    )
    active_spikes = [m for m in all_metrics if m.is_spike]

    return AnalyticsOverviewResponse(
        total_tickets=len(records),
        category_counts=category_counts,
        active_spikes=active_spikes,
        all_category_metrics=all_metrics,
        window_days=win,
        zscore_threshold=z_thresh,
        min_count=min_cnt,
    )
