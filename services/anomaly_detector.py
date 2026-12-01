"""Rolling 7-day Pandas Z-score spike detection, HITL quality analytics, and estimated time saved."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import TICKET_CATEGORIES, build_time_saved_label, get_settings
from app.database import AgentReview, Prediction, Ticket
from app.schemas import (
    AnalyticsOverviewResponse,
    CategoryHITLMetric,
    CategorySpikeMetric,
    HITLMetricsSummary,
    TimeSavedEstimate,
)

_APPROVED_AS_IS_DECISIONS = frozenset({"approved_as_is", "approved"})
_APPROVED_EDITED_DECISIONS = frozenset({"approved_with_edits", "edited"})
_REJECTED_DECISIONS = frozenset({"rejected"})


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


def compute_hitl_and_time_saved(
    review_records: List[Dict[str, object]],
    manual_baseline_seconds: int = 300,
) -> tuple[HITLMetricsSummary, TimeSavedEstimate]:
    """Compute per-category HITL approval/edit/rejection rates, mean edit ratio, and estimated time saved."""
    disclaimer = build_time_saved_label(manual_baseline_seconds)
    total = len(review_records)
    if total == 0:
        return (
            HITLMetricsSummary(
                total_reviews=0,
                overall_approval_rate=0.0,
                approved_as_is_rate=0.0,
                approved_with_edits_rate=0.0,
                rejection_rate=0.0,
                mean_edit_distance_ratio=0.0,
                by_category=[],
            ),
            TimeSavedEstimate(
                is_estimate=True,
                disclaimer_label=disclaimer,
                manual_baseline_seconds=manual_baseline_seconds,
                approved_review_count=0,
                mean_review_duration_seconds=0.0,
                mean_seconds_saved_per_ticket=0.0,
                total_estimated_seconds_saved=0.0,
                total_estimated_hours_saved=0.0,
            ),
        )

    as_is_total = 0
    edited_total = 0
    rejected_total = 0
    edit_ratios: List[float] = []
    approved_durations: List[int] = []
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for rec in review_records:
        decision = str(rec["decision"])
        ratio = float(rec["edit_distance_ratio"])
        dwell = int(rec["review_seconds"])
        cat = str(rec["category"])

        edit_ratios.append(ratio)
        grouped[cat].append(rec)

        if decision in _APPROVED_AS_IS_DECISIONS:
            as_is_total += 1
            approved_durations.append(dwell)
        elif decision in _APPROVED_EDITED_DECISIONS:
            edited_total += 1
            approved_durations.append(dwell)
        elif decision in _REJECTED_DECISIONS:
            rejected_total += 1

    by_category: List[CategoryHITLMetric] = []
    ordered_cats = [c for c in TICKET_CATEGORIES if c in grouped] + sorted(
        set(grouped.keys()) - set(TICKET_CATEGORIES)
    )
    for cat in ordered_cats:
        items = grouped[cat]
        n = len(items)
        c_as_is = sum(1 for i in items if str(i["decision"]) in _APPROVED_AS_IS_DECISIONS)
        c_edited = sum(1 for i in items if str(i["decision"]) in _APPROVED_EDITED_DECISIONS)
        c_rej = sum(1 for i in items if str(i["decision"]) in _REJECTED_DECISIONS)
        c_mean_edit = sum(float(i["edit_distance_ratio"]) for i in items) / n
        c_rej_rate = c_rej / n

        by_category.append(
            CategoryHITLMetric(
                category=cat,
                review_count=n,
                approved_as_is_rate=round(c_as_is / n, 4),
                approved_with_edits_rate=round(c_edited / n, 4),
                rejection_rate=round(c_rej_rate, 4),
                mean_edit_distance_ratio=round(c_mean_edit, 4),
                weak_policy_flag=bool(c_mean_edit >= 0.30 or c_rej_rate >= 0.25),
            )
        )

    approved_count = len(approved_durations)
    if approved_count > 0:
        mean_dwell = sum(approved_durations) / approved_count
        total_saved_sec = sum(float(manual_baseline_seconds - d) for d in approved_durations)
        mean_saved_sec = total_saved_sec / approved_count
        total_saved_hrs = total_saved_sec / 3600.0
    else:
        mean_dwell = 0.0
        total_saved_sec = 0.0
        mean_saved_sec = 0.0
        total_saved_hrs = 0.0

    hitl_summary = HITLMetricsSummary(
        total_reviews=total,
        overall_approval_rate=round((as_is_total + edited_total) / total, 4),
        approved_as_is_rate=round(as_is_total / total, 4),
        approved_with_edits_rate=round(edited_total / total, 4),
        rejection_rate=round(rejected_total / total, 4),
        mean_edit_distance_ratio=round(sum(edit_ratios) / total, 4),
        by_category=by_category,
    )
    time_saved = TimeSavedEstimate(
        is_estimate=True,
        disclaimer_label=disclaimer,
        manual_baseline_seconds=manual_baseline_seconds,
        approved_review_count=approved_count,
        mean_review_duration_seconds=round(mean_dwell, 2),
        mean_seconds_saved_per_ticket=round(mean_saved_sec, 2),
        total_estimated_seconds_saved=round(total_saved_sec, 2),
        total_estimated_hours_saved=round(total_saved_hrs, 4),
    )
    return hitl_summary, time_saved


def get_analytics_overview(
    db: Session,
    window_days: Optional[int] = None,
    zscore_threshold: Optional[float] = None,
    min_count: Optional[int] = None,
    manual_baseline_seconds: Optional[int] = None,
) -> AnalyticsOverviewResponse:
    """Aggregate persisted tickets, predictions, rolling Z-score spikes, HITL rates, and time-saved estimates."""
    settings = get_settings()
    win = window_days if window_days is not None else settings.anomaly_window_days
    z_thresh = zscore_threshold if zscore_threshold is not None else settings.anomaly_zscore_threshold
    min_cnt = min_count if min_count is not None else settings.anomaly_min_count
    baseline_sec = (
        manual_baseline_seconds
        if manual_baseline_seconds is not None
        else settings.manual_baseline_seconds
    )

    stmt = select(
        Ticket.id,
        Ticket.created_at,
        Prediction.ml_category,
        Prediction.llm_category,
        Prediction.routed_source,
    ).join(Prediction, Prediction.ticket_id == Ticket.id)
    rows = db.execute(stmt).all()

    records = []
    category_counts: Dict[str, int] = {}
    ticket_category_map: Dict[str, str] = {}
    for ticket_id, created_at, ml_cat, llm_cat, routed_source in rows:
        effective_cat = llm_cat if (routed_source == "llm" and llm_cat) else ml_cat
        ticket_category_map[ticket_id] = effective_cat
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

    # Collect HITL review audit rows joined to each ticket's effective category
    review_rows = db.execute(
        select(
            AgentReview.ticket_id,
            AgentReview.decision,
            AgentReview.edit_distance_ratio,
            AgentReview.review_seconds,
        )
    ).all()
    review_records = [
        {
            "category": ticket_category_map.get(tid, "Account / Other"),
            "decision": decision,
            "edit_distance_ratio": ratio,
            "review_seconds": dwell,
        }
        for tid, decision, ratio, dwell in review_rows
    ]
    hitl_metrics, time_saved = compute_hitl_and_time_saved(
        review_records=review_records,
        manual_baseline_seconds=baseline_sec,
    )

    return AnalyticsOverviewResponse(
        total_tickets=len(records),
        category_counts=category_counts,
        active_spikes=active_spikes,
        all_category_metrics=all_metrics,
        window_days=win,
        zscore_threshold=z_thresh,
        min_count=min_cnt,
        hitl_metrics=hitl_metrics,
        time_saved_estimate=time_saved,
    )
