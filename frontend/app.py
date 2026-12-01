"""Velora Commerce — AI Customer Support Intelligence Operations Console (Streamlit)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

# Ensure repo root is importable when invoked via `streamlit run frontend/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.api_client import (
    DEFAULT_API_BASE_URL,
    APIError,
    GroundedDraftItem,
    HybridTriageItem,
    SupportAPIClient,
    TicketItem,
    UserRole,
    issue_demo_jwt,
)

BASELINE_METRICS_PATH = REPO_ROOT / "data" / "baseline_metrics.json"
MILESTONE3_METRICS_PATH = REPO_ROOT / "data" / "milestone3_metrics.json"

ROLE_DISPLAY_TO_KEY: Dict[str, UserRole] = {
    "Customer": "customer",
    "Support Agent": "agent",
    "Senior Agent": "senior_agent",
}

ROLE_SUBJECTS: Dict[UserRole, str] = {
    "customer": "demo-customer-01",
    "agent": "demo-agent-01",
    "senior_agent": "demo-senior-01",
}

CATEGORIES = [
    "All",
    "Refund Request",
    "Delivery Delay",
    "Payment Failure",
    "Damaged Product",
    "Order Cancellation",
    "Account / Other",
]

STATUSES = [
    "All",
    "new",
    "triaged",
    "needs_rework",
    "escalated_senior_review",
    "resolved",
]


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1320px; }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-bottom: 0.25rem;
        }
        .badge-ml { background: #E0F2FE; color: #0369A1; }
        .badge-llm { background: #FEF3C7; color: #92400E; }
        .badge-ok { background: #D1FAE5; color: #065F46; }
        .badge-warn { background: #FEF3C7; color: #B45309; }
        .badge-crit { background: #FEE2E2; color: #991B1B; }
        .badge-policy { background: #E0E7FF; color: #3730A3; font-family: ui-monospace, monospace; }
        .escalation-banner {
            border-left: 4px solid #B91C1C;
            background: #FEF2F2;
            color: #7F1D1D;
            padding: 0.85rem 1rem;
            border-radius: 4px;
            margin: 0.75rem 0;
        }
        .disclaimer-box {
            border-left: 4px solid #1D4ED8;
            background: #EFF6FF;
            color: #1E3A8A;
            padding: 0.75rem 1rem;
            border-radius: 4px;
            margin: 0.5rem 0 1rem 0;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_api_error(exc: APIError) -> str:
    details = f" ({', '.join(str(d) for d in exc.details)})" if exc.details else ""
    return f"{exc.code} (HTTP {exc.status_code}): {exc.message}{details}"


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_client() -> tuple[SupportAPIClient, UserRole, int]:
    st.sidebar.title("Velora Support Console")
    st.sidebar.caption("Auditable Triage, Policy RAG & Human-in-the-Loop Operations")

    api_url = st.sidebar.text_input(
        "FastAPI Backend URL",
        value=st.session_state.get("api_base_url", DEFAULT_API_BASE_URL),
    ).strip()
    st.session_state["api_base_url"] = api_url

    selected_label = st.sidebar.radio(
        "Role & Session Switcher",
        options=list(ROLE_DISPLAY_TO_KEY.keys()),
        index=1,
        help="Mints a scoped demo JWT token for API authorization.",
    )
    role: UserRole = ROLE_DISPLAY_TO_KEY[selected_label]
    subject = ROLE_SUBJECTS[role]
    token = issue_demo_jwt(subject=subject, role=role)
    st.session_state["active_role"] = role
    st.session_state["active_token"] = token

    client = SupportAPIClient(base_url=api_url, token=token)

    # Connection health indicator
    try:
        health = client.health()
        st.sidebar.success(f"Backend connected ({health.environment})")
    except APIError as exc:
        st.sidebar.error(f"Backend offline: {exc.message}")

    perms = {
        "customer": "Submit single ticket",
        "agent": "Intake, CSV upload, triage, drafting, standard reviews, analytics",
        "senior_agent": "All agent capabilities + senior escalation sign-off",
    }
    st.sidebar.info(f"**Session:** `{subject}`\n\n**Scope:** {perms[role]}")

    manual_baseline = st.sidebar.slider(
        "Manual handling baseline (seconds)",
        min_value=120,
        max_value=600,
        value=300,
        step=30,
        help="Used solely for simulated time-saved estimates on the Operations Dashboard.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Demo Workspace")
    if role in ("agent", "senior_agent"):
        # Check whether database currently has tickets
        empty_db = False
        try:
            existing_tickets = client.list_tickets(limit=1)
            empty_db = len(existing_tickets) == 0
        except APIError:
            pass

        if empty_db:
            st.sidebar.warning("No tickets found in the database. Seed demo data to populate all views.")

        if st.sidebar.button("Seed demo data and policies", use_container_width=True, type="primary"):
            try:
                with st.spinner("Seeding 53 policy clauses and multi-day demo tickets..."):
                    seeded = client.seed_demo_workspace()
                st.sidebar.success(
                    f"Seeded {seeded.policies_seeded} policies and {seeded.tickets_ingested} tickets "
                    f"({seeded.tickets_duplicated} duplicates skipped)."
                )
                st.rerun()
            except APIError as exc:
                st.sidebar.error(_format_api_error(exc))
    else:
        st.sidebar.caption("Switch to Support Agent or Senior Agent to seed demo data and policies.")

    return client, role, manual_baseline


def _render_customer_portal(client: SupportAPIClient, role: UserRole) -> None:
    st.header("Customer Portal")
    st.write("Submit an individual support request or upload a validated CSV batch for automated Track A triage.")

    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        st.subheader("Submit a single ticket")
        with st.form("single_ticket_form", clear_on_submit=False):
            subject = st.text_input(
                "Subject",
                max_chars=300,
                placeholder="e.g., Ceramic dinnerware arrived shattered in crushed UPS box",
            )
            c1, c2 = st.columns(2)
            with c1:
                order_id = st.text_input("Order ID (optional)", max_chars=64, placeholder="ORD-2026-41001")
            with c2:
                customer_email = st.text_input(
                    "Customer email (optional)",
                    max_chars=255,
                    placeholder="customer@example.com",
                )
            body = st.text_area(
                "Complaint details",
                height=160,
                max_chars=5000,
                placeholder="Describe the issue. Any emails, phone numbers, or card/account digits are automatically redacted before LLM processing.",
            )
            submitted = st.form_submit_button("Submit ticket", type="primary")

        if submitted:
            try:
                created = client.create_ticket(
                    subject=subject,
                    body=body,
                    order_id=order_id or None,
                    customer_email=customer_email or None,
                )
                st.success(f"Ticket created (`{created.id}`) and triaged in {created.ml_latency_ms:.2f} ms.")
                m1, m2, m3 = st.columns(3)
                m1.metric("Track A Category", created.ml_category)
                m2.metric("Calibrated Confidence", f"{created.ml_confidence:.1%}")
                m3.metric("Status", created.status)
                with st.expander("Inspect PII-redacted text sent downstream", expanded=True):
                    st.markdown(f"**Sanitized subject:** {created.subject_clean}")
                    st.markdown(f"**Sanitized body:** {created.body_clean}")
            except APIError as exc:
                st.error(_format_api_error(exc))

    with right:
        st.subheader("Batch CSV upload")
        if role == "customer":
            st.warning(
                "Batch CSV upload (`POST /tickets/upload`) requires Support Agent or Senior Agent privileges. "
                "Switch roles in the sidebar to upload CSV batches."
            )
        uploaded = st.file_uploader(
            "Select a `.csv` file (max 5 MB; required columns: subject, body, created_at)",
            type=["csv"],
        )
        if uploaded is not None:
            st.caption(f"Selected: `{uploaded.name}` ({uploaded.size:,} bytes)")
            if st.button("Upload CSV batch", type="primary"):
                try:
                    raw_bytes = uploaded.getvalue()
                    summary = client.upload_tickets_csv(
                        filename=uploaded.name,
                        csv_bytes=raw_bytes,
                        content_type=uploaded.type or "text/csv",
                    )
                    st.success(
                        f"Processed {summary.total_rows} rows: {summary.ingested_count} ingested, "
                        f"{summary.duplicate_count} duplicates skipped (mean ML latency {summary.mean_ml_latency_ms:.2f} ms)."
                    )
                except APIError as exc:
                    st.error(_format_api_error(exc))


def _render_agent_triage_queue(client: SupportAPIClient, role: UserRole) -> None:
    st.header("Agent Triage & HITL Review Queue")
    if role == "customer":
        st.warning(
            "The Agent Triage & HITL Review Queue is restricted to Support Agent and Senior Agent roles. "
            "Use the sidebar Role & Session Switcher to inspect the queue."
        )
        return

    f1, f2, f3 = st.columns([1.2, 1.2, 0.8])
    with f1:
        status_filter = st.selectbox("Filter by status", options=STATUSES, index=0)
    with f2:
        category_filter = st.selectbox("Filter by Track A category", options=CATEGORIES, index=0)
    with f3:
        st.write("")
        st.write("")
        if st.button("Refresh queue", use_container_width=True):
            st.rerun()

    try:
        tickets = client.list_tickets(
            status=None if status_filter == "All" else status_filter,
            category=None if category_filter == "All" else category_filter,
            limit=100,
        )
    except APIError as exc:
        st.error(_format_api_error(exc))
        return

    if not tickets:
        st.info("No tickets match the current filters. Submit a ticket in Customer Portal or click 'Seed demo data and policies' in the sidebar.")
        return

    queue_df = pd.DataFrame(
        [
            {
                "ID": t.id[:8],
                "Status": t.status,
                "Subject": t.subject_clean[:68],
                "Track A": t.ml_category,
                "ML Conf": f"{t.ml_confidence:.1%}",
                "Track B": t.llm_category or "—",
                "Sentiment": t.sentiment or "—",
                "Urgency": t.urgency_score if t.urgency_score is not None else "—",
                "Route": t.routed_source.upper(),
            }
            for t in tickets
        ]
    )
    st.dataframe(queue_df, use_container_width=True, hide_index=True)

    # Select ticket to inspect & review
    ticket_options = {
        f"[{t.status}] {t.subject_clean[:64]} ({t.ml_category}, {t.ml_confidence:.0%}) · {t.id[:8]}": t
        for t in tickets
    }
    selected_key = st.selectbox("Select ticket to triage and review", options=list(ticket_options.keys()))
    ticket: TicketItem = ticket_options[selected_key]

    # Track live dwell time per opened ticket in session state
    dwell_key = f"dwell_start_{ticket.id}"
    if st.session_state.get("last_selected_ticket_id") != ticket.id:
        st.session_state["last_selected_ticket_id"] = ticket.id
        st.session_state[dwell_key] = time.time()
    elif dwell_key not in st.session_state:
        st.session_state[dwell_key] = time.time()

    elapsed_dwell = max(1, int(time.time() - st.session_state[dwell_key]))

    triage_cache: Dict[str, HybridTriageItem] = st.session_state.setdefault("triage_cache", {})
    draft_cache: Dict[str, GroundedDraftItem] = st.session_state.setdefault("draft_cache", {})
    triage_item: Optional[HybridTriageItem] = triage_cache.get(ticket.id)
    draft_item: Optional[GroundedDraftItem] = draft_cache.get(ticket.id)

    st.divider()
    left_pane, right_pane = st.columns([1.05, 1.15], gap="large")

    with left_pane:
        st.subheader("Ticket context & dual-track triage")
        st.markdown(f"**Subject (PII-redacted):** {ticket.subject_clean}")
        st.write(ticket.body_clean)
        with st.expander("View raw ingested text & metadata"):
            st.caption(f"Ticket ID: `{ticket.id}` | Order ID: `{ticket.order_id or 'None'}` | Source: `{ticket.source}`")
            st.text(ticket.body_raw)

        # Dual-track badges
        ml_cat = triage_item.ml_category if triage_item else ticket.ml_category
        ml_conf = triage_item.ml_confidence if triage_item else ticket.ml_confidence
        llm_cat = triage_item.llm_category if triage_item else ticket.llm_category
        sentiment = triage_item.sentiment if triage_item else ticket.sentiment
        urgency = triage_item.urgency if triage_item else ticket.urgency_score
        routed = triage_item.routed_source if triage_item else ticket.routed_source

        badges_html = (
            f'<span class="badge badge-ml">Track A: {ml_cat} ({ml_conf:.1%})</span>'
            f'<span class="badge badge-llm">Track B: {llm_cat or "Not escalated"}</span>'
            f'<span class="badge badge-ok">Route: {routed.upper()}</span>'
        )
        if sentiment:
            s_cls = "badge-crit" if sentiment == "Negative" else "badge-ok"
            badges_html += f'<span class="badge {s_cls}">Sentiment: {sentiment}</span>'
        if urgency is not None:
            u_cls = "badge-crit" if urgency >= 4 else ("badge-warn" if urgency == 3 else "badge-ok")
            badges_html += f'<span class="badge {u_cls}">Urgency: {urgency}/5</span>'
        st.markdown(badges_html, unsafe_allow_html=True)

        t1, t2 = st.columns([1.2, 0.8])
        with t1:
            force_llm = st.checkbox("Force Track B LLM comparison", value=False, key=f"force_llm_{ticket.id}")
        with t2:
            if st.button("Run dual-track triage", key=f"btn_triage_{ticket.id}", use_container_width=True):
                try:
                    with st.spinner("Running Hybrid Confidence Cascade..."):
                        triage_item = client.triage_ticket(ticket.id, force_llm=force_llm)
                    triage_cache[ticket.id] = triage_item
                    st.rerun()
                except APIError as exc:
                    st.error(_format_api_error(exc))

        if triage_item and triage_item.reasoning:
            st.caption(f"Track B reasoning: {triage_item.reasoning}")

        st.subheader("Retrieved company policies")
        if st.button("Generate policy draft", key=f"btn_draft_{ticket.id}", type="primary"):
            try:
                with st.spinner("Retrieving top-3 policies and verifying citations..."):
                    draft_item = client.generate_draft(ticket.id, top_k=3)
                draft_cache[ticket.id] = draft_item
                st.session_state[f"draft_editor_{ticket.id}"] = draft_item.draft_text
                st.session_state[dwell_key] = time.time()
                st.rerun()
            except APIError as exc:
                st.error(_format_api_error(exc))

        if draft_item is not None:
            if draft_item.insufficient_context:
                st.error(
                    f"INSUFFICIENT_POLICY_CONTEXT (max cosine similarity {draft_item.max_similarity:.3f}). "
                    "Automated policy grounding abstained; manual specialist review is required."
                )
            else:
                chips = " ".join(f'<span class="badge badge-policy">[{c}]</span>' for c in draft_item.cited_policy_codes)
                st.markdown(f"**Verified citations:** {chips}", unsafe_allow_html=True)

            for chunk in draft_item.retrieved_chunks:
                with st.expander(
                    f"[{chunk.policy_code}] {chunk.section_title} — similarity {chunk.similarity_score:.3f}",
                    expanded=False,
                ):
                    st.caption(f"Domain: {chunk.domain}")
                    st.write(chunk.content)

    with right_pane:
        st.subheader("Human-in-the-loop draft review")

        requires_senior = bool(
            (triage_item and triage_item.requires_senior_review)
            or (draft_item and draft_item.requires_senior_review)
            or (draft_item and draft_item.insufficient_context)
        )
        escalation_reasons: List[str] = []
        if triage_item:
            escalation_reasons.extend(triage_item.escalation_reasons)
        if draft_item:
            for r in draft_item.escalation_reasons:
                if r not in escalation_reasons:
                    escalation_reasons.append(r)
            if draft_item.insufficient_context and "insufficient_policy_context" not in escalation_reasons:
                escalation_reasons.append("insufficient_policy_context")

        if requires_senior:
            reason_txt = ", ".join(escalation_reasons) if escalation_reasons else "policy or risk escalation"
            st.markdown(
                f'<div class="escalation-banner">'
                f"<strong>Senior-agent review required.</strong> "
                f"Triggers: <code>{reason_txt}</code>. "
                f"This ticket cannot be resolved without explicit Senior Agent sign-off."
                f"</div>",
                unsafe_allow_html=True,
            )

        editor_key = f"draft_editor_{ticket.id}"
        if editor_key not in st.session_state:
            st.session_state[editor_key] = draft_item.draft_text if draft_item else ""

        edited_text = st.text_area(
            "Editable agent response draft",
            key=editor_key,
            height=220,
            help="Edit directly before choosing 'Approve with edits', or leave unchanged for 'Approve as-is'.",
        )

        d1, d2 = st.columns([1.0, 1.0])
        with d1:
            dwell_seconds = st.number_input(
                "Tracked dwell time (seconds)",
                min_value=0,
                max_value=86400,
                value=elapsed_dwell,
                step=5,
                help="Automatically initialized from time spent reviewing this ticket.",
            )
        with d2:
            senior_signoff = st.checkbox(
                "Senior agent sign-off",
                value=False,
                disabled=(role != "senior_agent"),
                help="Enabled only when signed in as Senior Agent.",
            )

        rejection_reason = st.text_input(
            "Rejection reason (mandatory when rejecting)",
            key=f"rej_reason_{ticket.id}",
            placeholder="Explain why the AI draft was inaccurate, incomplete, or unsafe.",
        )
        agent_notes = st.text_input(
            "Audit notes (optional)",
            key=f"notes_{ticket.id}",
            placeholder="Optional reviewer context saved in agent_reviews.",
        )

        b1, b2, b3 = st.columns(3)
        chosen_disposition = None
        if b1.button("Approve as-is", type="primary", use_container_width=True):
            chosen_disposition = "approved_as_is"
        if b2.button("Approve with edits", use_container_width=True):
            chosen_disposition = "approved_with_edits"
        if b3.button("Reject draft", use_container_width=True):
            chosen_disposition = "rejected"

        if chosen_disposition is not None:
            try:
                review = client.submit_review(
                    ticket.id,
                    disposition=chosen_disposition,
                    review_duration_seconds=int(dwell_seconds),
                    draft_id=draft_item.draft_id if draft_item else None,
                    final_text=edited_text if chosen_disposition != "approved_as_is" else None,
                    rejection_reason=rejection_reason or None,
                    agent_notes=agent_notes or None,
                    senior_signoff=senior_signoff,
                )
                st.success(
                    f"Saved `{review.disposition}` (edit distance ratio: {review.edit_distance_ratio:.2%}, "
                    f"dwell: {review.review_duration_seconds}s) — ticket status is now `{review.ticket_status}`."
                )
            except APIError as exc:
                st.error(_format_api_error(exc))

        with st.expander("Review audit history", expanded=False):
            try:
                history = client.list_reviews(ticket.id)
                if not history:
                    st.caption("No reviews logged yet for this ticket.")
                else:
                    for item in history:
                        st.markdown(
                            f"- **{item.disposition}** by `{item.reviewer_id}` (`{item.reviewer_role}`) · "
                            f"edit ratio `{item.edit_distance_ratio:.2%}` · dwell `{item.review_duration_seconds}s` · "
                            f"senior sign-off `{item.senior_signoff}`"
                        )
                        if item.rejection_reason:
                            st.caption(f"  Rejection reason: {item.rejection_reason}")
            except APIError as exc:
                st.error(_format_api_error(exc))


def _render_operations_dashboard(client: SupportAPIClient, role: UserRole, manual_baseline: int) -> None:
    st.header("Operations & Evaluation Dashboard")
    if role == "customer":
        st.warning(
            "Operations & Evaluation analytics are restricted to Support Agent and Senior Agent roles. "
            "Switch roles in the sidebar to view dashboards."
        )
        return

    try:
        overview = client.get_analytics_overview(manual_baseline_seconds=manual_baseline)
        spikes = client.get_analytics_spikes()
    except APIError as exc:
        st.error(_format_api_error(exc))
        return

    # 1. Active Z-Score Spike Alerts
    if spikes:
        for sp in spikes:
            st.error(
                f"Anomaly spike detected in **{sp.category}** on {sp.latest_date}: "
                f"{sp.current_count} tickets vs. {sp.window_days}-day rolling mean {sp.rolling_mean:.2f} "
                f"(Z-score = {sp.z_score:.2f} > {overview.zscore_threshold})."
            )
    else:
        st.success(
            f"No active complaint spikes detected (rolling {overview.window_days}-day Z > {overview.zscore_threshold}, "
            f"min count >= {overview.min_count})."
        )

    # 2. Estimated Time Saved (Explicitly Labeled)
    ts = overview.time_saved_estimate
    st.markdown(f'<div class="disclaimer-box">{ts.disclaimer_label}</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total ingested tickets", f"{overview.total_tickets}")
    k2.metric("Approved reviews", f"{ts.approved_review_count}")
    k3.metric("Mean review dwell time", f"{ts.mean_review_duration_seconds:.1f}s")
    k4.metric(
        "Est. total time saved",
        f"{ts.total_estimated_hours_saved:.2f} hrs",
        delta=f"{ts.mean_seconds_saved_per_ticket:.0f}s / ticket vs {ts.manual_baseline_seconds}s baseline",
    )

    # 3. Volume & Rolling Z-Score Charts
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.subheader("Complaint volume by category")
        if overview.category_counts:
            vol_df = pd.DataFrame(
                [{"Category": k, "Tickets": v} for k, v in overview.category_counts.items()]
            ).sort_values("Tickets", ascending=False)
            chart_vol = (
                alt.Chart(vol_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#1D4ED8")
                .encode(
                    x=alt.X("Tickets:Q", title="Ticket count"),
                    y=alt.Y("Category:N", sort="-x", title=None),
                    tooltip=["Category", "Tickets"],
                )
                .properties(height=260)
            )
            st.altair_chart(chart_vol, use_container_width=True)
        else:
            st.caption("No ticket volume data yet.")

    with c_right:
        st.subheader(f"Rolling {overview.window_days}-day Z-score monitor")
        if overview.all_category_metrics:
            z_df = pd.DataFrame(
                [
                    {
                        "Category": m.category,
                        "Z-Score": m.z_score,
                        "Today": m.current_count,
                        "Rolling Mean": m.rolling_mean,
                        "Spike": "Spike" if m.is_spike else "Normal",
                    }
                    for m in overview.all_category_metrics
                ]
            )
            z_chart = (
                alt.Chart(z_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("Z-Score:Q", title="Z-score vs. prior 7-day baseline"),
                    y=alt.Y("Category:N", sort="-x", title=None),
                    color=alt.Color(
                        "Spike:N",
                        scale=alt.Scale(domain=["Normal", "Spike"], range=["#64748B", "#B91C1C"]),
                        legend=None,
                    ),
                    tooltip=["Category", "Today", "Rolling Mean", "Z-Score", "Spike"],
                )
                .properties(height=260)
            )
            threshold_rule = (
                alt.Chart(pd.DataFrame({"x": [overview.zscore_threshold]}))
                .mark_rule(color="#B91C1C", strokeDash=[4, 4])
                .encode(x="x:Q")
            )
            st.altair_chart(z_chart + threshold_rule, use_container_width=True)
        else:
            st.caption("Not enough multi-day data to compute rolling Z-scores.")

    # 4. HITL Approval / Edit / Rejection Rates & Weak-Policy Flags
    st.divider()
    st.subheader("Human-in-the-loop quality & weak-policy diagnostics")
    hitl = overview.hitl_metrics
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Total HITL reviews", f"{hitl.total_reviews}")
    h2.metric("Approved as-is", f"{hitl.approved_as_is_rate:.1%}")
    h3.metric("Approved with edits", f"{hitl.approved_with_edits_rate:.1%}")
    h4.metric("Mean Levenshtein edit ratio", f"{hitl.mean_edit_distance_ratio:.2%}")

    if hitl.by_category:
        hitl_df = pd.DataFrame(
            [
                {
                    "Category": c.category,
                    "Reviews": c.review_count,
                    "As-Is": c.approved_as_is_rate,
                    "With Edits": c.approved_with_edits_rate,
                    "Rejected": c.rejection_rate,
                    "Mean Edit Ratio": c.mean_edit_distance_ratio,
                    "Weak Policy Flag": "Needs policy review" if c.weak_policy_flag else "Healthy",
                }
                for c in hitl.by_category
            ]
        )
        st.dataframe(hitl_df, use_container_width=True, hide_index=True)
    else:
        st.caption("Complete reviews in the Agent Triage Queue to populate per-category HITL diagnostics.")

    # 5. Offline Model & Retrieval Evaluation Benchmarks (60-ticket Golden Set)
    st.divider()
    st.subheader("Locked 60-ticket golden evaluation benchmarks")
    baseline_data = _load_json_if_exists(BASELINE_METRICS_PATH)
    m3_data = _load_json_if_exists(MILESTONE3_METRICS_PATH)

    if baseline_data and m3_data:
        rows = []
        cal_cmp = baseline_data.get("calibration_comparison", {})
        ta = baseline_data.get("golden_eval_out_of_sample", {})
        rows.append(
            {
                "Pipeline": f"Track A — Calibrated TF-IDF + LR (T={cal_cmp.get('temperature', 1.0)})",
                "Accuracy": ta.get("accuracy"),
                "Macro F1": ta.get("macro_f1"),
                "Mean Latency (ms)": ta.get("latency_ms", {}).get("mean"),
                "Notes": f"ECE {cal_cmp.get('uncalibrated_ece')} -> {cal_cmp.get('calibrated_ece')}; "
                f"{cal_cmp.get('fast_tracked_count_at_threshold', 0)}/60 fast-tracked @ 100% precision",
            }
        )
        ollama_c = m3_data.get("cascade_ollama")
        if ollama_c:
            tb = ollama_c["track_b_llm"]
            hyb_50 = ollama_c.get("hybrid_cascade_threshold_050", {})
            rows.append(
                {
                    "Pipeline": f"Track B — Live {ollama_c['llm_provider']}",
                    "Accuracy": tb["accuracy"],
                    "Macro F1": tb["macro_f1"],
                    "Mean Latency (ms)": tb["mean_latency_ms"],
                    "Notes": f"Urgency ±1 acc {tb['urgency_within_1_accuracy']:.1%}; 60/60 valid JSON",
                }
            )
            if hyb_50:
                rows.append(
                    {
                        "Pipeline": f"Hybrid Cascade ({ollama_c['llm_provider']}, 45% escalated)",
                        "Accuracy": hyb_50["accuracy"],
                        "Macro F1": hyb_50["macro_f1"],
                        "Mean Latency (ms)": hyb_50["mean_latency_ms"],
                        "Notes": "55.7% latency reduction & +9.0 pp Macro F1 over standalone 4B LLM",
                    }
                )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        b_left, b_right = st.columns([1.15, 0.85], gap="large")
        with b_left:
            st.markdown("**Track A 6×6 confusion matrix (locked 60-ticket golden set)**")
            labels = ta.get("labels", [])
            matrix = ta.get("confusion_matrix", [])
            if labels and matrix:
                cm_rows = []
                for true_lbl, row_vals in zip(labels, matrix):
                    for pred_lbl, count in zip(labels, row_vals):
                        cm_rows.append({"True": true_lbl, "Predicted": pred_lbl, "Count": count})
                cm_df = pd.DataFrame(cm_rows)
                heatmap = (
                    alt.Chart(cm_df)
                    .mark_rect()
                    .encode(
                        x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=-30)),
                        y=alt.Y("True:N", sort=labels),
                        color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                        tooltip=["True", "Predicted", "Count"],
                    )
                    .properties(height=300)
                )
                text_layer = heatmap.mark_text(baseline="middle").encode(
                    text="Count:Q",
                    color=alt.condition(alt.datum.Count > 5, alt.value("white"), alt.value("#14213D")),
                )
                st.altair_chart(heatmap + text_layer, use_container_width=True)

        with b_right:
            st.markdown("**Policy RAG retrieval benchmark (55 in-policy + 5 out-of-policy)**")
            ret_st = m3_data.get("retrieval_minilm", {})
            ret_lh = m3_data.get("retrieval_local_hash", {})
            ret_df = pd.DataFrame(
                [
                    {
                        "Embedder": "local_hash_384",
                        "Recall@3": ret_lh.get("recall_at_k"),
                        "HitRate@3": ret_lh.get("hit_rate_at_k"),
                        "Precision@3": ret_lh.get("precision_at_k"),
                        "OOS Abstain": f"{ret_lh.get('out_of_policy_abstained')}/{ret_lh.get('out_of_policy_count')}",
                    },
                    {
                        "Embedder": "all-MiniLM-L6-v2",
                        "Recall@3": ret_st.get("recall_at_k"),
                        "HitRate@3": ret_st.get("hit_rate_at_k"),
                        "Precision@3": ret_st.get("precision_at_k"),
                        "OOS Abstain": f"{ret_st.get('out_of_policy_abstained')}/{ret_st.get('out_of_policy_count')}",
                    },
                ]
            )
            st.dataframe(ret_df, use_container_width=True, hide_index=True)
    else:
        st.caption("Run `python -m services.train_baseline` and `python -m services.benchmark_milestone3` to populate offline benchmark artifacts.")


def main() -> None:
    st.set_page_config(
        page_title="Velora Support Intelligence Console",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    client, role, manual_baseline = _build_client()

    tab_portal, tab_queue, tab_ops = st.tabs(
        [
            "Customer Portal",
            "Agent Triage & HITL Queue",
            "Operations & Evaluation Dashboard",
        ]
    )

    with tab_portal:
        _render_customer_portal(client, role)
    with tab_queue:
        _render_agent_triage_queue(client, role)
    with tab_ops:
        _render_operations_dashboard(client, role, manual_baseline)


if __name__ == "__main__":
    main()
