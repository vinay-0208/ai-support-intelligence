"""AI Support Intelligence — B2B SaaS Operations Console (Streamlit)."""

from __future__ import annotations

import html
import json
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

ROLE_BADGE_META: Dict[UserRole, tuple[str, str]] = {
    "customer": ("Customer", "pill-indigo"),
    "agent": ("Support Agent", "pill-cyan"),
    "senior_agent": ("Senior Agent • Escalation & Policy Lead", "pill-gold"),
}

VIEWS = [
    ("portal", "Customer Portal"),
    ("triage", "Agent Triage & HITL Queue"),
    ("dashboard", "Operations Dashboard"),
]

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
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding-top: 2.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 1400px !important;
        }
        section[data-testid="stSidebar"] {
            background-color: #0B0F19;
            border-right: 1px solid #1F2937;
        }
        .app-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.75rem 1.1rem;
            background: #111827;
            border: 1px solid #1F2937;
            border-radius: 10px;
            margin-bottom: 0.9rem;
        }
        .app-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            font-size: 1.05rem;
            font-weight: 600;
            color: #F8FAFC;
            letter-spacing: -0.01em;
        }
        .app-brand-dot {
            width: 10px;
            height: 10px;
            border-radius: 3px;
            background: linear-gradient(135deg, #4F46E5, #0EA5E9);
            display: inline-block;
        }
        .app-sub {
            font-size: 0.82rem;
            color: #94A3B8;
        }
        .status-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.45rem;
            padding: 0.55rem 0.75rem;
            background: #111827;
            border: 1px solid #1F2937;
            border-radius: 8px;
            margin: 0.5rem 0 0.75rem 0;
            font-size: 0.79rem;
            color: #E2E8F0;
            flex-wrap: wrap;
        }
        .status-dot-ok {
            width: 8px; height: 8px; border-radius: 50%;
            background: #10B981; display: inline-block; margin-right: 0.35rem;
        }
        .status-dot-err {
            width: 8px; height: 8px; border-radius: 50%;
            background: #EF4444; display: inline-block; margin-right: 0.35rem;
        }
        .pill {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            border: 1px solid transparent;
            margin-right: 0.3rem;
            margin-bottom: 0.2rem;
            line-height: 1.3;
        }
        .pill-indigo { background: rgba(79,70,229,0.18); color: #A5B4FC; border-color: rgba(99,102,241,0.38); }
        .pill-cyan { background: rgba(14,165,233,0.16); color: #7DD3FC; border-color: rgba(14,165,233,0.38); }
        .pill-emerald { background: rgba(16,185,129,0.16); color: #6EE7B7; border-color: rgba(16,185,129,0.38); }
        .pill-amber { background: rgba(245,158,11,0.16); color: #FCD34D; border-color: rgba(245,158,11,0.40); }
        .pill-gold { background: rgba(217,119,6,0.22); color: #FDE68A; border-color: rgba(245,158,11,0.55); }
        .pill-rose { background: rgba(239,68,68,0.18); color: #FCA5A5; border-color: rgba(239,68,68,0.42); }
        .pill-slate { background: #1E293B; color: #CBD5E1; border-color: #334155; }
        .pill-mono { font-family: 'JetBrains Mono', monospace; }

        .surface-card {
            background: #111827;
            border: 1px solid #1F2937;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .governance-panel {
            background: rgba(120, 53, 15, 0.20);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-left: 4px solid #F59E0B;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.65rem 0;
            color: #FEF3C7;
            font-size: 0.87rem;
        }
        .lock-banner {
            border-left: 4px solid #EF4444;
            background: rgba(127, 29, 29, 0.26);
            border-top: 1px solid rgba(239, 68, 68, 0.35);
            border-right: 1px solid rgba(239, 68, 68, 0.35);
            border-bottom: 1px solid rgba(239, 68, 68, 0.35);
            color: #FECACA;
            padding: 0.8rem 1rem;
            border-radius: 8px;
            margin: 0.65rem 0;
            font-size: 0.87rem;
        }
        .queue-card {
            background: #111827;
            border: 1px solid #1F2937;
            border-radius: 8px;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.35rem;
        }
        .queue-card-active {
            background: #151E32;
            border: 1px solid #4F46E5;
            border-radius: 8px;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.35rem;
        }
        .kpi-card {
            background: #111827;
            border: 1px solid #1F2937;
            border-radius: 10px;
            padding: 0.9rem 1rem;
        }
        .kpi-label { font-size: 0.78rem; color: #94A3B8; font-weight: 500; margin-bottom: 0.25rem; }
        .kpi-value { font-size: 1.55rem; color: #F8FAFC; font-weight: 700; letter-spacing: -0.02em; }
        .kpi-sub { font-size: 0.76rem; color: #38BDF8; margin-top: 0.2rem; }

        .spike-card {
            border-left: 4px solid #EF4444;
            background: #111827;
            border-top: 1px solid #1F2937;
            border-right: 1px solid #1F2937;
            border-bottom: 1px solid #1F2937;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.6rem;
            color: #F8FAFC;
        }
        .disclaimer-box {
            border-left: 3px solid #0EA5E9;
            background: rgba(14, 165, 233, 0.10);
            border-top: 1px solid rgba(14, 165, 233, 0.25);
            border-right: 1px solid rgba(14, 165, 233, 0.25);
            border-bottom: 1px solid rgba(14, 165, 233, 0.25);
            color: #BAE6FD;
            padding: 0.65rem 0.9rem;
            border-radius: 8px;
            margin: 0.5rem 0 1rem 0;
            font-size: 0.84rem;
        }
        .cite-card {
            background: #0F172A;
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.5rem;
        }
        .sim-track {
            width: 100%; height: 5px; background: #1E293B; border-radius: 999px; margin: 0.35rem 0 0.45rem 0;
        }
        .sim-fill {
            height: 5px; border-radius: 999px; background: linear-gradient(90deg, #4F46E5, #0EA5E9);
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


def _style_altair(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="#111827")
        .configure_view(stroke="#1F2937", fill="#111827")
        .configure_axis(
            labelColor="#CBD5E1",
            titleColor="#94A3B8",
            gridColor="#1F2937",
            domainColor="#334155",
            tickColor="#334155",
        )
        .configure_title(color="#F8FAFC")
    )


def _ticket_requires_senior_ui(
    ticket: TicketItem,
    triage_item: Optional[HybridTriageItem] = None,
    draft_item: Optional[GroundedDraftItem] = None,
) -> tuple[bool, List[str]]:
    """Combine backend-authoritative ticket escalation flags with cached triage/draft signals."""
    reasons: List[str] = []
    if ticket.requires_senior_review:
        for r in ticket.escalation_reasons:
            if r not in reasons:
                reasons.append(r)
        if not reasons:
            reasons.append("requires_senior_review")
    if triage_item and triage_item.requires_senior_review:
        for r in triage_item.escalation_reasons:
            if r not in reasons:
                reasons.append(r)
    if draft_item:
        if draft_item.requires_senior_review:
            for r in draft_item.escalation_reasons:
                if r not in reasons:
                    reasons.append(r)
        if draft_item.insufficient_context and "insufficient_policy_context" not in reasons:
            reasons.append("insufficient_policy_context")
    if ticket.status == "escalated_senior_review" and "escalated_senior_review" not in reasons:
        reasons.append("escalated_senior_review")
    if ticket.urgency_score == 5 and "critical_urgency_5" not in reasons:
        reasons.append("critical_urgency_5")
    return len(reasons) > 0, reasons


def _build_sidebar_and_client() -> tuple[SupportAPIClient, UserRole, int, Optional[List[TicketItem]]]:
    st.sidebar.markdown(
        '<div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;margin-bottom:0.15rem;">'
        'AI Support Intelligence</div>'
        '<div style="font-size:0.78rem;color:#94A3B8;margin-bottom:0.75rem;">'
        'Operations Command Center</div>',
        unsafe_allow_html=True,
    )

    api_url = st.sidebar.text_input(
        "Backend API URL",
        value=st.session_state.get("api_base_url", DEFAULT_API_BASE_URL),
    ).strip()
    st.session_state["api_base_url"] = api_url

    selected_label = st.sidebar.radio(
        "Role & Session Switcher",
        options=list(ROLE_DISPLAY_TO_KEY.keys()),
        index=1,
        help="Mints a scoped demo JWT token for role-based API authorization.",
    )
    role: UserRole = ROLE_DISPLAY_TO_KEY[selected_label]
    subject = ROLE_SUBJECTS[role]
    token = issue_demo_jwt(subject=subject, role=role)
    client = SupportAPIClient(base_url=api_url, token=token)

    try:
        health = client.health()
        dot_html = f'<span class="status-dot-ok"></span>API Online ({html.escape(health.environment)})'
    except APIError:
        dot_html = '<span class="status-dot-err"></span>API Offline'

    badge_text, badge_cls = ROLE_BADGE_META[role]
    st.sidebar.markdown(
        f'<div class="status-strip">'
        f'<span>{dot_html}</span>'
        f'<span class="pill {badge_cls}" style="margin:0;">{html.escape(selected_label)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    pending_escalations = 0
    prefetched_tickets: Optional[List[TicketItem]] = None
    if role in ("agent", "senior_agent"):
        all_tickets: List[TicketItem] = []
        try:
            all_tickets = client.list_tickets(limit=100)
            prefetched_tickets = all_tickets
        except APIError:
            pass

        empty_db = len(all_tickets) == 0
        pending_escalations = sum(
            1
            for t in all_tickets
            if t.status != "resolved" and _ticket_requires_senior_ui(t)[0]
        )

        if role == "senior_agent":
            st.sidebar.markdown(
                f'<div class="status-strip">'
                f'<span>Escalations Queue</span>'
                f'<span class="pill pill-gold" style="margin:0;">{pending_escalations} pending</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.sidebar.divider()
        btn_label = (
            "Seed Demo Workspace (53 Policies + 31 Tickets)"
            if empty_db
            else "Re-seed Demo Workspace"
        )
        btn_type = "primary" if empty_db else "secondary"
        if empty_db:
            st.sidebar.info("Database is empty. Seed demo policies & multi-day tickets to populate all views.")

        if st.sidebar.button(btn_label, use_container_width=True, type=btn_type):
            try:
                with st.spinner("Seeding 53 policy clauses & 31 demo tickets..."):
                    seeded = client.seed_demo_workspace()
                st.sidebar.success(
                    f"Seeded {seeded.policies_seeded} policies & {seeded.tickets_ingested} new tickets."
                )
                st.rerun()
            except APIError as exc:
                st.sidebar.error(_format_api_error(exc))
    else:
        st.sidebar.divider()
        st.sidebar.caption("Switch to Support Agent or Senior Agent to seed demo data or access triage & analytics.")

    return client, role, pending_escalations, prefetched_tickets


def _render_top_header(role: UserRole, pending_escalations: int) -> str:
    badge_text, badge_cls = ROLE_BADGE_META[role]
    esc_pill = (
        f'<span class="pill pill-rose" style="margin:0 0 0 0.35rem;">{pending_escalations} Pending Escalations</span>'
        if role == "senior_agent"
        else ""
    )
    st.markdown(
        f'<div class="app-header">'
        f'<div>'
        f'<div class="app-brand"><span class="app-brand-dot"></span>AI Support Intelligence</div>'
        f'<div class="app-sub">Auditable Dual-Track Triage, Policy-Grounded RAG &amp; Human-in-the-Loop Operations</div>'
        f'</div>'
        f'<div><span class="pill {badge_cls}" style="margin:0;">{html.escape(badge_text)}</span>{esc_pill}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    active_view = st.session_state.setdefault("active_view", "triage")
    cols = st.columns(len(VIEWS))
    for col, (view_key, view_label) in zip(cols, VIEWS):
        is_active = active_view == view_key
        if col.button(
            view_label,
            key=f"nav_{view_key}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_view"] = view_key
            st.rerun()

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    return st.session_state["active_view"]


def _render_single_ticket_form(client: SupportAPIClient) -> None:
    st.markdown('<div class="surface-card"><strong>Submit a Support Ticket</strong></div>', unsafe_allow_html=True)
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
            customer_email = st.text_input("Customer email (optional)", max_chars=255, placeholder="shopper@example.com")
        body = st.text_area(
            "Complaint details",
            height=160,
            max_chars=5000,
            placeholder="Describe your issue. Emails, phone numbers, and card/account digits are automatically redacted prior to LLM processing.",
        )
        submitted = st.form_submit_button("Submit ticket", type="primary", use_container_width=True)

    if submitted:
        try:
            created = client.create_ticket(
                subject=subject,
                body=body,
                order_id=order_id or None,
                customer_email=customer_email or None,
            )
            st.success(f"Ticket `{created.id[:8]}` ingested & triaged in {created.ml_latency_ms:.2f} ms.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Track A Category", created.ml_category)
            m2.metric("Calibrated Confidence", f"{created.ml_confidence:.1%}")
            m3.metric("Status", created.status)
            with st.expander("PII-redacted text stored for downstream triage", expanded=True):
                st.markdown(f"**Sanitized subject:** {created.subject_clean}")
                st.markdown(f"**Sanitized body:** {created.body_clean}")
        except APIError as exc:
            st.error(_format_api_error(exc))


def _render_customer_portal(client: SupportAPIClient, role: UserRole) -> None:
    if role == "customer":
        _, center, _ = st.columns([0.16, 0.68, 0.16])
        with center:
            _render_single_ticket_form(client)
            st.info("Need bulk CSV ingestion? Switch to **Support Agent** in the sidebar.")
        return

    left, right = st.columns([1.15, 0.95], gap="large")
    with left:
        _render_single_ticket_form(client)
    with right:
        st.markdown(
            '<div class="surface-card">'
            '<div style="display:flex;justify-content:space-between;align-items:center;">'
            '<strong>Batch CSV Upload</strong>'
            '<span class="pill pill-slate pill-mono" style="margin:0;">5 MB max &bull; .csv only</span>'
            '</div>'
            '<div style="font-size:0.8rem;color:#94A3B8;margin-top:0.35rem;">'
            'Required columns: <code>subject</code>, <code>body</code>, <code>created_at</code>. '
            'Formula-injection cells (=, +, -, @) are blocked automatically.'
            '</div></div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("Choose a .csv ticket batch", type=["csv"], label_visibility="collapsed")
        if uploaded is not None:
            st.caption(f"Selected `{uploaded.name}` ({uploaded.size:,} bytes)")
            if st.button("Upload CSV batch", type="primary", use_container_width=True):
                try:
                    summary = client.upload_tickets_csv(
                        filename=uploaded.name,
                        csv_bytes=uploaded.getvalue(),
                        content_type=uploaded.type or "text/csv",
                    )
                    st.success(
                        f"Processed {summary.total_rows} rows: **{summary.ingested_count} ingested**, "
                        f"{summary.duplicate_count} duplicates skipped (mean ML latency {summary.mean_ml_latency_ms:.2f} ms)."
                    )
                except APIError as exc:
                    st.error(_format_api_error(exc))


def _render_agent_triage_queue(
    client: SupportAPIClient,
    role: UserRole,
    prefetched_tickets: Optional[List[TicketItem]] = None,
) -> None:
    if role == "customer":
        st.warning("Agent Triage & HITL Review Queue requires **Support Agent** or **Senior Agent** role.")
        return

    if role == "senior_agent":
        f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.0, 0.55])
        with f1:
            status_filter = st.selectbox("Status", options=STATUSES, index=0)
        with f2:
            category_filter = st.selectbox("Category", options=CATEGORIES, index=0)
        with f3:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            senior_queue_only = st.toggle("Senior Sign-Off Queue", value=False)
        with f4:
            st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("Refresh", use_container_width=True):
                st.rerun()
    else:
        senior_queue_only = False
        f1, f2, f3 = st.columns([1.2, 1.2, 0.6])
        with f1:
            status_filter = st.selectbox("Status", options=STATUSES, index=0)
        with f2:
            category_filter = st.selectbox("Category", options=CATEGORIES, index=0)
        with f3:
            st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("Refresh", use_container_width=True):
                st.rerun()

    try:
        if status_filter == "All" and category_filter == "All" and prefetched_tickets is not None:
            tickets = prefetched_tickets
        else:
            tickets = client.list_tickets(
                status=None if status_filter == "All" else status_filter,
                category=None if category_filter == "All" else category_filter,
                limit=100,
            )
    except APIError as exc:
        st.error(_format_api_error(exc))
        return

    triage_cache: Dict[str, HybridTriageItem] = st.session_state.setdefault("triage_cache", {})
    draft_cache: Dict[str, GroundedDraftItem] = st.session_state.setdefault("draft_cache", {})

    if senior_queue_only:
        tickets = [
            t
            for t in tickets
            if _ticket_requires_senior_ui(t, triage_cache.get(t.id), draft_cache.get(t.id))[0]
        ]

    if not tickets:
        st.info(
            "No tickets match the current filters. "
            + ("Disable 'Senior Sign-Off Queue' or seed demo tickets in the sidebar." if senior_queue_only else "Click **Seed Demo Workspace** in the sidebar to load sample tickets.")
        )
        return

    selected_id = st.session_state.get("selected_ticket_id")
    ticket_ids = [t.id for t in tickets]
    if selected_id not in ticket_ids:
        selected_id = tickets[0].id
        st.session_state["selected_ticket_id"] = selected_id

    # Split-pane master-detail workstation (40% queue / 60% active inspector)
    queue_col, inspector_col = st.columns([0.40, 0.60], gap="large")

    with queue_col:
        queue_label = "Senior Sign-Off Queue" if senior_queue_only else "Ticket Queue"
        st.caption(f"{queue_label} ({len(tickets)} tickets)")
        with st.container(height=630, border=True):
            for t in tickets:
                is_active = t.id == selected_id
                card_cls = "queue-card-active" if is_active else "queue-card"
                needs_senior, _ = _ticket_requires_senior_ui(t, triage_cache.get(t.id), draft_cache.get(t.id))
                urg = t.urgency_score
                urg_pill = (
                    f'<span class="pill pill-rose">U{urg}/5</span>'
                    if urg is not None and urg >= 4
                    else (
                        f'<span class="pill pill-amber">U{urg}/5</span>'
                        if urg == 3
                        else (f'<span class="pill pill-slate">U{urg}/5</span>' if urg is not None else "")
                    )
                )
                route_cls = "pill-cyan" if t.routed_source == "llm" else "pill-indigo"
                route_lbl = "Track B • LLM" if t.routed_source == "llm" else f"Track A • {t.ml_confidence:.0%}"
                status_cls = "pill-emerald" if t.status == "resolved" else ("pill-rose" if "escalated" in t.status else "pill-slate")
                lock_pill = (
                    '<span class="pill pill-gold">&#128274; Senior Sign-Off Required</span>'
                    if needs_senior and t.status != "resolved"
                    else ""
                )

                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<div style="font-size:0.86rem;font-weight:600;color:#F8FAFC;margin-bottom:0.35rem;">'
                    f'{html.escape(t.subject_clean[:72])}</div>'
                    f'<div>'
                    f'<span class="pill pill-slate">{html.escape(t.ml_category)}</span>'
                    f'<span class="pill {route_cls}">{route_lbl}</span>'
                    f'{urg_pill}'
                    f'<span class="pill {status_cls}">{html.escape(t.status)}</span>'
                    f'{lock_pill}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Inspecting" if is_active else "Open ticket",
                    key=f"select_{t.id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state["selected_ticket_id"] = t.id
                    st.rerun()

    ticket: TicketItem = next(t for t in tickets if t.id == selected_id)

    # Live dwell-time tracking per opened ticket
    dwell_key = f"dwell_start_{ticket.id}"
    if st.session_state.get("last_selected_ticket_id") != ticket.id:
        st.session_state["last_selected_ticket_id"] = ticket.id
        st.session_state[dwell_key] = time.time()
    elif dwell_key not in st.session_state:
        st.session_state[dwell_key] = time.time()
    elapsed_dwell = max(1, int(time.time() - st.session_state[dwell_key]))

    triage_item: Optional[HybridTriageItem] = triage_cache.get(ticket.id)
    draft_item: Optional[GroundedDraftItem] = draft_cache.get(ticket.id)

    with inspector_col:
        ml_cat = triage_item.ml_category if triage_item else ticket.ml_category
        ml_conf = triage_item.ml_confidence if triage_item else ticket.ml_confidence
        llm_cat = triage_item.llm_category if triage_item else ticket.llm_category
        sentiment = triage_item.sentiment if triage_item else ticket.sentiment
        urgency = triage_item.urgency if triage_item else ticket.urgency_score
        routed = triage_item.routed_source if triage_item else ticket.routed_source

        pills_html = (
            f'<span class="pill pill-indigo">Track A: {html.escape(ml_cat)} ({ml_conf:.1%})</span>'
            f'<span class="pill pill-cyan">Track B: {html.escape(llm_cat or "Not escalated")}</span>'
            f'<span class="pill pill-slate">Route: {routed.upper()}</span>'
            f'<span class="pill pill-emerald pill-mono">Dwell: {elapsed_dwell}s</span>'
        )
        if sentiment:
            s_cls = "pill-rose" if sentiment == "Negative" else "pill-emerald"
            pills_html += f'<span class="pill {s_cls}">{html.escape(sentiment)}</span>'
        if urgency is not None:
            u_cls = "pill-rose" if urgency >= 4 else ("pill-amber" if urgency == 3 else "pill-slate")
            pills_html += f'<span class="pill {u_cls}">Urgency {urgency}/5</span>'

        st.markdown(
            f'<div class="surface-card">'
            f'<div style="font-size:1.0rem;font-weight:600;color:#F8FAFC;margin-bottom:0.4rem;">'
            f'{html.escape(ticket.subject_clean)}</div>'
            f'<div style="margin-bottom:0.55rem;">{pills_html}</div>'
            f'<div style="font-size:0.9rem;color:#E2E8F0;line-height:1.5;">{html.escape(ticket.body_clean)}</div>'
            f'<div style="font-size:0.76rem;color:#64748B;margin-top:0.55rem;">'
            f'ID: <code>{ticket.id[:8]}</code> &bull; Order: <code>{html.escape(ticket.order_id or "None")}</code> &bull; Source: <code>{ticket.source}</code>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # Action bar: Triage + Policy Draft
        a1, a2, a3 = st.columns([0.9, 0.9, 1.1])
        with a1:
            force_llm = st.checkbox("Force Track B LLM", value=False, key=f"force_llm_{ticket.id}")
        with a2:
            if st.button("Run Dual-Track Triage", key=f"btn_triage_{ticket.id}", use_container_width=True):
                try:
                    with st.spinner("Running Hybrid Confidence Cascade..."):
                        triage_item = client.triage_ticket(ticket.id, force_llm=force_llm)
                    triage_cache[ticket.id] = triage_item
                    st.rerun()
                except APIError as exc:
                    st.error(_format_api_error(exc))
        with a3:
            if st.button("Generate Policy Draft", key=f"btn_draft_{ticket.id}", type="primary", use_container_width=True):
                try:
                    with st.spinner("Retrieving top-3 [POL-XXX-NN] clauses..."):
                        draft_item = client.generate_draft(ticket.id, top_k=3)
                    draft_cache[ticket.id] = draft_item
                    st.session_state[f"draft_editor_{ticket.id}"] = draft_item.draft_text
                    st.session_state[dwell_key] = time.time()
                    st.rerun()
                except APIError as exc:
                    st.error(_format_api_error(exc))

        if triage_item and triage_item.reasoning:
            st.caption(f"Track B reasoning: {triage_item.reasoning}")

        # Retrieved [POL-XXX-NN] Citation Cards
        if draft_item is not None:
            if draft_item.insufficient_context:
                st.error(
                    f"INSUFFICIENT_POLICY_CONTEXT (max cosine similarity {draft_item.max_similarity:.3f}). "
                    "Automated grounding abstained; specialist review required."
                )
            else:
                chips = " ".join(
                    f'<span class="pill pill-indigo pill-mono">[{html.escape(c)}]</span>'
                    for c in draft_item.cited_policy_codes
                )
                st.markdown(f"**Verified citations:** {chips}", unsafe_allow_html=True)

            for chunk in draft_item.retrieved_chunks:
                pct = max(0, min(100, int(round(chunk.similarity_score * 100))))
                st.markdown(
                    f'<div class="cite-card">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<span class="pill pill-indigo pill-mono" style="margin:0;">[{html.escape(chunk.policy_code)}] {html.escape(chunk.section_title)}</span>'
                    f'<span class="pill pill-cyan pill-mono" style="margin:0;">sim {chunk.similarity_score:.3f}</span>'
                    f'</div>'
                    f'<div class="sim-track"><div class="sim-fill" style="width:{pct}%;"></div></div>'
                    f'<div style="font-size:0.83rem;color:#CBD5E1;line-height:1.45;">{html.escape(chunk.content)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Role-differentiated Escalation & Governance Sign-Off Controls
        requires_senior, escalation_reasons = _ticket_requires_senior_ui(ticket, triage_item, draft_item)
        reason_txt = ", ".join(escalation_reasons) if escalation_reasons else "policy or risk escalation"

        editor_key = f"draft_editor_{ticket.id}"
        if editor_key not in st.session_state:
            st.session_state[editor_key] = draft_item.draft_text if draft_item else ""

        edited_text = st.text_area(
            "Editable agent response draft",
            key=editor_key,
            height=190,
            help="Leave unchanged for 'Approve As-Is' or edit prior to 'Approve With Edits'.",
        )

        dwell_seconds = st.number_input(
            "Review dwell time (seconds)",
            min_value=0,
            max_value=86400,
            value=elapsed_dwell,
            step=5,
        )

        r1, r2 = st.columns([1.0, 1.0])
        with r1:
            rejection_reason = st.text_input(
                "Rejection reason (mandatory if rejecting)",
                key=f"rej_reason_{ticket.id}",
                placeholder="Explain why the draft is rejected or escalated.",
            )
        with r2:
            agent_notes = st.text_input(
                "Audit notes (optional)",
                key=f"notes_{ticket.id}",
                placeholder="Logged to agent_reviews.",
            )

        senior_signoff = False
        approve_locked_for_agent = requires_senior and role == "agent"

        if requires_senior and role == "agent":
            st.markdown(
                f'<div class="lock-banner">'
                f'<strong>&#128274; Requires Senior Agent sign-off to close</strong><br/>'
                f'Triggers: <code>{html.escape(reason_txt)}</code>. '
                f'Approve controls are locked for Support Agents. You may reject &amp; escalate this ticket or switch to <strong>Senior Agent</strong> in the sidebar.'
                f'</div>',
                unsafe_allow_html=True,
            )
        elif requires_senior and role == "senior_agent":
            st.markdown(
                f'<div class="governance-panel">'
                f'<strong>&#9888; Senior Governance Sign-Off Panel</strong><br/>'
                f'Escalation triggers: <code>{html.escape(reason_txt)}</code>. '
                f'Confirm senior governance review below to unlock Approve &amp; Close.'
                f'</div>',
                unsafe_allow_html=True,
            )
            senior_signoff = st.checkbox(
                "Confirm Senior Governance Sign-Off (senior_signoff=True)",
                value=True,
                key=f"senior_gov_confirm_{ticket.id}",
            )

        approve_disabled = approve_locked_for_agent or (requires_senior and role == "senior_agent" and not senior_signoff)
        approve_as_is_label = (
            "Approve & Close with Senior Sign-Off"
            if (requires_senior and role == "senior_agent")
            else "Approve As-Is"
        )
        approve_edits_label = (
            "Approve Edits with Senior Sign-Off"
            if (requires_senior and role == "senior_agent")
            else "Approve With Edits"
        )

        b1, b2, b3 = st.columns(3)
        chosen = None
        if b1.button(approve_as_is_label, type="primary", use_container_width=True, disabled=approve_disabled):
            chosen = "approved_as_is"
        if b2.button(approve_edits_label, use_container_width=True, disabled=approve_disabled):
            chosen = "approved_with_edits"
        if b3.button("Reject & Escalate" if requires_senior else "Reject", use_container_width=True):
            chosen = "rejected"

        if chosen is not None:
            try:
                review = client.submit_review(
                    ticket.id,
                    disposition=chosen,
                    review_duration_seconds=int(dwell_seconds),
                    draft_id=draft_item.draft_id if draft_item else None,
                    final_text=edited_text if chosen != "approved_as_is" else None,
                    rejection_reason=rejection_reason or None,
                    agent_notes=agent_notes or None,
                    senior_signoff=senior_signoff,
                )
                st.success(
                    f"Saved `{review.disposition}` (Levenshtein edit ratio `{review.edit_distance_ratio:.2%}`, "
                    f"dwell `{review.review_duration_seconds}s`) — status: `{review.ticket_status}`."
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


def _render_operations_dashboard(client: SupportAPIClient, role: UserRole) -> None:
    if role == "customer":
        st.warning("Operations Dashboard requires **Support Agent** or **Senior Agent** role.")
        return

    manual_baseline = st.session_state.setdefault("manual_baseline_seconds", 300)

    if role == "senior_agent":
        st.subheader("Executive Operations & Governance Dashboard")
        g1, g2 = st.columns([1.4, 0.75], gap="large")
        with g1:
            manual_baseline = st.slider(
                "Manual handling baseline (seconds) — Senior Governance Control",
                min_value=120,
                max_value=600,
                value=int(manual_baseline),
                step=30,
            )
            st.session_state["manual_baseline_seconds"] = manual_baseline
        with g2:
            st.markdown("<div style='height:1.6rem;'></div>", unsafe_allow_html=True)
            if st.button("Re-Sync Policy Corpus", type="primary", use_container_width=True):
                try:
                    with st.spinner("Re-indexing 53 [POL-XXX-NN] policy clauses..."):
                        res = client.ingest_policies()
                    st.success(
                        f"Policy corpus synced: {res.total_clauses} clauses "
                        f"({res.inserted_count} inserted, {res.updated_count} updated, {res.embedding_dim}-dim)."
                    )
                except APIError as exc:
                    st.error(_format_api_error(exc))
    else:
        h_l, h_r = st.columns([1.4, 0.8])
        with h_l:
            st.subheader("Executive Operations Dashboard")
        with h_r:
            st.markdown(
                f'<div style="text-align:right;padding-top:0.55rem;">'
                f'<span class="pill pill-slate">Baseline: {manual_baseline}s (Read-Only • Senior Agent Governance)</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    try:
        overview = client.get_analytics_overview(manual_baseline_seconds=manual_baseline)
        spikes = client.get_analytics_spikes()
    except APIError as exc:
        st.error(_format_api_error(exc))
        return

    baseline_data = _load_json_if_exists(BASELINE_METRICS_PATH) or {}
    m3_data = _load_json_if_exists(MILESTONE3_METRICS_PATH) or {}
    cal_cmp = baseline_data.get("calibration_comparison", {})
    fast_track_rate = cal_cmp.get("fast_tracked_rate_at_threshold", 0.70)
    hybrid_f1 = (
        m3_data.get("cascade_ollama", {})
        .get("hybrid_cascade_threshold_050", {})
        .get("macro_f1", 0.8997)
    )

    ts = overview.time_saved_estimate
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Total Ingested Tickets</div>'
        f'<div class="kpi-value">{overview.total_tickets}</div>'
        f'<div class="kpi-sub">Active queue &amp; resolved</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Calibrated Fast-Track Rate</div>'
        f'<div class="kpi-value">{fast_track_rate:.1%}</div>'
        f'<div class="kpi-sub">100.0% precision @ conf &ge; 0.80</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Hybrid Macro F1 (60-Ticket Golden)</div>'
        f'<div class="kpi-value">{hybrid_f1:.3f}</div>'
        f'<div class="kpi-sub">Track A + Live Ollama qwen3:4b</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Estimated Time Saved</div>'
        f'<div class="kpi-value">{ts.total_estimated_hours_saved:.2f} hrs</div>'
        f'<div class="kpi-sub">{ts.mean_seconds_saved_per_ticket:.0f}s/ticket vs {ts.manual_baseline_seconds}s baseline</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="disclaimer-box">{html.escape(ts.disclaimer_label)}</div>', unsafe_allow_html=True)

    if spikes:
        for sp in spikes:
            st.markdown(
                f'<div class="spike-card">'
                f'<span class="pill pill-rose">ANOMALY SPIKE</span> '
                f'<strong>{html.escape(sp.category)}</strong> on <code>{html.escape(sp.latest_date)}</code> &mdash; '
                f'<strong>{sp.current_count}</strong> tickets vs. {sp.window_days}-day rolling mean '
                f'<code>{sp.rolling_mean:.2f}</code> (<strong>Z = {sp.z_score:.2f}</strong> &gt; {overview.zscore_threshold})'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.success(
            f"No active complaint spikes detected (rolling {overview.window_days}-day Z > {overview.zscore_threshold}, "
            f"min count >= {overview.min_count})."
        )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.markdown("**Complaint volume by category**")
        if overview.category_counts:
            vol_df = pd.DataFrame(
                [{"Category": k, "Tickets": v} for k, v in overview.category_counts.items()]
            ).sort_values("Tickets", ascending=False)
            chart_vol = (
                alt.Chart(vol_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#4F46E5")
                .encode(
                    x=alt.X("Tickets:Q", title="Ticket count"),
                    y=alt.Y("Category:N", sort="-x", title=None),
                    tooltip=["Category", "Tickets"],
                )
                .properties(height=260)
            )
            st.altair_chart(_style_altair(chart_vol), use_container_width=True)
        else:
            st.caption("No ticket volume data yet.")

    with c_right:
        st.markdown(f"**Rolling {overview.window_days}-day Z-score monitor**")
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
                        scale=alt.Scale(domain=["Normal", "Spike"], range=["#0EA5E9", "#EF4444"]),
                        legend=None,
                    ),
                    tooltip=["Category", "Today", "Rolling Mean", "Z-Score", "Spike"],
                )
                .properties(height=260)
            )
            threshold_rule = (
                alt.Chart(pd.DataFrame({"x": [overview.zscore_threshold]}))
                .mark_rule(color="#EF4444", strokeDash=[4, 4])
                .encode(x="x:Q")
            )
            st.altair_chart(_style_altair(z_chart + threshold_rule), use_container_width=True)
        else:
            st.caption("Not enough multi-day data to compute rolling Z-scores.")

    st.divider()
    st.markdown("**Human-in-the-loop quality & weak-policy diagnostics**")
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

    if baseline_data and m3_data:
        st.divider()
        st.markdown("**Locked 60-ticket golden evaluation benchmarks**")
        ta = baseline_data.get("golden_eval_out_of_sample", {})
        b_left, b_right = st.columns([1.1, 0.9], gap="large")
        with b_left:
            labels = ta.get("labels", [])
            matrix = ta.get("confusion_matrix", [])
            if labels and matrix:
                cm_rows = [
                    {"True": tl, "Predicted": pl, "Count": cnt}
                    for tl, row in zip(labels, matrix)
                    for pl, cnt in zip(labels, row)
                ]
                cm_df = pd.DataFrame(cm_rows)
                heatmap = (
                    alt.Chart(cm_df)
                    .mark_rect()
                    .encode(
                        x=alt.X(
                            "Predicted:N",
                            sort=labels,
                            axis=alt.Axis(labelOverlap=False, labelAngle=-30),
                        ),
                        y=alt.Y(
                            "True:N",
                            sort=labels,
                            axis=alt.Axis(labelOverlap=False),
                        ),
                        color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                        tooltip=["True", "Predicted", "Count"],
                    )
                    .properties(height=300, title="Track A 6×6 Confusion Matrix (Golden Set)")
                )
                text_layer = heatmap.mark_text(baseline="middle").encode(
                    text="Count:Q",
                    color=alt.condition(
                        alt.datum.Count >= 5,
                        alt.value("#F8FAFC"),
                        alt.value("#0F172A"),
                    ),
                )
                cm_chart = (
                    _style_altair(heatmap + text_layer)
                    .configure_view(strokeWidth=0, fill="#111827")
                    .properties(padding={"top": 18, "left": 18, "right": 18, "bottom": 12})
                )
                st.altair_chart(cm_chart, use_container_width=True)

        with b_right:
            ret_st = m3_data.get("retrieval_minilm", {})
            ret_lh = m3_data.get("retrieval_local_hash", {})
            ret_df = pd.DataFrame(
                [
                    {
                        "Embedder": "local_hash_384",
                        "Recall@3": ret_lh.get("recall_at_k"),
                        "HitRate@3": ret_lh.get("hit_rate_at_k"),
                        "OOS Abstain": f"{ret_lh.get('out_of_policy_abstained')}/{ret_lh.get('out_of_policy_count')}",
                    },
                    {
                        "Embedder": "all-MiniLM-L6-v2",
                        "Recall@3": ret_st.get("recall_at_k"),
                        "HitRate@3": ret_st.get("hit_rate_at_k"),
                        "OOS Abstain": f"{ret_st.get('out_of_policy_abstained')}/{ret_st.get('out_of_policy_count')}",
                    },
                ]
            )
            st.dataframe(ret_df, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="AI Support Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    client, role, pending_escalations, prefetched_tickets = _build_sidebar_and_client()
    active_view = _render_top_header(role, pending_escalations)

    if active_view == "portal":
        _render_customer_portal(client, role)
    elif active_view == "triage":
        _render_agent_triage_queue(client, role, prefetched_tickets=prefetched_tickets)
    else:
        _render_operations_dashboard(client, role)


if __name__ == "__main__":
    main()
