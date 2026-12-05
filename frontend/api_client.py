"""Decoupled typed HTTP client for communicating exclusively with the FastAPI backend via JWT."""

from __future__ import annotations

import csv
import io
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional

import httpx
import jwt
from pydantic import BaseModel, Field

UserRole = Literal["customer", "agent", "senior_agent"]
ReviewDisposition = Literal["approved_as_is", "approved_with_edits", "rejected"]

DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_JWT_SECRET = os.getenv("JWT_SECRET_KEY", "dev-only-insecure-local-secret-change-me-32b")
DEFAULT_JWT_ALGO = os.getenv("JWT_ALGORITHM", "HS256")


class APIError(Exception):
    """Structured API error parsed from the backend's uniform error envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Optional[List[Any]] = None,
    ) -> None:
        super().__init__(f"[{status_code} {code}] {message}")
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or []


# --- Typed Client Response Models (decoupled from backend internals) ---


class HealthStatus(BaseModel):
    status: str
    environment: str


class TicketItem(BaseModel):
    id: str
    external_id: Optional[str] = None
    order_id: Optional[str] = None
    subject_raw: str
    body_raw: str
    subject_clean: str
    body_clean: str
    source: str
    status: str
    created_at: datetime
    ml_category: str
    ml_confidence: float
    ml_latency_ms: float
    llm_category: Optional[str] = None
    llm_confidence: Optional[float] = None
    llm_latency_ms: Optional[float] = None
    sentiment: Optional[str] = None
    urgency_score: Optional[int] = None
    routed_source: str
    requires_senior_review: bool = False
    escalation_reasons: List[str] = Field(default_factory=list)


class BatchUploadSummary(BaseModel):
    total_rows: int
    ingested_count: int
    duplicate_count: int
    mean_ml_latency_ms: float
    ticket_ids: List[str] = Field(default_factory=list)


class HybridTriageItem(BaseModel):
    ticket_id: str
    ml_category: str
    ml_confidence: float
    ml_latency_ms: float
    llm_category: Optional[str] = None
    llm_confidence: Optional[float] = None
    llm_latency_ms: Optional[float] = None
    sentiment: Optional[str] = None
    urgency: Optional[int] = None
    entities: Dict[str, Optional[str]] = Field(default_factory=dict)
    reasoning: Optional[str] = None
    routed_source: Literal["ml", "llm"]
    escalated_to_llm: bool
    final_category: str
    requires_senior_review: bool
    escalation_reasons: List[str] = Field(default_factory=list)


class RetrievedPolicyItem(BaseModel):
    chunk_id: str
    policy_code: str
    section_title: str
    domain: str
    content: str
    similarity_score: float


class GroundedDraftItem(BaseModel):
    draft_id: str
    ticket_id: str
    status: Literal["GROUNDED_DRAFT", "INSUFFICIENT_POLICY_CONTEXT"]
    draft_text: str
    cited_policy_codes: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedPolicyItem] = Field(default_factory=list)
    max_similarity: float
    insufficient_context: bool
    requires_senior_review: bool
    escalation_reasons: List[str] = Field(default_factory=list)


class ReviewAuditItem(BaseModel):
    review_id: str
    ticket_id: str
    draft_id: Optional[str] = None
    reviewer_id: Optional[str] = None
    reviewer_role: str
    disposition: ReviewDisposition
    final_text: str
    edit_distance_ratio: float
    review_duration_seconds: int
    rejection_reason: Optional[str] = None
    senior_signoff: bool
    requires_senior_review: bool
    escalation_reasons: List[str] = Field(default_factory=list)
    ticket_status: str
    agent_notes: Optional[str] = None
    reviewed_at: datetime


class PolicyIngestSummary(BaseModel):
    total_clauses: int
    inserted_count: int
    updated_count: int
    embedding_dim: int
    provider: str


class PolicyClauseItem(BaseModel):
    id: str
    policy_code: str
    section_title: str
    document_title: str
    domain: str
    effective_date: str
    content: str
    embedding_dim: int


class CategorySpikeItem(BaseModel):
    category: str
    latest_date: str
    current_count: int
    rolling_mean: float
    rolling_std: float
    z_score: float
    is_spike: bool
    window_days: int


class CategoryHITLItem(BaseModel):
    category: str
    review_count: int
    approved_as_is_rate: float
    approved_with_edits_rate: float
    rejection_rate: float
    mean_edit_distance_ratio: float
    weak_policy_flag: bool


class HITLMetricsItem(BaseModel):
    total_reviews: int
    overall_approval_rate: float
    approved_as_is_rate: float
    approved_with_edits_rate: float
    rejection_rate: float
    mean_edit_distance_ratio: float
    by_category: List[CategoryHITLItem] = Field(default_factory=list)


class TimeSavedEstimateItem(BaseModel):
    is_estimate: Literal[True] = True
    disclaimer_label: str
    manual_baseline_seconds: int
    approved_review_count: int
    mean_review_duration_seconds: float
    mean_seconds_saved_per_ticket: float
    total_estimated_seconds_saved: float
    total_estimated_hours_saved: float


class AnalyticsOverviewItem(BaseModel):
    total_tickets: int
    category_counts: Dict[str, int] = Field(default_factory=dict)
    active_spikes: List[CategorySpikeItem] = Field(default_factory=list)
    all_category_metrics: List[CategorySpikeItem] = Field(default_factory=list)
    window_days: int
    zscore_threshold: float
    min_count: int
    hitl_metrics: HITLMetricsItem
    time_saved_estimate: TimeSavedEstimateItem


class DemoSeedSummary(BaseModel):
    policies_seeded: int
    tickets_ingested: int
    tickets_duplicated: int


def issue_demo_jwt(
    subject: str,
    role: UserRole,
    secret_key: Optional[str] = None,
    algorithm: Optional[str] = None,
    expires_minutes: int = 120,
) -> str:
    """Mint a local demo JWT token for Customer, Support Agent, or Senior Agent sessions."""
    secret = secret_key or os.getenv("JWT_SECRET_KEY", DEFAULT_JWT_SECRET)
    algo = algorithm or os.getenv("JWT_ALGORITHM", DEFAULT_JWT_ALGO)
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=algo)


def build_demo_seed_csv() -> bytes:
    """Generate a curated multi-day demo CSV including a Delivery Delay spike and escalation cases."""
    base_day = datetime.now(timezone.utc).replace(hour=10, minute=0, second=0, microsecond=0) - timedelta(days=7)
    rows: List[Dict[str, str]] = []
    seq = 1

    # 7-day steady baseline across categories
    baseline_templates = [
        (
            "Return request for winter jacket - unworn",
            "I received my winter jacket 10 days ago with original tags intact and want to return it under the 30-day return window.",
        ),
        (
            "Late UPS delivery for wireless headphones",
            "My wireless headphones missed the guaranteed Expedited Two-Day UPS delivery date and tracking is delayed.",
        ),
        (
            "Cancel my order placed 15 minutes ago",
            "I ordered a cast-iron skillet 15 minutes ago while it is still processing. Please cancel it before pick-pack.",
        ),
    ]
    for day_offset in range(7):
        dt = base_day + timedelta(days=day_offset)
        for subj, body in baseline_templates:
            rows.append(
                {
                    "external_id": f"DEMO-{seq:03d}",
                    "order_id": f"ORD-2026-{50000 + seq}",
                    "subject": f"{subj} (Day {day_offset + 1})",
                    "body": f"{body} Reference order ORD-2026-{50000 + seq}.",
                    "created_at": dt.isoformat(),
                }
            )
            seq += 1

    # Day 8 operational spike in Delivery Delay (7 delayed shipments -> triggers Z > 2.0 & count >= 5)
    today = base_day + timedelta(days=7)
    for i in range(7):
        rows.append(
            {
                "external_id": f"DEMO-{seq:03d}",
                "order_id": f"ORD-2026-{50000 + seq}",
                "subject": f"FedEx tracking frozen at Memphis hub #{i + 1}",
                "body": (
                    f"My domestic order ORD-2026-{50000 + seq} has had zero FedEx tracking scans for 6 business days "
                    "since leaving the regional hub. Please open a carrier trace or send a replacement."
                ),
                "created_at": (today + timedelta(minutes=i * 5)).isoformat(),
            }
        )
        seq += 1

    # Curated Day 8 edge cases: Damaged Product, Urgency 5 Chargeback + Attorney, Out-of-Policy
    specials = [
        (
            "Ceramic plates arrived shattered in crushed UPS box",
            "UPS dropped off my dinnerware 3 hours ago with a crushed corner and broken plates. I have photos of the box, label, foam, and shattered plates.",
        ),
        (
            "Filed a Visa chargeback - refund me directly or I call my lawyer",
            "I already opened a formal chargeback dispute with my bank yesterday for $260 and am consulting my attorney unless you refund directly.",
        ),
        (
            "Trade-in quote for my 3-year-old MacBook toward a new tablet",
            "Do you offer an electronics trade-in program? I want to trade in my 2023 MacBook Air for store credit toward a tablet.",
        ),
    ]
    for subj, body in specials:
        rows.append(
            {
                "external_id": f"DEMO-{seq:03d}",
                "order_id": f"ORD-2026-{50000 + seq}",
                "subject": subj,
                "body": body,
                "created_at": today.isoformat(),
            }
        )
        seq += 1

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["external_id", "order_id", "subject", "body", "created_at"])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


class SupportAPIClient:
    """Typed HTTP wrapper over FastAPI endpoints with Bearer JWT auth and structured error handling."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_BASE_URL,
        token: Optional[str] = None,
        timeout: float = 30.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._injected_client = http_client

    def set_token(self, token: Optional[str]) -> None:
        self.token = token

    def _headers(self) -> Dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
    ) -> Any:
        url = f"{self.base_url}{path}" if self._injected_client is None else path
        try:
            if self._injected_client is not None:
                resp = self._injected_client.request(
                    method,
                    url,
                    headers=self._headers(),
                    params=params,
                    json=json_body,
                    files=files,
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.request(
                        method,
                        url,
                        headers=self._headers(),
                        params=params,
                        json=json_body,
                        files=files,
                    )
        except httpx.HTTPError as exc:
            raise APIError(
                status_code=503,
                code="BACKEND_UNREACHABLE",
                message=f"Could not reach FastAPI backend at {self.base_url}: {exc}",
            ) from exc

        if resp.status_code >= 400:
            code = "HTTP_ERROR"
            message = resp.text or f"Request failed with status {resp.status_code}"
            details: List[Any] = []
            try:
                body = resp.json()
                if isinstance(body, dict) and isinstance(body.get("error"), dict):
                    err = body["error"]
                    code = str(err.get("code", code))
                    message = str(err.get("message", message))
                    details = list(err.get("details", []))
                elif isinstance(body, dict) and "detail" in body:
                    message = str(body["detail"])
            except Exception:
                pass
            raise APIError(status_code=resp.status_code, code=code, message=message, details=details)

        return resp.json()

    def health(self) -> HealthStatus:
        return HealthStatus.model_validate(self._request("GET", "/health"))

    def create_ticket(
        self,
        *,
        subject: str,
        body: str,
        order_id: Optional[str] = None,
        customer_email: Optional[str] = None,
        external_id: Optional[str] = None,
    ) -> TicketItem:
        payload: Dict[str, Any] = {"subject": subject, "body": body, "source": "form"}
        if order_id:
            payload["order_id"] = order_id
        if customer_email:
            payload["customer_email"] = customer_email
        if external_id:
            payload["external_id"] = external_id
        return TicketItem.model_validate(self._request("POST", "/tickets", json_body=payload))

    def upload_tickets_csv(
        self,
        filename: str,
        csv_bytes: bytes,
        content_type: str = "text/csv",
    ) -> BatchUploadSummary:
        data = self._request(
            "POST",
            "/tickets/upload",
            files={"file": (filename, csv_bytes, content_type)},
        )
        return BatchUploadSummary.model_validate(data)

    def list_tickets(
        self,
        *,
        status: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[TicketItem]:
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        if category:
            params["category"] = category
        data = self._request("GET", "/tickets", params=params)
        return [TicketItem.model_validate(item) for item in data]

    def triage_ticket(
        self,
        ticket_id: str,
        *,
        confidence_threshold: Optional[float] = None,
        force_llm: bool = False,
    ) -> HybridTriageItem:
        payload: Dict[str, Any] = {"force_llm": force_llm}
        if confidence_threshold is not None:
            payload["confidence_threshold"] = confidence_threshold
        data = self._request("POST", f"/triage/{ticket_id}", json_body=payload)
        return HybridTriageItem.model_validate(data)

    def generate_draft(
        self,
        ticket_id: str,
        *,
        top_k: int = 3,
        similarity_threshold: Optional[float] = None,
    ) -> GroundedDraftItem:
        payload: Dict[str, Any] = {"top_k": top_k}
        if similarity_threshold is not None:
            payload["similarity_threshold"] = similarity_threshold
        data = self._request("POST", f"/drafts/{ticket_id}", json_body=payload)
        return GroundedDraftItem.model_validate(data)

    def submit_review(
        self,
        ticket_id: str,
        *,
        disposition: ReviewDisposition,
        review_duration_seconds: int,
        draft_id: Optional[str] = None,
        final_text: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        agent_notes: Optional[str] = None,
        senior_signoff: bool = False,
    ) -> ReviewAuditItem:
        payload: Dict[str, Any] = {
            "disposition": disposition,
            "review_duration_seconds": review_duration_seconds,
            "senior_signoff": senior_signoff,
        }
        if draft_id is not None:
            payload["draft_id"] = draft_id
        if final_text is not None:
            payload["final_text"] = final_text
        if rejection_reason is not None:
            payload["rejection_reason"] = rejection_reason
        if agent_notes is not None:
            payload["agent_notes"] = agent_notes
        data = self._request("POST", f"/reviews/{ticket_id}", json_body=payload)
        return ReviewAuditItem.model_validate(data)

    def list_reviews(self, ticket_id: str) -> List[ReviewAuditItem]:
        data = self._request("GET", f"/reviews/{ticket_id}")
        return [ReviewAuditItem.model_validate(item) for item in data]

    def ingest_policies(
        self,
        *,
        policies_dir: Optional[str] = None,
        embedding_provider: Optional[str] = None,
    ) -> PolicyIngestSummary:
        payload: Dict[str, Any] = {}
        if policies_dir:
            payload["policies_dir"] = policies_dir
        if embedding_provider:
            payload["embedding_provider"] = embedding_provider
        data = self._request("POST", "/policies/ingest", json_body=payload or None)
        return PolicyIngestSummary.model_validate(data)

    def list_policies(self, domain: Optional[str] = None) -> List[PolicyClauseItem]:
        params = {"domain": domain} if domain else None
        data = self._request("GET", "/policies", params=params)
        return [PolicyClauseItem.model_validate(item) for item in data]

    def search_policies(self, query: str, top_k: int = 3) -> List[RetrievedPolicyItem]:
        data = self._request("GET", "/policies/search", params={"q": query, "top_k": top_k})
        return [RetrievedPolicyItem.model_validate(item) for item in data]

    def get_analytics_overview(
        self,
        *,
        window_days: Optional[int] = None,
        zscore_threshold: Optional[float] = None,
        min_count: Optional[int] = None,
        manual_baseline_seconds: Optional[int] = None,
    ) -> AnalyticsOverviewItem:
        params: Dict[str, Any] = {}
        if window_days is not None:
            params["window_days"] = window_days
        if zscore_threshold is not None:
            params["zscore_threshold"] = zscore_threshold
        if min_count is not None:
            params["min_count"] = min_count
        if manual_baseline_seconds is not None:
            params["manual_baseline_seconds"] = manual_baseline_seconds
        data = self._request("GET", "/analytics/overview", params=params or None)
        return AnalyticsOverviewItem.model_validate(data)

    def get_analytics_spikes(
        self,
        *,
        window_days: Optional[int] = None,
        zscore_threshold: Optional[float] = None,
        min_count: Optional[int] = None,
    ) -> List[CategorySpikeItem]:
        params: Dict[str, Any] = {}
        if window_days is not None:
            params["window_days"] = window_days
        if zscore_threshold is not None:
            params["zscore_threshold"] = zscore_threshold
        if min_count is not None:
            params["min_count"] = min_count
        data = self._request("GET", "/analytics/spikes", params=params or None)
        return [CategorySpikeItem.model_validate(item) for item in data]

    def seed_demo_workspace(self) -> DemoSeedSummary:
        """One-click seed calling only HTTP APIs: ingests all 53 policies and uploads demo CSV."""
        policy_res = self.ingest_policies()
        csv_bytes = build_demo_seed_csv()
        batch_res = self.upload_tickets_csv("demo_seed_tickets.csv", csv_bytes)
        return DemoSeedSummary(
            policies_seeded=policy_res.total_clauses,
            tickets_ingested=batch_res.ingested_count,
            tickets_duplicated=batch_res.duplicate_count,
        )
