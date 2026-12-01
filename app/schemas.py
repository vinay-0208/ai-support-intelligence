"""Pydantic v2 domain, evaluation, and strictly bounded API request/response schemas."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

TicketCategory = Literal[
    "Refund Request",
    "Delivery Delay",
    "Payment Failure",
    "Damaged Product",
    "Order Cancellation",
    "Account / Other",
]

SentimentLabel = Literal["Negative", "Neutral", "Positive"]
ReviewDecision = Literal["approved", "edited", "rejected"]
TicketStatus = Literal["new", "triaged", "resolved"]


class TicketCreate(BaseModel):
    """Strictly validated inbound customer support ticket payload."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    external_id: Optional[str] = Field(default=None, max_length=128)
    customer_email: Optional[str] = Field(default=None, max_length=255)
    order_id: Optional[str] = Field(default=None, max_length=64)
    subject: str = Field(..., min_length=3, max_length=300)
    body: str = Field(..., min_length=10, max_length=5000)
    source: Literal["form", "csv"] = "form"
    created_at: Optional[datetime] = None


class MLPrediction(BaseModel):
    """Track A classical ML classifier output."""

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: Dict[str, float]
    latency_ms: float = Field(..., ge=0.0)


class LLMTriageResult(BaseModel):
    """Track B structured LLM triage output schema (strict JSON enforcement)."""

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory
    sentiment: SentimentLabel
    urgency: int = Field(..., ge=1, le=5)
    entities: Dict[str, Optional[str]] = Field(default_factory=dict)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., min_length=5, max_length=1000)


class PolicyClause(BaseModel):
    """Self-contained policy clause parsed from markdown `##` sections."""

    model_config = ConfigDict(extra="forbid")

    policy_code: str = Field(..., pattern=r"^POL-[A-Z]{2,4}-\d{2}$")
    section_title: str = Field(..., min_length=3, max_length=255)
    document_title: str = Field(..., min_length=3, max_length=255)
    source_file: str = Field(..., max_length=255)
    domain: str = Field(..., max_length=64)
    effective_date: str = Field(..., max_length=32)
    content: str = Field(..., min_length=20, max_length=10000)


class GoldenEvalTicket(BaseModel):
    """Schema for each locked golden evaluation ticket in data/golden_eval.json."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(..., pattern=r"^GOLD-\d{3}$")
    order_id: Optional[str] = Field(default=None, max_length=64)
    subject: str = Field(..., min_length=5, max_length=300)
    body: str = Field(..., min_length=15, max_length=5000)
    category: TicketCategory
    sentiment: SentimentLabel
    urgency_score: int = Field(..., ge=1, le=5)
    expected_policy_codes: List[str] = Field(default_factory=list)
    insufficient_context: bool = False
    edge_case_note: str = Field(..., min_length=5, max_length=500)

    @field_validator("expected_policy_codes")
    @classmethod
    def validate_policy_codes(cls, codes: List[str]) -> List[str]:
        pattern = re.compile(r"^POL-[A-Z]{2,4}-\d{2}$")
        for code in codes:
            if not pattern.match(code):
                raise ValueError(f"Invalid policy code format: {code}")
        return codes


class DraftResponseSchema(BaseModel):
    """Grounded RAG draft output with mandatory citation tracking."""

    model_config = ConfigDict(extra="forbid")

    draft_text: str = Field(..., max_length=8000)
    cited_policy_codes: List[str] = Field(default_factory=list)
    insufficient_context: bool = False


class AgentReviewCreate(BaseModel):
    """Human-in-the-loop review submission (Milestone 5)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: ReviewDecision
    final_text: str = Field(..., min_length=1, max_length=8000)
    review_seconds: int = Field(..., ge=0, le=86400)
    agent_notes: Optional[str] = Field(default=None, max_length=2000)


class PolicyIngestRequest(BaseModel):
    """Optional request body for policy ingestion endpoint."""

    model_config = ConfigDict(extra="forbid")

    policies_dir: Optional[str] = Field(default=None, max_length=255)
    embedding_provider: Optional[str] = Field(default=None, max_length=64)


class TriageRequest(BaseModel):
    """Request payload for running Hybrid Confidence Cascade triage on a persisted ticket."""

    model_config = ConfigDict(extra="forbid")

    confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    force_llm: bool = False


class DraftRequest(BaseModel):
    """Request payload for generating a policy-grounded cited draft."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(default=3, ge=1, le=10)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class TicketResponse(BaseModel):
    """API response for a persisted ticket and its Track A ML prediction."""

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
    routed_source: str


class HybridTriageResponse(BaseModel):
    """Side-by-side Track A ML vs. Track B LLM triage response with escalation flags."""

    ticket_id: str
    ml_category: str
    ml_confidence: float
    ml_latency_ms: float
    llm_category: Optional[str] = None
    llm_confidence: Optional[float] = None
    llm_latency_ms: Optional[float] = None
    sentiment: Optional[SentimentLabel] = None
    urgency: Optional[int] = None
    entities: Dict[str, Optional[str]] = Field(default_factory=dict)
    reasoning: Optional[str] = None
    routed_source: Literal["ml", "llm"]
    escalated_to_llm: bool
    final_category: TicketCategory
    requires_senior_review: bool
    escalation_reasons: List[str] = Field(default_factory=list)


class RetrievedPolicyChunk(BaseModel):
    """Top-k retrieved policy clause with cosine similarity score."""

    chunk_id: str
    policy_code: str
    section_title: str
    domain: str
    content: str
    similarity_score: float


class GroundedDraftResponse(BaseModel):
    """Policy-grounded draft response with strict citation & abstention metadata."""

    draft_id: str
    ticket_id: str
    status: Literal["GROUNDED_DRAFT", "INSUFFICIENT_POLICY_CONTEXT"]
    draft_text: str
    cited_policy_codes: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedPolicyChunk] = Field(default_factory=list)
    max_similarity: float
    insufficient_context: bool
    requires_senior_review: bool
    escalation_reasons: List[str] = Field(default_factory=list)


class BatchUploadResponse(BaseModel):
    """Summary response for CSV batch ticket ingestion."""

    total_rows: int
    ingested_count: int
    duplicate_count: int
    mean_ml_latency_ms: float
    ticket_ids: List[str]


class PolicyIngestResponse(BaseModel):
    """Summary response for seeding policy chunks into pgvector."""

    total_clauses: int
    inserted_count: int
    updated_count: int
    embedding_dim: int
    provider: str


class PolicyChunkResponse(BaseModel):
    """Read-only API representation of a stored policy chunk."""

    id: str
    policy_code: str
    section_title: str
    document_title: str
    domain: str
    effective_date: str
    content: str
    embedding_dim: int


class CategorySpikeMetric(BaseModel):
    """Rolling baseline volume and Z-score spike alert for a complaint category."""

    category: str
    latest_date: str
    current_count: int
    rolling_mean: float
    rolling_std: float
    z_score: float
    is_spike: bool
    window_days: int


class AnalyticsOverviewResponse(BaseModel):
    """Operational overview including category counts and rolling Z-score spike alerts."""

    total_tickets: int
    category_counts: Dict[str, int]
    active_spikes: List[CategorySpikeMetric]
    all_category_metrics: List[CategorySpikeMetric]
    window_days: int
    zscore_threshold: float
    min_count: int
