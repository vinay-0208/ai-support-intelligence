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
    """Track B structured LLM triage output schema (Milestone 3)."""

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    sentiment: SentimentLabel
    urgency_score: int = Field(..., ge=1, le=5)
    order_entities: Dict[str, Optional[str]] = Field(default_factory=dict)
    rationale: str = Field(..., min_length=5, max_length=1000)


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
    """Grounded RAG draft output with mandatory citation tracking (Milestone 4)."""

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
