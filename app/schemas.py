"""Pydantic v2 domain, evaluation, and API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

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
    """Canonical inbound customer support ticket payload."""

    external_id: Optional[str] = None
    customer_email: Optional[str] = None
    order_id: Optional[str] = None
    subject: str = Field(..., min_length=3, max_length=300)
    body: str = Field(..., min_length=10, max_length=5000)
    source: Literal["form", "csv"] = "form"
    created_at: Optional[datetime] = None


class MLPrediction(BaseModel):
    """Track A classical ML classifier output."""

    category: TicketCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: Dict[str, float]
    latency_ms: float = Field(..., ge=0.0)


class LLMTriageResult(BaseModel):
    """Track B structured LLM triage output schema (Milestone 3)."""

    category: TicketCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    sentiment: SentimentLabel
    urgency_score: int = Field(..., ge=1, le=5)
    order_entities: Dict[str, Optional[str]] = Field(default_factory=dict)
    rationale: str = Field(..., min_length=5)


class PolicyClause(BaseModel):
    """Self-contained policy clause parsed from markdown `##` sections."""

    policy_code: str = Field(..., pattern=r"^POL-[A-Z]{2,4}-\d{2}$")
    section_title: str = Field(..., min_length=3)
    document_title: str = Field(..., min_length=3)
    source_file: str
    domain: str
    effective_date: str
    content: str = Field(..., min_length=20)


class GoldenEvalTicket(BaseModel):
    """Schema for each locked golden evaluation ticket in data/golden_eval.json."""

    ticket_id: str = Field(..., pattern=r"^GOLD-\d{3}$")
    order_id: Optional[str] = None
    subject: str = Field(..., min_length=5)
    body: str = Field(..., min_length=15)
    category: TicketCategory
    sentiment: SentimentLabel
    urgency_score: int = Field(..., ge=1, le=5)
    expected_policy_codes: List[str] = Field(default_factory=list)
    insufficient_context: bool = False
    edge_case_note: str = Field(..., min_length=5)

    @field_validator("expected_policy_codes")
    @classmethod
    def validate_policy_codes(cls, codes: List[str]) -> List[str]:
        import re

        pattern = re.compile(r"^POL-[A-Z]{2,4}-\d{2}$")
        for code in codes:
            if not pattern.match(code):
                raise ValueError(f"Invalid policy code format: {code}")
        return codes


class DraftResponseSchema(BaseModel):
    """Grounded RAG draft output with mandatory citation tracking (Milestone 4)."""

    draft_text: str
    cited_policy_codes: List[str] = Field(default_factory=list)
    insufficient_context: bool = False


class AgentReviewCreate(BaseModel):
    """Human-in-the-loop review submission (Milestone 5)."""

    decision: ReviewDecision
    final_text: str = Field(..., min_length=1)
    review_seconds: int = Field(..., ge=0)
    agent_notes: Optional[str] = None
