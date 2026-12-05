"""Human-in-the-loop (HITL) review workflow, Levenshtein diff, and senior-review guardrails."""

from __future__ import annotations

from typing import List, Optional

from fastapi import status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import AgentReview, DraftResponse, Prediction, Ticket
from app.schemas import ReviewDisposition, ReviewResponse, ReviewSubmitRequest
from app.security import AppError, Principal
from services.llm_classifier import evaluate_escalation_rules


def levenshtein_distance(source: str, target: str) -> int:
    """Compute exact Levenshtein edit distance using O(min(m, n)) space dynamic programming."""
    if source == target:
        return 0
    if len(source) < len(target):
        source, target = target, source
    if not target:
        return len(source)

    previous_row = list(range(len(target) + 1))
    for i, sc in enumerate(source, start=1):
        current_row = [i]
        for j, tc in enumerate(target, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if sc == tc else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row
    return previous_row[-1]


def normalized_edit_distance(draft_text: str, final_text: str) -> float:
    """Compute normalized Levenshtein diff ratio in [0.0, 1.0]."""
    max_len = max(len(draft_text), len(final_text))
    if max_len == 0:
        return 0.0
    dist = levenshtein_distance(draft_text, final_text)
    return round(dist / float(max_len), 4)


def _evaluate_ticket_senior_requirement(
    db: Session,
    ticket: Ticket,
    draft: Optional[DraftResponse],
) -> tuple[bool, List[str]]:
    """Determine if a ticket requires explicit senior-agent sign-off before closure."""
    latest_pred = (
        db.execute(
            select(Prediction)
            .where(Prediction.ticket_id == ticket.id)
            .order_by(Prediction.created_at.desc())
        )
        .scalars()
        .first()
    )
    requires_senior, reasons = evaluate_escalation_rules(
        text=f"{ticket.subject_clean} {ticket.body_clean}",
        sentiment=latest_pred.sentiment if latest_pred else None,
        urgency=latest_pred.urgency_score if latest_pred else None,
    )
    if draft is not None and draft.insufficient_context:
        requires_senior = True
        if "insufficient_policy_context" not in reasons:
            reasons.append("insufficient_policy_context")
    return requires_senior, reasons


def _to_review_response(
    review: AgentReview,
    ticket_status: str,
    requires_senior: bool,
    escalation_reasons: List[str],
) -> ReviewResponse:
    disposition: ReviewDisposition = review.decision  # type: ignore[assignment]
    return ReviewResponse(
        review_id=review.id,
        ticket_id=review.ticket_id,
        draft_id=review.draft_id,
        reviewer_id=review.reviewer_id,
        reviewer_role=review.reviewer_role,
        disposition=disposition,
        final_text=review.final_text,
        edit_distance_ratio=review.edit_distance_ratio,
        review_duration_seconds=review.review_seconds,
        rejection_reason=review.rejection_reason,
        senior_signoff=review.senior_signoff,
        requires_senior_review=requires_senior,
        escalation_reasons=escalation_reasons,
        ticket_status=ticket_status,
        agent_notes=review.agent_notes,
        reviewed_at=review.reviewed_at,
    )


def submit_agent_review(
    db: Session,
    ticket: Ticket,
    payload: ReviewSubmitRequest,
    principal: Principal,
) -> ReviewResponse:
    """Validate disposition, enforce senior sign-off guardrails, compute edit ratio, and persist audit."""
    if ticket.status == "resolved":
        raise AppError(
            status_code=status.HTTP_409_CONFLICT,
            code="TICKET_ALREADY_RESOLVED",
            message=f"Ticket '{ticket.id}' is already resolved and cannot be reviewed again.",
        )

    draft: Optional[DraftResponse] = None
    if payload.draft_id:
        draft = (
            db.execute(
                select(DraftResponse).where(
                    DraftResponse.id == payload.draft_id,
                    DraftResponse.ticket_id == ticket.id,
                )
            )
            .scalars()
            .first()
        )
        if draft is None:
            raise AppError(
                status_code=status.HTTP_404_NOT_FOUND,
                code="DRAFT_NOT_FOUND",
                message=f"Draft '{payload.draft_id}' was not found for ticket '{ticket.id}'.",
            )
    else:
        draft = (
            db.execute(
                select(DraftResponse)
                .where(DraftResponse.ticket_id == ticket.id)
                .order_by(DraftResponse.created_at.desc())
            )
            .scalars()
            .first()
        )

    draft_text = draft.draft_text if draft is not None else ""
    requires_senior, escalation_reasons = _evaluate_ticket_senior_requirement(db, ticket, draft)

    # 1. Enforce disposition-specific validation and compute normalized Levenshtein edit ratio
    if payload.disposition == "rejected":
        if not payload.rejection_reason:
            raise AppError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="MISSING_REJECTION_REASON",
                message="A non-empty rejection_reason is mandatory when disposition is 'rejected'.",
            )
        final_text = payload.final_text or ""
        edit_ratio = 1.0 if draft_text else 0.0
    elif payload.disposition == "approved_as_is":
        if not draft_text and not payload.final_text:
            raise AppError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="MISSING_DRAFT_TEXT",
                message="Cannot submit 'approved_as_is' without an existing AI draft or final_text.",
            )
        final_text = payload.final_text if payload.final_text is not None else draft_text
        if draft_text and final_text != draft_text:
            raise AppError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="APPROVED_AS_IS_MODIFIED",
                message="final_text differs from the AI draft; use disposition 'approved_with_edits'.",
            )
        edit_ratio = 0.0
    else:  # approved_with_edits
        if not payload.final_text:
            raise AppError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="MISSING_FINAL_TEXT",
                message="final_text is required when disposition is 'approved_with_edits'.",
            )
        final_text = payload.final_text
        if draft_text and final_text == draft_text:
            raise AppError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="NO_EDITS_DETECTED",
                message="final_text is identical to the AI draft; use disposition 'approved_as_is'.",
            )
        edit_ratio = normalized_edit_distance(draft_text, final_text)

    # 2. Enforce senior-review escalation guardrail prior to resolving/closing flagged tickets
    if requires_senior and payload.disposition in ("approved_as_is", "approved_with_edits"):
        if principal.role != "senior_agent" or not payload.senior_signoff:
            raise AppError(
                status_code=status.HTTP_403_FORBIDDEN,
                code="SENIOR_REVIEW_REQUIRED",
                message=(
                    "Ticket is flagged requires_senior_review and cannot be closed without "
                    "explicit senior_agent sign-off (role='senior_agent' and senior_signoff=true)."
                ),
                details=escalation_reasons,
            )

    if (
        payload.disposition == "approved_as_is"
        and draft is not None
        and draft.insufficient_context
        and not (principal.role == "senior_agent" and payload.senior_signoff)
    ):
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="INSUFFICIENT_CONTEXT_CANNOT_APPROVE_AS_IS",
            message=(
                "Cannot submit 'approved_as_is' for an INSUFFICIENT_POLICY_CONTEXT draft; "
                "use 'approved_with_edits', 'rejected', or explicit senior_signoff."
            ),
        )

    # 3. Update ticket lifecycle status based on disposition and escalation state
    if payload.disposition in ("approved_as_is", "approved_with_edits"):
        ticket.status = "resolved"
    else:
        ticket.status = "escalated_senior_review" if requires_senior else "needs_rework"

    review = AgentReview(
        ticket_id=ticket.id,
        draft_id=draft.id if draft is not None else None,
        reviewer_id=principal.sub,
        reviewer_role=principal.role,
        decision=payload.disposition,
        final_text=final_text,
        edit_distance_ratio=edit_ratio,
        review_seconds=payload.review_duration_seconds,
        rejection_reason=payload.rejection_reason,
        senior_signoff=bool(payload.senior_signoff and principal.role == "senior_agent"),
        agent_notes=payload.agent_notes,
    )
    db.add(review)
    db.commit()
    db.refresh(review)
    db.refresh(ticket)

    return _to_review_response(
        review=review,
        ticket_status=ticket.status,
        requires_senior=requires_senior,
        escalation_reasons=escalation_reasons,
    )


def list_ticket_reviews(db: Session, ticket: Ticket) -> List[ReviewResponse]:
    """Return full HITL review audit history for a ticket ordered newest first."""
    rows = (
        db.execute(
            select(AgentReview)
            .where(AgentReview.ticket_id == ticket.id)
            .order_by(AgentReview.reviewed_at.desc())
        )
        .scalars()
        .all()
    )
    latest_draft = (
        db.execute(
            select(DraftResponse)
            .where(DraftResponse.ticket_id == ticket.id)
            .order_by(DraftResponse.created_at.desc())
        )
        .scalars()
        .first()
    )
    requires_senior, escalation_reasons = _evaluate_ticket_senior_requirement(db, ticket, latest_draft)
    return [
        _to_review_response(
            review=row,
            ticket_status=ticket.status,
            requires_senior=requires_senior,
            escalation_reasons=escalation_reasons,
        )
        for row in rows
    ]
