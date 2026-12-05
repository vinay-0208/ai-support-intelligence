"""Security controls: PII redaction, CSV validation/formula sanitization, and JWT RBAC."""

from __future__ import annotations

import hashlib
import io
import re
from datetime import datetime, timedelta, timezone
from typing import Callable, Literal, Optional, Sequence

import jwt
import pandas as pd
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict

from app.config import USER_ROLES, get_settings

# --- HTML & PII Redaction ---

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# 13-19 digit card numbers separated by optional spaces or hyphens (never consumes trailing space)
_CARD_RE = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
# Labeled bank/account/routing/SSN identifiers or explicit SSN format
_LABELED_ACCOUNT_RE = re.compile(
    r"\b(?:account|acct|routing|iban|bank\s*acct|ssn)\s*(?:number|no\.?|#|id)?\s*[:#-]?\s*[A-Za-z0-9-]{6,22}\b",
    re.IGNORECASE,
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# International or US phone numbers (avoids matching ISO dates like 2026-12-01 or ORD-2026-12345)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)

# --- CSV Validation & Formula Injection ---

ALLOWED_CSV_MIME_TYPES = frozenset(
    {
        "text/csv",
        "application/csv",
        "application/vnd.ms-excel",
        "text/plain",
    }
)
REQUIRED_CSV_COLUMNS = ("subject", "body", "created_at")
FORMULA_TRIGGER_CHARS = ("=", "+", "-", "@")

_bearer_scheme = HTTPBearer(auto_error=False)


class AppError(HTTPException):
    """Structured HTTPException rendered by the uniform error envelope handler."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Optional[list] = None,
    ) -> None:
        super().__init__(
            status_code=status_code,
            detail={"code": code, "message": message, "details": details or []},
        )


def strip_html(text: str) -> str:
    """Remove HTML tags, script/style blocks, and collapse excess whitespace."""
    without_scripts = _SCRIPT_STYLE_RE.sub(" ", text)
    without_tags = _HTML_TAG_RE.sub(" ", without_scripts)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit-only string satisfies the Luhn checksum."""
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[ -]", "", raw)
    # Formatted 4-4-4-4 card groups (with spaces/hyphens) or Luhn-valid continuous digits
    # are masked; non-Luhn unseparated digit strings (e.g. carrier tracking IDs) are preserved.
    if ("-" in raw or " " in raw) or _passes_luhn(digits):
        return "[REDACTED_CARD]"
    return raw


def redact_pii(text: str) -> str:
    """Mask emails, card numbers, account/SSN numbers, and phone numbers prior to LLM calls."""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _CARD_RE.sub(_redact_card_match, cleaned)
    cleaned = _LABELED_ACCOUNT_RE.sub("[REDACTED_ACCOUNT]", cleaned)
    cleaned = _SSN_RE.sub("[REDACTED_ACCOUNT]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def clean_ticket_text(text: str) -> str:
    """Strip HTML artifacts and redact PII for safe storage and downstream LLM calls."""
    return redact_pii(strip_html(text))


def compute_content_hash(subject: str, body: str) -> str:
    """Compute a deterministic SHA-256 hash for ticket deduplication."""
    normalized = f"{subject.strip().lower()}||{body.strip().lower()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


_BENIGN_BULLET_RE = re.compile(r"^-\s+[A-Za-z]")
_BENIGN_HANDLE_RE = re.compile(r"^@[A-Za-z0-9_.-]+(?:\s|$)")
_BENIGN_INTL_PHONE_RE = re.compile(r"^\+\d{1,3}[\s.-](?:\(\d{2,4}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?:\s|$)")


def detect_formula_injection(value: str) -> bool:
    """Return True if a CSV cell starts with a spreadsheet formula trigger (=, +, -, @)."""
    stripped = value.lstrip(" \t\r\n")
    if not stripped or stripped[0] not in FORMULA_TRIGGER_CHARS:
        return False
    if stripped[0] == "=":
        return True
    if _BENIGN_BULLET_RE.match(stripped) or _BENIGN_INTL_PHONE_RE.match(stripped):
        return False
    if stripped[0] == "@" and _BENIGN_HANDLE_RE.match(stripped) and "(" not in stripped:
        return False
    return True


def sanitize_formula_cell(value: str) -> str:
    """Strip leading formula-injection trigger characters (=, +, -, @) from a cell value."""
    stripped = value.lstrip(" \t\r\n")
    while stripped and stripped[0] in FORMULA_TRIGGER_CHARS:
        stripped = stripped[1:].lstrip(" \t\r\n")
    return stripped


def parse_and_validate_csv(
    filename: Optional[str],
    content_type: Optional[str],
    raw_bytes: bytes,
    max_bytes: Optional[int] = None,
) -> pd.DataFrame:
    """Validate CSV MIME type, 5 MB max size, required columns, and reject formula injection."""
    limit = max_bytes if max_bytes is not None else get_settings().csv_max_bytes

    if not filename or not filename.lower().endswith(".csv"):
        raise AppError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="INVALID_FILE_EXTENSION",
            message="Uploaded file must have a .csv extension.",
        )

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    if normalized_mime not in ALLOWED_CSV_MIME_TYPES:
        raise AppError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="INVALID_MIME_TYPE",
            message=f"Unsupported MIME type '{normalized_mime or 'unknown'}'. Expected text/csv.",
        )

    if len(raw_bytes) == 0:
        raise AppError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="EMPTY_CSV",
            message="Uploaded CSV file is empty.",
        )

    if len(raw_bytes) > limit:
        raise AppError(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            code="CSV_FILE_TOO_LARGE",
            message=f"CSV upload exceeds maximum allowed size of {limit} bytes (5 MB).",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise AppError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="CSV_PARSE_ERROR",
            message="Malformed CSV payload could not be parsed.",
            details=[str(exc)],
        ) from exc

    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing:
        raise AppError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="CSV_MISSING_COLUMNS",
            message=f"CSV is missing required columns: {', '.join(missing)}.",
            details=missing,
        )

    if df.empty:
        raise AppError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="CSV_NO_ROWS",
            message="CSV contains headers but zero ticket rows.",
        )

    # Reject formula-injection payloads across all cells
    for row_idx, row in df.iterrows():
        for col in df.columns:
            cell_val = str(row[col])
            if detect_formula_injection(cell_val):
                raise AppError(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    code="CSV_FORMULA_INJECTION",
                    message=(
                        f"Potential CSV formula injection detected at row {int(row_idx) + 1}, "
                        f"column '{col}'."
                    ),
                )

    return df


# --- JWT Authentication & Role Separation ---


class Principal(BaseModel):
    """Authenticated caller identity extracted from a signed JWT."""

    model_config = ConfigDict(extra="forbid")

    sub: str
    role: Literal["customer", "agent", "senior_agent"]


def create_access_token(
    subject: str,
    role: Literal["customer", "agent", "senior_agent"],
    expires_minutes: Optional[int] = None,
) -> str:
    """Create a signed HS256 JWT carrying subject and role claims."""
    if role not in USER_ROLES:
        raise ValueError(f"Unsupported role: {role}")
    settings = get_settings()
    ttl = expires_minutes if expires_minutes is not None else settings.jwt_expire_minutes
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> Principal:
    """Verify JWT signature/expiry and return typed Principal or raise 401."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "role", "exp"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AppError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="TOKEN_EXPIRED",
            message="Authentication token has expired.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="INVALID_TOKEN",
            message="Invalid authentication token.",
        ) from exc

    role = payload.get("role")
    sub = payload.get("sub")
    if role not in USER_ROLES or not isinstance(sub, str) or not sub.strip():
        raise AppError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="INVALID_TOKEN_CLAIMS",
            message="Token contains invalid subject or role claims.",
        )
    return Principal(sub=sub, role=role)


def get_current_principal(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Principal:
    """Extract and validate Bearer JWT; fail closed with 401 if absent."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AppError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="MISSING_TOKEN",
            message="Missing Bearer authentication token.",
        )
    return decode_access_token(credentials.credentials)


def require_roles(*allowed_roles: str) -> Callable[[Principal], Principal]:
    """Dependency factory enforcing JWT role separation (403 on unauthorized role)."""
    allowed_set = set(allowed_roles)
    # senior_agent inherits standard agent endpoint access while remaining distinct for sign-off checks
    if "agent" in allowed_set:
        allowed_set.add("senior_agent")

    def _checker(principal: Principal = Depends(get_current_principal)) -> Principal:
        if principal.role not in allowed_set:
            raise AppError(
                status_code=status.HTTP_403_FORBIDDEN,
                code="INSUFFICIENT_ROLE",
                message=f"Role '{principal.role}' is not permitted for this operation.",
            )
        return principal

    return _checker
