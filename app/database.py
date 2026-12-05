"""SQLAlchemy 2.0 ORM models, pgvector column type, and session management."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Generator, List, Optional

from sqlalchemy import (
    DDL,
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from app.config import get_settings

try:
    from pgvector.sqlalchemy import Vector as PgVector
except ImportError:  # pragma: no cover - pgvector installed in Milestone 2+
    PgVector = None  # type: ignore[assignment]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class EmbeddingVector(TypeDecorator):
    """Dialect-aware embedding column: pgvector Vector(dim) on PostgreSQL, JSON on SQLite."""

    impl = JSON
    cache_ok = True

    def __init__(self, dim: int = 384) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and PgVector is not None:
            return dialect.type_descriptor(PgVector(self.dim))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Optional[List[float]], dialect):
        if value is None:
            return None
        vec = [float(x) for x in value]
        if len(vec) != self.dim:
            raise ValueError(f"Expected embedding dimension {self.dim}, got {len(vec)}")
        return vec

    def process_result_value(self, value, dialect) -> Optional[List[float]]:
        if value is None:
            return None
        return [float(x) for x in value]


class Base(DeclarativeBase):
    """SQLAlchemy ORM declarative base for PostgreSQL + pgvector tables."""


class Ticket(Base):
    """Canonical store for raw and PII-cleaned customer support complaints."""

    __tablename__ = "tickets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    external_id: Mapped[Optional[str]] = mapped_column(String(128), unique=True, nullable=True, index=True)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    customer_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    order_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)

    subject_raw: Mapped[str] = mapped_column(String(300), nullable=False)
    body_raw: Mapped[str] = mapped_column(Text, nullable=False)
    subject_clean: Mapped[str] = mapped_column(String(300), nullable=False)
    body_clean: Mapped[str] = mapped_column(Text, nullable=False)

    source: Mapped[str] = mapped_column(String(16), nullable=False, default="form")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="triaged", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now, index=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    predictions: Mapped[List["Prediction"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan"
    )
    drafts: Mapped[List["DraftResponse"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan"
    )
    reviews: Mapped[List["AgentReview"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan"
    )


class Prediction(Base):
    """Dual-track ML and LLM triage predictions stored side-by-side per ticket."""

    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    ticket_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )

    ml_category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    ml_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    ml_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

    llm_category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    llm_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    llm_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sentiment: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    urgency_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    routed_source: Mapped[str] = mapped_column(String(16), nullable=False, default="ml")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    ticket: Mapped["Ticket"] = relationship(back_populates="predictions")


class PolicyChunk(Base):
    """Self-contained `[POL-XXX-NN]` policy clause with 384-dim embedding vector."""

    __tablename__ = "policy_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    policy_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    section_title: Mapped[str] = mapped_column(String(255), nullable=False)
    document_title: Mapped[str] = mapped_column(String(255), nullable=False)
    source_file: Mapped[str] = mapped_column(String(255), nullable=False)
    domain: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[List[float]] = mapped_column(EmbeddingVector(384), nullable=False)
    effective_date: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)


class DraftResponse(Base):
    """Policy-grounded RAG draft linked explicitly to retrieved policy chunk IDs."""

    __tablename__ = "draft_responses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    ticket_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    draft_text: Mapped[str] = mapped_column(Text, nullable=False)
    cited_chunk_ids: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    insufficient_context: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    ticket: Mapped["Ticket"] = relationship(back_populates="drafts")
    reviews: Mapped[List["AgentReview"]] = relationship(back_populates="draft")


class AgentReview(Base):
    """Human-in-the-loop agent review decisions, edit distance, dwell time, and audit metadata."""

    __tablename__ = "agent_reviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    ticket_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    draft_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("draft_responses.id", ondelete="SET NULL"), nullable=True
    )
    reviewer_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    reviewer_role: Mapped[str] = mapped_column(String(24), nullable=False, default="agent")
    decision: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    final_text: Mapped[str] = mapped_column(Text, nullable=False)
    edit_distance_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    review_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejection_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    senior_signoff: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    agent_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    ticket: Mapped["Ticket"] = relationship(back_populates="reviews")
    draft: Mapped[Optional["DraftResponse"]] = relationship(back_populates="reviews")


# Composite index supporting queue filters & time-series anomaly queries
Index("ix_tickets_status_created_at", Ticket.status, Ticket.created_at)
Index("ix_predictions_ml_cat_created_at", Prediction.ml_category, Prediction.created_at)

# PostgreSQL-only pgvector HNSW cosine index for fast semantic policy retrieval
event.listen(
    PolicyChunk.__table__,
    "after_create",
    DDL(
        "CREATE INDEX IF NOT EXISTS ix_policy_chunks_embedding_hnsw "
        "ON policy_chunks USING hnsw (embedding vector_cosine_ops)"
    ).execute_if(dialect="postgresql"),
)

_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None


def build_engine(database_url: Optional[str] = None) -> Engine:
    """Create a configured SQLAlchemy engine for PostgreSQL or SQLite."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


def get_engine() -> Engine:
    """Return the lazily initialized module-level SQLAlchemy engine."""
    global _engine, _session_factory
    if _engine is None:
        _engine = build_engine()
        _session_factory = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def init_db(engine: Optional[Engine] = None) -> None:
    """Create database tables (and enable pgvector extension when running on PostgreSQL with privileges)."""
    target_engine = engine or get_engine()
    if target_engine.dialect.name == "postgresql":
        with target_engine.connect() as conn:
            is_super = bool(
                conn.execute(text("SELECT usesuper FROM pg_user WHERE usename = current_user")).scalar()
            )
            can_create = bool(
                conn.execute(text("SELECT has_schema_privilege(current_user, 'public', 'CREATE')")).scalar()
            )
        if is_super:
            with target_engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        if not can_create:
            # Least-privilege runtime role cannot run DDL; schema must be provisioned by admin/migrations.
            return
    Base.metadata.create_all(bind=target_engine)


def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    db = _session_factory()
    try:
        yield db
    finally:
        db.close()
