"""Database configuration and SQLAlchemy declarative base (implemented in Milestone 2)."""

from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """SQLAlchemy ORM declarative base for PostgreSQL + pgvector tables."""


def get_db_session():
    """Yield a database session (wired to PostgreSQL + pgvector in Milestone 2)."""
    raise NotImplementedError("Database engine and session pooling are implemented in Milestone 2.")
