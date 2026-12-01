"""Pluggable 384-dim embedding providers (local fast vectorizer for Milestone 2; all-MiniLM-L6-v2 ready)."""

from __future__ import annotations

from typing import List, Protocol, Sequence

from sklearn.feature_extraction.text import HashingVectorizer

from app.config import get_settings


class EmbeddingProvider(Protocol):
    """Interface for text embedding backends."""

    name: str
    dim: int

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a sequence of strings into fixed-dimension float vectors."""
        ...


class LocalHashEmbeddingProvider:
    """Deterministic, L2-normalized 384-dim local feature-hashing vectorizer (zero network I/O)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"local_hash_{dim}"
        self._vectorizer = HashingVectorizer(
            n_features=dim,
            ngram_range=(1, 2),
            norm="l2",
            alternate_sign=True,
            lowercase=True,
        )

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        matrix = self._vectorizer.transform(list(texts))
        return [[round(float(v), 6) for v in row] for row in matrix.toarray()]


def get_embedding_provider(provider_name: str | None = None) -> EmbeddingProvider:
    """Return the configured embedding provider (defaults to fast local 384-dim vectorizer)."""
    settings = get_settings()
    selected = (provider_name or settings.embedding_provider).strip().lower()
    if selected in ("local_hash_384", "local", "hash"):
        return LocalHashEmbeddingProvider(dim=settings.embedding_dim)
    raise ValueError(
        f"Unsupported embedding provider '{selected}' in Milestone 2. "
        "Use 'local_hash_384' (semantic all-MiniLM-L6-v2 is wired in Milestone 3)."
    )
