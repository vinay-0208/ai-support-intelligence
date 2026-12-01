"""Pluggable 384-dim embedding providers: local fast hash vectorizer + all-MiniLM-L6-v2."""

from __future__ import annotations

from typing import Dict, List, Protocol, Sequence

from sklearn.feature_extraction.text import HashingVectorizer

from app.config import get_settings

_ST_MODEL_CACHE: Dict[str, object] = {}


class EmbeddingProvider(Protocol):
    """Interface for text embedding backends."""

    name: str
    dim: int

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a sequence of strings into fixed-dimension float vectors."""
        ...


class LocalHashEmbeddingProvider:
    """Deterministic, L2-normalized 384-dim local feature-hashing vectorizer (fast offline tests)."""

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


class SentenceTransformerEmbeddingProvider:
    """Semantic 384-dim SentenceTransformer provider using all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.name = model_name
        self.dim = 384
        self._model = self._load_model(model_name)

    @staticmethod
    def _load_model(model_name: str):
        if model_name not in _ST_MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            _ST_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
        return _ST_MODEL_CACHE[model_name]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[round(float(v), 6) for v in row] for row in vectors]


def get_embedding_provider(provider_name: str | None = None) -> EmbeddingProvider:
    """Return the configured embedding provider."""
    settings = get_settings()
    selected = (provider_name or settings.embedding_provider).strip().lower()
    if selected in ("local_hash_384", "local", "hash"):
        return LocalHashEmbeddingProvider(dim=settings.embedding_dim)
    if selected in ("sentence_transformer", "sentence-transformer", "minilm", "all-minilm-l6-v2"):
        return SentenceTransformerEmbeddingProvider(model_name=settings.embedding_model)
    raise ValueError(
        f"Unsupported embedding provider '{selected}'. "
        "Supported values: 'sentence_transformer', 'local_hash_384'."
    )
