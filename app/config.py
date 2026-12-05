"""Application settings and canonical domain constants."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

load_dotenv(override=False)

_DEV_JWT_SECRET = "dev-only-insecure-local-secret-change-me-32b"

TICKET_CATEGORIES: Tuple[str, ...] = (
    "Refund Request",
    "Delivery Delay",
    "Payment Failure",
    "Damaged Product",
    "Order Cancellation",
    "Account / Other",
)

SENTIMENT_LABELS: Tuple[str, ...] = ("Negative", "Neutral", "Positive")
USER_ROLES: Tuple[str, ...] = ("customer", "agent", "senior_agent")

POLICY_CODE_PATTERN = r"\[POL-[A-Z]{2,4}-\d{2}\]"

ESTIMATED_TIME_SAVED_LABEL = (
    "Estimated Time Saved (Benchmark Simulation vs. 5.0-min Manual Baseline — "
    "Pending Live Production Study)"
)


def build_time_saved_label(manual_baseline_seconds: int) -> str:
    """Return an explicitly labeled simulation disclaimer for estimated agent time saved."""
    baseline_min = round(manual_baseline_seconds / 60.0, 1)
    return (
        f"Estimated Time Saved (Benchmark Simulation vs. {baseline_min}-min Manual Baseline — "
        "Pending Live Production Study)"
    )


class Settings(BaseModel):
    """Typed environment settings with safe local defaults."""

    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    app_host: str = Field(default_factory=lambda: os.getenv("APP_HOST", "0.0.0.0"))
    app_port: int = Field(default_factory=lambda: int(os.getenv("APP_PORT", "8000")))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://support_app:CHANGE_ME_APP_LOCAL_ONLY@localhost:5432/support_intelligence",
        )
    )

    jwt_secret_key: str = Field(
        default_factory=lambda: os.getenv("JWT_SECRET_KEY", _DEV_JWT_SECRET)
    )
    jwt_algorithm: str = Field(default_factory=lambda: os.getenv("JWT_ALGORITHM", "HS256"))
    jwt_expire_minutes: int = Field(default_factory=lambda: int(os.getenv("JWT_EXPIRE_MINUTES", "60")))

    csv_max_bytes: int = Field(default_factory=lambda: int(os.getenv("CSV_MAX_BYTES", str(5 * 1024 * 1024))))

    ml_model_path: Path = Field(
        default_factory=lambda: Path(os.getenv("ML_MODEL_PATH", "models/baseline_tfidf_lr.joblib"))
    )
    ml_confidence_threshold: float = Field(
        default_factory=lambda: float(os.getenv("ML_CONFIDENCE_THRESHOLD", "0.80"))
    )

    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama"))
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3:4b"))
    llm_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    )
    llm_max_retries: int = Field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3")))

    policies_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("POLICIES_DIR", "data/policies"))
    )
    golden_eval_path: Path = Field(
        default_factory=lambda: Path(os.getenv("GOLDEN_EVAL_PATH", "data/golden_eval.json"))
    )
    # Fast deterministic offline default; .env.example configures sentence_transformer for live semantic RAG
    embedding_provider: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local_hash_384")
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_dim: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "384")))
    rag_top_k: int = Field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "3")))
    rag_similarity_threshold: float = Field(
        default_factory=lambda: float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.49"))
    )

    anomaly_window_days: int = Field(
        default_factory=lambda: int(os.getenv("ANOMALY_WINDOW_DAYS", "7"))
    )
    anomaly_zscore_threshold: float = Field(
        default_factory=lambda: float(os.getenv("ANOMALY_ZSCORE_THRESHOLD", "2.0"))
    )
    anomaly_min_count: int = Field(
        default_factory=lambda: int(os.getenv("ANOMALY_MIN_COUNT", "5"))
    )
    manual_baseline_seconds: int = Field(
        default_factory=lambda: int(os.getenv("MANUAL_BASELINE_SECONDS", "300"))
    )

    @model_validator(mode="after")
    def _validate_production_secrets(self) -> "Settings":
        """Fail closed if the insecure dev JWT secret is used outside dev/test environments."""
        if self.app_env.lower() not in ("development", "dev", "test", "testing"):
            if not self.jwt_secret_key or self.jwt_secret_key == _DEV_JWT_SECRET or len(self.jwt_secret_key) < 32:
                raise ValueError(
                    "JWT_SECRET_KEY must be set to a strong (>=32 char) secret when APP_ENV is not development/test."
                )
        return self


def get_settings() -> Settings:
    """Return an instantiated Settings object."""
    return Settings()
