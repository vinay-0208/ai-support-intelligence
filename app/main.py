"""FastAPI application entrypoint (routes wired in Milestones 2–5)."""

from __future__ import annotations

from app.config import get_settings


def create_app():
    """Build and configure the FastAPI application instance."""
    try:
        from fastapi import FastAPI
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI is not installed in the current environment. "
            "Install requirements.txt before starting the HTTP API (Milestone 2)."
        ) from exc

    settings = get_settings()
    app = FastAPI(
        title="AI Customer Support Intelligence System",
        version="0.1.0",
        description="Auditable e-commerce ticket triage, policy-grounded drafting, and HITL operations.",
    )

    @app.get("/health")
    def health_check() -> dict:
        return {"status": "ok", "environment": settings.app_env}

    return app
