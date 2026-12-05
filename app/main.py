"""FastAPI application entrypoint with uniform error envelopes and all operational routers."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.database import init_db
from app.security import AppError
from routers.analytics import router as analytics_router
from routers.drafting import router as drafting_router
from routers.policies import router as policies_router
from routers.reviews import router as reviews_router
from routers.tickets import router as tickets_router
from routers.triage import router as triage_router


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title="AI Customer Support Intelligence System",
        version="1.0.0",
        description=(
            "Auditable e-commerce ticket triage, policy-grounded drafting, "
            "and human-in-the-loop operations."
        ),
        lifespan=_lifespan,
    )

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        detail = (
            exc.detail
            if isinstance(exc.detail, dict)
            else {"code": "APP_ERROR", "message": str(exc.detail), "details": []}
        )
        return JSONResponse(status_code=exc.status_code, content={"error": detail})

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", "Validation error"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request payload failed schema validation.",
                    "details": errors,
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        # Never leak raw stack traces or SQL internals to API clients
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected internal error occurred.",
                    "details": [],
                }
            },
        )

    @app.get("/health", tags=["system"])
    def health_check() -> dict:
        return {"status": "ok", "environment": settings.app_env}

    app.include_router(tickets_router)
    app.include_router(policies_router)
    app.include_router(triage_router)
    app.include_router(drafting_router)
    app.include_router(reviews_router)
    app.include_router(analytics_router)
    return app


app = create_app()
