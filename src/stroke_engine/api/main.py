"""
FastAPI application entry point.

This module creates and configures the FastAPI application.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from stroke_engine.api.schemas import ERROR_CODES, ErrorResponse
from stroke_engine.core.config import get_settings

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager for startup/shutdown."""
    settings = get_settings()
    logger.info(
        "Starting application",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )

    # Startup: Initialize database
    from stroke_engine.db import create_tables

    create_tables()
    logger.info("Database tables created/verified")

    yield

    # Shutdown: Clean up resources
    logger.info("Shutting down application")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=f"{settings.app_name} API v1",
        version=settings.app_version,
        description=(
            "Clinical decision support system for acute ischemic stroke. "
            "All endpoints are versioned under /api/v1/. "
            "For research and educational purposes only."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS middleware
    # Use explicit origin list when provided; wildcard only when empty + debug.
    # allow_credentials=True is incompatible with wildcard origins per the CORS spec,
    # so credentials are only allowed when a specific origin list is configured.
    _cors_origins: list[str] = settings.cors_origins or (["*"] if settings.debug else [])
    _allow_credentials: bool = bool(settings.cors_origins)  # False when wildcard
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Audit trail middleware
    from stroke_engine.audit.middleware import AuditMiddleware

    app.add_middleware(AuditMiddleware)

    # CSRF protection for UI form routes
    from stroke_engine.ui.middleware import CSRFMiddleware, RoleAccessMiddleware

    app.add_middleware(CSRFMiddleware)

    # Role-based access control for spoke/hub routes (runs after CSRF, after CORS)
    app.add_middleware(RoleAccessMiddleware)

    # Include API routers
    from stroke_engine.api.routes import (
        analytics,
        auth,
        cases,
        chw,
        decisions,
        followup,
        health,
        imaging,
        screening,
        telestroke,
        triage,
    )

    app.include_router(health.router, tags=["Health"])
    app.include_router(auth.router, tags=["Auth"])
    app.include_router(cases.router, prefix="/api/v1/cases", tags=["Cases"])
    app.include_router(decisions.router, prefix="/api/v1/decisions", tags=["Decisions"])
    app.include_router(triage.router, prefix="/api/v1/triage", tags=["Triage"])
    app.include_router(telestroke.router, prefix="/api/v1/telestroke", tags=["Telestroke"])
    app.include_router(
        telestroke.ws_router, prefix="/api/v1/telestroke", tags=["Telestroke WebSocket"]
    )
    app.include_router(screening.router, prefix="/api/v1/screening", tags=["Screening"])
    app.include_router(chw.router, prefix="/api/v1/chw", tags=["CHW Screening"])
    app.include_router(followup.router, prefix="/api/v1/followup", tags=["Follow-up"])
    app.include_router(analytics.router, prefix="/api/v1/analytics", tags=["Analytics"])
    app.include_router(imaging.router, prefix="/api/v1", tags=["Imaging"])

    # ML routes — only available when numpy/torch are installed
    try:
        from stroke_engine.api.routes import ml

        app.include_router(ml.router, prefix="/api/v1", tags=["ML"])
    except ImportError:
        logger.warning("ML routes disabled — numpy/torch not installed")

    # Report routes — only available when reportlab is installed
    try:
        from stroke_engine.api.routes import report

        app.include_router(report.router, prefix="/api/v1", tags=["Report"])
    except ImportError:
        logger.warning("Report routes disabled — reportlab not installed")

    # Include Web UI router
    from stroke_engine.ui.routes import router as ui_router

    app.include_router(ui_router, tags=["Web UI"])

    # Mount static files for PWA (manifest, service worker, JS, icons)
    from pathlib import Path

    from fastapi.staticfiles import StaticFiles

    static_dir = Path(__file__).parent.parent / "ui" / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Structured error handlers (same ErrorResponse shape for all 4xx/5xx)
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        code = ERROR_CODES.get(exc.status_code, "ERROR")
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        body = ErrorResponse(error=detail, detail=detail, code=code)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        code = ERROR_CODES.get(422, "VALIDATION_ERROR")
        body = ErrorResponse(
            error="Validation Error",
            detail="Request body or query parameters are invalid",
            code=code,
            errors=errors,
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled exception",
            error=str(exc),
            path=request.url.path,
            method=request.method,
        )
        # Only expose exception detail on 5xx in debug; 4xx always use generic messages
        # to prevent information leakage from auth/validation errors.
        detail = str(exc) if settings.debug else "An error occurred"
        body = ErrorResponse(
            error="Internal server error",
            detail=detail,
            code=ERROR_CODES.get(500, "INTERNAL_ERROR"),
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    return app


# Create app instance
app = create_app()
