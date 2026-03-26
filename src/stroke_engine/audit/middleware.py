"""FastAPI middleware for audit logging of all API requests."""

import time
from contextlib import contextmanager

from fastapi import BackgroundTasks, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from stroke_engine.db.session import SessionLocal


@contextmanager
def get_audit_db():
    """Context manager for audit database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def log_audit_entry(
    method: str,
    path: str,
    status_code: int,
    client_ip: str | None,
    user_role: str | None,
    elapsed_ms: int,
) -> None:
    """Background task to write audit log entry to the database.

    This function runs asynchronously and will not block the response.
    Any exceptions are silently caught to ensure audit logging never breaks the API.
    """
    try:
        with get_audit_db() as db:
            from stroke_engine.db.repository import AuditLogRepository

            repo = AuditLogRepository(db)
            repo.create(
                event_type="api_request",
                action=f"{method} {path}",
                method=method,
                path=path,
                status_code=status_code,
                client_ip=client_ip,
                user_role=user_role,
                processing_time_ms=elapsed_ms,
            )
    except Exception:
        # Audit logging must never break the API
        pass


class AuditMiddleware(BaseHTTPMiddleware):
    """Logs every API request to the audit_logs table.

    Captures method, path, status code, response time, and client IP.
    Static file requests and health checks are excluded to reduce noise.

    Uses FastAPI BackgroundTasks to write audit logs asynchronously,
    ensuring requests are not blocked by database writes.
    """

    EXCLUDED_PREFIXES = ("/static/", "/docs", "/redoc", "/openapi.json")

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path

        # Skip static/docs endpoints
        if any(path.startswith(p) for p in self.EXCLUDED_PREFIXES):
            return await call_next(request)

        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        # Extract request metadata
        client_ip = request.client.host if request.client else None
        user_role = request.headers.get("X-User-Role")

        # Schedule audit log write as a background task
        # This ensures the response is sent immediately without waiting for DB write
        background_tasks = BackgroundTasks()
        background_tasks.add_task(
            log_audit_entry,
            method=request.method,
            path=path,
            status_code=response.status_code,
            client_ip=client_ip,
            user_role=user_role,
            elapsed_ms=elapsed_ms,
        )

        # Attach background tasks to response
        response.background = background_tasks

        return response
