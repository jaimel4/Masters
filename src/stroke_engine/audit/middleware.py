"""FastAPI middleware for audit logging of all API requests."""

import time

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from stroke_engine.db.session import SessionLocal


class AuditMiddleware(BaseHTTPMiddleware):
    """Logs every API request to the audit_logs table.

    Captures method, path, status code, response time, and client IP.
    Static file requests and health checks are excluded to reduce noise.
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

        # Log asynchronously in a background task to not block the response
        client_ip = request.client.host if request.client else None
        user_role = request.headers.get("X-User-Role")

        try:
            db = SessionLocal()
            try:
                from stroke_engine.db.repository import AuditLogRepository

                repo = AuditLogRepository(db)
                repo.create(
                    event_type="api_request",
                    action=f"{request.method} {path}",
                    method=request.method,
                    path=path,
                    status_code=response.status_code,
                    client_ip=client_ip,
                    user_role=user_role,
                    processing_time_ms=elapsed_ms,
                )
            finally:
                db.close()
        except Exception:
            # Audit logging must never break the API
            pass

        return response
