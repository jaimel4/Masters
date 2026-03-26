"""Helper functions for audit logging from decision engine and ML services."""

from __future__ import annotations

from contextlib import contextmanager

from stroke_engine.db.session import SessionLocal


@contextmanager
def get_audit_db():
    """Context manager for audit database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def log_decision(
    case_id: str,
    recommendation: str,
    confidence: float,
    processing_time_ms: int | None = None,
    detail: dict | None = None,
) -> None:
    """Log a decision engine evaluation to the audit trail.

    This function writes synchronously but uses a context manager
    to ensure proper resource cleanup. For async contexts, consider
    scheduling this as a background task.
    """
    try:
        with get_audit_db() as db:
            from stroke_engine.db.repository import AuditLogRepository

            repo = AuditLogRepository(db)
            repo.create(
                event_type="decision",
                action="evaluate",
                case_id=case_id,
                recommendation=recommendation,
                confidence=confidence,
                processing_time_ms=processing_time_ms,
                detail=detail,
            )
    except Exception:
        pass


def log_ml_inference(
    case_id: str | None = None,
    model_name: str = "unknown",
    model_version: str | None = None,
    confidence: float | None = None,
    detail: dict | None = None,
) -> None:
    """Log an ML model inference call to the audit trail.

    This function writes synchronously but uses a context manager
    to ensure proper resource cleanup. For async contexts, consider
    scheduling this as a background task.
    """
    try:
        with get_audit_db() as db:
            from stroke_engine.db.repository import AuditLogRepository

            repo = AuditLogRepository(db)
            repo.create(
                event_type="ml_inference",
                action="predict",
                case_id=case_id,
                model_name=model_name,
                model_version=model_version,
                confidence=confidence,
                detail=detail,
            )
    except Exception:
        pass


def log_override(
    case_id: str,
    session_id: str | None = None,
    user_role: str | None = None,
    override_rationale: str | None = None,
    detail: dict | None = None,
) -> None:
    """Log a specialist override to the audit trail.

    This function writes synchronously but uses a context manager
    to ensure proper resource cleanup. For async contexts, consider
    scheduling this as a background task.
    """
    try:
        with get_audit_db() as db:
            from stroke_engine.db.repository import AuditLogRepository

            repo = AuditLogRepository(db)
            repo.create(
                event_type="override",
                action="specialist_override",
                case_id=case_id,
                session_id=session_id,
                user_role=user_role,
                override_rationale=override_rationale,
                detail=detail,
            )
    except Exception:
        pass
