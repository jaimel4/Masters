"""Background task for session timeout and abandonment detection.

Detects telestroke sessions that have been idle for an extended period
and marks them as abandoned. This prevents database bloat from incomplete
sessions and provides accurate metrics for session completion rates.

Timeout rules:
- Sessions in INITIATED status for > 30 minutes → ABANDONED
- Sessions in CONNECTED/ASSESSING status with no updates for > 60 minutes → ABANDONED
- Sessions in DECISION_MADE status for > 120 minutes without completion → ABANDONED

This module can be run as a standalone background task (e.g., via APScheduler)
or invoked periodically via an API endpoint.
"""

from datetime import datetime, timedelta

import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from stroke_engine.core.models import TelestrokeSessionStatus
from stroke_engine.db.models import TelestrokeSessionORM

logger = structlog.get_logger()


def detect_abandoned_sessions(
    db: Session,
    timeout_initiated_minutes: int = 30,
    timeout_active_minutes: int = 60,
    timeout_decided_minutes: int = 120,
) -> list[str]:
    """Detect and mark abandoned telestroke sessions.

    Args:
        db: SQLAlchemy session
        timeout_initiated_minutes: Timeout for INITIATED sessions (default 30)
        timeout_active_minutes: Timeout for CONNECTED/ASSESSING sessions (default 60)
        timeout_decided_minutes: Timeout for DECISION_MADE sessions (default 120)

    Returns:
        List of session IDs that were marked as abandoned
    """
    now = datetime.now()
    abandoned_ids = []

    # Check INITIATED sessions (timeout from initiated_at)
    initiated_cutoff = now - timedelta(minutes=timeout_initiated_minutes)
    stmt = (
        select(TelestrokeSessionORM)
        .where(TelestrokeSessionORM.status == TelestrokeSessionStatus.INITIATED.value)
        .where(TelestrokeSessionORM.initiated_at < initiated_cutoff)
    )
    initiated_sessions = db.scalars(stmt).all()

    for session in initiated_sessions:
        session.status = TelestrokeSessionStatus.ABANDONED.value
        session.completed_at = now
        if session.initiated_at:
            duration = int((now - session.initiated_at).total_seconds() / 60)
            session.session_duration_minutes = duration
        abandoned_ids.append(session.id)
        logger.warning(
            "Session abandoned (initiated timeout)",
            session_id=session.id,
            initiated_at=session.initiated_at,
            timeout_minutes=timeout_initiated_minutes,
        )

    # Check CONNECTED/ASSESSING sessions (timeout from last_modified)
    active_cutoff = now - timedelta(minutes=timeout_active_minutes)
    stmt = (
        select(TelestrokeSessionORM)
        .where(
            TelestrokeSessionORM.status.in_(
                [
                    TelestrokeSessionStatus.CONNECTED.value,
                    TelestrokeSessionStatus.ASSESSING.value,
                ]
            )
        )
        .where(TelestrokeSessionORM.last_modified < active_cutoff)
    )
    active_sessions = db.scalars(stmt).all()

    for session in active_sessions:
        session.status = TelestrokeSessionStatus.ABANDONED.value
        session.completed_at = now
        if session.initiated_at:
            duration = int((now - session.initiated_at).total_seconds() / 60)
            session.session_duration_minutes = duration
        abandoned_ids.append(session.id)
        logger.warning(
            "Session abandoned (active timeout)",
            session_id=session.id,
            last_modified=session.last_modified,
            timeout_minutes=timeout_active_minutes,
        )

    # Check DECISION_MADE sessions (timeout from decision_at)
    decided_cutoff = now - timedelta(minutes=timeout_decided_minutes)
    stmt = (
        select(TelestrokeSessionORM)
        .where(TelestrokeSessionORM.status == TelestrokeSessionStatus.DECISION_MADE.value)
        .where(TelestrokeSessionORM.decision_at < decided_cutoff)
    )
    decided_sessions = db.scalars(stmt).all()

    for session in decided_sessions:
        session.status = TelestrokeSessionStatus.ABANDONED.value
        session.completed_at = now
        if session.initiated_at:
            duration = int((now - session.initiated_at).total_seconds() / 60)
            session.session_duration_minutes = duration
        abandoned_ids.append(session.id)
        logger.warning(
            "Session abandoned (decision timeout)",
            session_id=session.id,
            decision_at=session.decision_at,
            timeout_minutes=timeout_decided_minutes,
        )

    # Commit all changes
    if abandoned_ids:
        db.commit()
        logger.info(
            "Abandoned sessions detected and marked",
            count=len(abandoned_ids),
            session_ids=abandoned_ids,
        )

    return abandoned_ids


def get_idle_session_count(db: Session, idle_minutes: int = 30) -> int:
    """Get count of potentially idle sessions (for monitoring/alerting).

    Args:
        db: SQLAlchemy session
        idle_minutes: Minutes of inactivity to consider idle

    Returns:
        Count of idle sessions
    """
    cutoff = datetime.now() - timedelta(minutes=idle_minutes)
    stmt = (
        select(TelestrokeSessionORM)
        .where(
            TelestrokeSessionORM.status.in_(
                [
                    TelestrokeSessionStatus.INITIATED.value,
                    TelestrokeSessionStatus.CONNECTED.value,
                    TelestrokeSessionStatus.ASSESSING.value,
                    TelestrokeSessionStatus.DECISION_MADE.value,
                ]
            )
        )
        .where(TelestrokeSessionORM.last_modified < cutoff)
    )
    return len(db.scalars(stmt).all())
