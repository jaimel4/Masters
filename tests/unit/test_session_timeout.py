"""Unit tests for session timeout detection.

Tests the background task that detects and marks abandoned telestroke sessions.
"""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from stroke_engine.core.models import TelestrokeSessionStatus
from stroke_engine.db.models import Base, TelestrokeSessionORM
from stroke_engine.db.session_timeout import detect_abandoned_sessions, get_idle_session_count


@pytest.fixture(scope="module")
def db_engine():
    """Create an in-memory SQLite engine for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def db_session(db_engine):
    """Create a test database session."""
    SessionLocal = sessionmaker(bind=db_engine)
    session = SessionLocal()
    yield session
    session.rollback()
    session.close()
    # Clear all sessions between tests
    with db_engine.connect() as conn:
        conn.execute(TelestrokeSessionORM.__table__.delete())
        conn.commit()


def create_test_session(
    db: Session,
    status: str,
    initiated_at: datetime | None = None,
    connected_at: datetime | None = None,
    decision_at: datetime | None = None,
    last_modified: datetime | None = None,
) -> str:
    """Helper to create a test session."""
    session = TelestrokeSessionORM(
        id=str(uuid4()),
        case_id=str(uuid4()),
        status=status,
        initiated_at=initiated_at or datetime.now(),
        connected_at=connected_at,
        decision_at=decision_at,
        last_modified=last_modified or datetime.now(),
        spoke_facility_name="Test Hospital",
    )
    db.add(session)
    db.commit()
    return session.id


class TestDetectAbandonedSessions:
    """Tests for detect_abandoned_sessions()."""

    def test_no_sessions_returns_empty_list(self, db_session: Session):
        """With no sessions, should return empty list."""
        result = detect_abandoned_sessions(db_session)
        assert result == []

    def test_initiated_session_within_timeout_not_abandoned(self, db_session: Session):
        """INITIATED session within timeout should not be abandoned."""
        now = datetime.now()
        recent = now - timedelta(minutes=20)  # 20 minutes ago (< 30 min timeout)
        session_id = create_test_session(db_session, "initiated", initiated_at=recent)

        result = detect_abandoned_sessions(db_session, timeout_initiated_minutes=30)

        assert session_id not in result
        db_session.refresh(db_session.get(TelestrokeSessionORM, session_id))
        assert db_session.get(TelestrokeSessionORM, session_id).status == "initiated"

    def test_initiated_session_exceeds_timeout_abandoned(self, db_session: Session):
        """INITIATED session exceeding timeout should be marked as abandoned."""
        now = datetime.now()
        old = now - timedelta(minutes=40)  # 40 minutes ago (> 30 min timeout)
        session_id = create_test_session(db_session, "initiated", initiated_at=old)

        result = detect_abandoned_sessions(db_session, timeout_initiated_minutes=30)

        assert session_id in result
        db_session.refresh(db_session.get(TelestrokeSessionORM, session_id))
        orm_session = db_session.get(TelestrokeSessionORM, session_id)
        assert orm_session.status == TelestrokeSessionStatus.ABANDONED.value
        assert orm_session.completed_at is not None
        assert orm_session.session_duration_minutes is not None

    def test_connected_session_exceeds_timeout_abandoned(self, db_session: Session):
        """CONNECTED session with stale last_modified should be abandoned."""
        now = datetime.now()
        old = now - timedelta(minutes=70)  # 70 minutes ago (> 60 min timeout)
        session_id = create_test_session(
            db_session,
            "connected",
            initiated_at=now - timedelta(minutes=80),
            connected_at=now - timedelta(minutes=70),
            last_modified=old,
        )

        result = detect_abandoned_sessions(db_session, timeout_active_minutes=60)

        assert session_id in result
        db_session.refresh(db_session.get(TelestrokeSessionORM, session_id))
        assert db_session.get(TelestrokeSessionORM, session_id).status == "abandoned"

    def test_assessing_session_exceeds_timeout_abandoned(self, db_session: Session):
        """ASSESSING session with stale last_modified should be abandoned."""
        now = datetime.now()
        old = now - timedelta(minutes=65)
        session_id = create_test_session(
            db_session,
            "assessing",
            initiated_at=now - timedelta(minutes=70),
            last_modified=old,
        )

        result = detect_abandoned_sessions(db_session, timeout_active_minutes=60)

        assert session_id in result
        db_session.refresh(db_session.get(TelestrokeSessionORM, session_id))
        assert db_session.get(TelestrokeSessionORM, session_id).status == "abandoned"

    def test_decision_made_session_exceeds_timeout_abandoned(self, db_session: Session):
        """DECISION_MADE session exceeding timeout should be abandoned."""
        now = datetime.now()
        old = now - timedelta(minutes=130)  # 130 minutes ago (> 120 min timeout)
        session_id = create_test_session(
            db_session,
            "decision_made",
            initiated_at=now - timedelta(minutes=140),
            decision_at=old,
        )

        result = detect_abandoned_sessions(db_session, timeout_decided_minutes=120)

        assert session_id in result
        db_session.refresh(db_session.get(TelestrokeSessionORM, session_id))
        assert db_session.get(TelestrokeSessionORM, session_id).status == "abandoned"

    def test_completed_session_not_touched(self, db_session: Session):
        """COMPLETED sessions should never be marked as abandoned."""
        now = datetime.now()
        old = now - timedelta(minutes=200)
        session_id = create_test_session(db_session, "completed", initiated_at=old)

        result = detect_abandoned_sessions(db_session)

        assert session_id not in result
        db_session.refresh(db_session.get(TelestrokeSessionORM, session_id))
        assert db_session.get(TelestrokeSessionORM, session_id).status == "completed"

    def test_already_abandoned_session_not_touched(self, db_session: Session):
        """Already abandoned sessions should not be processed again."""
        now = datetime.now()
        old = now - timedelta(minutes=100)
        session_id = create_test_session(db_session, "abandoned", initiated_at=old)

        result = detect_abandoned_sessions(db_session)

        assert session_id not in result

    def test_multiple_sessions_mixed_statuses(self, db_session: Session):
        """Should correctly handle multiple sessions with different statuses."""
        now = datetime.now()

        # Recent session — should not be abandoned
        recent_id = create_test_session(
            db_session, "initiated", initiated_at=now - timedelta(minutes=10)
        )

        # Old initiated session — should be abandoned
        old_initiated_id = create_test_session(
            db_session, "initiated", initiated_at=now - timedelta(minutes=40)
        )

        # Old connected session — should be abandoned
        old_connected_id = create_test_session(
            db_session,
            "connected",
            initiated_at=now - timedelta(minutes=80),
            last_modified=now - timedelta(minutes=70),
        )

        result = detect_abandoned_sessions(
            db_session, timeout_initiated_minutes=30, timeout_active_minutes=60
        )

        assert recent_id not in result
        assert old_initiated_id in result
        assert old_connected_id in result
        assert len(result) == 2

    def test_custom_timeout_values(self, db_session: Session):
        """Should respect custom timeout values."""
        now = datetime.now()
        session_id = create_test_session(
            db_session, "initiated", initiated_at=now - timedelta(minutes=15)
        )

        # With 10-minute timeout, should be abandoned
        result = detect_abandoned_sessions(db_session, timeout_initiated_minutes=10)
        assert session_id in result

    def test_session_duration_calculated_correctly(self, db_session: Session):
        """Session duration should be calculated from initiated_at to now."""
        now = datetime.now()
        initiated_at = now - timedelta(minutes=45)
        session_id = create_test_session(db_session, "initiated", initiated_at=initiated_at)

        detect_abandoned_sessions(db_session, timeout_initiated_minutes=30)

        db_session.refresh(db_session.get(TelestrokeSessionORM, session_id))
        orm_session = db_session.get(TelestrokeSessionORM, session_id)
        # Duration should be ~45 minutes (within ±1 minute tolerance)
        assert 44 <= orm_session.session_duration_minutes <= 46


class TestGetIdleSessionCount:
    """Tests for get_idle_session_count()."""

    def test_no_sessions_returns_zero(self, db_session: Session):
        """With no sessions, should return 0."""
        count = get_idle_session_count(db_session)
        assert count == 0

    def test_counts_idle_sessions_only(self, db_session: Session):
        """Should only count sessions that exceed idle threshold."""
        now = datetime.now()

        # Recent session — not idle
        create_test_session(db_session, "initiated", last_modified=now - timedelta(minutes=10))

        # Old initiated session — idle
        create_test_session(db_session, "initiated", last_modified=now - timedelta(minutes=40))

        # Old connected session — idle
        create_test_session(db_session, "connected", last_modified=now - timedelta(minutes=35))

        # Completed session — should not count
        create_test_session(db_session, "completed", last_modified=now - timedelta(minutes=50))

        count = get_idle_session_count(db_session, idle_minutes=30)
        assert count == 2  # Only the two old active sessions

    def test_custom_idle_threshold(self, db_session: Session):
        """Should respect custom idle threshold."""
        now = datetime.now()
        create_test_session(db_session, "initiated", last_modified=now - timedelta(minutes=15))

        # With 10-minute threshold, should count as idle
        count = get_idle_session_count(db_session, idle_minutes=10)
        assert count == 1

        # With 20-minute threshold, should not count
        count = get_idle_session_count(db_session, idle_minutes=20)
        assert count == 0
