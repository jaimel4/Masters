"""Tests for database operations."""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from stroke_engine.core.models import (
    CenterType,
    StrokeCase,
    TelestrokeSession,
    TelestrokeSessionStatus,
)
from stroke_engine.db.models import Base, CaseORM, TelestrokeSessionORM
from stroke_engine.db.repository import CaseRepository, TelestrokeSessionRepository


@pytest.fixture
def test_db():
    """Create an in-memory SQLite database for testing."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine)
    session = TestSession()
    yield session
    session.close()


@pytest.fixture
def sample_case() -> StrokeCase:
    """Create a sample case for testing."""
    return StrokeCase(
        symptom_onset=datetime.now() - timedelta(hours=2),
        arrival_time=datetime.now() - timedelta(minutes=30),
        nihss=12,
        aspects=8,
        sbp_mmhg=165,
        dbp_mmhg=95,
        age=68,
        center_type=CenterType.COMPREHENSIVE,
        lvo_probability=0.85,
        lvo_detected=True,
    )


class TestCaseRepository:
    """Tests for CaseRepository."""

    def test_create_case(self, test_db: Session, sample_case: StrokeCase):
        """Test creating a case in the database."""
        repo = CaseRepository(test_db)

        db_case = repo.create(sample_case)

        assert db_case is not None
        assert db_case.id == str(sample_case.case_id)
        assert db_case.nihss == sample_case.nihss
        assert db_case.aspects == sample_case.aspects

    def test_get_case(self, test_db: Session, sample_case: StrokeCase):
        """Test retrieving a case by ID."""
        repo = CaseRepository(test_db)
        repo.create(sample_case)

        retrieved = repo.get(sample_case.case_id)

        assert retrieved is not None
        assert retrieved.id == str(sample_case.case_id)

    def test_get_nonexistent_case(self, test_db: Session):
        """Test retrieving a case that doesn't exist."""
        repo = CaseRepository(test_db)

        retrieved = repo.get(uuid4())

        assert retrieved is None

    def test_get_all_cases(self, test_db: Session):
        """Test retrieving all cases with pagination."""
        repo = CaseRepository(test_db)

        # Create multiple cases
        for i in range(5):
            case = StrokeCase(nihss=i + 5, age=60 + i)
            repo.create(case)

        # Get all
        all_cases = repo.get_all()
        assert len(all_cases) == 5

        # Test pagination
        limited = repo.get_all(limit=3)
        assert len(limited) == 3

        offset_cases = repo.get_all(limit=3, offset=3)
        assert len(offset_cases) == 2

    def test_update_case(self, test_db: Session, sample_case: StrokeCase):
        """Test updating a case."""
        repo = CaseRepository(test_db)
        repo.create(sample_case)

        # Modify and update
        sample_case.nihss = 18
        sample_case.sbp_mmhg = 145
        repo.update(sample_case.case_id, sample_case)

        # Verify update
        updated = repo.get(sample_case.case_id)
        assert updated is not None
        assert updated.nihss == 18
        assert updated.sbp_mmhg == 145

    def test_delete_case(self, test_db: Session, sample_case: StrokeCase):
        """Test deleting a case."""
        repo = CaseRepository(test_db)
        repo.create(sample_case)

        # Verify exists
        assert repo.get(sample_case.case_id) is not None

        # Delete
        deleted = repo.delete(sample_case.case_id)
        assert deleted is True

        # Verify deleted
        assert repo.get(sample_case.case_id) is None

    def test_delete_nonexistent_case(self, test_db: Session):
        """Test deleting a case that doesn't exist."""
        repo = CaseRepository(test_db)

        deleted = repo.delete(uuid4())

        assert deleted is False

    def test_to_domain_conversion(self, test_db: Session, sample_case: StrokeCase):
        """Test converting ORM model to domain model."""
        repo = CaseRepository(test_db)
        db_case = repo.create(sample_case)

        domain_case = repo.to_domain(db_case)

        assert domain_case.case_id == sample_case.case_id
        assert domain_case.nihss == sample_case.nihss
        assert domain_case.aspects == sample_case.aspects
        assert domain_case.sbp_mmhg == sample_case.sbp_mmhg
        assert domain_case.center_type == sample_case.center_type
        assert domain_case.lvo_probability == sample_case.lvo_probability


class TestCaseORM:
    """Tests for the CaseORM model."""

    def test_orm_model_fields(self, test_db: Session):
        """Test ORM model has all required fields."""
        case = CaseORM(
            id=str(uuid4()),
            nihss=10,
            aspects=7,
            sbp_mmhg=160,
            age=70,
            center_type="comprehensive",
        )
        test_db.add(case)
        test_db.commit()

        retrieved = test_db.get(CaseORM, case.id)
        assert retrieved is not None
        assert retrieved.nihss == 10
        assert retrieved.aspects == 7

    def test_orm_default_values(self, test_db: Session):
        """Test ORM model default values."""
        case = CaseORM(id=str(uuid4()))
        test_db.add(case)
        test_db.commit()

        retrieved = test_db.get(CaseORM, case.id)
        assert retrieved is not None
        assert retrieved.on_anticoagulation is False
        assert retrieved.history_ich is False
        assert retrieved.cta_available is True
        assert retrieved.center_type == "primary"


class TestTelestrokeSessionLocking:
    """Tests for telestroke session pessimistic locking."""

    @pytest.fixture
    def sample_session(self) -> TelestrokeSession:
        """Create a sample telestroke session."""
        case_id = uuid4()
        return TelestrokeSession(
            case_id=case_id,
            status=TelestrokeSessionStatus.INITIATED,
            spoke_facility_name="District Hospital A",
            hub_facility_name="Academic Hospital",
        )

    def test_get_with_for_update(self, test_db: Session, sample_session: TelestrokeSession):
        """Test acquiring pessimistic lock on session."""
        repo = TelestrokeSessionRepository(test_db)
        repo.create(sample_session)

        # Get with lock
        locked_session = repo.get(sample_session.session_id, for_update=True)
        assert locked_session is not None
        assert locked_session.id == str(sample_session.session_id)

        # Lock is released after commit
        test_db.commit()

    def test_update_with_lock(self, test_db: Session, sample_session: TelestrokeSession):
        """Test updating session with pessimistic lock."""
        repo = TelestrokeSessionRepository(test_db)
        repo.create(sample_session)

        # Update with lock
        sample_session.status = TelestrokeSessionStatus.CONNECTED
        sample_session.connected_at = datetime.now()
        updated = repo.update_with_lock(sample_session.session_id, sample_session)

        assert updated is not None
        assert updated.status == "connected"
        assert updated.connected_at is not None
        assert updated.version == 2  # Version incremented

    def test_version_increments_on_update(
        self, test_db: Session, sample_session: TelestrokeSession
    ):
        """Test that version field increments on each update."""
        repo = TelestrokeSessionRepository(test_db)
        db_session = repo.create(sample_session)
        assert db_session.version == 1

        # Update multiple times
        sample_session.status = TelestrokeSessionStatus.CONNECTED
        updated1 = repo.update(sample_session.session_id, sample_session)
        assert updated1.version == 2

        sample_session.status = TelestrokeSessionStatus.COMPLETED
        updated2 = repo.update(sample_session.session_id, sample_session)
        assert updated2.version == 3

    def test_optimistic_concurrency_version_check(
        self, test_db: Session, sample_session: TelestrokeSession
    ):
        """Test optimistic concurrency control with version check."""
        repo = TelestrokeSessionRepository(test_db)
        db_session = repo.create(sample_session)
        current_version = db_session.version

        # Update with correct version succeeds
        sample_session.status = TelestrokeSessionStatus.CONNECTED
        updated = repo.update(
            sample_session.session_id, sample_session, expected_version=current_version
        )
        assert updated is not None
        assert updated.version == current_version + 1

        # Update with stale version fails
        sample_session.status = TelestrokeSessionStatus.COMPLETED
        failed_update = repo.update(
            sample_session.session_id, sample_session, expected_version=current_version
        )
        assert failed_update is None  # Version mismatch

    def test_telestroke_session_has_version_and_last_modified(self, test_db: Session):
        """Test that TelestrokeSessionORM has version and last_modified fields."""
        session = TelestrokeSessionORM(
            id=str(uuid4()),
            case_id=str(uuid4()),
            status="initiated",
        )
        test_db.add(session)
        test_db.commit()

        retrieved = test_db.get(TelestrokeSessionORM, session.id)
        assert retrieved is not None
        assert retrieved.version == 1
        assert retrieved.last_modified is not None
        assert isinstance(retrieved.last_modified, datetime)

    def test_last_modified_updates_on_change(
        self, test_db: Session, sample_session: TelestrokeSession
    ):
        """Test that last_modified timestamp updates on each change."""
        repo = TelestrokeSessionRepository(test_db)
        db_session = repo.create(sample_session)
        initial_modified = db_session.last_modified

        # Small delay to ensure timestamp difference
        import time

        time.sleep(0.01)

        # Update session
        sample_session.status = TelestrokeSessionStatus.CONNECTED
        updated = repo.update(sample_session.session_id, sample_session)

        assert updated.last_modified > initial_modified
