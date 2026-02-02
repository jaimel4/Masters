"""Tests for database operations."""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from stroke_engine.core.models import CenterType, StrokeCase
from stroke_engine.db.models import Base, CaseORM
from stroke_engine.db.repository import CaseRepository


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
