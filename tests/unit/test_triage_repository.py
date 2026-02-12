"""
Unit tests for triage case and result database repositories.

Tests cover:
- CRUD operations for TriageCaseRepository
- CRUD operations for TriageResultRepository
- JSON round-trip: RACE/LAMS/FAST scale serialization/deserialization
- to_domain() produces correct TriageCase/TriageResult objects
"""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from stroke_engine.core.models import (
    FacilityTier,
    FASTAssessment,
    LAMSAssessment,
    RACEAssessment,
    TriageCase,
    TriageResult,
    TriageUrgency,
)
from stroke_engine.db.models import Base
from stroke_engine.db.repository import TriageCaseRepository, TriageResultRepository


@pytest.fixture()
def db_session():
    """Create an in-memory SQLite database for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _make_triage_case(**overrides) -> TriageCase:
    """Create a TriageCase with sensible defaults."""
    defaults = {
        "age": 68,
        "sex": "male",
        "symptom_onset": datetime.now() - timedelta(hours=1),
        "race": RACEAssessment(
            facial_palsy=2, arm_motor=2, leg_motor=1, gaze_deviation=1, aphasia_agnosia=0
        ),
        "sbp_mmhg": 170,
        "facility_tier": FacilityTier.DISTRICT,
        "province": "Limpopo",
        "gps_latitude": -23.9,
        "gps_longitude": 29.4,
        "estimated_transfer_minutes": 90,
        "created_offline": True,
    }
    defaults.update(overrides)
    return TriageCase(**defaults)


def _make_triage_result(case_id=None, **overrides) -> TriageResult:
    """Create a TriageResult with sensible defaults."""
    defaults = {
        "case_id": case_id or uuid4(),
        "stroke_suspected": True,
        "lvo_suspected": True,
        "lvo_probability": 0.82,
        "urgency": TriageUrgency.EMERGENT,
        "recommended_destination": "EVT-capable centre",
        "transfer_recommended": True,
        "thrombolytic_recommendation": "tenecteplase 0.25 mg/kg IV bolus",
        "scale_used": "race",
        "scale_score": 6,
        "scale_cutoff": 5,
        "within_treatment_window": True,
        "time_since_onset_minutes": 60,
        "confidence": 0.85,
        "confidence_level": "high",
        "warnings": ["Blood thinner use reported"],
        "missing_data": ["glucose"],
        "immediate_actions": ["Maintain NPO", "Record BP q15min"],
        "pre_notification": "RACE 6, LVO suspected, ETA 90 min",
    }
    defaults.update(overrides)
    return TriageResult(**defaults)


# ---------------------------------------------------------------------------
# TriageCaseRepository tests
# ---------------------------------------------------------------------------


class TestTriageCaseRepository:
    """CRUD and serialization tests for TriageCaseRepository."""

    def test_create_case(self, db_session: Session):
        """Creating a triage case should persist it to the DB."""
        repo = TriageCaseRepository(db_session)
        case = _make_triage_case()
        orm = repo.create(case)

        assert orm.id == str(case.case_id)
        assert orm.age == 68
        assert orm.sex == "male"
        assert orm.created_offline is True
        assert orm.facility_tier == "district"
        assert orm.province == "Limpopo"

    def test_get_case(self, db_session: Session):
        """Getting a case by ID should return the persisted case."""
        repo = TriageCaseRepository(db_session)
        case = _make_triage_case()
        repo.create(case)

        found = repo.get(case.case_id)
        assert found is not None
        assert found.id == str(case.case_id)

    def test_get_nonexistent_returns_none(self, db_session: Session):
        """Getting a non-existent case should return None."""
        repo = TriageCaseRepository(db_session)
        assert repo.get(uuid4()) is None

    def test_get_all_pagination(self, db_session: Session):
        """get_all should respect limit and offset."""
        repo = TriageCaseRepository(db_session)
        for _ in range(5):
            repo.create(_make_triage_case())

        assert len(repo.get_all(limit=3)) == 3
        assert len(repo.get_all(limit=10, offset=3)) == 2
        assert len(repo.get_all(limit=10, offset=10)) == 0

    def test_count(self, db_session: Session):
        """count() should return the number of persisted cases."""
        repo = TriageCaseRepository(db_session)
        assert repo.count() == 0
        for _ in range(3):
            repo.create(_make_triage_case())
        assert repo.count() == 3

    def test_race_json_roundtrip(self, db_session: Session):
        """RACE assessment should survive JSON serialization/deserialization."""
        repo = TriageCaseRepository(db_session)
        case = _make_triage_case(
            race=RACEAssessment(
                facial_palsy=2, arm_motor=1, leg_motor=2, gaze_deviation=1, aphasia_agnosia=2
            )
        )
        repo.create(case)

        orm = repo.get(case.case_id)
        domain = repo.to_domain(orm)
        assert domain.race is not None
        assert domain.race.facial_palsy == 2
        assert domain.race.arm_motor == 1
        assert domain.race.leg_motor == 2
        assert domain.race.gaze_deviation == 1
        assert domain.race.aphasia_agnosia == 2
        assert domain.race.total_score == 8

    def test_lams_json_roundtrip(self, db_session: Session):
        """LAMS assessment should survive JSON serialization/deserialization."""
        repo = TriageCaseRepository(db_session)
        case = _make_triage_case(
            race=None,
            lams=LAMSAssessment(facial_droop=1, arm_drift=2, grip_strength=2),
        )
        repo.create(case)

        domain = repo.to_domain(repo.get(case.case_id))
        assert domain.lams is not None
        assert domain.lams.total_score == 5
        assert domain.race is None

    def test_fast_json_roundtrip(self, db_session: Session):
        """FAST assessment should survive JSON serialization/deserialization."""
        repo = TriageCaseRepository(db_session)
        case = _make_triage_case(
            race=None,
            fast=FASTAssessment(face_droop=True, arm_weakness=True, speech_difficulty=False),
        )
        repo.create(case)

        domain = repo.to_domain(repo.get(case.case_id))
        assert domain.fast is not None
        assert domain.fast.face_droop is True
        assert domain.fast.speech_difficulty is False

    def test_to_domain_full(self, db_session: Session):
        """to_domain should reconstruct a complete TriageCase."""
        repo = TriageCaseRepository(db_session)
        case = _make_triage_case()
        repo.create(case)

        domain = repo.to_domain(repo.get(case.case_id))
        assert domain.case_id == case.case_id
        assert domain.age == case.age
        assert domain.sex == case.sex
        assert domain.province == "Limpopo"
        assert domain.facility_tier == FacilityTier.DISTRICT
        assert domain.gps_latitude == pytest.approx(-23.9)
        assert domain.estimated_transfer_minutes == 90

    def test_null_scales_roundtrip(self, db_session: Session):
        """Case with no scales should roundtrip cleanly."""
        repo = TriageCaseRepository(db_session)
        case = _make_triage_case(race=None, lams=None, fast=None)
        repo.create(case)

        domain = repo.to_domain(repo.get(case.case_id))
        assert domain.race is None
        assert domain.lams is None
        assert domain.fast is None


# ---------------------------------------------------------------------------
# TriageResultRepository tests
# ---------------------------------------------------------------------------


class TestTriageResultRepository:
    """CRUD and serialization tests for TriageResultRepository."""

    def test_create_result(self, db_session: Session):
        """Creating a triage result should persist it."""
        repo = TriageResultRepository(db_session)
        result = _make_triage_result()
        orm = repo.create(result)

        assert orm.id == str(result.triage_id)
        assert orm.stroke_suspected is True
        assert orm.urgency == "emergent"

    def test_get_result(self, db_session: Session):
        """Getting a result by ID should work."""
        repo = TriageResultRepository(db_session)
        result = _make_triage_result()
        repo.create(result)

        found = repo.get(result.triage_id)
        assert found is not None
        assert found.scale_used == "race"

    def test_get_by_case(self, db_session: Session):
        """get_by_case should return the result for a given case_id."""
        repo = TriageResultRepository(db_session)
        case_id = uuid4()
        result = _make_triage_result(case_id=case_id)
        repo.create(result)

        found = repo.get_by_case(case_id)
        assert found is not None
        assert found.case_id == str(case_id)

    def test_get_by_case_nonexistent(self, db_session: Session):
        """get_by_case should return None for unknown case_id."""
        repo = TriageResultRepository(db_session)
        assert repo.get_by_case(uuid4()) is None

    def test_to_domain(self, db_session: Session):
        """to_domain should reconstruct a valid TriageResult."""
        repo = TriageResultRepository(db_session)
        result = _make_triage_result()
        repo.create(result)

        domain = repo.to_domain(repo.get(result.triage_id))
        assert domain.triage_id == result.triage_id
        assert domain.stroke_suspected is True
        assert domain.lvo_suspected is True
        assert domain.lvo_probability == pytest.approx(0.82)
        assert domain.urgency == TriageUrgency.EMERGENT
        assert domain.recommended_destination == "EVT-capable centre"
        assert domain.transfer_recommended is True
        assert domain.scale_used == "race"
        assert domain.scale_score == 6
        assert domain.confidence_level == "high"
        assert "glucose" in domain.missing_data
        assert len(domain.immediate_actions) == 2
        assert domain.pre_notification is not None

    def test_warnings_json_roundtrip(self, db_session: Session):
        """Warnings list should survive JSON roundtrip."""
        repo = TriageResultRepository(db_session)
        result = _make_triage_result(warnings=["High BP", "Blood thinners", "Wake-up stroke"])
        repo.create(result)

        domain = repo.to_domain(repo.get(result.triage_id))
        assert len(domain.warnings) == 3
        assert "High BP" in domain.warnings

    def test_empty_lists_roundtrip(self, db_session: Session):
        """Empty lists should roundtrip as empty (not None)."""
        repo = TriageResultRepository(db_session)
        result = _make_triage_result(warnings=[], missing_data=[], immediate_actions=[])
        repo.create(result)

        domain = repo.to_domain(repo.get(result.triage_id))
        assert domain.warnings == []
        assert domain.missing_data == []
        assert domain.immediate_actions == []
