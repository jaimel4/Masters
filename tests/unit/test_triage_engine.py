"""
Unit tests for the prehospital triage engine.

Tests cover:
- RACE, LAMS, and FAST scale evaluation
- LVO probability estimation from scale scores
- Urgency determination logic
- Destination recommendation
- Degraded input handling (missing scales, unknown onset)
- Confidence calculation
- Thrombolytic recommendation
- Pre-notification generation
"""

from datetime import datetime, timedelta

import pytest

from stroke_engine.core.models import (
    FASTAssessment,
    LAMSAssessment,
    RACEAssessment,
    TriageCase,
    TriageResult,
    TriageUrgency,
)
from stroke_engine.decision.triage import TriageEngine


@pytest.fixture
def engine() -> TriageEngine:
    """Create a triage engine instance."""
    return TriageEngine()


@pytest.fixture
def race_positive_case() -> TriageCase:
    """RACE-positive case (score >= 5) within treatment window."""
    return TriageCase(
        age=72,
        sex="male",
        symptom_onset=datetime.now() - timedelta(hours=1),
        race=RACEAssessment(
            facial_palsy=2,
            arm_motor=2,
            leg_motor=1,
            gaze_deviation=1,
            aphasia_agnosia=0,
        ),
        sbp_mmhg=170,
        dbp_mmhg=95,
        on_blood_thinners=False,
        estimated_transfer_minutes=45,
    )


@pytest.fixture
def lams_positive_case() -> TriageCase:
    """LAMS-positive case (score >= 4)."""
    return TriageCase(
        age=65,
        sex="female",
        symptom_onset=datetime.now() - timedelta(hours=2),
        lams=LAMSAssessment(
            facial_droop=1,
            arm_drift=2,
            grip_strength=2,
        ),
        sbp_mmhg=155,
        on_blood_thinners=True,
    )


@pytest.fixture
def fast_positive_case() -> TriageCase:
    """FAST-positive only (no RACE/LAMS)."""
    return TriageCase(
        age=58,
        sex="male",
        symptom_onset=datetime.now() - timedelta(minutes=90),
        fast=FASTAssessment(
            face_droop=True,
            arm_weakness=True,
            speech_difficulty=False,
        ),
        sbp_mmhg=145,
    )


@pytest.fixture
def minimal_case() -> TriageCase:
    """Minimal case with no scales, no vitals."""
    return TriageCase()


class TestRACEEvaluation:
    """Tests for RACE scale evaluation and LVO probability."""

    def test_high_race_score_suspects_lvo(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """RACE >= 5 should suspect LVO."""
        result = engine.evaluate(race_positive_case)
        assert result.lvo_suspected is True
        assert result.scale_used == "race"
        assert result.scale_score == 6  # 2+2+1+1+0

    def test_high_race_gives_high_lvo_probability(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """RACE 5-6 should give ~0.55 LVO probability."""
        result = engine.evaluate(race_positive_case)
        assert 0.4 <= result.lvo_probability <= 0.7

    def test_low_race_does_not_suspect_lvo(self, engine: TriageEngine):
        """RACE < 5 should not suspect LVO."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=1,
                arm_motor=1,
                leg_motor=0,
                gaze_deviation=0,
                aphasia_agnosia=0,
            ),
            symptom_onset=datetime.now() - timedelta(hours=1),
        )
        result = engine.evaluate(case)
        assert result.lvo_suspected is False
        assert result.scale_score == 2

    def test_race_9_gives_highest_probability(self, engine: TriageEngine):
        """Maximum RACE (9) should give highest LVO probability bracket."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=2,
                arm_motor=2,
                leg_motor=2,
                gaze_deviation=1,
                aphasia_agnosia=2,
            ),
            symptom_onset=datetime.now() - timedelta(hours=1),
        )
        result = engine.evaluate(case)
        assert result.lvo_probability >= 0.70

    def test_race_zero_gives_low_probability(self, engine: TriageEngine):
        """RACE 0 should give very low LVO probability."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=0,
                arm_motor=0,
                leg_motor=0,
                gaze_deviation=0,
                aphasia_agnosia=0,
            ),
            symptom_onset=datetime.now() - timedelta(hours=1),
        )
        result = engine.evaluate(case)
        assert result.lvo_probability <= 0.10


class TestLAMSEvaluation:
    """Tests for LAMS scale evaluation."""

    def test_high_lams_suspects_lvo(self, engine: TriageEngine, lams_positive_case: TriageCase):
        """LAMS >= 4 should suspect LVO."""
        result = engine.evaluate(lams_positive_case)
        assert result.lvo_suspected is True
        assert result.scale_used == "lams"
        assert result.scale_score == 5  # 1+2+2

    def test_lams_4_gives_high_probability(self, engine: TriageEngine):
        """LAMS 4-5 should give ~0.70 probability."""
        case = TriageCase(
            lams=LAMSAssessment(facial_droop=1, arm_drift=2, grip_strength=1),
            symptom_onset=datetime.now() - timedelta(hours=1),
        )
        result = engine.evaluate(case)
        assert result.lvo_probability >= 0.5

    def test_low_lams_does_not_suspect(self, engine: TriageEngine):
        """LAMS < 4 should not suspect LVO."""
        case = TriageCase(
            lams=LAMSAssessment(facial_droop=0, arm_drift=1, grip_strength=0),
            symptom_onset=datetime.now() - timedelta(hours=1),
        )
        result = engine.evaluate(case)
        assert result.lvo_suspected is False


class TestFASTEvaluation:
    """Tests for FAST screening evaluation."""

    def test_fast_positive_suspects_stroke_not_lvo(
        self, engine: TriageEngine, fast_positive_case: TriageCase
    ):
        """FAST positive should suspect stroke but not LVO specifically."""
        result = engine.evaluate(fast_positive_case)
        assert result.stroke_suspected is True
        assert result.lvo_suspected is False  # FAST cannot determine LVO
        assert result.scale_used == "fast"

    def test_fast_gives_low_lvo_probability(
        self, engine: TriageEngine, fast_positive_case: TriageCase
    ):
        """FAST alone gives low LVO probability (poor discrimination)."""
        result = engine.evaluate(fast_positive_case)
        assert result.lvo_probability <= 0.20


class TestScalePriority:
    """Tests for scale selection priority (RACE > LAMS > FAST)."""

    def test_race_preferred_over_lams(self, engine: TriageEngine):
        """When both RACE and LAMS are present, RACE should be used."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=2, arm_motor=2, leg_motor=1, gaze_deviation=1, aphasia_agnosia=0
            ),
            lams=LAMSAssessment(facial_droop=1, arm_drift=2, grip_strength=2),
            symptom_onset=datetime.now() - timedelta(hours=1),
        )
        result = engine.evaluate(case)
        assert result.scale_used == "race"

    def test_lams_preferred_over_fast(self, engine: TriageEngine):
        """When LAMS and FAST are present but no RACE, LAMS should be used."""
        case = TriageCase(
            lams=LAMSAssessment(facial_droop=1, arm_drift=1, grip_strength=0),
            fast=FASTAssessment(face_droop=True, arm_weakness=True, speech_difficulty=False),
            symptom_onset=datetime.now() - timedelta(hours=1),
        )
        result = engine.evaluate(case)
        assert result.scale_used == "lams"


class TestUrgencyDetermination:
    """Tests for urgency level assignment."""

    def test_lvo_within_window_is_emergent(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """LVO suspected + within window = EMERGENT."""
        result = engine.evaluate(race_positive_case)
        assert result.urgency == TriageUrgency.EMERGENT

    def test_stroke_within_window_is_urgent(
        self, engine: TriageEngine, fast_positive_case: TriageCase
    ):
        """Stroke suspected (non-LVO) + within window = URGENT."""
        result = engine.evaluate(fast_positive_case)
        assert result.urgency == TriageUrgency.URGENT

    def test_no_stroke_is_observe(self, engine: TriageEngine):
        """No stroke indicators = OBSERVE."""
        case = TriageCase(
            fast=FASTAssessment(face_droop=False, arm_weakness=False, speech_difficulty=False),
        )
        result = engine.evaluate(case)
        assert result.urgency == TriageUrgency.OBSERVE

    def test_lvo_outside_window_still_urgent(self, engine: TriageEngine):
        """LVO suspected but outside 4.5h window is still URGENT (extended window possible)."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=2, arm_motor=2, leg_motor=1, gaze_deviation=1, aphasia_agnosia=0
            ),
            symptom_onset=datetime.now() - timedelta(hours=8),
        )
        result = engine.evaluate(case)
        assert result.urgency == TriageUrgency.URGENT

    def test_lvo_unknown_onset_is_emergent(self, engine: TriageEngine):
        """LVO suspected + unknown onset = EMERGENT (need imaging to determine)."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=2, arm_motor=2, leg_motor=1, gaze_deviation=1, aphasia_agnosia=0
            ),
            onset_unknown=True,
        )
        result = engine.evaluate(case)
        assert result.urgency == TriageUrgency.EMERGENT


class TestDestinationRecommendation:
    """Tests for destination facility recommendation."""

    def test_lvo_emergent_near_evt_recommends_direct(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """LVO + EMERGENT + EVT centre reachable -> direct transport."""
        result = engine.evaluate(race_positive_case)
        assert "EVT" in result.recommended_destination

    def test_lvo_emergent_distant_evt_recommends_nearest(self, engine: TriageEngine):
        """LVO + EMERGENT but EVT > 180 min -> nearest stroke centre."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=2, arm_motor=2, leg_motor=1, gaze_deviation=1, aphasia_agnosia=0
            ),
            symptom_onset=datetime.now() - timedelta(hours=1),
            estimated_transfer_minutes=240,
        )
        result = engine.evaluate(case)
        assert (
            "thrombolysis" in result.recommended_destination.lower()
            or "stroke centre" in result.recommended_destination.lower()
        )

    def test_no_stroke_recommends_observe(self, engine: TriageEngine):
        """No stroke suspected -> observe at current facility."""
        case = TriageCase(
            fast=FASTAssessment(face_droop=False, arm_weakness=False, speech_difficulty=False),
        )
        result = engine.evaluate(case)
        assert "observe" in result.recommended_destination.lower()


class TestDegradedInput:
    """Tests for handling missing/incomplete data."""

    def test_no_scales_still_evaluates(self, engine: TriageEngine, minimal_case: TriageCase):
        """Engine should produce a result even with no scale data."""
        result = engine.evaluate(minimal_case)
        assert isinstance(result, TriageResult)
        assert result.scale_used == "none"
        assert result.stroke_suspected is False

    def test_no_scales_has_warnings(self, engine: TriageEngine, minimal_case: TriageCase):
        """Missing scales should generate warnings."""
        result = engine.evaluate(minimal_case)
        assert len(result.warnings) > 0
        assert any("scale" in w.lower() or "judgement" in w.lower() for w in result.warnings)

    def test_missing_data_lowers_confidence(self, engine: TriageEngine, minimal_case: TriageCase):
        """Missing data should lower confidence score."""
        result = engine.evaluate(minimal_case)
        assert result.confidence < 0.5
        assert result.confidence_level == "low"

    def test_complete_data_has_high_confidence(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """Complete data should give high confidence."""
        result = engine.evaluate(race_positive_case)
        assert result.confidence >= 0.6
        assert result.confidence_level in ("high", "medium")

    def test_missing_data_tracked(self, engine: TriageEngine, minimal_case: TriageCase):
        """Missing critical data should be listed."""
        result = engine.evaluate(minimal_case)
        assert len(result.missing_data) > 0
        missing_text = " ".join(result.missing_data).lower()
        assert "age" in missing_text
        assert "blood pressure" in missing_text


class TestThrombolyticRecommendation:
    """Tests for thrombolytic treatment guidance."""

    def test_within_window_recommends_tenecteplase(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """Within treatment window should recommend tenecteplase (AHA/ASA 2026)."""
        result = engine.evaluate(race_positive_case)
        assert result.thrombolytic_recommendation is not None
        assert "tenecteplase" in result.thrombolytic_recommendation.lower()

    def test_on_blood_thinners_warns(self, engine: TriageEngine, lams_positive_case: TriageCase):
        """On anticoagulation should warn about contraindication."""
        result = engine.evaluate(lams_positive_case)
        assert result.thrombolytic_recommendation is not None
        assert "contraindicated" in result.thrombolytic_recommendation.lower()

    def test_no_stroke_no_thrombolytic(self, engine: TriageEngine, minimal_case: TriageCase):
        """No stroke suspected -> no thrombolytic recommendation."""
        result = engine.evaluate(minimal_case)
        assert result.thrombolytic_recommendation is None


class TestPreNotification:
    """Tests for pre-notification message generation."""

    def test_stroke_generates_notification(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """Suspected stroke should generate a pre-notification."""
        result = engine.evaluate(race_positive_case)
        assert result.pre_notification is not None
        assert "STROKE ALERT" in result.pre_notification

    def test_notification_includes_scale_score(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """Pre-notification should include the scale name and score."""
        result = engine.evaluate(race_positive_case)
        assert "RACE" in result.pre_notification
        assert "6" in result.pre_notification

    def test_notification_includes_lvo_flag(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """Pre-notification should flag LVO suspicion."""
        result = engine.evaluate(race_positive_case)
        assert "LVO" in result.pre_notification

    def test_no_stroke_no_notification(self, engine: TriageEngine, minimal_case: TriageCase):
        """No stroke -> no pre-notification."""
        result = engine.evaluate(minimal_case)
        assert result.pre_notification is None


class TestImmediateActions:
    """Tests for immediate clinical action generation."""

    def test_stroke_generates_actions(self, engine: TriageEngine, race_positive_case: TriageCase):
        """Suspected stroke should generate a list of actions."""
        result = engine.evaluate(race_positive_case)
        assert len(result.immediate_actions) > 0

    def test_actions_include_npo(self, engine: TriageEngine, race_positive_case: TriageCase):
        """Actions should include NPO (nil per os)."""
        result = engine.evaluate(race_positive_case)
        actions_text = " ".join(result.immediate_actions).lower()
        assert "npo" in actions_text

    def test_high_bp_flagged(self, engine: TriageEngine):
        """Very high BP should be flagged in actions."""
        case = TriageCase(
            race=RACEAssessment(
                facial_palsy=2, arm_motor=2, leg_motor=1, gaze_deviation=1, aphasia_agnosia=0
            ),
            symptom_onset=datetime.now() - timedelta(hours=1),
            sbp_mmhg=230,
        )
        result = engine.evaluate(case)
        actions_text = " ".join(result.immediate_actions).lower()
        assert "sbp" in actions_text or "bp" in actions_text

    def test_emergent_includes_rapid_transport(
        self, engine: TriageEngine, race_positive_case: TriageCase
    ):
        """EMERGENT urgency should include rapid transport directive."""
        result = engine.evaluate(race_positive_case)
        actions_text = " ".join(result.immediate_actions).lower()
        assert "rapid" in actions_text or "emergent" in actions_text


class TestEngineVersion:
    """Tests for engine metadata."""

    def test_result_includes_version(self, engine: TriageEngine, race_positive_case: TriageCase):
        """Result should include engine version."""
        result = engine.evaluate(race_positive_case)
        assert result.engine_version is not None
        assert result.engine_version == "0.1.0"

    def test_result_includes_case_id(self, engine: TriageEngine, race_positive_case: TriageCase):
        """Result should include the case_id."""
        result = engine.evaluate(race_positive_case)
        assert result.case_id == race_positive_case.case_id
