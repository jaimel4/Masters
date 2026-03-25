"""Tests for clinical outcome prediction scores and recovery trajectory.

Covers:
  - ASTRAL score computation (boundary values, all components)
  - DRAGON score computation (tPA-specific)
  - THRIVE score computation (EVT-specific)
  - PLAN score computation (mortality)
  - Trajectory class assignment
  - Exponential recovery curve
  - Outcome prediction integration
  - Feature extraction and edge cases
"""

import pytest

from stroke_engine.core.models import (
    FollowUpAssessment,
    OutcomePrediction,
    TrajectoryClass,
)
from stroke_engine.decision.followup import FollowUpEngine, predict_outcome


@pytest.fixture
def engine():
    return FollowUpEngine()


def _make_assessment(**kwargs):
    """Helper to create a FollowUpAssessment with sensible defaults."""
    defaults = {
        "patient_id": "P001",
        "days_post_stroke": 30,
        "mrs_score": 2,
    }
    defaults.update(kwargs)
    return FollowUpAssessment(**defaults)


# ==================== ASTRAL Score ====================


class TestASTRALScore:
    def test_young_mild_fast_alert(self, engine):
        """Young patient, NIHSS 2, fast admission, alert → low score."""
        score = engine.compute_astral(age=40, nihss=2, onset_to_admission_hours=1.0)
        # age=40//5=8, nihss=2, time=0, visual=0, glucose=None, consciousness=0
        assert score == 10

    def test_old_severe_late_unconscious(self, engine):
        """Old patient, severe NIHSS, late, unconscious → high score."""
        score = engine.compute_astral(
            age=85,
            nihss=30,
            onset_to_admission_hours=24,
            visual_field_deficit=True,
            glucose_mmol=20.0,
            consciousness="unconscious",
        )
        # age=85//5=17→capped 14, nihss=30→capped 24, time=3, visual=2,
        # glucose=20*18=360→3, consciousness=3
        assert score == 14 + 24 + 3 + 2 + 3 + 3
        assert score == 49

    def test_age_component_capped_at_14(self, engine):
        """Age component should cap at 14 points."""
        score = engine.compute_astral(age=100, nihss=0, onset_to_admission_hours=1.0)
        # 100//5=20 → capped at 14
        assert score == 14

    def test_nihss_component_capped_at_24(self, engine):
        """NIHSS component should cap at 24 points."""
        score = engine.compute_astral(age=25, nihss=42, onset_to_admission_hours=1.0)
        # age=25//5=5, nihss=42→capped 24
        assert score == 29

    def test_time_bands(self, engine):
        """Test all four time-to-admission bands."""
        base = {"age": 50, "nihss": 0}
        assert engine.compute_astral(**base, onset_to_admission_hours=2.0) == 10  # ≤3h → 0
        assert engine.compute_astral(**base, onset_to_admission_hours=5.0) == 11  # ≤6h → 1
        assert engine.compute_astral(**base, onset_to_admission_hours=10.0) == 12  # ≤12h → 2
        assert engine.compute_astral(**base, onset_to_admission_hours=24.0) == 13  # >12h → 3

    def test_visual_field_deficit(self, engine):
        """Visual field deficit adds 2 points."""
        base_score = engine.compute_astral(age=50, nihss=0, onset_to_admission_hours=1.0)
        with_visual = engine.compute_astral(
            age=50, nihss=0, onset_to_admission_hours=1.0, visual_field_deficit=True
        )
        assert with_visual == base_score + 2

    def test_glucose_bands(self, engine):
        """Test glucose scoring bands."""
        base = {"age": 50, "nihss": 0, "onset_to_admission_hours": 1.0}
        # Normal glucose (< 131 mg/dL = 7.28 mmol/L)
        assert engine.compute_astral(**base, glucose_mmol=6.0) == 10  # 108 mg/dL → 0
        # Mildly elevated (131-175 mg/dL = 7.28-9.72 mmol/L)
        assert engine.compute_astral(**base, glucose_mmol=8.0) == 11  # 144 mg/dL → 1
        # Elevated (175-250 mg/dL = 9.72-13.89 mmol/L)
        assert engine.compute_astral(**base, glucose_mmol=12.0) == 12  # 216 mg/dL → 2
        # Very high (>250 mg/dL = >13.89 mmol/L)
        assert engine.compute_astral(**base, glucose_mmol=16.0) == 13  # 288 mg/dL → 3

    def test_consciousness_levels(self, engine):
        """Test all consciousness levels."""
        base = {"age": 50, "nihss": 0, "onset_to_admission_hours": 1.0}
        assert engine.compute_astral(**base, consciousness="alert") == 10  # +0
        assert engine.compute_astral(**base, consciousness="drowsy") == 11  # +1
        assert engine.compute_astral(**base, consciousness="unconscious") == 13  # +3

    def test_minimum_score(self, engine):
        """Minimum possible ASTRAL score is 0."""
        score = engine.compute_astral(age=0, nihss=0, onset_to_admission_hours=1.0)
        assert score == 0

    def test_glucose_none_skipped(self, engine):
        """If glucose is None, glucose component should be 0."""
        score_no_glucose = engine.compute_astral(
            age=50, nihss=0, onset_to_admission_hours=1.0, glucose_mmol=None
        )
        score_normal_glucose = engine.compute_astral(
            age=50, nihss=0, onset_to_admission_hours=1.0, glucose_mmol=5.0
        )
        assert score_no_glucose == score_normal_glucose


# ==================== DRAGON Score ====================


class TestDRAGONScore:
    def test_minimum_score(self, engine):
        """Minimum DRAGON score = 0."""
        score = engine.compute_dragon(
            dense_artery_sign=False,
            mrs_baseline=0,
            age=50,
            glucose_mmol=5.0,
            onset_to_treatment_minutes=120,
            nihss=3,
        )
        assert score == 0

    def test_maximum_score(self, engine):
        """Maximum DRAGON score = 10."""
        score = engine.compute_dragon(
            dense_artery_sign=True,  # +2
            mrs_baseline=2,  # +1
            age=85,  # +2
            glucose_mmol=12.0,  # +1 (>8)
            onset_to_treatment_minutes=60,  # +1 (≤90)
            nihss=20,  # +3 (≥15)
        )
        assert score == 10

    def test_dense_artery_sign(self, engine):
        """Dense artery sign adds 2 points."""
        base = engine.compute_dragon(age=50, nihss=3)
        with_das = engine.compute_dragon(dense_artery_sign=True, age=50, nihss=3)
        assert with_das == base + 2

    def test_pre_stroke_mrs(self, engine):
        """Pre-stroke mRS > 1 adds 1 point."""
        base = engine.compute_dragon(age=50, nihss=3, mrs_baseline=0)
        with_mrs = engine.compute_dragon(age=50, nihss=3, mrs_baseline=2)
        assert with_mrs == base + 1
        # mRS=1 should not add points
        mrs_1 = engine.compute_dragon(age=50, nihss=3, mrs_baseline=1)
        assert mrs_1 == base

    def test_age_bands(self, engine):
        """Test age scoring: <65=0, 65-79=1, ≥80=2."""
        base = {"nihss": 3}
        assert engine.compute_dragon(age=50, **base) == 0
        assert engine.compute_dragon(age=65, **base) == 1
        assert engine.compute_dragon(age=79, **base) == 1
        assert engine.compute_dragon(age=80, **base) == 2

    def test_glucose_threshold(self, engine):
        """Glucose > 8 mmol/L adds 1 point."""
        base = engine.compute_dragon(age=50, nihss=3, glucose_mmol=7.0)
        high_glucose = engine.compute_dragon(age=50, nihss=3, glucose_mmol=9.0)
        assert high_glucose == base + 1

    def test_early_treatment(self, engine):
        """Onset-to-treatment ≤ 90 minutes adds 1 point."""
        late = engine.compute_dragon(age=50, nihss=3, onset_to_treatment_minutes=120)
        early = engine.compute_dragon(age=50, nihss=3, onset_to_treatment_minutes=60)
        assert early == late + 1

    def test_nihss_bands(self, engine):
        """Test NIHSS scoring: <5=0, 5-9=1, 10-14=2, ≥15=3."""
        base = {"age": 50}
        assert engine.compute_dragon(nihss=3, **base) == 0
        assert engine.compute_dragon(nihss=7, **base) == 1
        assert engine.compute_dragon(nihss=12, **base) == 2
        assert engine.compute_dragon(nihss=20, **base) == 3


# ==================== THRIVE Score ====================


class TestTHRIVEScore:
    def test_minimum_score(self, engine):
        """Minimum THRIVE score = 0."""
        score = engine.compute_thrive(age=50, nihss=5)
        assert score == 0

    def test_maximum_score(self, engine):
        """Maximum THRIVE score = 9."""
        score = engine.compute_thrive(
            age=85, nihss=25, hypertension=True, diabetes=True, atrial_fibrillation=True
        )
        # NIHSS≥21→4, age≥80→2, HTN→1, DM→1, AF→1 = 9
        assert score == 9

    def test_nihss_bands(self, engine):
        """Test NIHSS scoring: <11=0, 11-15=2, 16-20=3, ≥21=4."""
        base = {"age": 50}
        assert engine.compute_thrive(nihss=8, **base) == 0
        assert engine.compute_thrive(nihss=12, **base) == 2
        assert engine.compute_thrive(nihss=18, **base) == 3
        assert engine.compute_thrive(nihss=25, **base) == 4

    def test_age_bands(self, engine):
        """Test age scoring: <60=0, 60-79=1, ≥80=2."""
        base = {"nihss": 5}
        assert engine.compute_thrive(age=50, **base) == 0
        assert engine.compute_thrive(age=65, **base) == 1
        assert engine.compute_thrive(age=85, **base) == 2

    def test_comorbidities(self, engine):
        """Each comorbidity adds 1 point."""
        base = {"age": 50, "nihss": 5}
        assert engine.compute_thrive(**base) == 0
        assert engine.compute_thrive(**base, hypertension=True) == 1
        assert engine.compute_thrive(**base, diabetes=True) == 1
        assert engine.compute_thrive(**base, atrial_fibrillation=True) == 1
        assert (
            engine.compute_thrive(
                **base, hypertension=True, diabetes=True, atrial_fibrillation=True
            )
            == 3
        )


# ==================== PLAN Score ====================


class TestPLANScore:
    def test_minimum_score(self, engine):
        """Minimum PLAN score = 0."""
        score = engine.compute_plan(mrs_baseline=0, consciousness="alert", age=50, nihss=3)
        assert score == 0

    def test_maximum_score(self, engine):
        """Maximum PLAN score = 11."""
        score = engine.compute_plan(mrs_baseline=4, consciousness="unconscious", age=90, nihss=25)
        # pre-mRS≥3→2, unconscious→2, age≥85→3, NIHSS≥20→4 = 11
        assert score == 11

    def test_pre_stroke_mrs(self, engine):
        """Pre-stroke mRS: 0→0, 1-2→1, ≥3→2."""
        base = {"consciousness": "alert", "age": 50, "nihss": 3}
        assert engine.compute_plan(mrs_baseline=0, **base) == 0
        assert engine.compute_plan(mrs_baseline=1, **base) == 1
        assert engine.compute_plan(mrs_baseline=2, **base) == 1
        assert engine.compute_plan(mrs_baseline=3, **base) == 2
        assert engine.compute_plan(mrs_baseline=5, **base) == 2

    def test_consciousness(self, engine):
        """Consciousness: alert→0, drowsy→1, unconscious→2."""
        base = {"mrs_baseline": 0, "age": 50, "nihss": 3}
        assert engine.compute_plan(consciousness="alert", **base) == 0
        assert engine.compute_plan(consciousness="drowsy", **base) == 1
        assert engine.compute_plan(consciousness="unconscious", **base) == 2

    def test_age_bands(self, engine):
        """Age: <65→0, 65-74→1, 75-84→2, ≥85→3."""
        base = {"mrs_baseline": 0, "consciousness": "alert", "nihss": 3}
        assert engine.compute_plan(age=50, **base) == 0
        assert engine.compute_plan(age=65, **base) == 1
        assert engine.compute_plan(age=75, **base) == 2
        assert engine.compute_plan(age=85, **base) == 3

    def test_nihss_bands(self, engine):
        """NIHSS: <5→0, 5-9→1, 10-14→2, 15-19→3, ≥20→4."""
        base = {"mrs_baseline": 0, "consciousness": "alert", "age": 50}
        assert engine.compute_plan(nihss=3, **base) == 0
        assert engine.compute_plan(nihss=7, **base) == 1
        assert engine.compute_plan(nihss=12, **base) == 2
        assert engine.compute_plan(nihss=17, **base) == 3
        assert engine.compute_plan(nihss=25, **base) == 4


# ==================== Trajectory Class ====================


class TestTrajectoryClass:
    def test_mild_young_fast_recovery(self, engine):
        """NIHSS ≤ 5, age < 70 → fast recovery."""
        result = engine.predict_recovery_trajectory(mrs_baseline=2, nihss=4, age=55)
        assert result == TrajectoryClass.FAST_RECOVERY

    def test_mild_old_moderate_plateau(self, engine):
        """NIHSS ≤ 5, age ≥ 70 → moderate plateau."""
        result = engine.predict_recovery_trajectory(mrs_baseline=2, nihss=4, age=75)
        assert result == TrajectoryClass.MODERATE_PLATEAU

    def test_moderate_young_moderate_plateau(self, engine):
        """NIHSS 6-15, age < 75 → moderate plateau."""
        result = engine.predict_recovery_trajectory(mrs_baseline=3, nihss=10, age=60)
        assert result == TrajectoryClass.MODERATE_PLATEAU

    def test_moderate_old_minimal(self, engine):
        """NIHSS 6-15, age ≥ 75 → minimal improvement."""
        result = engine.predict_recovery_trajectory(mrs_baseline=3, nihss=10, age=80)
        assert result == TrajectoryClass.MINIMAL_IMPROVEMENT

    def test_severe_old_decline(self, engine):
        """NIHSS > 15, age ≥ 75 → decline."""
        result = engine.predict_recovery_trajectory(mrs_baseline=5, nihss=20, age=80)
        assert result == TrajectoryClass.DECLINE

    def test_severe_middle_minimal(self, engine):
        """NIHSS > 15, age 65-74 → minimal improvement."""
        result = engine.predict_recovery_trajectory(mrs_baseline=5, nihss=20, age=70)
        assert result == TrajectoryClass.MINIMAL_IMPROVEMENT

    def test_dead_patient_decline(self, engine):
        """mRS 6 (dead) → decline."""
        result = engine.predict_recovery_trajectory(mrs_baseline=6, nihss=0, age=50)
        assert result == TrajectoryClass.DECLINE

    def test_no_nihss_uses_mrs_proxy(self, engine):
        """Without NIHSS, uses mRS × 5 as severity proxy."""
        # mrs=1 → severity=5, age=50 → fast recovery
        result = engine.predict_recovery_trajectory(mrs_baseline=1, nihss=None, age=50)
        assert result == TrajectoryClass.FAST_RECOVERY

    def test_no_age_defaults_65(self, engine):
        """Without age, defaults to 65."""
        # nihss=4, age=65 → fast recovery (since 65 < 70)
        result = engine.predict_recovery_trajectory(mrs_baseline=2, nihss=4, age=None)
        assert result == TrajectoryClass.FAST_RECOVERY


# ==================== Exponential Recovery Model ====================


class TestExponentialRecovery:
    def test_fast_recovery_mrs_decreases(self, engine):
        """Fast recovery: mRS should decrease substantially by day 90."""
        mrs_90, tau = engine.predict_mrs_at_time(mrs_baseline=4, days=90, nihss=3, age=55)
        assert mrs_90 < 4  # Should improve
        assert tau == 30.0  # Fast recovery tau

    def test_decline_mrs_increases(self, engine):
        """Decline trajectory: mRS should not decrease."""
        mrs_90, tau = engine.predict_mrs_at_time(mrs_baseline=5, days=90, nihss=25, age=80)
        assert mrs_90 >= 5  # Should not improve

    def test_day_0_equals_baseline(self, engine):
        """At day 0, predicted mRS should equal baseline."""
        mrs_0, _ = engine.predict_mrs_at_time(mrs_baseline=3, days=0, nihss=3, age=55)
        assert mrs_0 == 3

    def test_day_365_approaches_final(self, engine):
        """At day 365, fast recovery should approach final mRS."""
        mrs_365, tau = engine.predict_mrs_at_time(mrs_baseline=4, days=365, nihss=3, age=55)
        # Fast recovery: mrs_final = max(0, 4-3) = 1, tau=30
        # At 365 days: e^(-365/30) ≈ 0, so should be near 1
        assert mrs_365 <= 2

    def test_mrs_clamped_0_to_6(self, engine):
        """Predicted mRS must be in 0-6 range."""
        mrs, _ = engine.predict_mrs_at_time(mrs_baseline=0, days=90, nihss=1, age=40)
        assert 0 <= mrs <= 6

    def test_moderate_plateau_slower(self, engine):
        """Moderate plateau should have longer tau than fast recovery."""
        _, tau_fast = engine.predict_mrs_at_time(mrs_baseline=3, days=90, nihss=3, age=55)
        _, tau_moderate = engine.predict_mrs_at_time(mrs_baseline=3, days=90, nihss=10, age=60)
        assert tau_moderate > tau_fast

    def test_recovery_monotonic(self, engine):
        """For non-decline trajectories, mRS should not increase over time."""
        prev_mrs = 4
        for days in [30, 60, 90, 180, 365]:
            mrs, _ = engine.predict_mrs_at_time(mrs_baseline=4, days=days, nihss=3, age=55)
            assert mrs <= prev_mrs
            prev_mrs = mrs


# ==================== Outcome Prediction Integration ====================


class TestOutcomePrediction:
    def test_all_scores_with_full_data(self, engine):
        """With full data, all 4 scores should be computed."""
        assessment = _make_assessment(mrs_score=3, nihss_score=12)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=12,
            age=70,
            consciousness="alert",
            onset_to_admission_hours=2.0,
            glucose_mmol=7.0,
            onset_to_treatment_minutes=120,
            mrs_baseline=1,
            hypertension=True,
        )
        assert "ASTRAL" in result.scores_computed
        assert "DRAGON" in result.scores_computed
        assert "THRIVE" in result.scores_computed
        assert "PLAN" in result.scores_computed
        assert result.astral_score is not None
        assert result.dragon_score is not None
        assert result.thrive_score is not None
        assert result.plan_score is not None

    def test_missing_onset_time_skips_astral(self, engine):
        """Without onset-to-admission time, ASTRAL should be unavailable."""
        assessment = _make_assessment(mrs_score=3, nihss_score=12)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=12,
            age=70,
        )
        assert "ASTRAL" not in result.scores_computed
        assert "ASTRAL" in result.scores_unavailable
        assert "onset-to-admission time" in result.scores_unavailable["ASTRAL"]

    def test_missing_nihss_skips_all_scores(self, engine):
        """Without NIHSS, no clinical scores can be computed."""
        assessment = _make_assessment(mrs_score=3, nihss_score=None)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=None,
            age=None,
        )
        assert len(result.scores_computed) == 0
        assert "ASTRAL" in result.scores_unavailable
        assert "DRAGON" in result.scores_unavailable
        assert "THRIVE" in result.scores_unavailable
        assert "PLAN" in result.scores_unavailable

    def test_trajectory_always_computed(self, engine):
        """Trajectory should be computed even without clinical scores."""
        assessment = _make_assessment(mrs_score=3)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=None,
            age=None,
        )
        assert result.predicted_trajectory is not None
        assert result.predicted_mrs_90d is not None
        assert result.predicted_mrs_365d is not None
        assert result.recovery_time_constant_days is not None

    def test_astral_probability_range(self, engine):
        """ASTRAL probability should be 0-100%."""
        assessment = _make_assessment(mrs_score=3, nihss_score=15)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=15,
            age=70,
            onset_to_admission_hours=3.0,
        )
        assert result.astral_poor_outcome_pct is not None
        assert 0 <= result.astral_poor_outcome_pct <= 100

    def test_dragon_probability_range(self, engine):
        """DRAGON probability should be 0-100%."""
        assessment = _make_assessment(mrs_score=3)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=15,
            age=70,
            onset_to_treatment_minutes=120,
        )
        assert result.dragon_poor_outcome_pct is not None
        assert 0 <= result.dragon_poor_outcome_pct <= 100

    def test_plan_mortality_range(self, engine):
        """PLAN mortality should be 0-100%."""
        assessment = _make_assessment(mrs_score=3)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=15,
            age=70,
        )
        assert result.plan_mortality_pct is not None
        assert 0 <= result.plan_mortality_pct <= 100

    def test_calibration_note_present(self, engine):
        """Calibration note should always be present."""
        assessment = _make_assessment(mrs_score=2)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=5,
            age=60,
        )
        assert "calibration" in result.calibration_note.lower()

    def test_uses_assessment_nihss_as_fallback(self, engine):
        """If nihss kwarg is None, should use assessment.nihss_score."""
        assessment = _make_assessment(mrs_score=2, nihss_score=8)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=None,
            age=60,
            onset_to_admission_hours=2.0,
            onset_to_treatment_minutes=120,
        )
        # Should compute scores using assessment.nihss_score=8
        assert "THRIVE" in result.scores_computed
        assert "PLAN" in result.scores_computed

    def test_outcome_prediction_is_pydantic_model(self, engine):
        """OutcomePrediction should be a valid Pydantic model."""
        assessment = _make_assessment(mrs_score=3)
        result = engine.compute_outcome_prediction(
            assessment=assessment,
            nihss=10,
            age=65,
        )
        assert isinstance(result, OutcomePrediction)
        # Should be serializable
        data = result.model_dump()
        assert "predicted_trajectory" in data
        assert "scores_computed" in data


# ==================== Convenience Function ====================


class TestConvenienceFunction:
    def test_predict_outcome_function(self):
        """Module-level predict_outcome function should work."""
        assessment = _make_assessment(mrs_score=2, nihss_score=8)
        result = predict_outcome(
            assessment=assessment,
            nihss=8,
            age=65,
            onset_to_admission_hours=2.0,
        )
        assert isinstance(result, OutcomePrediction)
        assert "ASTRAL" in result.scores_computed


# ==================== Edge Cases ====================


class TestEdgeCases:
    def test_age_0_astral(self, engine):
        """Age 0 should give 0 age points in ASTRAL."""
        score = engine.compute_astral(age=0, nihss=0, onset_to_admission_hours=1.0)
        assert score == 0

    def test_nihss_0_all_scores(self, engine):
        """NIHSS 0 should work for all scores."""
        assert engine.compute_astral(age=50, nihss=0, onset_to_admission_hours=1.0) >= 0
        assert engine.compute_dragon(age=50, nihss=0) >= 0
        assert engine.compute_thrive(age=50, nihss=0) >= 0
        assert engine.compute_plan(age=50, nihss=0) >= 0

    def test_nihss_42_all_scores(self, engine):
        """Maximum NIHSS should work for all scores."""
        assert engine.compute_astral(age=50, nihss=42, onset_to_admission_hours=1.0) >= 0
        assert engine.compute_dragon(age=50, nihss=42) >= 0
        assert engine.compute_thrive(age=50, nihss=42) >= 0
        assert engine.compute_plan(age=50, nihss=42) >= 0

    def test_mrs_6_trajectory(self, engine):
        """mRS 6 should predict decline trajectory."""
        assessment = _make_assessment(mrs_score=6)
        result = engine.compute_outcome_prediction(assessment=assessment, nihss=30, age=80)
        assert result.predicted_trajectory == TrajectoryClass.DECLINE

    def test_mrs_0_trajectory(self, engine):
        """mRS 0 should predict fast recovery (no deficit)."""
        assessment = _make_assessment(mrs_score=0)
        result = engine.compute_outcome_prediction(assessment=assessment, nihss=2, age=50)
        assert result.predicted_trajectory == TrajectoryClass.FAST_RECOVERY

    def test_very_high_glucose(self, engine):
        """Very high glucose should give maximum glucose points."""
        score_high = engine.compute_astral(
            age=50, nihss=0, onset_to_admission_hours=1.0, glucose_mmol=30.0
        )
        score_normal = engine.compute_astral(
            age=50, nihss=0, onset_to_admission_hours=1.0, glucose_mmol=5.0
        )
        assert score_high > score_normal

    def test_consciousness_case_insensitive(self, engine):
        """Consciousness string should be case-insensitive."""
        assert engine.compute_plan(consciousness="ALERT", age=50, nihss=5) == engine.compute_plan(
            consciousness="alert", age=50, nihss=5
        )
        assert engine.compute_plan(consciousness="DROWSY", age=50, nihss=5) == engine.compute_plan(
            consciousness="drowsy", age=50, nihss=5
        )

    def test_somnolent_equals_drowsy(self, engine):
        """'Somnolent' should be treated same as 'drowsy'."""
        assert engine.compute_astral(
            age=50, nihss=0, onset_to_admission_hours=1.0, consciousness="somnolent"
        ) == engine.compute_astral(
            age=50, nihss=0, onset_to_admission_hours=1.0, consciousness="drowsy"
        )

    def test_coma_equals_unconscious(self, engine):
        """'Coma' should be treated same as 'unconscious'."""
        assert engine.compute_plan(consciousness="coma", age=50, nihss=5) == engine.compute_plan(
            consciousness="unconscious", age=50, nihss=5
        )
