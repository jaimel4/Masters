"""Tests for the post-stroke follow-up engine.

Covers:
  - mRS classification and trajectory detection
  - NIHSS severity classification
  - Barthel Index dependency levels
  - Depression screening (PHQ-9 thresholds)
  - Cognitive screening (MoCA thresholds)
  - Falls risk (Berg Balance thresholds)
  - Dysphagia screening
  - Secondary prevention compliance
  - Medication compliance classification
  - Follow-up scheduling
  - Comprehensive evaluate()
  - Edge cases
"""

import pytest

from stroke_engine.core.models import (
    FollowUpAssessment,
    FunctionalTrajectory,
    MedicationCompliance,
    MRSCategory,
    NIHSSSeverity,
)
from stroke_engine.decision.followup import FollowUpEngine, evaluate_followup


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


# ==================== mRS Classification ====================


class TestMRSClassification:
    def test_mrs_0_no_symptoms(self, engine):
        assert engine.classify_mrs(0) == MRSCategory.NO_SYMPTOMS

    def test_mrs_1_independent(self, engine):
        assert engine.classify_mrs(1) == MRSCategory.INDEPENDENT

    def test_mrs_2_independent(self, engine):
        assert engine.classify_mrs(2) == MRSCategory.INDEPENDENT

    def test_mrs_3_dependent_walking(self, engine):
        assert engine.classify_mrs(3) == MRSCategory.DEPENDENT_WALKING

    def test_mrs_4_dependent_severe(self, engine):
        assert engine.classify_mrs(4) == MRSCategory.DEPENDENT_SEVERE

    def test_mrs_5_dependent_severe(self, engine):
        assert engine.classify_mrs(5) == MRSCategory.DEPENDENT_SEVERE

    def test_mrs_6_dead(self, engine):
        assert engine.classify_mrs(6) == MRSCategory.DEAD


# ==================== NIHSS Severity ====================


class TestNIHSSSeverity:
    def test_nihss_0_none(self, engine):
        assert engine.classify_nihss(0) == NIHSSSeverity.NONE

    def test_nihss_3_minor(self, engine):
        assert engine.classify_nihss(3) == NIHSSSeverity.MINOR

    def test_nihss_10_moderate(self, engine):
        assert engine.classify_nihss(10) == NIHSSSeverity.MODERATE

    def test_nihss_18_moderate_severe(self, engine):
        assert engine.classify_nihss(18) == NIHSSSeverity.MODERATE_SEVERE

    def test_nihss_30_severe(self, engine):
        assert engine.classify_nihss(30) == NIHSSSeverity.SEVERE

    def test_nihss_boundary_4_minor(self, engine):
        assert engine.classify_nihss(4) == NIHSSSeverity.MINOR

    def test_nihss_boundary_5_moderate(self, engine):
        assert engine.classify_nihss(5) == NIHSSSeverity.MODERATE


# ==================== Barthel Index ====================


class TestBarthelClassification:
    def test_barthel_0_total(self, engine):
        assert engine.classify_barthel(0) == "total_dependence"

    def test_barthel_50_severe(self, engine):
        assert engine.classify_barthel(50) == "severe_dependence"

    def test_barthel_75_moderate(self, engine):
        assert engine.classify_barthel(75) == "moderate_dependence"

    def test_barthel_95_slight(self, engine):
        assert engine.classify_barthel(95) == "slight_dependence"

    def test_barthel_100_independent(self, engine):
        assert engine.classify_barthel(100) == "independent"


# ==================== Trajectory Detection ====================


class TestTrajectory:
    def test_no_previous_is_baseline(self, engine):
        result = engine.detect_trajectory(2, [])
        assert result == FunctionalTrajectory.BASELINE

    def test_improving_trajectory(self, engine):
        prev = [_make_assessment(mrs_score=4, days_post_stroke=30)]
        result = engine.detect_trajectory(2, prev)
        assert result == FunctionalTrajectory.IMPROVING

    def test_stable_trajectory(self, engine):
        prev = [_make_assessment(mrs_score=2, days_post_stroke=30)]
        result = engine.detect_trajectory(2, prev)
        assert result == FunctionalTrajectory.STABLE

    def test_worsening_trajectory(self, engine):
        prev = [_make_assessment(mrs_score=1, days_post_stroke=30)]
        result = engine.detect_trajectory(3, prev)
        assert result == FunctionalTrajectory.WORSENING

    def test_uses_most_recent_assessment(self, engine):
        prev = [
            _make_assessment(mrs_score=4, days_post_stroke=30),
            _make_assessment(mrs_score=2, days_post_stroke=90),
        ]
        # Most recent (day 90) has mRS 2; current is 3 → worsening
        result = engine.detect_trajectory(3, prev)
        assert result == FunctionalTrajectory.WORSENING

    def test_improving_from_severe(self, engine):
        prev = [_make_assessment(mrs_score=5, days_post_stroke=30)]
        result = engine.detect_trajectory(3, prev)
        assert result == FunctionalTrajectory.IMPROVING


# ==================== Depression Screening (PHQ-9) ====================


class TestDepressionScreening:
    def test_none_score_no_alert(self, engine):
        assert engine.check_depression(None) is None

    def test_score_5_no_alert(self, engine):
        assert engine.check_depression(5) is None

    def test_score_9_no_alert(self, engine):
        assert engine.check_depression(9) is None

    def test_score_10_moderate(self, engine):
        alert = engine.check_depression(10)
        assert alert is not None
        assert alert.severity == "moderate"
        assert alert.category == "depression"

    def test_score_15_high(self, engine):
        alert = engine.check_depression(15)
        assert alert is not None
        assert alert.severity == "high"

    def test_score_20_critical(self, engine):
        alert = engine.check_depression(20)
        assert alert is not None
        assert alert.severity == "critical"

    def test_score_27_max_critical(self, engine):
        alert = engine.check_depression(27)
        assert alert is not None
        assert alert.severity == "critical"


# ==================== Cognitive Screening (MoCA) ====================


class TestCognitiveScreening:
    def test_none_score_no_alert(self, engine):
        assert engine.check_cognitive(None) is None

    def test_score_26_no_alert(self, engine):
        assert engine.check_cognitive(26) is None

    def test_score_30_no_alert(self, engine):
        assert engine.check_cognitive(30) is None

    def test_score_25_moderate(self, engine):
        alert = engine.check_cognitive(25)
        assert alert is not None
        assert alert.severity == "moderate"
        assert alert.category == "cognitive"

    def test_score_17_high(self, engine):
        alert = engine.check_cognitive(17)
        assert alert is not None
        assert alert.severity == "high"

    def test_score_0_high(self, engine):
        alert = engine.check_cognitive(0)
        assert alert is not None
        assert alert.severity == "high"


# ==================== Falls Risk (Berg Balance) ====================


class TestFallsRisk:
    def test_none_score_no_alert(self, engine):
        assert engine.check_falls_risk(None) is None

    def test_score_56_no_alert(self, engine):
        assert engine.check_falls_risk(56) is None

    def test_score_45_no_alert(self, engine):
        assert engine.check_falls_risk(45) is None

    def test_score_44_moderate(self, engine):
        alert = engine.check_falls_risk(44)
        assert alert is not None
        assert alert.severity == "moderate"
        assert alert.category == "falls"

    def test_score_20_high(self, engine):
        alert = engine.check_falls_risk(20)
        assert alert is not None
        assert alert.severity == "high"

    def test_score_0_high(self, engine):
        alert = engine.check_falls_risk(0)
        assert alert is not None
        assert alert.severity == "high"


# ==================== Dysphagia ====================


class TestDysphagia:
    def test_none_no_alert(self, engine):
        assert engine.check_dysphagia(None) is None

    def test_passed_no_alert(self, engine):
        assert engine.check_dysphagia(True) is None

    def test_failed_alert(self, engine):
        alert = engine.check_dysphagia(False)
        assert alert is not None
        assert alert.severity == "high"
        assert alert.category == "dysphagia"
        assert "NPO" in alert.message


# ==================== Secondary Prevention ====================


class TestSecondaryPrevention:
    def test_no_antithrombotics_alert(self, engine):
        a = _make_assessment(on_anticoagulation=False, on_antiplatelet=False)
        alerts = engine.check_secondary_prevention(a)
        med_alerts = [al for al in alerts if "antithrombotic" in al.message.lower()]
        assert len(med_alerts) == 1

    def test_antiplatelet_ok(self, engine):
        a = _make_assessment(on_antiplatelet=True, on_statin=True, on_antihypertensive=True)
        alerts = engine.check_secondary_prevention(a)
        med_alerts = [al for al in alerts if "antithrombotic" in al.message.lower()]
        assert len(med_alerts) == 0

    def test_anticoagulation_ok(self, engine):
        a = _make_assessment(on_anticoagulation=True, on_statin=True, on_antihypertensive=True)
        alerts = engine.check_secondary_prevention(a)
        med_alerts = [al for al in alerts if "antithrombotic" in al.message.lower()]
        assert len(med_alerts) == 0

    def test_no_statin_alert(self, engine):
        a = _make_assessment(on_antiplatelet=True, on_statin=False)
        alerts = engine.check_secondary_prevention(a)
        statin_alerts = [al for al in alerts if "statin" in al.message.lower()]
        assert len(statin_alerts) == 1

    def test_high_bp_alert(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            bp_systolic=150,
            bp_diastolic=95,
        )
        alerts = engine.check_secondary_prevention(a)
        bp_alerts = [al for al in alerts if al.category == "blood_pressure"]
        assert len(bp_alerts) == 1

    def test_bp_at_target_no_alert(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            bp_systolic=125,
            bp_diastolic=75,
        )
        alerts = engine.check_secondary_prevention(a)
        bp_alerts = [al for al in alerts if al.category == "blood_pressure"]
        assert len(bp_alerts) == 0

    def test_hypertensive_no_treatment_alert(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=False,
            bp_systolic=145,
            bp_diastolic=85,
        )
        alerts = engine.check_secondary_prevention(a)
        hyp_alerts = [
            al
            for al in alerts
            if "hypertensive" in al.message.lower()
            and "not on antihypertensive" in al.message.lower()
        ]
        assert len(hyp_alerts) == 1

    def test_poor_adherence_alert(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            medication_adherence="poor",
        )
        alerts = engine.check_secondary_prevention(a)
        adh_alerts = [al for al in alerts if al.category == "adherence"]
        assert len(adh_alerts) == 1
        assert adh_alerts[0].severity == "high"

    def test_partial_adherence_alert(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            medication_adherence="partial",
        )
        alerts = engine.check_secondary_prevention(a)
        adh_alerts = [al for al in alerts if al.category == "adherence"]
        assert len(adh_alerts) == 1
        assert adh_alerts[0].severity == "moderate"

    def test_good_adherence_no_alert(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            medication_adherence="good",
        )
        alerts = engine.check_secondary_prevention(a)
        adh_alerts = [al for al in alerts if al.category == "adherence"]
        assert len(adh_alerts) == 0


# ==================== Medication Compliance ====================


class TestMedicationCompliance:
    def test_full_compliance(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            medication_adherence="good",
        )
        assert engine.classify_medication_compliance(a) == MedicationCompliance.FULL

    def test_partial_compliance(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=False,
            medication_adherence="partial",
        )
        assert engine.classify_medication_compliance(a) == MedicationCompliance.PARTIAL

    def test_non_compliant_poor_adherence(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            medication_adherence="poor",
        )
        assert engine.classify_medication_compliance(a) == MedicationCompliance.NON_COMPLIANT

    def test_non_compliant_few_meds(self, engine):
        a = _make_assessment(
            on_antiplatelet=True,
            on_statin=False,
            on_antihypertensive=False,
            medication_adherence="good",
        )
        assert engine.classify_medication_compliance(a) == MedicationCompliance.NON_COMPLIANT


# ==================== Scheduling ====================


class TestScheduling:
    def test_next_after_day_0(self, engine):
        tp = engine.get_next_timepoint(0)
        assert tp is not None
        assert tp.days == 30

    def test_next_after_day_30(self, engine):
        tp = engine.get_next_timepoint(30)
        assert tp is not None
        assert tp.days == 90

    def test_next_after_day_90(self, engine):
        tp = engine.get_next_timepoint(90)
        assert tp is not None
        assert tp.days == 365

    def test_no_next_after_day_365(self, engine):
        tp = engine.get_next_timepoint(365)
        assert tp is None

    def test_30_day_assessments(self, engine):
        tp = engine.get_next_timepoint(0)
        assert "mRS" in tp.assessments
        assert "PHQ-9" in tp.assessments

    def test_90_day_assessments(self, engine):
        tp = engine.get_next_timepoint(30)
        assert "MoCA" in tp.assessments
        assert "Barthel Index" in tp.assessments
        assert "Berg Balance" in tp.assessments


# ==================== Comprehensive Evaluate ====================


class TestEvaluate:
    def test_baseline_assessment(self, engine):
        a = _make_assessment(
            mrs_score=2,
            nihss_score=5,
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            medication_adherence="good",
        )
        result = engine.evaluate(a)
        assert result.mrs_category == MRSCategory.INDEPENDENT
        assert result.nihss_severity == NIHSSSeverity.MODERATE
        assert result.trajectory == FunctionalTrajectory.BASELINE
        assert result.medication_compliance == MedicationCompliance.FULL
        assert result.engine_version == "0.1.0"

    def test_worsening_generates_alert(self, engine):
        prev = [_make_assessment(mrs_score=1, days_post_stroke=30)]
        current = _make_assessment(
            mrs_score=4,
            days_post_stroke=90,
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            medication_adherence="good",
        )
        result = engine.evaluate(current, prev)
        assert result.trajectory == FunctionalTrajectory.WORSENING
        traj_alerts = [a for a in result.alerts if a.category == "trajectory"]
        assert len(traj_alerts) == 1

    def test_depression_alert_in_evaluate(self, engine):
        a = _make_assessment(
            phq9_score=15,
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            medication_adherence="good",
        )
        result = engine.evaluate(a)
        dep_alerts = [al for al in result.alerts if al.category == "depression"]
        assert len(dep_alerts) == 1

    def test_multiple_alerts(self, engine):
        a = _make_assessment(
            phq9_score=12,
            moca_score=20,
            berg_balance_score=30,
            swallow_passed=False,
            on_antiplatelet=False,
            on_anticoagulation=False,
            on_statin=False,
            medication_adherence="poor",
        )
        result = engine.evaluate(a)
        assert result.alert_count >= 5
        assert result.high_priority_count >= 2

    def test_healthy_patient_few_alerts(self, engine):
        a = _make_assessment(
            mrs_score=0,
            nihss_score=0,
            barthel_index=100,
            phq9_score=3,
            moca_score=28,
            berg_balance_score=55,
            swallow_passed=True,
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            bp_systolic=120,
            bp_diastolic=75,
            medication_adherence="good",
        )
        result = engine.evaluate(a)
        assert result.mrs_category == MRSCategory.NO_SYMPTOMS
        assert result.trajectory == FunctionalTrajectory.BASELINE
        assert result.alert_count == 0

    def test_next_timepoint_included(self, engine):
        a = _make_assessment(days_post_stroke=30)
        result = engine.evaluate(a)
        assert result.next_timepoint is not None
        assert result.next_timepoint.days == 90

    def test_guidelines_referenced(self, engine):
        a = _make_assessment()
        result = engine.evaluate(a)
        assert len(result.guidelines_referenced) > 0

    def test_nihss_none_handled(self, engine):
        a = _make_assessment(nihss_score=None)
        result = engine.evaluate(a)
        assert result.nihss_severity is None

    def test_barthel_none_handled(self, engine):
        a = _make_assessment(barthel_index=None)
        result = engine.evaluate(a)
        assert result.barthel_level is None


# ==================== Module-Level Function ====================


class TestConvenienceFunction:
    def test_evaluate_followup(self):
        a = _make_assessment(
            mrs_score=1,
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            medication_adherence="good",
        )
        result = evaluate_followup(a)
        assert result.mrs_category == MRSCategory.INDEPENDENT


# ==================== Edge Cases ====================


class TestEdgeCases:
    def test_mrs_0_with_all_meds(self, engine):
        a = _make_assessment(
            mrs_score=0,
            on_antiplatelet=True,
            on_statin=True,
            on_antihypertensive=True,
            medication_adherence="good",
        )
        result = engine.evaluate(a)
        assert result.medication_compliance == MedicationCompliance.FULL
        assert result.mrs_category == MRSCategory.NO_SYMPTOMS

    def test_day_0_assessment(self, engine):
        a = _make_assessment(days_post_stroke=0, mrs_score=5)
        result = engine.evaluate(a)
        assert result.mrs_category == MRSCategory.DEPENDENT_SEVERE
        assert result.next_timepoint.days == 30

    def test_very_late_assessment(self, engine):
        a = _make_assessment(days_post_stroke=730)
        result = engine.evaluate(a)
        assert result.next_timepoint is None

    def test_all_screening_none(self, engine):
        a = _make_assessment(
            phq9_score=None,
            moca_score=None,
            berg_balance_score=None,
            swallow_passed=None,
        )
        result = engine.evaluate(a)
        # Only medication alerts, no screening alerts
        screening_alerts = [
            al
            for al in result.alerts
            if al.category in ("depression", "cognitive", "falls", "dysphagia")
        ]
        assert len(screening_alerts) == 0
