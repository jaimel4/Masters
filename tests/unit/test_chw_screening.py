"""Tests for CHW (Community Health Worker) stroke screening engine.

Covers:
  - Referral tier determination (IMMEDIATE/URGENT/ROUTINE/SAFETY_NET)
  - FAST assessment integration
  - Mimic detection (hypoglycaemia, seizure, Bell's palsy, migraine)
  - BP and glucose classification
  - Consent handling
  - Handover summary generation
  - Edge cases and boundary conditions
"""

import pytest

from stroke_engine.core.models import (
    CHWReferralTier,
    CHWScreeningCase,
    CHWScreeningResult,
    FASTAssessment,
)
from stroke_engine.decision.chw_screening import CHWScreeningEngine, evaluate_chw_screening

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine():
    return CHWScreeningEngine()


def _make_case(**kwargs) -> CHWScreeningCase:
    """Helper to create a CHWScreeningCase with sensible defaults."""
    defaults = {
        "patient_age": 65,
        "patient_sex": "male",
        "patient_consent_given": True,
    }
    defaults.update(kwargs)
    return CHWScreeningCase(**defaults)


def _fast(face=None, arm=None, speech=None) -> FASTAssessment:
    """Shorthand for FASTAssessment."""
    return FASTAssessment(
        face_droop=face,
        arm_weakness=arm,
        speech_difficulty=speech,
    )


# ===========================================================================
# IMMEDIATE tier tests
# ===========================================================================


class TestImmediateTier:
    """FAST+ within treatment window (≤6h) → IMMEDIATE."""

    def test_fast_positive_within_6h(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE
        assert result.fast_positive is True

    def test_fast_single_component_positive_within_window(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=True, speech=False),
            symptom_onset_known=True,
            hours_since_onset=5.5,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE

    def test_immediate_at_exactly_6h(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=True),
            symptom_onset_known=True,
            hours_since_onset=6.0,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE

    def test_immediate_action_mentions_ambulance(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=True),
            symptom_onset_known=True,
            hours_since_onset=1.0,
        )
        result = engine.evaluate(case)
        assert "ambulance" in result.action_required.lower()
        assert result.time_frame == "Within 1 hour"


# ===========================================================================
# URGENT tier tests
# ===========================================================================


class TestUrgentTier:
    """FAST+ outside treatment window, unknown onset, or hypertensive crisis."""

    def test_fast_positive_6_to_24h(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=True),
            symptom_onset_known=True,
            hours_since_onset=12.0,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT

    def test_fast_positive_unknown_onset(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=False),
            symptom_onset_known=False,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT
        assert any("onset time unknown" in w.lower() for w in result.warnings)

    def test_fast_positive_beyond_24h(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=48.0,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT

    def test_hypertensive_crisis_fast_negative(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            sbp_mmhg=200,
            dbp_mmhg=120,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT
        assert result.bp_category == "crisis"

    def test_hypertensive_crisis_sbp_only(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            sbp_mmhg=185,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT

    def test_hypertensive_crisis_dbp_only(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            dbp_mmhg=115,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT

    def test_urgent_facility_instruction_mentions_fast(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=False),
            symptom_onset_known=True,
            hours_since_onset=10.0,
        )
        result = engine.evaluate(case)
        assert "FAST-positive" in result.facility_instruction


# ===========================================================================
# ROUTINE tier tests
# ===========================================================================


class TestRoutineTier:
    """Recurrent TIA-like episodes → ROUTINE."""

    def test_recurrent_tia_episodes(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            similar_episodes_past=True,
            episodes_in_last_month=3,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.ROUTINE

    def test_single_prior_episode(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            similar_episodes_past=True,
            episodes_in_last_month=1,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.ROUTINE

    def test_prior_episodes_no_count(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            similar_episodes_past=True,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.ROUTINE

    def test_routine_time_frame(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            similar_episodes_past=True,
            episodes_in_last_month=4,
        )
        result = engine.evaluate(case)
        assert "7 days" in result.time_frame

    def test_routine_mentions_tia(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            similar_episodes_past=True,
            episodes_in_last_month=2,
        )
        result = engine.evaluate(case)
        assert "TIA" in result.facility_instruction


# ===========================================================================
# SAFETY_NET tier tests
# ===========================================================================


class TestSafetyNetTier:
    """Uncertain or incomplete presentations → SAFETY_NET."""

    def test_fast_negative_no_other_flags(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.SAFETY_NET

    def test_no_fast_components_assessed(self, engine):
        case = _make_case(
            fast=FASTAssessment(),  # all None
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.SAFETY_NET
        assert any("no fast components" in w.lower() for w in result.warnings)

    def test_safety_net_time_frame(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
        )
        result = engine.evaluate(case)
        assert "48 hours" in result.time_frame


# ===========================================================================
# Mimic detection tests
# ===========================================================================


class TestMimicDetection:
    """Stroke mimic flags for CHW."""

    def test_hypoglycaemia_detected(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
            blood_glucose_mmol=2.5,
        )
        result = engine.evaluate(case)
        assert result.mimic_suspected is True
        hypo = [f for f in result.mimic_flags if f.condition == "Hypoglycaemia"]
        assert len(hypo) == 1
        assert hypo[0].detected is True

    def test_hypoglycaemia_overrides_immediate_to_urgent(self, engine):
        """Hypoglycaemia + FAST+ within window → URGENT (treat glucose first)."""
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
            blood_glucose_mmol=2.0,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT
        assert any("glucose" in w.lower() for w in result.warnings)

    def test_normal_glucose_no_mimic(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            blood_glucose_mmol=5.5,
        )
        result = engine.evaluate(case)
        hypo = [f for f in result.mimic_flags if f.condition == "Hypoglycaemia"]
        assert len(hypo) == 1
        assert hypo[0].detected is False

    def test_seizure_history_flagged(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=3.0,
            history_seizures=True,
        )
        result = engine.evaluate(case)
        assert result.mimic_suspected is True
        seizure = [f for f in result.mimic_flags if f.condition == "Seizure history"]
        assert len(seizure) == 1
        assert seizure[0].detected is True

    def test_bells_palsy_flagged(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=4.0,
            history_bells_palsy=True,
        )
        result = engine.evaluate(case)
        bells = [f for f in result.mimic_flags if f.condition == "Bell's palsy history"]
        assert len(bells) == 1
        assert bells[0].detected is True

    def test_migraine_aura_flagged(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=True, speech=False),
            symptom_onset_known=True,
            hours_since_onset=1.0,
            history_migraine_aura=True,
        )
        result = engine.evaluate(case)
        migraine = [f for f in result.mimic_flags if f.condition == "Migraine with aura"]
        assert len(migraine) == 1
        assert migraine[0].detected is True

    def test_no_glucose_no_mimic_flag_for_hypo(self, engine):
        """No glucose reading → no hypoglycaemia flag."""
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
        )
        result = engine.evaluate(case)
        hypo = [f for f in result.mimic_flags if f.condition == "Hypoglycaemia"]
        assert len(hypo) == 0

    def test_multiple_mimics(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
            blood_glucose_mmol=2.0,
            history_seizures=True,
            history_bells_palsy=True,
        )
        result = engine.evaluate(case)
        detected = [f for f in result.mimic_flags if f.detected]
        assert len(detected) == 3


# ===========================================================================
# Vitals classification tests
# ===========================================================================


class TestVitalsClassification:
    """BP and glucose classification."""

    def test_bp_normal(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            sbp_mmhg=120,
            dbp_mmhg=80,
        )
        result = engine.evaluate(case)
        assert result.bp_category == "normal"

    def test_bp_elevated(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            sbp_mmhg=150,
            dbp_mmhg=85,
        )
        result = engine.evaluate(case)
        assert result.bp_category == "elevated"

    def test_bp_crisis(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            sbp_mmhg=190,
            dbp_mmhg=100,
        )
        result = engine.evaluate(case)
        assert result.bp_category == "crisis"

    def test_bp_none(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
        )
        result = engine.evaluate(case)
        assert result.bp_category is None

    def test_glucose_low(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            blood_glucose_mmol=2.5,
        )
        result = engine.evaluate(case)
        assert result.glucose_category == "low"

    def test_glucose_normal(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            blood_glucose_mmol=6.0,
        )
        result = engine.evaluate(case)
        assert result.glucose_category == "normal"

    def test_glucose_high(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            blood_glucose_mmol=15.0,
        )
        result = engine.evaluate(case)
        assert result.glucose_category == "high"

    def test_glucose_none(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
        )
        result = engine.evaluate(case)
        assert result.glucose_category is None


# ===========================================================================
# Consent handling tests
# ===========================================================================


class TestConsentHandling:
    """Consent workflow for CHW screening."""

    def test_consent_given_no_warning(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            patient_consent_given=True,
        )
        result = engine.evaluate(case)
        assert result.consent_recorded is True
        assert not any("consent" in w.lower() for w in result.warnings)

    def test_no_consent_warning(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            patient_consent_given=False,
        )
        result = engine.evaluate(case)
        assert result.consent_recorded is False
        assert any("consent" in w.lower() for w in result.warnings)

    def test_consent_does_not_block_screening(self, engine):
        """Screening should still produce a result even without consent."""
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=True),
            symptom_onset_known=True,
            hours_since_onset=1.0,
            patient_consent_given=False,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE


# ===========================================================================
# Handover summary tests
# ===========================================================================


class TestHandoverSummary:
    """Handover summary for receiving facility."""

    def test_handover_includes_demographics(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            patient_age=72,
            patient_sex="female",
            symptom_onset_known=True,
            hours_since_onset=3.0,
        )
        result = engine.evaluate(case)
        assert "72y" in result.handover_summary
        assert "female" in result.handover_summary

    def test_handover_includes_fast_results(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=True),
            symptom_onset_known=True,
            hours_since_onset=2.0,
        )
        result = engine.evaluate(case)
        assert "Face:+" in result.handover_summary
        assert "Arm:-" in result.handover_summary
        assert "Speech:+" in result.handover_summary
        assert "POSITIVE" in result.handover_summary

    def test_handover_includes_vitals(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            sbp_mmhg=160,
            dbp_mmhg=95,
            blood_glucose_mmol=7.2,
        )
        result = engine.evaluate(case)
        assert "160" in result.handover_summary
        assert "95" in result.handover_summary
        assert "7.2" in result.handover_summary

    def test_handover_includes_onset(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=4.5,
        )
        result = engine.evaluate(case)
        assert "4.5h" in result.handover_summary

    def test_handover_unknown_onset(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=False,
        )
        result = engine.evaluate(case)
        assert "Unknown" in result.handover_summary

    def test_handover_includes_mimic_flags(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
            history_seizures=True,
        )
        result = engine.evaluate(case)
        assert "Seizure" in result.handover_summary

    def test_handover_includes_recurrent_episodes(self, engine):
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            similar_episodes_past=True,
            episodes_in_last_month=5,
        )
        result = engine.evaluate(case)
        assert "5 in last month" in result.handover_summary


# ===========================================================================
# Edge cases and boundary tests
# ===========================================================================


class TestEdgeCases:
    """Boundary conditions and edge cases."""

    def test_young_patient(self, engine):
        case = _make_case(
            patient_age=25,
            fast=_fast(face=True, arm=True, speech=True),
            symptom_onset_known=True,
            hours_since_onset=1.0,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE

    def test_elderly_patient(self, engine):
        case = _make_case(
            patient_age=95,
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=3.0,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE

    def test_all_fast_components_none(self, engine):
        case = _make_case(fast=FASTAssessment())
        result = engine.evaluate(case)
        assert result.fast_positive is False
        assert result.fast_components_assessed == 0

    def test_onset_exactly_at_boundary_6h(self, engine):
        """6.0h should still be in treatment window."""
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=6.0,
        )
        assert case.in_treatment_window is True

    def test_onset_just_beyond_6h(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=6.1,
        )
        assert case.in_treatment_window is False
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.URGENT

    def test_onset_exactly_24h(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=24.0,
        )
        assert case.in_extended_window is True

    def test_glucose_exactly_at_hypo_threshold(self, engine):
        """Glucose at exactly 3.0 is NOT hypoglycaemia (< 3.0 required)."""
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
            blood_glucose_mmol=3.0,
        )
        result = engine.evaluate(case)
        # 3.0 is not < 3.0, so no hypo
        assert result.referral_tier == CHWReferralTier.IMMEDIATE  # Not downgraded to URGENT

    def test_hypertensive_crisis_plus_fast_positive(self, engine):
        """FAST+ with hypertensive crisis — FAST pathway takes priority."""
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
            sbp_mmhg=200,
        )
        result = engine.evaluate(case)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE

    def test_result_is_valid_model(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
        )
        result = engine.evaluate(case)
        assert isinstance(result, CHWScreeningResult)
        assert result.engine_version == "0.1.0"
        assert result.case_id == case.case_id

    def test_incomplete_fast_warning(self, engine):
        case = _make_case(
            fast=_fast(face=True, arm=None, speech=None),
            symptom_onset_known=True,
            hours_since_onset=2.0,
        )
        result = engine.evaluate(case)
        assert any("1/3" in w for w in result.warnings)


# ===========================================================================
# Config override tests
# ===========================================================================


class TestConfigOverrides:
    """Engine configuration overrides."""

    def test_custom_hypo_threshold(self):
        engine = CHWScreeningEngine(config={"chw_screening": {"hypo_glucose_mmol": 4.0}})
        case = _make_case(
            fast=_fast(face=True, arm=False, speech=False),
            symptom_onset_known=True,
            hours_since_onset=2.0,
            blood_glucose_mmol=3.5,
        )
        result = engine.evaluate(case)
        # 3.5 < 4.0 custom threshold → hypo detected
        assert result.mimic_suspected is True

    def test_custom_recurrence_threshold(self):
        engine = CHWScreeningEngine(config={"chw_screening": {"tia_recurrence_threshold": 5}})
        case = _make_case(
            fast=_fast(face=False, arm=False, speech=False),
            similar_episodes_past=True,
            episodes_in_last_month=3,
        )
        result = engine.evaluate(case)
        # 3 < 5 threshold, but similar_episodes_past is True → still ROUTINE
        assert result.referral_tier == CHWReferralTier.ROUTINE


# ===========================================================================
# Convenience function test
# ===========================================================================


class TestConvenienceFunction:
    """Module-level evaluate_chw_screening function."""

    def test_convenience_function_works(self):
        case = _make_case(
            fast=_fast(face=True, arm=True, speech=True),
            symptom_onset_known=True,
            hours_since_onset=1.0,
        )
        result = evaluate_chw_screening(case)
        assert isinstance(result, CHWScreeningResult)
        assert result.referral_tier == CHWReferralTier.IMMEDIATE


# ===========================================================================
# Model property tests
# ===========================================================================


class TestCaseProperties:
    """Test CHWScreeningCase computed properties."""

    def test_hypertensive_crisis_sbp(self):
        case = _make_case(sbp_mmhg=185)
        assert case.has_hypertensive_crisis is True

    def test_hypertensive_crisis_dbp(self):
        case = _make_case(dbp_mmhg=115)
        assert case.has_hypertensive_crisis is True

    def test_no_hypertensive_crisis(self):
        case = _make_case(sbp_mmhg=140, dbp_mmhg=90)
        assert case.has_hypertensive_crisis is False

    def test_no_bp_no_crisis(self):
        case = _make_case()
        assert case.has_hypertensive_crisis is False

    def test_hypoglycaemia_true(self):
        case = _make_case(blood_glucose_mmol=2.5)
        assert case.has_hypoglycaemia is True

    def test_hypoglycaemia_false(self):
        case = _make_case(blood_glucose_mmol=5.0)
        assert case.has_hypoglycaemia is False

    def test_no_glucose_no_hypo(self):
        case = _make_case()
        assert case.has_hypoglycaemia is False

    def test_in_treatment_window(self):
        case = _make_case(symptom_onset_known=True, hours_since_onset=3.0)
        assert case.in_treatment_window is True

    def test_not_in_treatment_window(self):
        case = _make_case(symptom_onset_known=True, hours_since_onset=8.0)
        assert case.in_treatment_window is False

    def test_treatment_window_unknown_onset(self):
        case = _make_case(symptom_onset_known=False)
        assert case.in_treatment_window is False

    def test_in_extended_window(self):
        case = _make_case(symptom_onset_known=True, hours_since_onset=20.0)
        assert case.in_extended_window is True

    def test_not_in_extended_window(self):
        case = _make_case(symptom_onset_known=True, hours_since_onset=30.0)
        assert case.in_extended_window is False

    def test_offline_fields(self):
        case = _make_case(
            created_offline=True,
            chw_id="CHW-001",
            facility_code="PHC-GP-123",
        )
        assert case.created_offline is True
        assert case.chw_id == "CHW-001"
        assert case.facility_code == "PHC-GP-123"
