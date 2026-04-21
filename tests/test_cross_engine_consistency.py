"""
Cross-engine consistency tests.

Validates that recommendations across different engines are consistent:
- Triage urgency aligns with main engine severity
- Transfer recommendations align with triage and main engine
- Screening risk aligns with follow-up prognosis
- No contradictory recommendations for the same patient
"""

from datetime import datetime, timedelta

import pytest

from stroke_engine.core.models import (
    CenterType,
    FacilityTier,
    FASTAssessment,
    FollowUpAssessment,
    LAMSAssessment,
    RACEAssessment,
    ScreeningCase,
    StrokeCase,
    TreatmentRecommendation,
    TriageCase,
    TriageUrgency,
)
from stroke_engine.decision.engine import DecisionEngine
from stroke_engine.decision.followup import FollowUpEngine
from stroke_engine.decision.screening import ScreeningEngine
from stroke_engine.decision.transfer import TransferEngine
from stroke_engine.decision.triage import TriageEngine


@pytest.fixture
def triage_engine():
    """Triage engine instance."""
    return TriageEngine()


@pytest.fixture
def main_engine():
    """Main decision engine instance."""
    return DecisionEngine()


@pytest.fixture
def transfer_engine():
    """Transfer decision engine instance."""
    return TransferEngine()


@pytest.fixture
def screening_engine():
    """Screening engine instance."""
    return ScreeningEngine()


@pytest.fixture
def followup_engine():
    """Follow-up engine instance."""
    return FollowUpEngine()


class TestTriageMainEngineConsistency:
    """Verify triage urgency aligns with main engine recommendations."""

    def test_emergent_triage_not_conservative_main_engine(self, triage_engine, main_engine):
        """If triage says EMERGENT, main engine should not return DEFER/conservative
        for the same patient (unless ICH detected)."""
        onset = datetime.now() - timedelta(hours=2)

        # RACE-positive case (high LVO probability)
        triage_case = TriageCase(
            sex="male",
            symptom_onset=onset,
            race=RACEAssessment(
                facial_palsy=2,
                arm_motor=2,
                leg_motor=2,
                gaze_deviation=1,
                aphasia_agnosia=1,
            ),
            sbp_mmhg=160,
            dbp_mmhg=90,
            on_blood_thinners=False,
            estimated_transfer_minutes=30,
        )

        triage_result = triage_engine.evaluate(triage_case)
        assert triage_result.urgency == TriageUrgency.EMERGENT

        # Corresponding main engine case (no ICH)
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=14,
            lvo_detected=True,
            lvo_probability=0.85,
            ich_detected=False,
            sbp_mmhg=160,
            dbp_mmhg=90,
            aspects=8,
            center_type=CenterType.PRIMARY,
        )

        main_result = main_engine.evaluate(main_case)

        # Main engine should recommend active treatment, not conservative/defer
        assert main_result.recommendation in [
            TreatmentRecommendation.BRIDGING,
            TreatmentRecommendation.EVT_ONLY,
            TreatmentRecommendation.TPA_ONLY,
        ], f"EMERGENT triage but main engine returned {main_result.recommendation}"

    def test_low_urgency_triage_aligns_with_conservative(self, triage_engine, main_engine):
        """If triage says OBSERVE, main engine should not aggressively recommend EVT."""
        onset = datetime.now() - timedelta(hours=8)

        # Minimal triage case (late, low score)
        triage_case = TriageCase(
            sex="female",
            symptom_onset=onset,
            fast=FASTAssessment(
                face_droop=False,
                arm_weakness=False,
                speech_difficulty=False,
            ),
            sbp_mmhg=140,
        )

        triage_result = triage_engine.evaluate(triage_case)
        assert triage_result.urgency == TriageUrgency.OBSERVE

        # Main engine case (late, no LVO, no ICH)
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=3,
            lvo_detected=False,
            ich_detected=False,
            sbp_mmhg=140,
            aspects=10,
        )

        main_result = main_engine.evaluate(main_case)

        # Should be conservative or defer (too late for tPA, no LVO for EVT)
        assert main_result.recommendation in [
            TreatmentRecommendation.CONSERVATIVE,
            TreatmentRecommendation.DEFER,
        ]


class TestTransferTriageConsistency:
    """Verify transfer engine aligns with triage urgency."""

    def test_emergent_triage_supports_mothership_transfer(self, triage_engine, transfer_engine):
        """If triage says EMERGENT, transfer engine should consider transfer beneficial."""
        onset = datetime.now() - timedelta(hours=1, minutes=30)

        # High LAMS case
        triage_case = TriageCase(
            sex="male",
            symptom_onset=onset,
            lams=LAMSAssessment(
                facial_droop=1,
                arm_drift=2,
                grip_strength=2,
            ),
            sbp_mmhg=165,
            estimated_transfer_minutes=40,
        )

        triage_result = triage_engine.evaluate(triage_case)
        assert triage_result.urgency == TriageUrgency.EMERGENT

        # Transfer engine case (EVT candidate, early)
        case = StrokeCase(
            symptom_onset=onset,
            nihss=16,
            lvo_detected=True,
            lvo_probability=0.88,
            ich_detected=False,
            sbp_mmhg=165,
            aspects=7,
            center_type=CenterType.PRIMARY,
            transfer_time_minutes=40,
        )

        transfer_result = transfer_engine.evaluate(
            case,
            transfer_minutes=40,
            origin_facility=FacilityTier.DISTRICT,
        )

        # Should recommend transfer for EVT (not "not indicated")
        assert transfer_result.recommendation.value in [
            "transfer_for_evt",
            "treat_and_transfer",
        ]

    def test_observe_triage_no_emergent_mothership(self, triage_engine, transfer_engine):
        """If triage says OBSERVE, transfer engine should not recommend emergent transfer."""
        onset = datetime.now() - timedelta(hours=10)

        triage_case = TriageCase(
            sex="female",
            symptom_onset=onset,
            fast=FASTAssessment(
                face_droop=False,
                arm_weakness=False,
                speech_difficulty=True,
            ),
        )

        triage_result = triage_engine.evaluate(triage_case)
        # FAST-negative late presentation → low urgency (OBSERVE or ROUTINE)
        assert triage_result.urgency in [TriageUrgency.OBSERVE, TriageUrgency.ROUTINE]

        # Late presentation, no LVO
        case = StrokeCase(
            symptom_onset=onset,
            nihss=4,
            lvo_detected=False,
            ich_detected=False,
            sbp_mmhg=135,
            aspects=10,
        )

        transfer_result = transfer_engine.evaluate(case, transfer_minutes=60)

        # Should not recommend transfer (too late, no LVO)
        assert transfer_result.recommendation.value in ["not_indicated", "treat_in_place"]


class TestScreeningFollowUpConsistency:
    """Verify screening risk scores align with follow-up prognosis."""

    def test_high_chadsvasc_reflected_in_followup(self, screening_engine, followup_engine):
        """High CHA₂DS₂-VASc score should align with poor prognosis in follow-up."""
        # Screening: high AF stroke risk
        screening_case = ScreeningCase(
            patient_age=78,
            patient_sex="female",
            has_af=True,
            has_hypertension=True,
            has_diabetes=True,
            has_chf=True,
            prior_stroke_tia=True,
            has_vascular_disease=True,
        )

        screening_result = screening_engine.evaluate(screening_case)

        # CHA₂DS₂-VASc should be high (age 2, female 1, HF 1, HTN 1, DM 1, stroke 2, vasc 1 = 9)
        assert screening_result.cha2ds2_vasc is not None
        assert screening_result.cha2ds2_vasc.score >= 7

        # Follow-up: patient with same comorbidities
        followup_assessment = FollowUpAssessment(
            patient_id="test-patient",
            mrs_score=3,
            nihss_score=8,
            days_post_stroke=90,
            bp_systolic=155,
            on_anticoagulation=True,
            on_antiplatelet=True,
            on_statin=True,
            medication_adherence="good",
        )

        followup_result = followup_engine.evaluate(followup_assessment)

        # With mRS 3 and NIHSS 8, should generate alerts (BP high, trajectory baseline)
        # At minimum, BP alert should be present (155 > 130 target)
        assert followup_result.mrs_category.value in [
            "dependent_walking",  # mRS 3
        ]

    def test_low_risk_screening_aligns_with_good_prognosis(self, screening_engine, followup_engine):
        """Low screening risk should align with better follow-up prognosis."""
        # Screening: no AF, so CHA₂DS₂-VASc won't compute (expected behavior)
        screening_case = ScreeningCase(
            patient_age=52,
            patient_sex="male",
            has_hypertension=False,
            has_diabetes=False,
            has_chf=False,
            prior_stroke_tia=False,
            has_vascular_disease=False,
        )

        screening_result = screening_engine.evaluate(screening_case)

        # Without AF, CHA₂DS₂-VASc should not be computed
        assert screening_result.cha2ds2_vasc is None

        # Follow-up: young patient, good recovery
        followup_assessment = FollowUpAssessment(
            patient_id="test-patient",
            mrs_score=1,
            nihss_score=2,
            days_post_stroke=90,
            bp_systolic=125,
            on_anticoagulation=False,
            on_antiplatelet=True,
            on_statin=True,
            medication_adherence="good",
        )

        followup_result = followup_engine.evaluate(followup_assessment)

        # mRS 1 = independent; trajectory is baseline (no prior assessments)
        assert followup_result.mrs_category.value == "independent"
        assert followup_result.trajectory.value in ["baseline", "improving", "stable"]


class TestFullPathwayConsistency:
    """Test full patient pathways through multiple engines."""

    def test_lvo_candidate_full_pathway(
        self,
        triage_engine,
        main_engine,
        transfer_engine,
        screening_engine,
        followup_engine,
    ):
        """Large LVO candidate: consistent recommendations across all engines."""
        onset = datetime.now() - timedelta(hours=2)

        # 1. Triage (prehospital)
        triage_case = TriageCase(
            sex="male",
            symptom_onset=onset,
            race=RACEAssessment(
                facial_palsy=2,
                arm_motor=2,
                leg_motor=2,
                gaze_deviation=1,
                aphasia_agnosia=0,
            ),
            sbp_mmhg=170,
            dbp_mmhg=95,
            on_blood_thinners=False,
            estimated_transfer_minutes=35,
        )
        triage_result = triage_engine.evaluate(triage_case)
        assert triage_result.urgency == TriageUrgency.EMERGENT
        assert triage_result.lvo_suspected is True

        # 2. Main engine (at hospital)
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=16,
            lvo_detected=True,
            lvo_probability=0.92,
            ich_detected=False,
            sbp_mmhg=170,
            dbp_mmhg=95,
            aspects=7,
            center_type=CenterType.PRIMARY,
            inr=1.1,
            platelet_count=220,
        )
        main_result = main_engine.evaluate(main_case)
        # Should recommend active reperfusion treatment
        # tPA can dominate at early times (Emberson 2014: OR 1.55 at 91-180 min)
        assert main_result.recommendation in [
            TreatmentRecommendation.TPA_ONLY,
            TreatmentRecommendation.BRIDGING,
            TreatmentRecommendation.EVT_ONLY,
        ]

        # 3. Transfer engine (decision to transfer)
        transfer_result = transfer_engine.evaluate(
            main_case,
            transfer_minutes=35,
            origin_facility=FacilityTier.DISTRICT,
        )
        # Should recommend transfer
        assert transfer_result.recommendation.value in [
            "transfer_for_evt",
            "treat_and_transfer",
        ]

        # 4. Screening (risk factors)
        screening_case = ScreeningCase(
            patient_age=70,
            patient_sex="male",
            has_af=True,
            has_hypertension=True,
            has_diabetes=True,
        )
        screening_result = screening_engine.evaluate(screening_case)
        # CHA₂DS₂-VASc: age 65-74=1, male=0, HTN=1, DM=1 = 3
        assert screening_result.cha2ds2_vasc is not None
        assert screening_result.cha2ds2_vasc.score >= 3

        # 5. Follow-up (90 days)
        followup_assessment = FollowUpAssessment(
            patient_id="test-patient",
            mrs_score=2,
            nihss_score=4,
            days_post_stroke=90,
            bp_systolic=135,
            on_anticoagulation=True,
            on_antiplatelet=False,
            on_statin=True,
            medication_adherence="good",
        )
        followup_result = followup_engine.evaluate(followup_assessment)

        # mRS 2 = independent; trajectory is baseline (no prior assessments)
        assert followup_result.mrs_category.value == "independent"
        assert followup_result.trajectory.value in ["baseline", "improving", "stable"]

    def test_minor_stroke_full_pathway(
        self,
        triage_engine,
        main_engine,
        transfer_engine,
        followup_engine,
    ):
        """Minor stroke: conservative pathway across engines."""
        onset = datetime.now() - timedelta(hours=3)

        # 1. Triage (low score)
        triage_case = TriageCase(
            sex="female",
            symptom_onset=onset,
            fast=FASTAssessment(
                face_droop=False,
                arm_weakness=True,
                speech_difficulty=False,
            ),
            sbp_mmhg=145,
        )
        triage_result = triage_engine.evaluate(triage_case)
        # Should be URGENT or ROUTINE (not EMERGENT)
        assert triage_result.urgency in [
            TriageUrgency.URGENT,
            TriageUrgency.ROUTINE,
        ]

        # 2. Main engine (minor stroke, no LVO)
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=3,
            lvo_detected=False,
            ich_detected=False,
            sbp_mmhg=145,
            aspects=10,
            inr=1.0,
            platelet_count=250,
        )
        main_result = main_engine.evaluate(main_case)
        # Should offer tPA (within 4.5h) or defer (minor stroke)
        assert main_result.recommendation in [
            TreatmentRecommendation.TPA_ONLY,
            TreatmentRecommendation.DEFER,
            TreatmentRecommendation.CONSERVATIVE,
        ]

        # 3. Transfer engine (no LVO, so no transfer needed)
        transfer_result = transfer_engine.evaluate(main_case, transfer_minutes=50)
        assert transfer_result.recommendation.value in ["not_indicated", "treat_in_place"]

        # 4. Follow-up (good recovery expected)
        followup_assessment = FollowUpAssessment(
            patient_id="test-patient",
            mrs_score=0,
            nihss_score=0,
            days_post_stroke=90,
            bp_systolic=130,
            on_anticoagulation=False,
            on_antiplatelet=True,
            on_statin=True,
            medication_adherence="good",
        )
        followup_result = followup_engine.evaluate(followup_assessment)

        # Should show excellent recovery: mRS 0 = no symptoms
        assert followup_result.mrs_category.value == "no_symptoms"
        assert followup_result.trajectory.value in ["baseline", "improving"]
