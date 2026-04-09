"""
Cross-module integration tests.

Validates full patient pathways through multiple engines:
- Data flows correctly between engines
- No contradictory recommendations
- Intermediate outputs are consumed correctly downstream
"""

from datetime import datetime, timedelta

import pytest

from stroke_engine.core.models import (
    CenterType,
    FacilityTier,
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
def all_engines():
    """All decision engines."""
    return {
        "triage": TriageEngine(),
        "main": DecisionEngine(),
        "transfer": TransferEngine(),
        "screening": ScreeningEngine(),
        "followup": FollowUpEngine(),
    }


class TestCompleteStrokePathway:
    """Test complete patient pathways from screening to follow-up."""

    def test_full_pathway_high_risk_patient(self, all_engines):
        """Complete pathway for high-risk AF patient with LVO stroke."""
        patient_age = 75
        onset = datetime.now() - timedelta(hours=1, minutes=30)

        # Step 1: Pre-stroke screening (outpatient clinic)
        screening_case = ScreeningCase(
            patient_age=patient_age,
            patient_sex="female",
            has_af=True,
            has_hypertension=True,
            has_diabetes=True,
            has_chf=False,
            prior_stroke_tia=False,
            has_vascular_disease=True,
            sbp_mmhg=155,
            current_smoker=False,
        )
        screening_result = all_engines["screening"].evaluate(screening_case)

        # Should identify high stroke risk (CHA₂DS₂-VASc ≥ 4)
        assert screening_result.cha2ds2_vasc is not None
        assert screening_result.cha2ds2_vasc.score >= 4
        assert screening_result.cha2ds2_vasc.anticoagulation.value in [
            "recommended",
            "strongly_recommended",
        ]

        # Step 2: Prehospital triage (stroke occurs)
        triage_case = TriageCase(
            age=patient_age,
            sex="female",
            symptom_onset=onset,
            race=RACEAssessment(
                facial_palsy=2,
                arm_motor=2,
                leg_motor=1,
                gaze_deviation=1,
                aphasia_agnosia=1,
            ),
            sbp_mmhg=170,
            dbp_mmhg=95,
            on_blood_thinners=True,  # From screening recommendation
            estimated_transfer_minutes=35,
        )
        triage_result = all_engines["triage"].evaluate(triage_case)

        # Should identify high LVO probability and EMERGENT urgency
        assert triage_result.lvo_suspected is True
        assert triage_result.urgency == TriageUrgency.EMERGENT
        assert triage_result.lvo_probability >= 0.5

        # Step 3: Hospital decision engine (arrives at primary center)
        main_case = StrokeCase(
            age=patient_age,
            symptom_onset=onset,
            nihss=15,  # Consistent with high RACE
            lvo_detected=True,  # Confirmed on CTA
            lvo_probability=0.88,
            lvo_location="M1",
            ich_detected=False,
            sbp_mmhg=170,
            dbp_mmhg=95,
            aspects=7,
            center_type=CenterType.PRIMARY,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=14.0,  # Last dose yesterday
            inr=1.2,
            platelet_count=215,
            creatinine_mg_dl=1.1,
            transfer_time_minutes=35,
        )
        main_result = all_engines["main"].evaluate(main_case)

        # Should recommend treatment (DOAC timing allows)
        # Last dose 14h ago + hemorrhage ruled out → eligible
        assert main_result.recommendation in [
            TreatmentRecommendation.BRIDGING,
            TreatmentRecommendation.EVT_ONLY,
        ]
        # EVT should be eligible (LVO, early window, good ASPECTS)
        assert main_result.evt_eligibility is not None
        assert main_result.evt_eligibility.eligible is True

        # Step 4: Transfer decision (drip-and-ship vs mothership)
        transfer_result = all_engines["transfer"].evaluate(
            main_case,
            transfer_minutes=35,
            origin_facility=FacilityTier.DISTRICT,
        )

        # Should recommend transfer for EVT (within time window)
        assert transfer_result.recommendation.value in [
            "transfer_for_evt",
            "treat_and_transfer",
        ]

        # Step 5: Follow-up assessment (90 days post-EVT)
        followup_assessment = FollowUpAssessment(
            patient_id="test-patient",
            mrs_score=2,  # Slight disability after treatment
            nihss_score=3,  # Significant improvement
            days_post_stroke=90,
            bp_systolic=138,
            bp_diastolic=82,
            on_anticoagulation=True,  # Continued from pre-stroke
            on_antiplatelet=False,  # Not on dual therapy (on DOAC)
            on_statin=True,
            phq9_score=6,  # Mild depressive symptoms
            moca_score=24,  # Mild cognitive impairment
            medication_adherence="good",
        )
        followup_result = all_engines["followup"].evaluate(followup_assessment)

        # Should show good recovery (mRS 2 = independent)
        assert followup_result.trajectory.value in ["baseline", "improving", "stable"]
        assert followup_result.mrs_category.value == "independent"

        # Should generate cognitive impairment alert (MoCA 24 < 26)
        alert_categories = [alert.category for alert in followup_result.alerts]
        assert "cognitive" in alert_categories or followup_assessment.moca_score >= 26

        # Verify cross-engine consistency
        assert triage_result.urgency == TriageUrgency.EMERGENT
        assert main_result.recommendation in [
            TreatmentRecommendation.BRIDGING,
            TreatmentRecommendation.EVT_ONLY,
        ]
        assert transfer_result.recommendation.value in [
            "transfer_for_evt",
            "treat_and_transfer",
        ]

    def test_full_pathway_minor_stroke(self, all_engines):
        """Complete pathway for young patient with minor stroke (no LVO)."""
        patient_age = 52
        onset = datetime.now() - timedelta(hours=3, minutes=45)

        # Step 1: Pre-stroke screening (low risk)
        screening_case = ScreeningCase(
            patient_age=patient_age,
            patient_sex="male",
            has_hypertension=False,
            has_diabetes=False,
            has_chf=False,
            prior_stroke_tia=False,
            has_vascular_disease=False,
            sbp_mmhg=125,
            current_smoker=False,
        )
        screening_result = all_engines["screening"].evaluate(screening_case)

        # Low risk (no AF, so CHA₂DS₂-VASc not applicable)
        # Framingham should be low
        if screening_result.framingham:
            assert screening_result.framingham.ten_year_risk_pct <= 10.0

        # Step 2: Prehospital triage (mild symptoms)
        triage_case = TriageCase(
            age=patient_age,
            sex="male",
            symptom_onset=onset,
            lams=LAMSAssessment(
                facial_droop=0,
                arm_drift=1,
                grip_strength=1,
            ),
            sbp_mmhg=130,
            on_blood_thinners=False,
            estimated_transfer_minutes=25,
        )
        triage_result = all_engines["triage"].evaluate(triage_case)

        # LAMS = 2 (low LVO probability)
        assert triage_result.lvo_suspected is False
        assert triage_result.urgency in [
            TriageUrgency.URGENT,
            TriageUrgency.ROUTINE,
        ]

        # Step 3: Hospital decision engine
        main_case = StrokeCase(
            age=patient_age,
            symptom_onset=onset,
            nihss=4,  # Minor stroke
            lvo_detected=False,
            ich_detected=False,
            sbp_mmhg=130,
            aspects=10,
            inr=1.0,
            platelet_count=245,
        )
        main_result = all_engines["main"].evaluate(main_case)

        # Within tPA window but minor stroke: may DEFER or offer TPA
        assert main_result.recommendation in [
            TreatmentRecommendation.TPA_ONLY,
            TreatmentRecommendation.DEFER,
            TreatmentRecommendation.CONSERVATIVE,
        ]

        # Step 4: Transfer decision (no LVO, so no transfer needed)
        transfer_result = all_engines["transfer"].evaluate(
            main_case, transfer_minutes=25, origin_facility=FacilityTier.DISTRICT
        )

        # Should not recommend transfer (no LVO)
        assert transfer_result.recommendation.value in [
            "not_indicated",
            "treat_in_place",
        ]

        # Step 5: Follow-up (90 days, excellent recovery)
        followup_assessment = FollowUpAssessment(
            patient_id="test-patient",
            mrs_score=0,
            nihss_score=0,
            days_post_stroke=90,
            bp_systolic=122,
            on_anticoagulation=False,
            on_antiplatelet=True,
            on_statin=True,
            phq9_score=3,
            moca_score=28,
            medication_adherence="good",
        )
        followup_result = all_engines["followup"].evaluate(followup_assessment)

        # Should show excellent recovery
        assert followup_result.mrs_category.value == "no_symptoms"
        assert followup_result.trajectory.value in ["baseline", "improving"]
        # Minimal alerts (young, good recovery, compliant)
        assert len(followup_result.alerts) <= 1

        # Verify cross-engine consistency
        assert triage_result.urgency != TriageUrgency.EMERGENT
        assert main_result.recommendation != TreatmentRecommendation.BRIDGING
        assert transfer_result.recommendation.value != "transfer_for_evt"


class TestEngineDataFlowIntegration:
    """Test that data flows correctly between engines."""

    def test_triage_outputs_inform_main_engine(self, all_engines):
        """Triage LVO probability should inform main engine case construction."""
        onset = datetime.now() - timedelta(hours=1, minutes=45)

        # Triage identifies high LVO probability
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
            sbp_mmhg=165,
        )
        triage_result = all_engines["triage"].evaluate(triage_case)

        # Construct main engine case using triage outputs
        main_case = StrokeCase(
            age=triage_case.age,
            symptom_onset=triage_case.symptom_onset,
            nihss=14,  # Assessed at hospital
            lvo_detected=triage_result.lvo_suspected,  # From triage
            lvo_probability=triage_result.lvo_probability,  # From triage
            ich_detected=False,
            sbp_mmhg=triage_case.sbp_mmhg,
            aspects=8,
            center_type=CenterType.THROMBECTOMY_CAPABLE,
        )

        main_result = all_engines["main"].evaluate(main_case)

        # Main engine should use triage LVO data
        assert main_case.lvo_detected == triage_result.lvo_suspected
        assert main_result.recommendation in [
            TreatmentRecommendation.BRIDGING,
            TreatmentRecommendation.EVT_ONLY,
        ]

    def test_main_engine_outputs_inform_transfer(self, all_engines):
        """Main engine eligibility should inform transfer decision."""
        onset = datetime.now() - timedelta(hours=2, minutes=30)

        # Main engine evaluates case
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=16,
            lvo_detected=True,
            lvo_probability=0.90,
            ich_detected=False,
            sbp_mmhg=160,
            aspects=7,
            center_type=CenterType.PRIMARY,
            inr=1.1,
            platelet_count=220,
        )
        main_result = all_engines["main"].evaluate(main_case)

        # Transfer engine uses main engine case
        transfer_result = all_engines["transfer"].evaluate(
            main_case, transfer_minutes=40, origin_facility=FacilityTier.DISTRICT
        )

        # If main engine says EVT eligible, transfer should consider it
        if main_result.evt_eligibility and main_result.evt_eligibility.eligible:
            # Transfer should evaluate EVT benefit
            assert transfer_result.recommendation.value in [
                "transfer_for_evt",
                "treat_and_transfer",
                "not_indicated",  # May not be indicated if time is tight
            ]

    def test_screening_outputs_inform_followup(self, all_engines):
        """Screening risk factors should inform follow-up assessment."""
        patient_age = 72

        # Screening identifies high AF risk
        screening_case = ScreeningCase(
            patient_age=patient_age,
            patient_sex="female",
            has_af=True,
            has_hypertension=True,
            has_diabetes=True,
            has_chf=True,
            prior_stroke_tia=False,
            has_vascular_disease=False,
            sbp_mmhg=165,
        )
        all_engines["screening"].evaluate(screening_case)  # verify no error

        # Follow-up uses same risk factors
        followup_assessment = FollowUpAssessment(
            patient_id="test-patient",
            mrs_score=2,
            nihss_score=4,
            days_post_stroke=90,
            bp_systolic=155,
            bp_diastolic=92,
            on_anticoagulation=True,  # Per screening recommendation
            on_antiplatelet=False,
            on_statin=True,
            medication_adherence="good",
        )
        followup_result = all_engines["followup"].evaluate(followup_assessment)

        # Follow-up should reflect screening risk (AF, DM, HTN, HF)
        # BP alert should fire (155/92 > 130/80 target)
        assert followup_result.mrs_category.value == "independent"
        bp_alert = any(a.category == "blood_pressure" for a in followup_result.alerts)
        assert bp_alert, "Expected blood pressure alert for SBP 155/92"


class TestContradictionDetection:
    """Test that engines do not produce contradictory recommendations."""

    def test_no_transfer_if_conservative_treatment(self, all_engines):
        """If main engine says conservative, transfer should not recommend EVT transfer."""
        onset = datetime.now() - timedelta(hours=12)

        # Very late presentation, no extended window criteria
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=8,
            lvo_detected=True,
            ich_detected=False,
            sbp_mmhg=155,
            aspects=5,  # Low ASPECTS
            center_type=CenterType.PRIMARY,
            favorable_perfusion_imaging=False,  # No salvageable tissue
        )
        main_result = all_engines["main"].evaluate(main_case)

        # Main engine should say conservative (too late, low ASPECTS)
        assert main_result.recommendation in [
            TreatmentRecommendation.CONSERVATIVE,
            TreatmentRecommendation.DEFER,
        ]

        # Transfer engine should not recommend transfer
        transfer_result = all_engines["transfer"].evaluate(main_case, transfer_minutes=40)
        assert transfer_result.recommendation.value in [
            "not_indicated",
            "treat_in_place",
        ]

    def test_no_aggressive_treatment_if_ich_detected(self, all_engines):
        """If ICH detected, no engine should recommend reperfusion."""
        onset = datetime.now() - timedelta(hours=2)

        # Triage (pre-hospital, symptoms suggest LVO)
        triage_case = TriageCase(
            sex="male",
            symptom_onset=onset,
            race=RACEAssessment(
                facial_palsy=2, arm_motor=2, leg_motor=1, gaze_deviation=1, aphasia_agnosia=0
            ),
            sbp_mmhg=170,
        )
        all_engines["triage"].evaluate(triage_case)  # prehospital, no ICH info yet

        # Main engine (ICH detected on CT)
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=14,
            lvo_detected=True,
            ich_detected=True,  # CRITICAL: hemorrhage detected
            sbp_mmhg=170,
            aspects=8,
        )
        main_result = all_engines["main"].evaluate(main_case)

        # Must be conservative (absolute contraindication)
        assert main_result.recommendation == TreatmentRecommendation.CONSERVATIVE

        # Transfer should not recommend EVT transfer (ICH check in transfer engine)
        transfer_result = all_engines["transfer"].evaluate(main_case, transfer_minutes=30)
        assert transfer_result.recommendation.value in [
            "not_indicated",
            "treat_in_place",
        ]

    def test_consistent_urgency_across_engines(self, all_engines):
        """Urgent triage + eligible main engine → transfer should be considered."""
        onset = datetime.now() - timedelta(hours=2)

        # Triage: EMERGENT
        triage_case = TriageCase(
            sex="female",
            symptom_onset=onset,
            lams=LAMSAssessment(facial_droop=1, arm_drift=2, grip_strength=2),
            sbp_mmhg=160,
            estimated_transfer_minutes=30,
        )
        triage_result = all_engines["triage"].evaluate(triage_case)
        assert triage_result.urgency == TriageUrgency.EMERGENT

        # Main engine: EVT eligible
        main_case = StrokeCase(
            symptom_onset=onset,
            nihss=14,
            lvo_detected=True,
            lvo_probability=0.88,
            ich_detected=False,
            sbp_mmhg=160,
            aspects=8,
            center_type=CenterType.PRIMARY,
            inr=1.0,
            platelet_count=230,
        )
        main_result = all_engines["main"].evaluate(main_case)
        assert main_result.evt_eligibility.eligible is True

        # Transfer: should recommend transfer
        transfer_result = all_engines["transfer"].evaluate(
            main_case, transfer_minutes=30, origin_facility=FacilityTier.DISTRICT
        )
        # Consistent: EMERGENT + EVT eligible → transfer recommended
        assert transfer_result.recommendation.value in [
            "transfer_for_evt",
            "treat_and_transfer",
        ]
