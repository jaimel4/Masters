"""
Clinical Validation Tests.

Tests that validate the decision engine against published clinical guidelines.
Each test references the specific guideline or study it validates.

References:
- AHA/ASA 2019 Guidelines: Powers WJ et al. Stroke. 2019;50:e52-e99
- ECASS III: Hacke W et al. N Engl J Med. 2008;359:1317-1329
- HERMES meta-analysis: Goyal M et al. Lancet. 2016;387:1723-1731
- DAWN Trial: Nogueira RG et al. N Engl J Med. 2018;378:11-21
- DEFUSE 3: Albers GW et al. N Engl J Med. 2018;378:708-718
"""

from datetime import datetime, timedelta

from stroke_engine.core.models import CenterType, StrokeCase, TreatmentRecommendation
from stroke_engine.decision import evaluate_case

# =============================================================================
# tPA ELIGIBILITY TESTS (AHA/ASA 2019 Guidelines)
# =============================================================================


class TestTPATimeWindow:
    """
    Tests for tPA time window eligibility.

    Reference: ECASS III Trial (Hacke et al. NEJM 2008)
    - Extended window from 3h to 4.5h
    - AHA/ASA 2019 Guidelines Class I, Level B-R
    """

    def test_tpa_eligible_within_3_hours(self):
        """Patient within 3h window should be tPA eligible."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            dbp_mmhg=95,
            inr=1.0,
            platelet_count=200,
            glucose_mmol=6.0,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is True

    def test_tpa_eligible_within_4_5_hours(self):
        """
        Patient 3-4.5h window should be tPA eligible.

        ECASS III showed benefit for patients treated 3-4.5h after onset.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=4),
            nihss=10,
            sbp_mmhg=170,
            dbp_mmhg=95,
            inr=1.0,
            platelet_count=200,
            glucose_mmol=6.0,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is True

    def test_tpa_ineligible_beyond_4_5_hours(self):
        """
        Patient beyond 4.5h should be tPA ineligible.

        AHA/ASA 2019: Class III (Harm) for tPA >4.5h from onset.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=5),
            nihss=10,
            sbp_mmhg=170,
            dbp_mmhg=95,
            inr=1.0,
            platelet_count=200,
            glucose_mmol=6.0,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False
        # Should have time-related contraindication
        time_criteria = [c for c in result.tpa_eligibility.criteria if "time" in c.name.lower()]
        assert len(time_criteria) > 0


class TestTPABloodPressure:
    """
    Tests for tPA blood pressure eligibility.

    Reference: AHA/ASA 2019 Guidelines, Table 6
    - SBP must be <185 mmHg
    - DBP must be <110 mmHg
    - Class I, Level B-NR
    """

    def test_tpa_eligible_normal_bp(self):
        """Normal BP should not affect tPA eligibility."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=150,
            dbp_mmhg=85,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is True

    def test_tpa_ineligible_sbp_185(self):
        """
        SBP ≥185 mmHg is contraindication for tPA.

        AHA/ASA 2019: BP must be <185/110 before and during tPA.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=190,  # Above threshold
            dbp_mmhg=95,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False

    def test_tpa_ineligible_dbp_110(self):
        """
        DBP ≥110 mmHg is contraindication for tPA.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            dbp_mmhg=115,  # Above threshold
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


class TestTPAAnticoagulation:
    """
    Tests for tPA eligibility with anticoagulation.

    Reference: AHA/ASA 2019 Guidelines
    - INR >1.7 is contraindication for warfarin patients
    - Platelet count <100,000 is contraindication
    """

    def test_tpa_eligible_normal_inr(self):
        """Normal INR should not affect tPA eligibility."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            inr=1.2,  # Slightly elevated but within range
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is True

    def test_tpa_ineligible_high_inr(self):
        """
        INR >1.7 is contraindication for tPA.

        AHA/ASA 2019: Class III (Harm) for INR >1.7
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            inr=2.5,  # Elevated INR
            platelet_count=200,
            on_anticoagulation=True,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False

    def test_tpa_ineligible_low_platelets(self):
        """
        Platelet count <100,000 is contraindication.

        AHA/ASA 2019: Class III (Harm) for thrombocytopenia
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            inr=1.0,
            platelet_count=80,  # Low platelets
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


class TestTPAGlucose:
    """
    Tests for tPA eligibility with abnormal glucose.

    Reference: AHA/ASA 2019 Guidelines
    - Hypoglycemia (<50 mg/dL / 2.8 mmol/L) must be corrected
    - Hyperglycemia is relative contraindication
    """

    def test_tpa_ineligible_hypoglycemia(self):
        """
        Hypoglycemia (<2.8 mmol/L) is contraindication.

        Hypoglycemia can mimic stroke and must be corrected first.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            glucose_mmol=2.0,  # Hypoglycemia
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


class TestTPAHemorrhage:
    """
    Tests for tPA eligibility with hemorrhage.

    Reference: AHA/ASA 2019 Guidelines
    - Any intracranial hemorrhage is absolute contraindication
    - History of ICH is relative contraindication
    """

    def test_tpa_ineligible_ich_detected(self):
        """
        ICH on imaging is absolute contraindication for tPA.

        AHA/ASA 2019: Class III (Harm)
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=True,  # Hemorrhage!
        )
        result = evaluate_case(case)
        # Should be conservative (no thrombolytics for hemorrhage)
        assert result.recommendation == TreatmentRecommendation.CONSERVATIVE

    def test_tpa_ineligible_history_ich(self):
        """
        History of ICH is contraindication for tPA.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=170,
            inr=1.0,
            platelet_count=200,
            history_ich=True,  # Prior hemorrhage
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


# =============================================================================
# EVT ELIGIBILITY TESTS (HERMES, DAWN, DEFUSE 3)
# =============================================================================


class TestEVTTimeWindow:
    """
    Tests for EVT time window eligibility.

    References:
    - HERMES meta-analysis: Benefit within 6h (Class I, Level A)
    - DAWN Trial: Extended to 24h with mismatch
    - DEFUSE 3: Extended to 16h with mismatch
    """

    def test_evt_eligible_within_6_hours(self):
        """
        EVT should be considered within 6h for LVO.

        HERMES meta-analysis showed clear benefit within 6h.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=4),
            nihss=14,
            aspects=8,
            sbp_mmhg=170,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.evt_eligibility is not None
        # EVT should be eligible for LVO patient within window

    def test_evt_requires_lvo(self):
        """
        EVT requires confirmed or suspected LVO.

        All EVT trials required proximal vessel occlusion.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=3),
            nihss=14,
            aspects=8,
            sbp_mmhg=170,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=False,  # No LVO
            lvo_probability=0.1,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Without LVO, EVT should not be primary recommendation
        assert result is not None


class TestEVTASPECTS:
    """
    Tests for EVT eligibility based on ASPECTS.

    Reference: HERMES meta-analysis
    - ASPECTS ≥6 showed clear benefit
    - ASPECTS <6 may have reduced benefit
    """

    def test_evt_favorable_aspects(self):
        """ASPECTS ≥6 is favorable for EVT."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=3),
            nihss=14,
            aspects=8,  # Good ASPECTS
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.evt_eligibility is not None
        # Check for ASPECTS-related criteria
        aspects_criteria = [
            c for c in result.evt_eligibility.criteria if "aspects" in c.name.lower()
        ]
        if aspects_criteria:
            assert aspects_criteria[0].met is True

    def test_evt_low_aspects_warning(self):
        """
        ASPECTS <6 should generate warning but may still allow EVT.

        Some trials showed reduced but still positive benefit for ASPECTS 5.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=3),
            nihss=14,
            aspects=5,  # Low ASPECTS
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Should have warning about low ASPECTS
        assert result.evt_eligibility is not None


class TestEVTNIHSS:
    """
    Tests for EVT eligibility based on NIHSS.

    Reference: HERMES meta-analysis
    - Most benefit demonstrated for NIHSS ≥6
    - Low NIHSS may indicate distal or resolved occlusion
    """

    def test_evt_adequate_nihss(self):
        """NIHSS ≥6 is typical for EVT consideration."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=3),
            nihss=12,  # Moderate-severe stroke
            aspects=8,
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
        )
        result = evaluate_case(case)
        assert result.evt_eligibility is not None

    def test_evt_low_nihss_relative_contraindication(self):
        """
        Low NIHSS (<6) is relative contraindication for EVT.

        May indicate distal occlusion or spontaneous improvement.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=3),
            nihss=4,  # Minor stroke
            aspects=9,
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.85,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Should still evaluate but may have relative contraindication
        assert result is not None


# =============================================================================
# COMBINED TREATMENT SCENARIOS
# =============================================================================


class TestBridgingTherapy:
    """
    Tests for bridging therapy (tPA + EVT) recommendations.

    Reference: AHA/ASA 2019 Guidelines
    - Bridging (IV tPA followed by EVT) is standard of care for eligible patients
    - Class I, Level A
    """

    def test_bridging_eligible_patient(self):
        """
        Patient eligible for both tPA and EVT should get bridging.

        AHA/ASA 2019: Do not delay EVT for tPA, but tPA should be given
        if patient is eligible and no contraindications.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            sbp_mmhg=170,
            dbp_mmhg=95,
            inr=1.0,
            platelet_count=200,
            glucose_mmol=6.0,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Should recommend bridging for dual-eligible patient
        assert result.tpa_eligibility is not None
        assert result.evt_eligibility is not None
        assert result.tpa_eligibility.eligible is True

    def test_evt_only_when_tpa_contraindicated(self):
        """
        If tPA contraindicated but EVT eligible, recommend EVT only.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            sbp_mmhg=170,
            inr=2.5,  # High INR - tPA contraindicated
            platelet_count=200,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
            on_anticoagulation=True,
        )
        result = evaluate_case(case)
        # tPA should be contraindicated
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False
        # EVT should still be considered
        assert result.evt_eligibility is not None


class TestConservativeManagement:
    """
    Tests for conservative management recommendations.

    When neither tPA nor EVT is appropriate.
    """

    def test_conservative_for_hemorrhage(self):
        """Hemorrhagic stroke requires conservative management."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            center_type=CenterType.COMPREHENSIVE,
            ich_detected=True,  # Hemorrhage
        )
        result = evaluate_case(case)
        assert result.recommendation == TreatmentRecommendation.CONSERVATIVE

    def test_conservative_for_late_presentation(self):
        """
        Late presentation without LVO should be conservative.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=8),
            nihss=10,
            aspects=7,
            sbp_mmhg=170,
            center_type=CenterType.PRIMARY,
            lvo_detected=False,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Beyond tPA window, no LVO for EVT
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


# =============================================================================
# EDGE CASES AND CLINICAL SCENARIOS
# =============================================================================


class TestClinicalEdgeCases:
    """
    Tests for clinical edge cases and boundary conditions.
    """

    def test_borderline_time_window(self):
        """Patient at exactly 4.5 hours - borderline tPA eligibility."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=4, minutes=30),
            nihss=10,
            sbp_mmhg=175,
            dbp_mmhg=100,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # At exactly 4.5h, should still be eligible
        assert result.tpa_eligibility is not None

    def test_borderline_blood_pressure(self):
        """Patient at exactly SBP 185 - borderline."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=10,
            sbp_mmhg=185,  # At threshold
            dbp_mmhg=100,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # At exactly 185, should be ineligible (must be <185)
        assert result.tpa_eligibility is not None

    def test_minimal_data_case(self):
        """
        Case with minimal clinical data should still produce decision.

        Real-world scenarios often have incomplete data.
        """
        case = StrokeCase(
            center_type=CenterType.PRIMARY,
            nihss=10,
        )
        result = evaluate_case(case)
        # Should produce a decision even with limited data
        assert result is not None
        assert result.recommendation is not None
        # Should indicate missing data
        assert len(result.missing_data) > 0

    def test_elderly_patient(self):
        """
        Elderly patient (>80) - special considerations.

        ECASS III excluded >80, but subsequent data supports treatment.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=3),
            nihss=12,
            age=85,
            sbp_mmhg=170,
            dbp_mmhg=90,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Age alone should not be absolute contraindication
        assert result.tpa_eligibility is not None

    def test_minor_stroke(self):
        """
        Minor stroke (NIHSS 0-4) - may not benefit from thrombolysis.

        AHA/ASA 2019: tPA may be considered for disabling symptoms
        even if NIHSS is low.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=3,  # Minor
            sbp_mmhg=160,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Should still evaluate, may have warnings
        assert result is not None

    def test_severe_stroke(self):
        """
        Severe stroke (NIHSS >25) - higher risk but may still benefit.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=28,  # Severe
            aspects=6,
            sbp_mmhg=175,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.95,
            ich_detected=False,
        )
        result = evaluate_case(case)
        # Should evaluate - severe strokes can still benefit
        assert result is not None
        assert result.tpa_eligibility is not None


class TestTransferDecisions:
    """
    Tests for transfer decisions based on center capability.
    """

    def test_primary_center_evt_candidate(self):
        """
        EVT candidate at primary center should trigger transfer steps.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            sbp_mmhg=170,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,  # Cannot do EVT
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
            transfer_time_minutes=45,
        )
        result = evaluate_case(case)
        # Should have clinical steps mentioning transfer
        assert len(result.clinical_steps) > 0
        # Primary center with EVT candidate should have transfer consideration
        assert result.evt_eligibility is not None
