"""
Tests for DOAC (Direct Oral Anticoagulant) handling.

DOACs include:
- Apixaban (Eliquis) - Factor Xa inhibitor
- Rivaroxaban (Xarelto) - Factor Xa inhibitor
- Dabigatran (Pradaxa) - Direct thrombin inhibitor
- Edoxaban (Savaysa) - Factor Xa inhibitor

References:
- AHA/ASA 2019 Guidelines
- Seiffge et al. Stroke 2017 - DOAC and thrombolysis
- RE-VERSE AD Trial (Pollack et al. NEJM 2015) - Idarucizumab for dabigatran
- ANNEXA-4 Trial (Connolly et al. NEJM 2016) - Andexanet alfa
"""

from datetime import datetime, timedelta

from stroke_engine.core.models import CenterType, StrokeCase
from stroke_engine.decision import evaluate_case


class TestDOACContraindication:
    """Tests for DOAC as contraindication for tPA."""

    def test_recent_apixaban_contraindicated(self):
        """
        Patient on apixaban with recent dose should be tPA ineligible.

        AHA/ASA 2019: DOACs generally contraindicate tPA.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=6,  # Recent dose
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False
        # Check DOAC criterion
        doac_criteria = [c for c in result.tpa_eligibility.criteria if "doac" in c.name.lower()]
        assert len(doac_criteria) > 0
        assert doac_criteria[0].met is False

    def test_recent_rivaroxaban_contraindicated(self):
        """Patient on rivaroxaban with recent dose should be tPA ineligible."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="rivaroxaban",
            last_anticoagulant_dose_hours=12,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False

    def test_recent_dabigatran_contraindicated(self):
        """Patient on dabigatran with recent dose should be tPA ineligible."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="dabigatran",
            last_anticoagulant_dose_hours=8,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False

    def test_unknown_doac_timing_contraindicated(self):
        """
        Patient on DOAC with unknown timing should be contraindicated.

        When last dose timing is unknown, cannot safely give tPA.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=None,  # Unknown!
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


class TestDOACTimeWindow:
    """Tests for DOAC timing allowing tPA."""

    def test_doac_over_48_hours_eligible(self):
        """
        Patient with last DOAC dose >48h ago may be tPA eligible.

        AHA/ASA 2019 / Seiffge et al.: >48h with normal renal function
        may allow thrombolysis.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=52,  # >48h ago
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        # With >48h since DOAC, should be eligible (if other criteria met)
        doac_criteria = [c for c in result.tpa_eligibility.criteria if "doac" in c.name.lower()]
        assert len(doac_criteria) > 0
        assert doac_criteria[0].met is True

    def test_doac_exactly_48_hours_borderline(self):
        """Patient with exactly 48h since DOAC is borderline."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="rivaroxaban",
            last_anticoagulant_dose_hours=48,  # Exactly at threshold
        )
        result = evaluate_case(case)
        # At exactly 48h, should meet criteria
        doac_criteria = [c for c in result.tpa_eligibility.criteria if "doac" in c.name.lower()]
        assert len(doac_criteria) > 0


class TestDOACReversal:
    """Tests for DOAC reversal agents enabling tPA."""

    def test_dabigatran_with_idarucizumab_eligible(self):
        """
        Dabigatran patient with idarucizumab reversal may be tPA eligible.

        RE-VERSE AD Trial showed idarucizumab fully reverses dabigatran.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="dabigatran",
            last_anticoagulant_dose_hours=4,  # Recent dose
            anticoagulant_reversal_given=True,  # Idarucizumab given
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        # With reversal, DOAC should not prevent tPA
        doac_criteria = [c for c in result.tpa_eligibility.criteria if "doac" in c.name.lower()]
        assert len(doac_criteria) > 0
        assert doac_criteria[0].met is True

    def test_apixaban_with_reversal_eligible(self):
        """Factor Xa inhibitor with reversal (andexanet alfa) may be eligible."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=3,
            anticoagulant_reversal_given=True,
        )
        result = evaluate_case(case)
        doac_criteria = [c for c in result.tpa_eligibility.criteria if "doac" in c.name.lower()]
        assert len(doac_criteria) > 0
        assert doac_criteria[0].met is True


class TestDOACLevel:
    """Tests for DOAC level-based eligibility."""

    def test_subtherapeutic_doac_level_eligible(self):
        """
        Patient with confirmed subtherapeutic DOAC level may be tPA eligible.

        If drug level testing confirms DOAC is subtherapeutic,
        thrombolysis may be considered.
        """
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="rivaroxaban",
            last_anticoagulant_dose_hours=20,  # <48h but level known
            doac_level_known=True,
            doac_level_subtherapeutic=True,
        )
        result = evaluate_case(case)
        doac_criteria = [c for c in result.tpa_eligibility.criteria if "doac" in c.name.lower()]
        assert len(doac_criteria) > 0
        assert doac_criteria[0].met is True

    def test_therapeutic_doac_level_contraindicated(self):
        """Patient with therapeutic DOAC level should be contraindicated."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=10,
            doac_level_known=True,
            doac_level_subtherapeutic=False,  # Level is therapeutic
        )
        result = evaluate_case(case)
        # Therapeutic DOAC level means still anticoagulated
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


class TestWarfarinVsDOAC:
    """Tests comparing warfarin and DOAC handling."""

    def test_warfarin_uses_inr_not_doac_logic(self):
        """Warfarin patients should use INR, not DOAC timing logic."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            inr=1.3,  # Below threshold
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="warfarin",
        )
        result = evaluate_case(case)
        # Should have INR criterion, not DOAC criterion
        inr_criteria = [c for c in result.tpa_eligibility.criteria if "inr" in c.name.lower()]
        doac_criteria = [c for c in result.tpa_eligibility.criteria if "doac" in c.name.lower()]
        assert len(inr_criteria) > 0
        assert len(doac_criteria) == 0

    def test_high_inr_warfarin_contraindicated(self):
        """High INR on warfarin should contraindicate tPA."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            inr=2.5,  # Above threshold
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="warfarin",
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


class TestDOACMissingData:
    """Tests for missing data warnings with DOAC patients."""

    def test_missing_doac_timing_warning(self):
        """Should warn when DOAC timing is unknown."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=12,
            sbp_mmhg=170,
            center_type=CenterType.PRIMARY,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=None,
        )
        result = evaluate_case(case)
        # Should have missing data about DOAC timing
        assert any("doac" in msg.lower() for msg in result.missing_data)
