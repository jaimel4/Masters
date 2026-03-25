"""Tests for the stroke risk screening engine.

Covers CHA₂DS₂-VASc, ABCD², ESRS, Framingham, ML prediction,
INTERSTROKE risk factors, and comprehensive evaluation logic.

~50 tests total.
"""

from unittest.mock import MagicMock

import pytest

from stroke_engine.core.models import (
    AnticoagulationAdvice,
    MLPredictionResult,
    RecurrenceRisk,
    ScreeningCase,
    ScreeningResult,
    TIARiskLevel,
)
from stroke_engine.decision.screening import ScreeningEngine


@pytest.fixture
def engine():
    """Create a ScreeningEngine with default config."""
    return ScreeningEngine()


def _make_case(**overrides) -> ScreeningCase:
    """Helper to build a ScreeningCase with sensible defaults."""
    defaults = {
        "patient_age": 50,
        "patient_sex": "male",
    }
    defaults.update(overrides)
    return ScreeningCase(**defaults)


# ======================================================================
# CHA₂DS₂-VASc Tests
# ======================================================================


class TestCHA2DS2VASc:
    """Tests for CHA₂DS₂-VASc scoring (Lip et al. 2010)."""

    def test_score_zero_young_male_no_risk(self, engine):
        """Young male with no risk factors → score 0."""
        case = _make_case(patient_age=50, patient_sex="male")
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 0
        assert result.anticoagulation == AnticoagulationAdvice.NOT_INDICATED
        assert result.annual_stroke_risk_pct == 0.0

    def test_score_max_all_factors(self, engine):
        """All risk factors present → score 9."""
        case = _make_case(
            patient_age=80,
            patient_sex="female",
            has_chf=True,
            has_hypertension=True,
            has_diabetes=True,
            prior_stroke_tia=True,
            has_vascular_disease=True,
        )
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 9
        assert result.anticoagulation == AnticoagulationAdvice.RECOMMENDED
        assert result.annual_stroke_risk_pct == 15.2

    def test_male_score_2_anticoag_recommended(self, engine):
        """Male with score ≥2 → anticoagulation recommended."""
        case = _make_case(
            patient_age=50,
            patient_sex="male",
            has_hypertension=True,
            has_diabetes=True,
        )
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 2
        assert result.anticoagulation == AnticoagulationAdvice.RECOMMENDED

    def test_male_score_1_consider(self, engine):
        """Male with score 1 → consider anticoagulation."""
        case = _make_case(patient_age=50, patient_sex="male", has_hypertension=True)
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 1
        assert result.anticoagulation == AnticoagulationAdvice.CONSIDER

    def test_female_score_1_not_indicated(self, engine):
        """Female score 1 (sex alone) → not indicated."""
        case = _make_case(patient_age=50, patient_sex="female")
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 1
        assert result.anticoagulation == AnticoagulationAdvice.NOT_INDICATED

    def test_female_score_2_consider(self, engine):
        """Female with score 2 → consider anticoagulation."""
        case = _make_case(patient_age=50, patient_sex="female", has_hypertension=True)
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 2
        assert result.anticoagulation == AnticoagulationAdvice.CONSIDER

    def test_female_score_3_recommended(self, engine):
        """Female with score ≥3 → anticoagulation recommended."""
        case = _make_case(
            patient_age=50,
            patient_sex="female",
            has_hypertension=True,
            has_diabetes=True,
        )
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 3
        assert result.anticoagulation == AnticoagulationAdvice.RECOMMENDED

    def test_age_75_plus_gives_2_points(self, engine):
        """Age ≥75 → 2 points (not 1)."""
        case = _make_case(patient_age=75, patient_sex="male")
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 2

    def test_age_65_to_74_gives_1_point(self, engine):
        """Age 65-74 → 1 point."""
        case = _make_case(patient_age=70, patient_sex="male")
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 1

    def test_prior_stroke_gives_2_points(self, engine):
        """Prior stroke/TIA → 2 points."""
        case = _make_case(patient_age=50, patient_sex="male", prior_stroke_tia=True)
        result = engine.calculate_cha2ds2_vasc(case)
        assert result.score == 2

    def test_annual_risk_lookup(self, engine):
        """Various scores map to correct annual risk."""
        for score_val, expected_risk in [(0, 0.0), (3, 3.2), (5, 6.7), (9, 15.2)]:
            risk = engine._annual_risk.get(score_val, 0.0)
            assert risk == expected_risk

    def test_rationale_contains_score(self, engine):
        """Rationale string includes the score value."""
        case = _make_case(patient_age=50, patient_sex="male", has_hypertension=True)
        result = engine.calculate_cha2ds2_vasc(case)
        assert "1" in result.rationale


# ======================================================================
# ABCD² Tests
# ======================================================================


class TestABCD2:
    """Tests for ABCD² scoring (Johnston et al. 2007)."""

    def test_score_zero_young_no_features(self, engine):
        """Young patient with no features → score 0, low risk."""
        case = _make_case(patient_age=50, is_tia_presentation=True)
        result = engine.calculate_abcd2(case)
        assert result.score == 0
        assert result.risk_level == TIARiskLevel.LOW

    def test_score_max(self, engine):
        """All components present → score 7."""
        case = _make_case(
            patient_age=65,
            is_tia_presentation=True,
            sbp_mmhg=160,
            tia_unilateral_weakness=True,
            tia_duration_minutes=90,
            has_diabetes=True,
        )
        result = engine.calculate_abcd2(case)
        assert result.score == 7
        assert result.risk_level == TIARiskLevel.HIGH
        assert result.two_day_stroke_risk_pct == 8.1

    def test_moderate_risk_band(self, engine):
        """Score 4-5 → moderate risk."""
        case = _make_case(
            patient_age=65,
            is_tia_presentation=True,
            sbp_mmhg=150,
            tia_speech_impairment=True,
            has_diabetes=True,
        )
        result = engine.calculate_abcd2(case)
        assert result.score == 4
        assert result.risk_level == TIARiskLevel.MODERATE
        assert result.two_day_stroke_risk_pct == 4.1

    def test_bp_threshold_sbp_140(self, engine):
        """SBP ≥140 → 1 point."""
        case = _make_case(patient_age=50, is_tia_presentation=True, sbp_mmhg=140)
        result = engine.calculate_abcd2(case)
        assert result.score == 1

    def test_bp_threshold_dbp_90(self, engine):
        """DBP ≥90 → 1 point (when SBP <140)."""
        case = _make_case(patient_age=50, is_tia_presentation=True, sbp_mmhg=130, dbp_mmhg=95)
        result = engine.calculate_abcd2(case)
        assert result.score == 1

    def test_weakness_over_speech(self, engine):
        """Weakness (2 points) takes priority over speech (1 point)."""
        case = _make_case(
            patient_age=50,
            is_tia_presentation=True,
            tia_unilateral_weakness=True,
            tia_speech_impairment=True,
        )
        result = engine.calculate_abcd2(case)
        # Only weakness counted (2 pts), not both
        assert result.score == 2

    def test_duration_10_to_59_gives_1(self, engine):
        """Duration 10-59 min → 1 point."""
        case = _make_case(patient_age=50, is_tia_presentation=True, tia_duration_minutes=30)
        result = engine.calculate_abcd2(case)
        assert result.score == 1

    def test_duration_60_plus_gives_2(self, engine):
        """Duration ≥60 min → 2 points."""
        case = _make_case(patient_age=50, is_tia_presentation=True, tia_duration_minutes=60)
        result = engine.calculate_abcd2(case)
        assert result.score == 2


# ======================================================================
# ESRS Tests
# ======================================================================


class TestESRS:
    """Tests for Essen Stroke Risk Score (Weimar et al. 2009)."""

    def test_score_zero_young_no_factors(self, engine):
        """Young patient, no factors → score 0, low risk."""
        case = _make_case(patient_age=50)
        result = engine.calculate_esrs(case)
        assert result.score == 0
        assert result.risk_level == RecurrenceRisk.LOW

    def test_high_risk_cutoff(self, engine):
        """Score ≥3 → high recurrence risk."""
        case = _make_case(
            patient_age=70,
            has_hypertension=True,
            has_diabetes=True,
        )
        result = engine.calculate_esrs(case)
        assert result.score == 3
        assert result.risk_level == RecurrenceRisk.HIGH

    def test_age_bands(self, engine):
        """Age scoring: <65→0, 65-75→1, >75→2."""
        case_young = _make_case(patient_age=50)
        case_mid = _make_case(patient_age=70)
        case_old = _make_case(patient_age=80)
        assert engine.calculate_esrs(case_young).score == 0
        assert engine.calculate_esrs(case_mid).score == 1
        assert engine.calculate_esrs(case_old).score == 2

    def test_max_score_all_factors(self, engine):
        """All factors present → maximum score."""
        case = _make_case(
            patient_age=80,
            has_hypertension=True,
            has_diabetes=True,
            prior_mi=True,
            other_cvd_not_mi_stroke=True,
            has_pad=True,
            current_smoker=True,
            prior_tia_additional=True,
        )
        result = engine.calculate_esrs(case)
        assert result.score == 9
        assert result.risk_level == RecurrenceRisk.HIGH


# ======================================================================
# Framingham Tests
# ======================================================================


class TestFramingham:
    """Tests for Framingham Stroke Risk Profile (Wolf et al. 1991)."""

    def test_male_low_risk(self, engine):
        """Young healthy male → low 10-year risk."""
        case = _make_case(patient_age=50, patient_sex="male", sbp_mmhg=120)
        result = engine.calculate_framingham(case)
        assert result.ten_year_risk_pct <= 10.0
        assert result.risk_category == "Low"

    def test_female_low_risk(self, engine):
        """Young healthy female → low 10-year risk."""
        case = _make_case(patient_age=50, patient_sex="female", sbp_mmhg=120)
        result = engine.calculate_framingham(case)
        assert result.ten_year_risk_pct <= 10.0
        assert result.risk_category == "Low"

    def test_high_risk_multiple_factors(self, engine):
        """Elderly patient with multiple risk factors → high risk."""
        case = _make_case(
            patient_age=80,
            patient_sex="male",
            sbp_mmhg=180,
            on_hypertension_treatment=True,
            has_diabetes=True,
            current_smoker=True,
            has_af=True,
            has_lvh=True,
            prior_cvd=True,
        )
        result = engine.calculate_framingham(case)
        assert result.ten_year_risk_pct >= 20.0
        assert result.risk_category == "High"

    def test_treated_vs_untreated_bp(self, engine):
        """Treated hypertension assigns more points than untreated at same SBP."""
        base = {"patient_age": 60, "patient_sex": "male", "sbp_mmhg": 160}
        case_treated = _make_case(**base, on_hypertension_treatment=True)
        case_untreated = _make_case(**base, on_hypertension_treatment=False)
        result_treated = engine.calculate_framingham(case_treated)
        result_untreated = engine.calculate_framingham(case_untreated)
        assert result_treated.points >= result_untreated.points

    def test_probability_bounds(self, engine):
        """10-year risk is always in [0, 100]."""
        for age in [18, 50, 90, 120]:
            case = _make_case(patient_age=age, patient_sex="male")
            result = engine.calculate_framingham(case)
            assert 0.0 <= result.ten_year_risk_pct <= 100.0


# ======================================================================
# ML Prediction Tests
# ======================================================================


class TestMLPrediction:
    """Tests for ML stroke risk prediction."""

    def test_model_missing_returns_none(self, engine):
        """If model file doesn't exist, predict_ml returns None."""
        case = _make_case(avg_glucose_level=100.0, bmi=25.0)
        result = engine.predict_ml(case)
        assert result is None

    def test_missing_features_returns_none(self, engine):
        """If required features missing, returns None."""
        case = _make_case()  # No avg_glucose_level or bmi
        result = engine.predict_ml(case)
        assert result is None

    def test_model_available_returns_result(self):
        """When model is loaded, predict_ml returns MLPredictionResult."""
        engine = ScreeningEngine()
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = [[0.8, 0.2]]
        mock_model.feature_importances_ = [0.3, 0.2, 0.1, 0.15, 0.1, 0.05, 0.05, 0.05]
        engine._ml_model = mock_model
        engine._ml_model_loaded = True

        case = _make_case(avg_glucose_level=120.0, bmi=28.0)
        result = engine.predict_ml(case)
        assert result is not None
        assert isinstance(result, MLPredictionResult)
        assert 0.0 <= result.stroke_probability <= 1.0
        assert result.model_name == "random_forest"

    def test_probability_maps_to_risk_category(self):
        """Probability thresholds map to correct risk categories."""
        engine = ScreeningEngine()
        engine._ml_model_loaded = True

        for proba, expected_cat in [(0.05, "low"), (0.20, "moderate"), (0.50, "high")]:
            mock_model = MagicMock()
            mock_model.predict_proba.return_value = [[1 - proba, proba]]
            engine._ml_model = mock_model
            case = _make_case(avg_glucose_level=100.0, bmi=25.0)
            result = engine.predict_ml(case)
            assert result is not None
            assert result.risk_category == expected_cat

    def test_feature_importance_ranking(self):
        """Top features are returned in importance order."""
        engine = ScreeningEngine()
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = [[0.7, 0.3]]
        mock_model.feature_importances_ = [0.4, 0.1, 0.05, 0.25, 0.1, 0.02, 0.03, 0.05]
        engine._ml_model = mock_model
        engine._ml_model_loaded = True

        case = _make_case(avg_glucose_level=100.0, bmi=25.0)
        result = engine.predict_ml(case)
        assert result is not None
        assert result.top_features[0] == "age"  # Highest importance (0.4)
        assert len(result.top_features) == 5


# ======================================================================
# INTERSTROKE Tests
# ======================================================================


class TestINTERSTROKE:
    """Tests for INTERSTROKE modifiable risk factor counting."""

    def test_zero_factors(self, engine):
        """No risk factors → count 0."""
        case = _make_case()
        factors, count = engine._count_interstroke_factors(case)
        assert count == 0
        assert factors == []

    def test_single_factor(self, engine):
        """One risk factor → count 1."""
        case = _make_case(has_hypertension=True)
        factors, count = engine._count_interstroke_factors(case)
        assert count == 1
        assert "Hypertension" in factors[0]

    def test_multiple_factors(self, engine):
        """Multiple risk factors correctly counted."""
        case = _make_case(
            has_hypertension=True,
            has_diabetes=True,
            current_smoker=True,
            has_af=True,
            bmi=30.0,
            prior_cvd=True,
        )
        factors, count = engine._count_interstroke_factors(case)
        # hypertension, obesity (bmi>=25), smoker, cardiac (AF), diabetes, prior_cvd = 6
        assert count == 6


# ======================================================================
# Comprehensive Evaluation Tests
# ======================================================================


class TestComprehensiveEvaluation:
    """Tests for the evaluate() method that runs all applicable scores."""

    def test_af_triggers_cha2ds2_vasc(self, engine):
        """AF patient gets CHA₂DS₂-VASc score."""
        case = _make_case(has_af=True)
        result = engine.evaluate(case)
        assert result.cha2ds2_vasc is not None
        assert "CHA2DS2-VASc" in result.scores_computed

    def test_no_af_skips_cha2ds2_vasc(self, engine):
        """Non-AF patient does not get CHA₂DS₂-VASc."""
        case = _make_case(has_af=False)
        result = engine.evaluate(case)
        assert result.cha2ds2_vasc is None
        assert "CHA2DS2-VASc" not in result.scores_computed

    def test_tia_triggers_abcd2(self, engine):
        """TIA presentation gets ABCD² score."""
        case = _make_case(is_tia_presentation=True)
        result = engine.evaluate(case)
        assert result.abcd2 is not None
        assert "ABCD2" in result.scores_computed

    def test_no_tia_skips_abcd2(self, engine):
        """Non-TIA patient does not get ABCD²."""
        case = _make_case(is_tia_presentation=False)
        result = engine.evaluate(case)
        assert result.abcd2 is None
        assert "ABCD2" not in result.scores_computed

    def test_always_computes_esrs_and_framingham(self, engine):
        """ESRS and Framingham are always computed."""
        case = _make_case()
        result = engine.evaluate(case)
        assert result.esrs is not None
        assert result.framingham is not None
        assert "ESRS" in result.scores_computed
        assert "Framingham" in result.scores_computed

    def test_interstroke_counted(self, engine):
        """INTERSTROKE factors are always counted."""
        case = _make_case(has_hypertension=True, current_smoker=True)
        result = engine.evaluate(case)
        assert result.interstroke_count == 2
        assert len(result.interstroke_risk_factors) == 2

    def test_ml_included_when_available(self):
        """ML prediction included when model is loaded."""
        engine = ScreeningEngine()
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = [[0.85, 0.15]]
        mock_model.feature_importances_ = [0.3, 0.2, 0.1, 0.15, 0.1, 0.05, 0.05, 0.05]
        engine._ml_model = mock_model
        engine._ml_model_loaded = True

        case = _make_case(avg_glucose_level=100.0, bmi=25.0)
        result = engine.evaluate(case)
        assert result.ml_prediction is not None
        assert "ML_prediction" in result.scores_computed

    def test_engine_version_in_result(self, engine):
        """Engine version is set in result."""
        case = _make_case()
        result = engine.evaluate(case)
        assert result.engine_version == "0.1.0"

    def test_guidelines_referenced(self, engine):
        """Guidelines referenced list is populated."""
        case = _make_case(has_af=True, is_tia_presentation=True)
        result = engine.evaluate(case)
        assert len(result.guidelines_referenced) >= 4


# ======================================================================
# Edge Cases
# ======================================================================


class TestEdgeCases:
    """Edge case and boundary value tests."""

    def test_minimum_age(self, engine):
        """Age 18 (minimum) doesn't crash."""
        case = _make_case(patient_age=18)
        result = engine.evaluate(case)
        assert result.esrs.score == 0  # No age points at 18

    def test_maximum_age(self, engine):
        """Age 120 (maximum) doesn't crash."""
        case = _make_case(patient_age=120)
        result = engine.evaluate(case)
        assert result.esrs is not None

    def test_missing_bp_for_abcd2(self, engine):
        """ABCD² with no BP data → BP component scores 0."""
        case = _make_case(patient_age=65, is_tia_presentation=True)
        result = engine.calculate_abcd2(case)
        assert result.score == 1  # Only age point

    def test_missing_duration_for_abcd2(self, engine):
        """ABCD² with no TIA duration → duration component scores 0."""
        case = _make_case(patient_age=65, is_tia_presentation=True, sbp_mmhg=150)
        result = engine.calculate_abcd2(case)
        assert result.score == 2  # Age + BP only


# ======================================================================
# Module-level convenience function
# ======================================================================


class TestModuleFunction:
    """Test the module-level evaluate_screening function."""

    def test_convenience_function(self):
        """evaluate_screening() returns a ScreeningResult."""
        from stroke_engine.decision.screening import evaluate_screening

        case = _make_case(has_af=True)
        result = evaluate_screening(case)
        assert isinstance(result, ScreeningResult)
        assert result.cha2ds2_vasc is not None
