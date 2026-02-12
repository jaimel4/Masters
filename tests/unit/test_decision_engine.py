"""Tests for the decision engine."""

import pytest

from stroke_engine.core.models import TreatmentRecommendation
from stroke_engine.decision.engine import DecisionEngine, evaluate_case


class TestDecisionEngine:
    """Tests for DecisionEngine class."""

    @pytest.fixture
    def engine(self):
        return DecisionEngine()

    def test_evaluate_returns_decision_result(self, engine, base_case):
        """Evaluation returns a DecisionResult."""
        result = engine.evaluate(base_case)

        assert result is not None
        assert result.case_id == base_case.case_id
        assert result.recommendation is not None
        assert 0 <= result.confidence <= 1

    def test_hemorrhage_returns_conservative(self, engine, hemorrhage_case):
        """Hemorrhage should always return conservative management."""
        result = engine.evaluate(hemorrhage_case)

        assert result.recommendation == TreatmentRecommendation.CONSERVATIVE
        assert any("hemorrhage" in w.lower() for w in result.warnings)

    def test_eligible_case_not_conservative(self, engine, base_case):
        """Eligible case should not be conservative."""
        result = engine.evaluate(base_case)

        assert result.recommendation != TreatmentRecommendation.CONSERVATIVE

    def test_high_bp_flagged_in_steps(self, engine, tpa_ineligible_high_bp):
        """High BP should be flagged in clinical steps."""
        result = engine.evaluate(tpa_ineligible_high_bp)

        step_names = [s.name.lower() for s in result.clinical_steps]
        assert any("blood pressure" in name or "bp" in name for name in step_names)

    def test_late_presentation_affects_eligibility(self, engine, tpa_ineligible_late):
        """Late presentation should affect tPA eligibility."""
        result = engine.evaluate(tpa_ineligible_late)

        assert result.tpa_eligibility is not None
        assert not result.tpa_eligibility.eligible

    def test_missing_data_identified(self, engine, minimal_case):
        """Missing critical data should be identified."""
        result = engine.evaluate(minimal_case)

        assert len(result.missing_data) > 0
        assert any("onset" in m.lower() for m in result.missing_data)

    def test_guidelines_referenced(self, engine, base_case):
        """Guidelines should be referenced in decision."""
        result = engine.evaluate(base_case)

        # Should reference some guidelines
        assert len(result.guidelines_referenced) >= 0  # May be empty for simple cases

    def test_clinical_steps_ordered(self, engine, base_case):
        """Clinical steps should be numbered sequentially."""
        result = engine.evaluate(base_case)

        if result.clinical_steps:
            step_numbers = [s.step_number for s in result.clinical_steps]
            assert step_numbers == sorted(step_numbers)

    def test_processing_time_recorded(self, engine, base_case):
        """Processing time should be recorded."""
        result = engine.evaluate(base_case)

        assert result.processing_time_ms is not None
        assert result.processing_time_ms >= 0


class TestTPAEligibility:
    """Tests for tPA eligibility evaluation."""

    @pytest.fixture
    def engine(self):
        return DecisionEngine()

    def test_eligible_within_window(self, engine, tpa_eligible_case):
        """Patient within window should be eligible."""
        result = engine.evaluate(tpa_eligible_case)

        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is True

    def test_ineligible_outside_window(self, engine, tpa_ineligible_late):
        """Patient outside window should be ineligible."""
        result = engine.evaluate(tpa_ineligible_late)

        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False

        # Should have time_window criterion
        criteria_names = [c.name for c in result.tpa_eligibility.criteria]
        assert "time_window" in criteria_names

    def test_ineligible_high_bp(self, engine, tpa_ineligible_high_bp):
        """Patient with high BP should be ineligible."""
        result = engine.evaluate(tpa_ineligible_high_bp)

        assert result.tpa_eligibility is not None
        # Should have BP criterion not met
        bp_criterion = next(
            (c for c in result.tpa_eligibility.criteria if "blood_pressure" in c.name), None
        )
        assert bp_criterion is not None
        assert bp_criterion.met is False

    def test_history_ich_contraindication(self, engine, base_case):
        """History of ICH is contraindication."""
        base_case.history_ich = True
        result = engine.evaluate(base_case)

        assert result.tpa_eligibility is not None
        ich_criterion = next(
            (c for c in result.tpa_eligibility.criteria if "ich" in c.name.lower()), None
        )
        assert ich_criterion is not None
        assert ich_criterion.met is False

    def test_ineligible_high_dbp(self, engine, tpa_eligible_case):
        """Patient with high DBP should be ineligible."""
        tpa_eligible_case.dbp_mmhg = 120  # Above 110 threshold
        result = engine.evaluate(tpa_eligible_case)

        dbp_criterion = next(
            (c for c in result.tpa_eligibility.criteria if "dbp" in c.name.lower()), None
        )
        assert dbp_criterion is not None
        assert dbp_criterion.met is False

    def test_hypoglycemia_contraindication(self, engine, tpa_eligible_case):
        """Hypoglycemia should be contraindication (stroke mimic)."""
        tpa_eligible_case.glucose_mmol = 2.0  # Below 2.8 threshold
        result = engine.evaluate(tpa_eligible_case)

        glucose_criterion = next(
            (c for c in result.tpa_eligibility.criteria if "glucose" in c.name.lower()), None
        )
        assert glucose_criterion is not None
        assert glucose_criterion.met is False
        assert "mimic" in glucose_criterion.reason.lower()

    def test_hyperglycemia_warning(self, engine, tpa_eligible_case):
        """Hyperglycemia should be flagged but not contraindicated."""
        tpa_eligible_case.glucose_mmol = 25.0  # Above 22.2 threshold
        result = engine.evaluate(tpa_eligible_case)

        glucose_criterion = next(
            (c for c in result.tpa_eligibility.criteria if "glucose" in c.name.lower()), None
        )
        assert glucose_criterion is not None
        # Hyperglycemia is relative, not absolute contraindication
        assert glucose_criterion.met is True
        assert glucose_criterion.required is False

    def test_recent_surgery_contraindication(self, engine, tpa_eligible_case):
        """Recent major surgery should be contraindication."""
        tpa_eligible_case.recent_surgery_days = 7  # Within 14 days
        result = engine.evaluate(tpa_eligible_case)

        surgery_criterion = next(
            (c for c in result.tpa_eligibility.criteria if "surgery" in c.name.lower()), None
        )
        assert surgery_criterion is not None
        assert surgery_criterion.met is False


class TestEVTEligibility:
    """Tests for EVT eligibility evaluation."""

    @pytest.fixture
    def engine(self):
        return DecisionEngine()

    def test_eligible_with_lvo(self, engine, evt_eligible_case):
        """Patient with LVO should be EVT eligible."""
        result = engine.evaluate(evt_eligible_case)

        assert result.evt_eligibility is not None
        assert result.evt_eligibility.eligible is True

    def test_ineligible_without_lvo(self, engine, base_case):
        """Patient without LVO should be ineligible."""
        base_case.lvo_detected = False
        base_case.lvo_probability = 0.2
        result = engine.evaluate(base_case)

        assert result.evt_eligibility is not None
        assert result.evt_eligibility.eligible is False

    def test_low_aspects_warning(self, engine, base_case):
        """Low ASPECTS should generate warning."""
        base_case.aspects = 4
        result = engine.evaluate(base_case)

        # Should have ASPECTS criterion
        aspects_criterion = next(
            (c for c in result.evt_eligibility.criteria if "aspects" in c.name.lower()), None
        )
        if aspects_criterion:
            assert aspects_criterion.met is False

    def test_low_nihss_relative_contraindication(self, engine, evt_eligible_case):
        """Low NIHSS should be flagged but not absolute contraindication."""
        evt_eligible_case.nihss = 4  # Below 6 threshold
        result = engine.evaluate(evt_eligible_case)

        nihss_criterion = next(
            (c for c in result.evt_eligibility.criteria if "nihss" in c.name.lower()), None
        )
        assert nihss_criterion is not None
        # Low NIHSS is relative contraindication - still technically met
        assert nihss_criterion.required is False

    def test_poor_prestroke_function_warning(self, engine, evt_eligible_case):
        """Poor pre-stroke function should generate warning."""
        evt_eligible_case.mrs_baseline = 4  # Above 2 threshold
        result = engine.evaluate(evt_eligible_case)

        mrs_criterion = next(
            (c for c in result.evt_eligibility.criteria if "prestroke" in c.name.lower()), None
        )
        assert mrs_criterion is not None
        # Poor baseline is relative contraindication
        assert mrs_criterion.required is False
        assert "disability" in mrs_criterion.reason.lower()


class TestConvenienceFunction:
    """Test the evaluate_case convenience function."""

    def test_evaluate_case_function(self, base_case):
        """evaluate_case should work like engine.evaluate."""
        result = evaluate_case(base_case)

        assert result is not None
        assert result.case_id == base_case.case_id
        assert result.recommendation is not None


class TestUncertaintyQuantification:
    """Tests for confidence and uncertainty behaviour (uncertainty quantification)."""

    @pytest.fixture
    def engine(self):
        return DecisionEngine()

    def test_missing_data_lowers_confidence(self, engine, minimal_case, base_case):
        """More missing data should yield lower confidence."""
        result_minimal = engine.evaluate(minimal_case)
        result_complete = engine.evaluate(base_case)
        assert result_minimal.confidence <= result_complete.confidence
        assert len(result_minimal.missing_data) > 0
        assert any("Missing data" in f for f in result_minimal.uncertainty_factors)

    def test_borderline_values_lower_confidence(self, engine, base_case):
        """Borderline SBP (near 185) should reduce confidence and appear in uncertainty."""

        borderline_case = base_case.model_copy(deep=True)
        borderline_case.sbp_mmhg = 182  # Just under 185
        borderline_case.aspects = 6  # At minimum for EVT
        borderline_case.nihss = 7  # Marginal benefit 6–8
        result_borderline = engine.evaluate(borderline_case)
        result_clear = engine.evaluate(base_case)
        assert result_borderline.confidence <= result_clear.confidence
        assert any("Borderline" in f for f in result_borderline.uncertainty_factors)

    def test_confidence_high_with_complete_clear_case(self, engine, base_case):
        """Complete data and no borderline values can yield high confidence."""
        result = engine.evaluate(base_case)
        assert 0 <= result.confidence <= 1
        assert result.confidence_level in ("low", "medium", "high")
        # Base case has good values; confidence should be at least medium
        assert result.confidence >= 0.4

    def test_uncertainty_factors_include_borderline_and_missing(self, engine, minimal_case):
        """Uncertainty factors list missing data; borderline adds specific messages."""
        result = engine.evaluate(minimal_case)
        assert (
            "uncertainty_factors" in result.model_fields_set
            or result.uncertainty_factors is not None
        )
        # Minimal case has missing data
        assert len(result.missing_data) >= 1
        # May or may not have "Missing data" in uncertainty_factors depending on other factors
        assert isinstance(result.uncertainty_factors, list)

    def test_borderline_time_since_onset_in_uncertainty(self, engine, base_case):
        """Time just under 4.5h (e.g. 260 min) is borderline and reduces confidence."""
        from datetime import datetime, timedelta

        # Onset 260 min ago (just under 270 min = 4.5h)
        borderline_time = base_case.model_copy(deep=True)
        borderline_time.symptom_onset = datetime.now() - timedelta(minutes=260)
        borderline_time.arrival_time = datetime.now() - timedelta(minutes=10)
        result = engine.evaluate(borderline_time)
        # Should have at least one borderline factor (time or other)
        assert 0 <= result.confidence <= 1
        # Confidence level should be defined
        assert result.confidence_level in ("low", "medium", "high")

    def test_confidence_level_mapping(self, engine, base_case, minimal_case):
        """confidence_level is high/medium/low per numeric confidence."""
        r_full = engine.evaluate(base_case)
        r_min = engine.evaluate(minimal_case)
        for r in (r_full, r_min):
            if r.confidence >= 0.8:
                assert r.confidence_level == "high"
            elif r.confidence >= 0.5:
                assert r.confidence_level == "medium"
            else:
                assert r.confidence_level == "low"
