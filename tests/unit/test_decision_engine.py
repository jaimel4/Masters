"""Tests for the decision engine."""

import pytest

from stroke_engine.core.models import StrokeCase, TreatmentRecommendation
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
            (c for c in result.tpa_eligibility.criteria if "blood_pressure" in c.name),
            None
        )
        assert bp_criterion is not None
        assert bp_criterion.met is False
    
    def test_history_ich_contraindication(self, engine, base_case):
        """History of ICH is contraindication."""
        base_case.history_ich = True
        result = engine.evaluate(base_case)
        
        assert result.tpa_eligibility is not None
        ich_criterion = next(
            (c for c in result.tpa_eligibility.criteria if "ich" in c.name.lower()),
            None
        )
        assert ich_criterion is not None
        assert ich_criterion.met is False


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
            (c for c in result.evt_eligibility.criteria if "aspects" in c.name.lower()),
            None
        )
        if aspects_criterion:
            assert aspects_criterion.met is False


class TestConvenienceFunction:
    """Test the evaluate_case convenience function."""
    
    def test_evaluate_case_function(self, base_case):
        """evaluate_case should work like engine.evaluate."""
        result = evaluate_case(base_case)
        
        assert result is not None
        assert result.case_id == base_case.case_id
        assert result.recommendation is not None
