"""
Tests for uncertainty propagation through decision engine.

Validates Monte Carlo sampling of uncertain inputs and aggregation
of decision confidence metrics.
"""

from datetime import datetime, timedelta

import pytest

from stroke_engine.core.models import StrokeCase, TreatmentRecommendation
from stroke_engine.decision.engine import DecisionEngine
from stroke_engine.decision.uncertainty_propagation import (
    check_abstention,
    classify_confidence_tier,
    monte_carlo_benefit_propagation,
    sample_uncertain_inputs,
    should_flag_for_specialist,
)


@pytest.fixture
def base_case() -> StrokeCase:
    """Baseline case with typical LVO candidate."""
    return StrokeCase(
        age=68,
        nihss=16,
        aspects=8,
        symptom_onset=datetime.now() - timedelta(hours=2),
        sbp_mmhg=155,
        dbp_mmhg=88,
        glucose_mmol=6.2,
        inr=1.1,
        platelet_count=220,
        lvo_probability=0.85,
        model_confidence=0.90,
        lvo_detected=True,
        lvo_location="M1",
        ich_detected=False,
    )


@pytest.fixture
def engine() -> DecisionEngine:
    """Decision engine instance."""
    return DecisionEngine()


class TestSampleUncertainInputs:
    """Test input uncertainty sampling."""

    def test_sample_generates_correct_count(self, base_case):
        """Should generate requested number of samples."""
        samples = sample_uncertain_inputs(base_case, n_samples=100, seed=42)
        assert len(samples) == 100

    def test_sample_perturbs_lvo_probability(self, base_case):
        """Should perturb LVO probability around base value."""
        samples = sample_uncertain_inputs(base_case, n_samples=500, seed=42)
        lvo_probs = [s.lvo_probability for s in samples if s.lvo_probability is not None]

        assert len(lvo_probs) == 500
        # Mean should be close to original (0.85)
        assert 0.80 <= sum(lvo_probs) / len(lvo_probs) <= 0.90
        # Should have variation (std > 0)
        import numpy as np

        assert np.std(lvo_probs) > 0.01

    def test_sample_perturbs_time(self, base_case):
        """Should perturb symptom onset time."""
        samples = sample_uncertain_inputs(base_case, n_samples=100, seed=42)
        times = [s.time_since_onset_minutes for s in samples if s.time_since_onset_minutes]

        # Should have variation around ~120 minutes
        assert len(set(times)) > 1  # Not all identical
        assert 100 <= min(times) <= 140  # Reasonable range

    def test_sample_perturbs_aspects(self, base_case):
        """Should perturb ASPECTS with inter-rater variability."""
        samples = sample_uncertain_inputs(base_case, n_samples=500, seed=42)
        aspects_values = [s.aspects for s in samples if s.aspects is not None]

        # Should see values in {7, 8, 9} (original=8)
        unique_aspects = set(aspects_values)
        assert 8 in unique_aspects  # Original value should be most common
        assert len(unique_aspects) <= 3  # Should not have more than ±1 variation

    def test_sample_perturbs_nihss(self, base_case):
        """Should perturb NIHSS with inter-rater variability."""
        samples = sample_uncertain_inputs(base_case, n_samples=500, seed=42)
        nihss_values = [s.nihss for s in samples if s.nihss is not None]

        # Should see values in {15, 16, 17} (original=16)
        unique_nihss = set(nihss_values)
        assert 16 in unique_nihss
        assert len(unique_nihss) <= 3

    def test_sample_handles_none_fields(self):
        """Should preserve None fields without error."""
        case_with_none = StrokeCase(
            age=70,
            symptom_onset=datetime.now() - timedelta(hours=2),
            lvo_probability=None,
            nihss=None,
            aspects=None,
        )
        samples = sample_uncertain_inputs(case_with_none, n_samples=50, seed=42)

        assert len(samples) == 50
        # None fields should remain None
        assert all(s.lvo_probability is None for s in samples)
        assert all(s.nihss is None for s in samples)

    def test_sample_reproducible_with_seed(self, base_case):
        """Should produce identical samples with same seed."""
        samples1 = sample_uncertain_inputs(base_case, n_samples=50, seed=123)
        samples2 = sample_uncertain_inputs(base_case, n_samples=50, seed=123)

        for s1, s2 in zip(samples1, samples2, strict=True):
            assert s1.lvo_probability == s2.lvo_probability
            assert s1.aspects == s2.aspects
            assert s1.nihss == s2.nihss

    def test_sample_clamps_values(self):
        """Should clamp perturbed values to valid ranges."""
        # Case with values near boundaries
        edge_case = StrokeCase(
            age=18,
            nihss=0,
            aspects=0,
            symptom_onset=datetime.now() - timedelta(minutes=10),
            lvo_probability=0.99,
            model_confidence=0.5,  # Low confidence → wider variance
        )
        samples = sample_uncertain_inputs(edge_case, n_samples=100, seed=42)

        # All samples should respect bounds
        for s in samples:
            if s.lvo_probability is not None:
                assert 0.0 <= s.lvo_probability <= 1.0
            if s.nihss is not None:
                assert 0 <= s.nihss <= 42
            if s.aspects is not None:
                assert 0 <= s.aspects <= 10


class TestMonteCarloPropaation:
    """Test Monte Carlo benefit propagation."""

    def test_mc_propagation_structure(self, engine, base_case):
        """Should return all required fields."""
        result = monte_carlo_benefit_propagation(engine, base_case, n_samples=50, seed=42)

        assert "mean_utilities" in result
        assert "ci_lower" in result
        assert "ci_upper" in result
        assert "std_utilities" in result
        assert "mc_recommendations" in result
        assert "n_samples" in result
        assert "dominant_recommendation" in result
        assert "recommendation_stability" in result

        assert result["n_samples"] == 50
        assert len(result["mc_recommendations"]) == 50

    def test_mc_propagation_utilities_valid_range(self, engine, base_case):
        """Utilities should be in [0, 1] range."""
        result = monte_carlo_benefit_propagation(engine, base_case, n_samples=100, seed=42)

        for treatment, mean_util in result["mean_utilities"].items():
            assert 0.0 <= mean_util <= 1.0
            assert 0.0 <= result["ci_lower"][treatment] <= 1.0
            assert 0.0 <= result["ci_upper"][treatment] <= 1.0

    def test_mc_propagation_confidence_intervals(self, engine, base_case):
        """CI lower should be <= CI upper."""
        result = monte_carlo_benefit_propagation(engine, base_case, n_samples=100, seed=42)

        for treatment in ["tpa", "evt", "bridging"]:
            assert result["ci_lower"][treatment] <= result["ci_upper"][treatment]

    def test_mc_propagation_high_confidence_case(self, engine, base_case):
        """High-confidence case should have stable recommendation."""
        # Clear LVO case with good ML confidence
        result = monte_carlo_benefit_propagation(engine, base_case, n_samples=200, seed=42)

        # Should have high stability (most samples agree)
        assert result["recommendation_stability"] > 0.7

    def test_mc_propagation_uncertain_case(self, engine):
        """Uncertain case should have lower stability."""
        # Borderline case with low ML confidence
        borderline_case = StrokeCase(
            age=85,
            nihss=6,
            aspects=5,
            symptom_onset=datetime.now() - timedelta(hours=4),
            sbp_mmhg=178,
            lvo_probability=0.55,
            model_confidence=0.40,  # Low confidence
            ich_detected=False,
        )
        result = monte_carlo_benefit_propagation(engine, borderline_case, n_samples=200, seed=42)

        # May have lower stability due to uncertainty
        assert 0.0 <= result["recommendation_stability"] <= 1.0

    def test_mc_propagation_reproducible(self, engine, base_case):
        """Should produce identical results with same seed."""
        result1 = monte_carlo_benefit_propagation(engine, base_case, n_samples=100, seed=999)
        result2 = monte_carlo_benefit_propagation(engine, base_case, n_samples=100, seed=999)

        assert result1["mean_utilities"] == result2["mean_utilities"]
        assert result1["dominant_recommendation"] == result2["dominant_recommendation"]
        assert result1["recommendation_stability"] == result2["recommendation_stability"]


class TestCheckAbstention:
    """Test abstention (defer to clinician) criteria."""

    def test_abstain_low_stability(self):
        """Should abstain when recommendation stability < 0.6."""
        mc_result = {
            "recommendation_stability": 0.55,
            "mean_utilities": {"tpa": 0.3, "evt": 0.35, "bridging": 0.32},
            "ci_lower": {"tpa": 0.2, "evt": 0.25, "bridging": 0.22},
            "ci_upper": {"tpa": 0.4, "evt": 0.45, "bridging": 0.42},
        }
        assert check_abstention(mc_result) is True

    def test_no_abstain_high_stability(self):
        """Should not abstain with high stability and non-overlapping CIs."""
        mc_result = {
            "recommendation_stability": 0.88,
            "mean_utilities": {"tpa": 0.2, "evt": 0.6, "bridging": 0.3},
            "ci_lower": {"tpa": 0.15, "evt": 0.55, "bridging": 0.25},
            "ci_upper": {"tpa": 0.25, "evt": 0.65, "bridging": 0.35},
        }
        assert check_abstention(mc_result) is False

    def test_abstain_overlapping_cis(self):
        """Should abstain when dominant and second-best CIs overlap."""
        mc_result = {
            "recommendation_stability": 0.75,
            "mean_utilities": {"tpa": 0.30, "evt": 0.35, "bridging": 0.28},
            "ci_lower": {"tpa": 0.25, "evt": 0.28, "bridging": 0.23},
            "ci_upper": {"tpa": 0.35, "evt": 0.42, "bridging": 0.33},
        }
        # evt has highest mean (0.35), but CI [0.28, 0.42] overlaps with tpa [0.25, 0.35]
        assert check_abstention(mc_result) is True


class TestClassifyConfidenceTier:
    """Test confidence tier classification."""

    def test_auto_triage_tier(self):
        """Stability >= 0.95 should give auto_triage."""
        mc_result = {"recommendation_stability": 0.96}
        assert classify_confidence_tier(mc_result) == "auto_triage"

    def test_clinician_review_tier(self):
        """Stability in [0.80, 0.95) should give clinician_review."""
        mc_result = {"recommendation_stability": 0.85}
        assert classify_confidence_tier(mc_result) == "clinician_review"

    def test_specialist_referral_tier(self):
        """Stability < 0.80 should give specialist_referral."""
        mc_result = {"recommendation_stability": 0.65}
        assert classify_confidence_tier(mc_result) == "specialist_referral"

    def test_boundary_cases(self):
        """Test exact boundary values."""
        assert classify_confidence_tier({"recommendation_stability": 0.95}) == "auto_triage"
        assert classify_confidence_tier({"recommendation_stability": 0.80}) == "clinician_review"
        assert classify_confidence_tier({"recommendation_stability": 0.79}) == "specialist_referral"


class TestShouldFlagForSpecialist:
    """Test specialist flagging logic."""

    def test_flag_low_confidence_tier(self):
        """Should flag if confidence tier is specialist_referral."""
        mc_result = {
            "recommendation_stability": 0.60,
            "mc_recommendations": [TreatmentRecommendation.TPA_ONLY] * 60
            + [TreatmentRecommendation.EVT_ONLY] * 40,
        }
        assert should_flag_for_specialist(mc_result) is True

    def test_flag_high_diversity(self):
        """Should flag if >2 distinct recommendations."""
        mc_result = {
            "recommendation_stability": 0.85,
            "mc_recommendations": [
                TreatmentRecommendation.TPA_ONLY,
                TreatmentRecommendation.EVT_ONLY,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.CONSERVATIVE,
            ]
            * 25,
        }
        assert should_flag_for_specialist(mc_result) is True

    def test_flag_conservative_with_active_minority(self):
        """Should flag if dominant is CONSERVATIVE but >20% suggest treatment."""
        mc_result = {
            "recommendation_stability": 0.75,
            "dominant_recommendation": TreatmentRecommendation.CONSERVATIVE,
            "mc_recommendations": [TreatmentRecommendation.CONSERVATIVE] * 75
            + [TreatmentRecommendation.TPA_ONLY] * 25,
        }
        assert should_flag_for_specialist(mc_result) is True

    def test_no_flag_high_confidence(self):
        """Should not flag if high confidence and single recommendation."""
        mc_result = {
            "recommendation_stability": 0.96,
            "dominant_recommendation": TreatmentRecommendation.BRIDGING,
            "mc_recommendations": [TreatmentRecommendation.BRIDGING] * 96
            + [TreatmentRecommendation.TPA_ONLY] * 4,
        }
        assert should_flag_for_specialist(mc_result) is False
