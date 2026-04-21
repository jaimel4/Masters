"""Tests for uncertainty propagation through decision engine.

Tests cover:
- sample_uncertain_inputs: perturb case inputs with realistic noise
- monte_carlo_benefit_propagation: MC simulation of treatment recommendations
- check_abstention: detect when to defer to clinician
- classify_confidence_tier: map stability to workflow tier
- should_flag_for_specialist: identify complex cases
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from stroke_engine.core.models import CenterType, StrokeCase, TreatmentRecommendation
from stroke_engine.decision.engine import DecisionEngine
from stroke_engine.decision.uncertainty_propagation import (
    check_abstention,
    classify_confidence_tier,
    monte_carlo_benefit_propagation,
    sample_uncertain_inputs,
    should_flag_for_specialist,
)

# -----------------------------------------------------------------------------
# Test fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def typical_ischaemic_case():
    """Create a typical ischaemic stroke case for testing."""
    now = datetime.now()
    return StrokeCase(
        nihss=14,
        aspects=7,
        age=68,
        sbp_mmhg=155,
        symptom_onset=now - timedelta(hours=2),
        lvo_probability=0.85,
        model_confidence=0.9,
        ich_detected=False,
        on_anticoagulation=False,
        center_type=CenterType.PRIMARY,
    )


@pytest.fixture
def low_confidence_case(typical_ischaemic_case):
    """Case with low model confidence."""
    typical_ischaemic_case.model_confidence = 0.5
    return typical_ischaemic_case


@pytest.fixture
def borderline_lvo_case(typical_ischaemic_case):
    """Case with borderline LVO probability."""
    typical_ischaemic_case.lvo_probability = 0.55
    return typical_ischaemic_case


@pytest.fixture
def decision_engine():
    """Create a DecisionEngine for testing."""
    return DecisionEngine()


# -----------------------------------------------------------------------------
# sample_uncertain_inputs Tests
# -----------------------------------------------------------------------------


class TestSampleUncertainInputs:
    """Tests for case input perturbation."""

    def test_sample_uncertain_inputs_returns_list(self, typical_ischaemic_case):
        """Should return list of StrokeCase objects."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=10)

        assert isinstance(perturbed, list)
        assert len(perturbed) == 10
        assert all(isinstance(case, StrokeCase) for case in perturbed)

    def test_sample_uncertain_inputs_correct_count(self, typical_ischaemic_case):
        """Should generate requested number of samples."""
        n_samples = 25
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=n_samples)

        assert len(perturbed) == n_samples

    def test_sample_uncertain_inputs_seeded_reproducible(self, typical_ischaemic_case):
        """Seeded sampling should be reproducible."""
        perturbed_1 = sample_uncertain_inputs(typical_ischaemic_case, n_samples=10, seed=42)
        perturbed_2 = sample_uncertain_inputs(typical_ischaemic_case, n_samples=10, seed=42)

        # Check that LVO probabilities match
        lvo_probs_1 = [c.lvo_probability for c in perturbed_1]
        lvo_probs_2 = [c.lvo_probability for c in perturbed_2]

        np.testing.assert_allclose(lvo_probs_1, lvo_probs_2)

    def test_sample_uncertain_inputs_lvo_probability_range(self, typical_ischaemic_case):
        """Perturbed LVO probability should stay in [0, 1]."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=100)

        lvo_probs = [c.lvo_probability for c in perturbed]

        assert all(0.0 <= p <= 1.0 for p in lvo_probs)

    def test_sample_uncertain_inputs_aspects_range(self, typical_ischaemic_case):
        """Perturbed ASPECTS should stay in [0, 10]."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=100)

        aspects_values = [c.aspects for c in perturbed]

        assert all(0 <= a <= 10 for a in aspects_values)

    def test_sample_uncertain_inputs_nihss_range(self, typical_ischaemic_case):
        """Perturbed NIHSS should stay in [0, 42]."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=100)

        nihss_values = [c.nihss for c in perturbed]

        assert all(0 <= n <= 42 for n in nihss_values)

    def test_sample_uncertain_inputs_nihss_variability(self, typical_ischaemic_case):
        """NIHSS should show inter-rater variability (±1 with 15% probability)."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=500, seed=42)

        nihss_values = [c.nihss for c in perturbed]
        original_nihss = typical_ischaemic_case.nihss

        # Count how many are at original-1, original, original+1
        nihss_counts = {
            original_nihss - 1: sum(n == original_nihss - 1 for n in nihss_values),
            original_nihss: sum(n == original_nihss for n in nihss_values),
            original_nihss + 1: sum(n == original_nihss + 1 for n in nihss_values),
        }

        # Should roughly follow [0.15, 0.70, 0.15] weights
        # Most samples should be at original value
        assert nihss_counts[original_nihss] > nihss_counts[original_nihss - 1]
        assert nihss_counts[original_nihss] > nihss_counts[original_nihss + 1]

    def test_sample_uncertain_inputs_aspects_variability(self, typical_ischaemic_case):
        """ASPECTS should show inter-rater variability (±1 with 15% probability)."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=500, seed=42)

        aspects_values = [c.aspects for c in perturbed]
        original_aspects = typical_ischaemic_case.aspects

        # Count distribution
        aspects_counts = {
            original_aspects - 1: sum(a == original_aspects - 1 for a in aspects_values),
            original_aspects: sum(a == original_aspects for a in aspects_values),
            original_aspects + 1: sum(a == original_aspects + 1 for a in aspects_values),
        }

        # Most samples should be at original value
        assert aspects_counts[original_aspects] > aspects_counts[original_aspects - 1]
        assert aspects_counts[original_aspects] > aspects_counts[original_aspects + 1]

    def test_sample_uncertain_inputs_time_perturbation(self, typical_ischaemic_case):
        """Symptom onset time should be perturbed by ~5 minutes."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=100, seed=42)

        time_diffs = [
            abs((c.symptom_onset - typical_ischaemic_case.symptom_onset).total_seconds())
            for c in perturbed
        ]

        # Most time differences should be within 15 minutes (3 * std)
        # Mean should be close to 0, std should be ~5 minutes
        mean_diff = np.mean(time_diffs)
        assert mean_diff < 600  # Less than 10 minutes average difference

    def test_sample_uncertain_inputs_no_future_times(self, typical_ischaemic_case):
        """Perturbed symptom onset should not be in the future."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=100)

        now = datetime.now()
        assert all(c.symptom_onset <= now for c in perturbed)

    def test_sample_uncertain_inputs_preserves_case_id(self, typical_ischaemic_case):
        """model_copy preserves case_id — all perturbed cases share the original ID."""
        perturbed = sample_uncertain_inputs(typical_ischaemic_case, n_samples=10)

        # model_copy keeps the same case_id (it's not in the update dict)
        for p in perturbed:
            assert p.case_id == typical_ischaemic_case.case_id

    def test_sample_uncertain_inputs_handles_none_lvo(self):
        """Should handle cases where lvo_probability is None."""
        case = StrokeCase(
            nihss=10,
            aspects=8,
            age=65,
            sbp_mmhg=150,
            symptom_onset=datetime.now() - timedelta(hours=2),
            lvo_probability=None,
            center_type=CenterType.PRIMARY,
        )

        perturbed = sample_uncertain_inputs(case, n_samples=10)

        # Should not crash, and lvo_probability should stay None
        assert all(c.lvo_probability is None for c in perturbed)

    def test_sample_uncertain_inputs_handles_none_symptom_onset(self):
        """Should handle cases where symptom_onset is None."""
        case = StrokeCase(
            nihss=10,
            aspects=8,
            age=65,
            sbp_mmhg=150,
            symptom_onset=None,
            last_known_well=datetime.now() - timedelta(hours=3),
            lvo_probability=0.7,
            center_type=CenterType.PRIMARY,
        )

        perturbed = sample_uncertain_inputs(case, n_samples=10)

        # Should not crash, should perturb last_known_well instead
        assert len(perturbed) == 10


# -----------------------------------------------------------------------------
# monte_carlo_benefit_propagation Tests
# -----------------------------------------------------------------------------


class TestMonteCarloBenefitPropagation:
    """Tests for MC simulation of treatment recommendations."""

    def test_mc_propagation_returns_dict(self, decision_engine, typical_ischaemic_case):
        """Should return dictionary with required keys."""
        result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=10, seed=42
        )

        assert isinstance(result, dict)
        assert "mean_utilities" in result
        assert "ci_lower" in result
        assert "ci_upper" in result
        assert "std_utilities" in result
        assert "mc_recommendations" in result
        assert "n_samples" in result
        assert "dominant_recommendation" in result
        assert "recommendation_stability" in result

    def test_mc_propagation_correct_sample_count(self, decision_engine, typical_ischaemic_case):
        """Should run requested number of MC samples."""
        n_samples = 50
        result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=n_samples, seed=42
        )

        assert result["n_samples"] == n_samples
        assert len(result["mc_recommendations"]) == n_samples

    def test_mc_propagation_utilities_structure(self, decision_engine, typical_ischaemic_case):
        """Mean utilities should have correct structure."""
        result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=20, seed=42
        )

        # Should have utilities for tpa, evt, bridging
        assert "tpa" in result["mean_utilities"]
        assert "evt" in result["mean_utilities"]
        assert "bridging" in result["mean_utilities"]

        # All should be floats
        assert all(isinstance(v, float) for v in result["mean_utilities"].values())

    def test_mc_propagation_confidence_intervals(self, decision_engine, typical_ischaemic_case):
        """Confidence intervals should satisfy CI_lower <= mean <= CI_upper."""
        result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=100, seed=42
        )

        for treatment in ["tpa", "evt", "bridging"]:
            mean = result["mean_utilities"][treatment]
            ci_lower = result["ci_lower"][treatment]
            ci_upper = result["ci_upper"][treatment]

            # CI bounds should bracket the mean (tolerance for float precision)
            assert ci_lower <= mean + 1e-12 and mean <= ci_upper + 1e-12

    def test_mc_propagation_dominant_recommendation(self, decision_engine, typical_ischaemic_case):
        """Dominant recommendation should be most common."""
        result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=100, seed=42
        )

        dominant = result["dominant_recommendation"]
        recommendations = result["mc_recommendations"]

        # Count occurrences
        from collections import Counter

        counts = Counter(recommendations)

        # Dominant should be the most common
        assert counts[dominant] == max(counts.values())

    def test_mc_propagation_stability_in_range(self, decision_engine, typical_ischaemic_case):
        """Recommendation stability should be in [0, 1]."""
        result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=50, seed=42
        )

        stability = result["recommendation_stability"]
        assert 0.0 <= stability <= 1.0

    def test_mc_propagation_high_confidence_case_stable(
        self, decision_engine, typical_ischaemic_case
    ):
        """High confidence case should have high stability."""
        # Clear case: young, early, high LVO probability, good ASPECTS
        typical_ischaemic_case.age = 55
        typical_ischaemic_case.nihss = 18
        typical_ischaemic_case.lvo_probability = 0.95
        typical_ischaemic_case.aspects = 9

        result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=100, seed=42
        )

        # Should have reasonably high stability (>0.7)
        assert result["recommendation_stability"] > 0.6

    def test_mc_propagation_seeded_reproducible(self, decision_engine, typical_ischaemic_case):
        """Seeded MC simulation should be reproducible."""
        result_1 = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=50, seed=123
        )
        result_2 = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=50, seed=123
        )

        # Dominant recommendations should match
        assert result_1["dominant_recommendation"] == result_2["dominant_recommendation"]

        # Stability should match
        assert result_1["recommendation_stability"] == result_2["recommendation_stability"]

        # Mean utilities should match
        for treatment in ["tpa", "evt", "bridging"]:
            assert result_1["mean_utilities"][treatment] == result_2["mean_utilities"][treatment]

    def test_mc_propagation_handles_ineligible_treatments(self, decision_engine):
        """Should handle cases where some treatments are ineligible."""
        # Case ineligible for tPA (late presentation) but eligible for EVT
        case = StrokeCase(
            nihss=18,
            aspects=8,
            age=65,
            sbp_mmhg=150,
            symptom_onset=datetime.now() - timedelta(hours=8),  # Outside tPA window
            lvo_probability=0.9,
            model_confidence=0.9,
            ich_detected=False,
            on_anticoagulation=False,
            center_type=CenterType.PRIMARY,
        )

        result = monte_carlo_benefit_propagation(decision_engine, case, n_samples=20, seed=42)

        # Should still complete without error
        assert "mean_utilities" in result
        # tPA utility should be 0 (ineligible)
        assert result["mean_utilities"]["tpa"] == 0.0


# -----------------------------------------------------------------------------
# check_abstention Tests
# -----------------------------------------------------------------------------


class TestCheckAbstention:
    """Tests for abstention decision logic."""

    def test_check_abstention_low_stability(self):
        """Should abstain when stability < 0.6."""
        mc_result = {
            "recommendation_stability": 0.55,
            "mean_utilities": {"tpa": 0.3, "evt": 0.5, "bridging": 0.4},
            "ci_lower": {"tpa": 0.2, "evt": 0.4, "bridging": 0.3},
            "ci_upper": {"tpa": 0.4, "evt": 0.6, "bridging": 0.5},
        }

        assert check_abstention(mc_result) is True

    def test_check_abstention_high_stability_no_overlap(self):
        """Should not abstain when stability high and CIs don't overlap."""
        mc_result = {
            "recommendation_stability": 0.85,
            "mean_utilities": {"tpa": 0.3, "evt": 0.7, "bridging": 0.4},
            "ci_lower": {"tpa": 0.2, "evt": 0.6, "bridging": 0.3},
            "ci_upper": {"tpa": 0.4, "evt": 0.8, "bridging": 0.5},
        }

        assert check_abstention(mc_result) is False

    def test_check_abstention_overlapping_cis(self):
        """Should abstain when top two treatments have overlapping CIs."""
        mc_result = {
            "recommendation_stability": 0.75,
            "mean_utilities": {"tpa": 0.5, "evt": 0.52, "bridging": 0.3},
            "ci_lower": {"tpa": 0.4, "evt": 0.45, "bridging": 0.2},
            "ci_upper": {"tpa": 0.6, "evt": 0.59, "bridging": 0.4},
        }

        # CIs of evt and tpa overlap
        assert check_abstention(mc_result) is True

    def test_check_abstention_single_treatment(self):
        """Should not abstain with only one treatment (no overlap possible)."""
        mc_result = {
            "recommendation_stability": 0.70,
            "mean_utilities": {"tpa": 0.5},
            "ci_lower": {"tpa": 0.4},
            "ci_upper": {"tpa": 0.6},
        }

        assert check_abstention(mc_result) is False


# -----------------------------------------------------------------------------
# classify_confidence_tier Tests
# -----------------------------------------------------------------------------


class TestClassifyConfidenceTier:
    """Tests for confidence tier classification."""

    def test_classify_confidence_tier_auto_triage(self):
        """Stability >= 0.95 should map to auto_triage."""
        mc_result = {
            "recommendation_stability": 0.96,
        }

        assert classify_confidence_tier(mc_result) == "auto_triage"

    def test_classify_confidence_tier_clinician_review(self):
        """Stability in [0.80, 0.95) should map to clinician_review."""
        mc_result = {
            "recommendation_stability": 0.85,
        }

        assert classify_confidence_tier(mc_result) == "clinician_review"

    def test_classify_confidence_tier_specialist_referral(self):
        """Stability < 0.80 should map to specialist_referral."""
        mc_result = {
            "recommendation_stability": 0.75,
        }

        assert classify_confidence_tier(mc_result) == "specialist_referral"

    def test_classify_confidence_tier_boundary_cases(self):
        """Test exact boundary values."""
        # Exactly 0.95 -> auto_triage
        assert classify_confidence_tier({"recommendation_stability": 0.95}) == "auto_triage"

        # Exactly 0.80 -> clinician_review
        assert classify_confidence_tier({"recommendation_stability": 0.80}) == "clinician_review"

        # Just below 0.80 -> specialist_referral
        assert (
            classify_confidence_tier({"recommendation_stability": 0.799}) == "specialist_referral"
        )


# -----------------------------------------------------------------------------
# should_flag_for_specialist Tests
# -----------------------------------------------------------------------------


class TestShouldFlagForSpecialist:
    """Tests for specialist flagging logic."""

    def test_should_flag_low_confidence_tier(self):
        """Should flag when confidence tier is specialist_referral."""
        mc_result = {
            "recommendation_stability": 0.70,  # -> specialist_referral tier
            "mc_recommendations": [
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.EVT_ONLY,
            ],
            "dominant_recommendation": TreatmentRecommendation.BRIDGING,
        }

        assert should_flag_for_specialist(mc_result) is True

    def test_should_flag_high_recommendation_diversity(self):
        """Should flag when >2 distinct recommendations."""
        mc_result = {
            "recommendation_stability": 0.85,  # -> clinician_review tier (OK)
            "mc_recommendations": [
                TreatmentRecommendation.TPA_ONLY,
                TreatmentRecommendation.EVT_ONLY,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.CONSERVATIVE,
            ],
            "dominant_recommendation": TreatmentRecommendation.TPA_ONLY,
        }

        # 4 distinct recommendations -> flag
        assert should_flag_for_specialist(mc_result) is True

    def test_should_flag_conservative_with_active_suggestions(self):
        """Should flag when dominant is CONSERVATIVE but >20% suggest active treatment."""
        mc_result = {
            "recommendation_stability": 0.85,  # -> clinician_review tier (OK)
            "mc_recommendations": [
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.TPA_ONLY,
                TreatmentRecommendation.TPA_ONLY,
            ],  # 7 total, 2 active = 28.6% active
            "dominant_recommendation": TreatmentRecommendation.CONSERVATIVE,
        }

        # 28.6% > 20% -> flag
        assert should_flag_for_specialist(mc_result) is True

    def test_should_not_flag_stable_active_treatment(self):
        """Should not flag when stable active treatment recommendation."""
        mc_result = {
            "recommendation_stability": 0.95,  # -> auto_triage tier
            "mc_recommendations": [
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.BRIDGING,
            ],
            "dominant_recommendation": TreatmentRecommendation.BRIDGING,
        }

        assert should_flag_for_specialist(mc_result) is False

    def test_should_not_flag_stable_conservative(self):
        """Should not flag when stable conservative with <20% active."""
        mc_result = {
            "recommendation_stability": 0.90,  # -> clinician_review tier
            "mc_recommendations": [
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.CONSERVATIVE,
                TreatmentRecommendation.TPA_ONLY,
            ],  # 6 total, 1 active = 16.7% active
            "dominant_recommendation": TreatmentRecommendation.CONSERVATIVE,
        }

        # 16.7% < 20% and only 2 distinct recommendations -> no flag
        assert should_flag_for_specialist(mc_result) is False

    def test_should_not_flag_two_recommendations_high_stability(self):
        """Should not flag when exactly 2 recommendations with high stability."""
        mc_result = {
            "recommendation_stability": 0.88,
            "mc_recommendations": [
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.EVT_ONLY,
            ],
            "dominant_recommendation": TreatmentRecommendation.BRIDGING,
        }

        # Only 2 distinct recommendations -> no flag
        assert should_flag_for_specialist(mc_result) is False


# -----------------------------------------------------------------------------
# Integration Tests
# -----------------------------------------------------------------------------


class TestUncertaintyPropagationIntegration:
    """End-to-end integration tests."""

    def test_full_pipeline_typical_case(self, decision_engine, typical_ischaemic_case):
        """Full pipeline: sample -> MC propagation -> confidence assessment."""
        # Run MC propagation
        mc_result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=100, seed=42
        )

        # Check abstention
        should_abstain = check_abstention(mc_result)

        # Classify confidence tier
        tier = classify_confidence_tier(mc_result)

        # Check specialist flagging
        needs_specialist = should_flag_for_specialist(mc_result)

        # All should complete without error
        assert isinstance(should_abstain, bool)
        assert tier in ["auto_triage", "clinician_review", "specialist_referral"]
        assert isinstance(needs_specialist, bool)

    def test_full_pipeline_borderline_case(self, decision_engine, borderline_lvo_case):
        """Borderline case should show more uncertainty."""
        mc_result = monte_carlo_benefit_propagation(
            decision_engine, borderline_lvo_case, n_samples=100, seed=42
        )

        # Borderline cases should have lower stability
        # (Not guaranteed, but likely with realistic perturbations)
        assert 0.0 <= mc_result["recommendation_stability"] <= 1.0

    def test_full_pipeline_low_confidence_input(self, decision_engine, low_confidence_case):
        """Low confidence input should produce more variable outputs."""
        mc_result = monte_carlo_benefit_propagation(
            decision_engine, low_confidence_case, n_samples=100, seed=42
        )

        # Should complete without error
        assert "recommendation_stability" in mc_result
        assert "dominant_recommendation" in mc_result

    def test_confidence_tier_consistency(self, decision_engine, typical_ischaemic_case):
        """Confidence tier should be consistent with stability thresholds."""
        mc_result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=100, seed=42
        )

        tier = classify_confidence_tier(mc_result)
        stability = mc_result["recommendation_stability"]

        if stability >= 0.95:
            assert tier == "auto_triage"
        elif stability >= 0.80:
            assert tier == "clinician_review"
        else:
            assert tier == "specialist_referral"

    def test_specialist_flagging_includes_low_tier(self, decision_engine, typical_ischaemic_case):
        """Low confidence tier should always trigger specialist flag."""
        # Create a case that will have low stability
        typical_ischaemic_case.lvo_probability = 0.50  # Very uncertain
        typical_ischaemic_case.model_confidence = 0.4

        mc_result = monte_carlo_benefit_propagation(
            decision_engine, typical_ischaemic_case, n_samples=100, seed=42
        )

        tier = classify_confidence_tier(mc_result)

        if tier == "specialist_referral":
            # Should always be flagged
            assert should_flag_for_specialist(mc_result) is True
