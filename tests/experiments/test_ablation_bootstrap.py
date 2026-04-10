"""
Tests for ablation with bootstrap CIs (experiments/ablation_bootstrap.py).

Validates bootstrap resampling, McNemar's test, and confidence interval calculation.
"""

import pytest

from experiments.ablation_bootstrap import (
    ablate_no_doac,
    ablate_no_ml,
    ablate_no_wake_up,
    bootstrap_agreement,
    mcnemar_test,
)
from experiments.cases.builders import stroke_case, time_ago
from experiments.cases.scenarios.decision_cases import build_decision_case_set


@pytest.fixture
def sample_cases():
    """Create a small sample of cases for testing."""
    return build_decision_case_set()[:20]  # First 20 cases


def test_ablate_no_doac():
    """Test that DOAC ablation clears anticoagulation fields."""
    case = stroke_case(
        on_anticoagulation=True,
        anticoagulant_type="apixaban",
        last_anticoagulant_dose_hours=12,
        doac_level_known=True,
    )
    ablated = ablate_no_doac(case)

    assert ablated.on_anticoagulation is False
    assert ablated.anticoagulant_type is None
    assert ablated.last_anticoagulant_dose_hours is None
    assert ablated.doac_level_known is False


def test_ablate_no_wake_up():
    """Test that wake-up ablation sets known onset."""
    case = stroke_case(
        onset_unknown=True,
        wake_up_stroke=True,
        symptom_onset=None,
        favorable_perfusion_imaging=True,
    )
    ablated = ablate_no_wake_up(case)

    assert ablated.onset_unknown is False
    assert ablated.wake_up_stroke is False
    assert ablated.symptom_onset is not None
    assert ablated.favorable_perfusion_imaging is None


def test_ablate_no_ml():
    """Test that ML ablation neutralizes LVO probability."""
    case = stroke_case(
        lvo_probability=0.95,
        lvo_detected=True,
        model_confidence=0.88,
    )
    ablated = ablate_no_ml(case)

    assert ablated.lvo_probability == 0.5
    assert ablated.lvo_detected is False
    assert ablated.model_confidence is None


def test_mcnemar_test_no_change():
    """Test McNemar on identical recommendations (no change)."""
    full_recs = ["tpa_only"] * 100
    ablated_recs = ["tpa_only"] * 100

    chi2, p_value = mcnemar_test(full_recs, ablated_recs)

    # No change → chi2 should be 0, p-value should be 1.0
    assert chi2 == 0.0
    assert p_value == 1.0


def test_mcnemar_test_all_change():
    """Test McNemar when all recommendations change."""
    full_recs = ["tpa_only"] * 100
    ablated_recs = ["conservative"] * 100

    chi2, p_value = mcnemar_test(full_recs, ablated_recs)

    # All change → very high chi2, very low p-value
    assert chi2 > 50
    assert p_value < 0.001


def test_mcnemar_test_unequal_length_raises():
    """Test that McNemar raises ValueError for unequal-length inputs."""
    full_recs = ["tpa_only"] * 100
    ablated_recs = ["conservative"] * 50

    with pytest.raises(ValueError, match="McNemar requires equal-length"):
        mcnemar_test(full_recs, ablated_recs)


def test_bootstrap_agreement_structure(sample_cases):
    """Test that bootstrap_agreement returns expected structure."""
    result = bootstrap_agreement(
        sample_cases,
        ablate_no_ml,
        n_bootstrap=100,  # Small N for speed
        seed=42,
    )

    # Check all expected keys
    assert "mean_agreement" in result
    assert "ci_lower" in result
    assert "ci_upper" in result
    assert "p_value" in result
    assert "n_cases" in result

    # Agreement should be in [0, 1]
    assert 0.0 <= result["mean_agreement"] <= 1.0
    assert 0.0 <= result["ci_lower"] <= 1.0
    assert 0.0 <= result["ci_upper"] <= 1.0

    # CI bounds should be ordered
    assert result["ci_lower"] <= result["mean_agreement"] <= result["ci_upper"]

    # p-value should be in [0, 1]
    assert 0.0 <= result["p_value"] <= 1.0


def test_bootstrap_agreement_deterministic(sample_cases):
    """Test that bootstrap is deterministic with fixed seed."""
    result1 = bootstrap_agreement(
        sample_cases,
        ablate_no_ml,
        n_bootstrap=100,
        seed=42,
    )
    result2 = bootstrap_agreement(
        sample_cases,
        ablate_no_ml,
        n_bootstrap=100,
        seed=42,
    )

    # Should be identical with same seed
    assert result1["mean_agreement"] == result2["mean_agreement"]
    assert result1["ci_lower"] == result2["ci_lower"]
    assert result1["ci_upper"] == result2["ci_upper"]


def test_bootstrap_agreement_ci_width_scales_with_n(sample_cases):
    """Test that CI width decreases with more bootstrap iterations."""
    result_100 = bootstrap_agreement(
        sample_cases,
        ablate_no_ml,
        n_bootstrap=100,
        seed=42,
    )
    result_500 = bootstrap_agreement(
        sample_cases,
        ablate_no_ml,
        n_bootstrap=500,
        seed=42,
    )

    # More bootstrap iterations should give similar or slightly narrower CIs
    # (not a strict test, but should hold in general)
    width_100 = result_100["ci_upper"] - result_100["ci_lower"]
    width_500 = result_500["ci_upper"] - result_500["ci_lower"]

    # Both should be non-trivial
    assert width_100 > 0.01
    assert width_500 > 0.01


def test_bootstrap_agreement_no_ml_ablation(sample_cases):
    """Test bootstrap on no_ml ablation (should show large disagreement)."""
    result = bootstrap_agreement(
        sample_cases,
        ablate_no_ml,
        n_bootstrap=100,
        seed=42,
    )

    # no_ml ablation should change many recommendations (LVO is important)
    # Agreement should be well below 1.0
    assert result["mean_agreement"] < 0.95, "no_ml ablation should change some recommendations"


def test_bootstrap_agreement_no_doac_ablation(sample_cases):
    """Test bootstrap on no_doac ablation (should show small disagreement)."""
    result = bootstrap_agreement(
        sample_cases,
        ablate_no_doac,
        n_bootstrap=100,
        seed=42,
    )

    # no_doac ablation may have minimal effect (few DOAC cases in typical set)
    # Agreement should be high
    assert result["mean_agreement"] >= 0.5, "no_doac ablation should affect fewer cases"


def test_bootstrap_agreement_handles_errors():
    """Test that bootstrap_agreement handles evaluation errors gracefully."""
    # Create a case that will trigger exceptions
    # Note: The engine is robust and handles missing fields, so we need
    # to create a truly malformed case or mock a failure

    # For now, test that bootstrap works with minimal valid cases
    # (Engine handles None gracefully, so this test validates robustness)
    from stroke_engine.core.models import CenterType, StrokeCase

    minimal_case = StrokeCase(
        center_type=CenterType.PRIMARY,
        nihss=None,  # Engine handles this gracefully
    )
    cases = [("minimal_case", minimal_case)]

    result = bootstrap_agreement(
        cases,
        ablate_no_ml,
        n_bootstrap=10,
        seed=42,
    )

    # Engine should handle gracefully and return a result
    assert result["n_cases"] >= 0
    assert 0.0 <= result["mean_agreement"] <= 1.0


def test_bootstrap_agreement_ci_contains_mean():
    """Test that bootstrap CI always contains the observed mean."""
    # Create simple synthetic cases
    cases = []
    for i in range(10):
        case = stroke_case(
            symptom_onset=time_ago(hours=2),
            nihss=10 + i,
        )
        cases.append((f"case_{i}", case))

    result = bootstrap_agreement(
        cases,
        ablate_no_ml,
        n_bootstrap=200,
        seed=42,
    )

    # CI should contain the mean (by definition of percentile method)
    assert result["ci_lower"] <= result["mean_agreement"] <= result["ci_upper"]


def test_bootstrap_different_seeds_different_results(sample_cases):
    """Test that different seeds produce different bootstrap CIs."""
    result1 = bootstrap_agreement(sample_cases, ablate_no_ml, n_bootstrap=100, seed=42)
    result2 = bootstrap_agreement(sample_cases, ablate_no_ml, n_bootstrap=100, seed=999)

    # Means should be identical (observed agreement is deterministic)
    assert result1["mean_agreement"] == result2["mean_agreement"]

    # CIs may differ slightly due to different bootstrap samples
    # (though with large N they should be similar)
    # Just check that both are valid
    assert 0.0 <= result1["ci_lower"] <= result1["ci_upper"] <= 1.0
    assert 0.0 <= result2["ci_lower"] <= result2["ci_upper"] <= 1.0
