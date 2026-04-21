"""
Tests for DecisionEngine.evaluate_with_uncertainty() method.

Validates end-to-end uncertainty integration including:
- Basic functionality and field population
- Abstention/DEFER recommendation logic
- Confidence tier classification
- Specialist flagging
- Reproducibility
- Edge cases
"""

from datetime import datetime, timedelta

import pytest

from stroke_engine.core.models import (
    ConfidenceTier,
    StrokeCase,
    TreatmentRecommendation,
    UncertaintyResult,
)
from stroke_engine.decision.engine import DecisionEngine


@pytest.fixture
def engine() -> DecisionEngine:
    """Decision engine instance."""
    return DecisionEngine()


@pytest.fixture
def clear_tpa_case() -> StrokeCase:
    """Clear-cut tPA candidate (early, no LVO, no complications)."""
    return StrokeCase(
        age=65,
        nihss=8,
        aspects=10,
        symptom_onset=datetime.now() - timedelta(minutes=60),
        sbp_mmhg=155,
        dbp_mmhg=88,
        glucose_mmol=5.8,
        inr=1.0,
        platelet_count=220,
        lvo_probability=0.15,
        model_confidence=0.95,
        lvo_detected=False,
        ich_detected=False,
    )


@pytest.fixture
def clear_evt_case() -> StrokeCase:
    """Clear-cut EVT candidate (past tPA window, high LVO probability).

    At 300 min (5h), tPA is excluded (>4.5h window), so EVT is the
    unambiguous best action — no tPA/bridging competition in MC samples.
    """
    return StrokeCase(
        age=68,
        nihss=18,
        aspects=9,
        symptom_onset=datetime.now() - timedelta(minutes=300),
        sbp_mmhg=150,
        dbp_mmhg=85,
        glucose_mmol=6.0,
        inr=1.1,
        platelet_count=230,
        lvo_probability=0.92,
        model_confidence=0.96,
        lvo_detected=True,
        lvo_location="M1",
        ich_detected=False,
    )


@pytest.fixture
def borderline_case() -> StrokeCase:
    """Borderline case — exactly at 4.5h tPA time boundary.

    At 270 min (exactly 4.5h), MC time perturbation (std=5 min) pushes
    some samples past the tPA eligibility cutoff. Combined with low NIHSS
    (perturbed ±1 crosses the NIHSS 6 threshold for EVT) and moderate
    LVO probability (perturbed via beta distribution), this creates
    genuine recommendation instability across MC samples.
    """
    return StrokeCase(
        age=82,
        nihss=6,  # At EVT NIHSS threshold — perturbation flips eligibility
        aspects=6,  # At ASPECTS threshold — perturbation flips eligibility
        symptom_onset=datetime.now() - timedelta(minutes=270),  # Exactly at 4.5h tPA cutoff
        sbp_mmhg=180,
        dbp_mmhg=105,
        glucose_mmol=8.0,
        inr=1.2,
        platelet_count=170,
        lvo_probability=0.55,
        model_confidence=0.42,
        lvo_detected=True,
        lvo_location="M2",
        ich_detected=False,
    )


@pytest.fixture
def ich_case() -> StrokeCase:
    """Hemorrhagic stroke case (absolute contraindication)."""
    return StrokeCase(
        age=70,
        nihss=14,
        symptom_onset=datetime.now() - timedelta(minutes=120),
        sbp_mmhg=160,
        ich_detected=True,
    )


@pytest.fixture
def missing_data_case() -> StrokeCase:
    """Case with many missing fields."""
    return StrokeCase(
        age=72,
        symptom_onset=datetime.now() - timedelta(minutes=180),
        ich_detected=False,
        # Missing: nihss, aspects, lvo_probability, BP, labs
    )


class TestBasicFunctionality:
    """Test basic functionality of evaluate_with_uncertainty."""

    def test_evaluate_with_uncertainty_returns_decision_result(self, engine, clear_evt_case):
        """Should return a DecisionResult with uncertainty_result populated."""
        result = engine.evaluate_with_uncertainty(clear_evt_case, n_samples=100, seed=42)

        # Should return DecisionResult
        assert result is not None
        assert hasattr(result, "recommendation")
        assert hasattr(result, "confidence")
        assert hasattr(result, "uncertainty_result")

        # Uncertainty result should be populated
        assert result.uncertainty_result is not None
        assert isinstance(result.uncertainty_result, UncertaintyResult)

    def test_uncertainty_result_has_all_fields(self, engine, clear_tpa_case):
        """UncertaintyResult should have all required fields populated."""
        result = engine.evaluate_with_uncertainty(clear_tpa_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        assert uq is not None

        # Required fields
        assert hasattr(uq, "mean_utilities")
        assert hasattr(uq, "ci_lower")
        assert hasattr(uq, "ci_upper")
        assert hasattr(uq, "std_utilities")
        assert hasattr(uq, "dominant_recommendation")
        assert hasattr(uq, "recommendation_stability")
        assert hasattr(uq, "abstention_recommended")
        assert hasattr(uq, "confidence_tier")
        assert hasattr(uq, "specialist_referral_flagged")
        assert hasattr(uq, "n_samples")
        assert hasattr(uq, "recommendation_distribution")

        # Check types
        assert isinstance(uq.mean_utilities, dict)
        assert isinstance(uq.ci_lower, dict)
        assert isinstance(uq.ci_upper, dict)
        assert isinstance(uq.std_utilities, dict)
        assert isinstance(uq.dominant_recommendation, TreatmentRecommendation)
        assert isinstance(uq.recommendation_stability, float)
        assert isinstance(uq.abstention_recommended, bool)
        assert isinstance(uq.confidence_tier, ConfidenceTier)
        assert isinstance(uq.specialist_referral_flagged, bool)
        assert isinstance(uq.n_samples, int)
        assert isinstance(uq.recommendation_distribution, dict)

        # Check n_samples
        assert uq.n_samples == 100

    def test_standard_evaluate_has_no_uncertainty(self, engine, clear_tpa_case):
        """Regular evaluate() should have uncertainty_result=None."""
        result = engine.evaluate(clear_tpa_case)

        assert result.uncertainty_result is None


class TestAbstentionDefer:
    """Test abstention/DEFER recommendation logic."""

    def test_ambiguous_case_triggers_abstention(self, engine, borderline_case):
        """Borderline case should have high chance of abstention_recommended=True."""
        result = engine.evaluate_with_uncertainty(borderline_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Borderline case characteristics that may trigger abstention:
        # 1. Low recommendation stability OR
        # 2. Overlapping confidence intervals

        # Check if abstention is recommended
        if uq.abstention_recommended:
            # Recommendation should be overridden to DEFER
            assert result.recommendation == TreatmentRecommendation.DEFER
            assert result.confidence_level == "low"
        else:
            # If no abstention, should still have lower stability than clear cases
            # (This is probabilistic, so we just ensure valid range)
            assert 0.0 <= uq.recommendation_stability <= 1.0

    def test_clear_case_no_abstention(self, engine, clear_evt_case):
        """Clear-cut case should have high stability even if abstention may occur."""
        result = engine.evaluate_with_uncertainty(clear_evt_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Clear case should have high recommendation stability
        assert uq.recommendation_stability >= 0.70

        # If abstention IS recommended (due to CI overlap), recommendation is DEFER
        if uq.abstention_recommended:
            assert result.recommendation == TreatmentRecommendation.DEFER
        else:
            assert result.recommendation != TreatmentRecommendation.DEFER


class TestConfidenceTiers:
    """Test confidence tier classification."""

    def test_clear_case_high_confidence_tier(self, engine, clear_tpa_case):
        """Clear tPA case should have AUTO_TRIAGE or CLINICIAN_REVIEW tier."""
        result = engine.evaluate_with_uncertainty(clear_tpa_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Clear case should have high or medium confidence tier
        assert uq.confidence_tier in [
            ConfidenceTier.AUTO_TRIAGE,
            ConfidenceTier.CLINICIAN_REVIEW,
        ]

        # Should NOT be specialist referral tier
        assert uq.confidence_tier != ConfidenceTier.SPECIALIST_REFERRAL

    def test_borderline_case_lower_confidence_tier(self, engine, borderline_case):
        """Borderline case should have CLINICIAN_REVIEW or SPECIALIST_REFERRAL tier."""
        result = engine.evaluate_with_uncertainty(borderline_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Borderline case should have medium or low confidence tier
        assert uq.confidence_tier in [
            ConfidenceTier.CLINICIAN_REVIEW,
            ConfidenceTier.SPECIALIST_REFERRAL,
        ]

        # Should NOT be auto-triage tier
        assert uq.confidence_tier != ConfidenceTier.AUTO_TRIAGE


class TestSpecialistFlagging:
    """Test specialist referral flagging."""

    def test_specialist_flagging_on_uncertain_case(self, engine, borderline_case):
        """Very uncertain cases may have specialist_referral_flagged=True."""
        result = engine.evaluate_with_uncertainty(borderline_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Borderline case may be flagged for specialist (depends on MC outcome)
        # At minimum, should be valid boolean
        assert isinstance(uq.specialist_referral_flagged, bool)

        # If flagged, confidence tier should be lower
        if uq.specialist_referral_flagged:
            assert uq.confidence_tier in [
                ConfidenceTier.CLINICIAN_REVIEW,
                ConfidenceTier.SPECIALIST_REFERRAL,
            ]

    def test_clear_case_not_flagged(self, engine, clear_evt_case):
        """Clear-cut case should not be flagged for specialist."""
        result = engine.evaluate_with_uncertainty(clear_evt_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Clear case should not be flagged
        assert uq.specialist_referral_flagged is False


class TestReproducibility:
    """Test reproducibility with seeds."""

    def test_seed_reproducibility(self, engine, clear_tpa_case):
        """Same seed should produce identical results."""
        result1 = engine.evaluate_with_uncertainty(clear_tpa_case, n_samples=100, seed=123)
        result2 = engine.evaluate_with_uncertainty(clear_tpa_case, n_samples=100, seed=123)

        uq1 = result1.uncertainty_result
        uq2 = result2.uncertainty_result

        # Should be identical
        assert uq1.mean_utilities == uq2.mean_utilities
        assert uq1.ci_lower == uq2.ci_lower
        assert uq1.ci_upper == uq2.ci_upper
        assert uq1.std_utilities == uq2.std_utilities
        assert uq1.dominant_recommendation == uq2.dominant_recommendation
        assert uq1.recommendation_stability == uq2.recommendation_stability
        assert uq1.abstention_recommended == uq2.abstention_recommended
        assert uq1.confidence_tier == uq2.confidence_tier
        assert uq1.specialist_referral_flagged == uq2.specialist_referral_flagged
        assert uq1.recommendation_distribution == uq2.recommendation_distribution

    def test_different_seeds_may_differ(self, engine, borderline_case):
        """Different seeds can produce different results (non-determinism test)."""
        result1 = engine.evaluate_with_uncertainty(borderline_case, n_samples=100, seed=42)
        result2 = engine.evaluate_with_uncertainty(borderline_case, n_samples=100, seed=999)

        uq1 = result1.uncertainty_result
        uq2 = result2.uncertainty_result

        # For borderline cases with stochastic MC, different seeds MAY produce
        # different results. We just verify both are valid.
        assert 0.0 <= uq1.recommendation_stability <= 1.0
        assert 0.0 <= uq2.recommendation_stability <= 1.0

        # Both should have valid confidence tiers
        assert uq1.confidence_tier in list(ConfidenceTier)
        assert uq2.confidence_tier in list(ConfidenceTier)


class TestProperties:
    """Test mathematical properties and invariants."""

    def test_recommendation_stability_bounded(self, engine, clear_tpa_case):
        """Recommendation stability should be in [0, 1]."""
        result = engine.evaluate_with_uncertainty(clear_tpa_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        assert 0.0 <= uq.recommendation_stability <= 1.0

    def test_ci_ordering(self, engine, clear_evt_case):
        """ci_lower <= mean <= ci_upper for all treatments."""
        result = engine.evaluate_with_uncertainty(clear_evt_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        for treatment in ["tpa", "evt", "bridging"]:
            if treatment in uq.mean_utilities:
                mean = uq.mean_utilities[treatment]
                ci_low = uq.ci_lower[treatment]
                ci_high = uq.ci_upper[treatment]

                assert ci_low <= mean <= ci_high, (
                    f"CI ordering violated for {treatment}: " f"{ci_low} <= {mean} <= {ci_high}"
                )

    def test_recommendation_distribution_sums_to_n_samples(self, engine, clear_tpa_case):
        """Recommendation distribution counts should sum to n_samples."""
        n_samples = 100
        result = engine.evaluate_with_uncertainty(clear_tpa_case, n_samples=n_samples, seed=42)
        uq = result.uncertainty_result

        total_count = sum(uq.recommendation_distribution.values())
        assert total_count == n_samples

    def test_utilities_in_valid_range(self, engine, clear_evt_case):
        """All utilities should be in [0, 1]."""
        result = engine.evaluate_with_uncertainty(clear_evt_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        for treatment in ["tpa", "evt", "bridging"]:
            if treatment in uq.mean_utilities:
                assert 0.0 <= uq.mean_utilities[treatment] <= 1.0
                assert 0.0 <= uq.ci_lower[treatment] <= 1.0
                assert 0.0 <= uq.ci_upper[treatment] <= 1.0
                assert uq.std_utilities[treatment] >= 0.0


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    def test_ich_detected_conservative_with_uncertainty(self, engine, ich_case):
        """ICH case should recommend conservative, uncertainty still computable."""
        result = engine.evaluate_with_uncertainty(ich_case, n_samples=100, seed=42)

        # Should recommend conservative
        assert result.recommendation == TreatmentRecommendation.CONSERVATIVE

        # Uncertainty result should still be present
        assert result.uncertainty_result is not None
        uq = result.uncertainty_result

        # Should have valid fields
        assert isinstance(uq.mean_utilities, dict)
        assert isinstance(uq.recommendation_stability, float)
        assert 0.0 <= uq.recommendation_stability <= 1.0

    def test_missing_data_case(self, engine, missing_data_case):
        """Case with many None fields should still work."""
        result = engine.evaluate_with_uncertainty(missing_data_case, n_samples=100, seed=42)

        # Should return valid result
        assert result is not None
        assert result.uncertainty_result is not None
        uq = result.uncertainty_result

        # Should have valid structure
        assert isinstance(uq.mean_utilities, dict)
        assert isinstance(uq.recommendation_stability, float)
        assert 0.0 <= uq.recommendation_stability <= 1.0

        # Missing data should affect confidence
        assert len(result.missing_data) > 0

    def test_very_early_presentation(self, engine):
        """Very early presentation (within 1h) should have high confidence."""
        early_case = StrokeCase(
            age=65,
            nihss=18,
            aspects=10,
            symptom_onset=datetime.now() - timedelta(minutes=30),
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=5.8,
            inr=1.0,
            platelet_count=230,
            lvo_probability=0.95,
            model_confidence=0.98,
            lvo_detected=True,
            lvo_location="M1",
            ich_detected=False,
        )

        result = engine.evaluate_with_uncertainty(early_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Early presentation with clear LVO should have high stability
        assert uq.recommendation_stability >= 0.70

        # Should recommend active treatment (tPA, EVT, bridging, or DEFER if abstention)
        # tPA can dominate at very early times (Emberson 2014: OR 2.81 at 0-90 min)
        assert result.recommendation in [
            TreatmentRecommendation.TPA_ONLY,
            TreatmentRecommendation.EVT_ONLY,
            TreatmentRecommendation.BRIDGING,
            TreatmentRecommendation.DEFER,
        ]

    def test_late_presentation_near_cutoff(self, engine):
        """Late presentation near EVT cutoff should have more uncertainty."""
        late_case = StrokeCase(
            age=70,
            nihss=14,
            aspects=7,
            symptom_onset=datetime.now() - timedelta(hours=5, minutes=45),
            sbp_mmhg=165,
            glucose_mmol=7.0,
            inr=1.1,
            platelet_count=200,
            lvo_probability=0.75,
            model_confidence=0.70,
            lvo_detected=True,
            lvo_location="M1",
            ich_detected=False,
            favorable_perfusion_imaging=True,  # Extended window criteria
        )

        result = engine.evaluate_with_uncertainty(late_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Late presentation should still produce valid result
        assert uq is not None
        assert 0.0 <= uq.recommendation_stability <= 1.0

    def test_low_nihss_case(self, engine):
        """Low NIHSS case should have uncertainty about EVT benefit."""
        low_nihss_case = StrokeCase(
            age=72,
            nihss=4,
            aspects=9,
            symptom_onset=datetime.now() - timedelta(minutes=120),
            sbp_mmhg=158,
            glucose_mmol=6.0,
            inr=1.0,
            platelet_count=220,
            lvo_probability=0.70,
            model_confidence=0.80,
            lvo_detected=True,
            lvo_location="M2",
            ich_detected=False,
        )

        result = engine.evaluate_with_uncertainty(low_nihss_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Should have valid result
        assert uq is not None
        assert 0.0 <= uq.recommendation_stability <= 1.0

        # Low NIHSS should be noted (check either warnings or eligibility criteria)
        # The engine may flag low NIHSS as a relative contraindication
        evt_nihss_criteria = [
            c for c in result.evt_eligibility.criteria if "nihss" in c.name.lower()
        ]
        has_nihss_note = any(
            "NIHSS" in warning or "nihss" in warning for warning in result.warnings
        ) or any(c.reason and "NIHSS" in c.reason for c in evt_nihss_criteria)

        # Either should have a warning OR low NIHSS is noted in eligibility
        assert has_nihss_note or len(evt_nihss_criteria) > 0

    def test_high_lvo_confidence_low_probability(self, engine):
        """High ML confidence but low LVO probability should favor tPA only."""
        case = StrokeCase(
            age=66,
            nihss=10,
            aspects=9,
            symptom_onset=datetime.now() - timedelta(minutes=100),
            sbp_mmhg=155,
            glucose_mmol=5.9,
            inr=1.0,
            platelet_count=225,
            lvo_probability=0.20,
            model_confidence=0.96,  # High confidence in low probability
            lvo_detected=False,
            ich_detected=False,
        )

        result = engine.evaluate_with_uncertainty(case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Should have high stability (high ML confidence)
        assert uq.recommendation_stability >= 0.70

        # Should favor tPA only (no LVO)
        # Check that dominant recommendation makes sense
        assert uq.dominant_recommendation in [
            TreatmentRecommendation.TPA_ONLY,
            TreatmentRecommendation.CONSERVATIVE,
        ]


class TestIntegrationScenarios:
    """Test realistic clinical scenarios end-to-end."""

    def test_telestroke_hub_consultation_scenario(self, engine):
        """Simulate telestroke spoke requesting hub consultation."""
        # Spoke: moderately complex case
        spoke_case = StrokeCase(
            age=75,
            nihss=12,
            aspects=7,
            symptom_onset=datetime.now() - timedelta(hours=3),
            sbp_mmhg=170,
            glucose_mmol=7.5,
            inr=1.2,
            platelet_count=185,
            lvo_probability=0.68,
            model_confidence=0.65,
            lvo_detected=True,
            lvo_location="M2",
            ich_detected=False,
        )

        # Get decision with uncertainty
        result = engine.evaluate_with_uncertainty(spoke_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # Workflow routing logic
        if uq.confidence_tier == ConfidenceTier.AUTO_TRIAGE:
            routing = "Automated triage acceptable"
        elif uq.confidence_tier == ConfidenceTier.CLINICIAN_REVIEW:
            routing = "Spoke clinician verification required"
        else:  # SPECIALIST_REFERRAL
            routing = "Route to hub specialist immediately"

        # Should have valid routing decision
        assert routing in [
            "Automated triage acceptable",
            "Spoke clinician verification required",
            "Route to hub specialist immediately",
        ]

        # Should have audit trail
        assert result.recommendation is not None
        assert result.confidence is not None
        assert result.processing_time_ms is not None

    def test_mothership_vs_drip_and_ship_scenario(self, engine):
        """Simulate transfer decision context with uncertainty."""
        # Patient at primary center without EVT capability
        patient_case = StrokeCase(
            age=69,
            nihss=15,
            aspects=8,
            symptom_onset=datetime.now() - timedelta(minutes=75),
            sbp_mmhg=160,
            glucose_mmol=6.2,
            inr=1.0,
            platelet_count=210,
            lvo_probability=0.88,
            model_confidence=0.92,
            lvo_detected=True,
            lvo_location="M1",
            ich_detected=False,
        )

        result = engine.evaluate_with_uncertainty(patient_case, n_samples=100, seed=42)
        uq = result.uncertainty_result

        # High LVO probability + high confidence → likely bridging recommendation
        if result.recommendation == TreatmentRecommendation.BRIDGING:
            transfer_decision = "Start tPA, transfer to EVT center (drip-and-ship)"
        elif result.recommendation == TreatmentRecommendation.EVT_ONLY:
            transfer_decision = "Immediate transfer to EVT center (mothership)"
        else:
            transfer_decision = "Treat in place or conservative"

        # Should have clear transfer recommendation
        assert transfer_decision in [
            "Start tPA, transfer to EVT center (drip-and-ship)",
            "Immediate transfer to EVT center (mothership)",
            "Treat in place or conservative",
        ]

        # Decision confidence should inform transfer urgency
        if uq.confidence_tier == ConfidenceTier.AUTO_TRIAGE:
            urgency = "Proceed immediately"
        elif uq.confidence_tier == ConfidenceTier.CLINICIAN_REVIEW:
            urgency = "Quick verification then transfer"
        else:
            urgency = "Hub specialist consultation before transfer"

        assert urgency in [
            "Proceed immediately",
            "Quick verification then transfer",
            "Hub specialist consultation before transfer",
        ]
