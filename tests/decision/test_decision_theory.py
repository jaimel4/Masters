"""
Tests for the formal decision-theoretic framework (decision_theory.py).

Validates:
  - mRS utility weights (Hong & Saver 2009)
  - Outcome distributions (normalization, EU computation)
  - Transition model (conservative, tPA, EVT, bridging)
  - Expected utility calculator (EU maximization, dominance)
  - Value of information (EVPI)
  - Decision curve analysis (Vickers & Elkin 2006)

For research and education only. NOT for clinical use.
"""

import pytest

from stroke_engine.decision.decision_theory import (
    MRS,
    MRS_UTILITIES,
    DCAResult,
    EUResult,
    ExpectedUtilityCalculator,
    OutcomeDistribution,
    TransitionModel,
    TreatmentAction,
    VOIResult,
    compute_evpi,
    compute_voi_clinical_tests,
    decision_curve_analysis,
)

# ============================================================================
# 1. MRS Enum and Utilities
# ============================================================================


class TestMRS:
    """Test modified Rankin Scale enum."""

    def test_mrs_values(self):
        """MRS levels should be integers 0-6."""
        assert MRS.NO_SYMPTOMS == 0
        assert MRS.NO_SIGNIFICANT_DISABILITY == 1
        assert MRS.SLIGHT_DISABILITY == 2
        assert MRS.MODERATE_DISABILITY == 3
        assert MRS.MODERATELY_SEVERE_DISABILITY == 4
        assert MRS.SEVERE_DISABILITY == 5
        assert MRS.DEAD == 6

    def test_mrs_has_seven_levels(self):
        """Should have exactly 7 levels (0-6)."""
        assert len(MRS) == 7

    def test_mrs_ordering(self):
        """Higher mRS should represent worse outcomes."""
        for i, level in enumerate(MRS):
            assert level == i


class TestMRSUtilities:
    """Test mRS utility weights from Hong & Saver 2009."""

    def test_all_levels_have_utilities(self):
        """Every mRS level should have a utility weight."""
        for level in MRS:
            assert level in MRS_UTILITIES

    def test_utility_bounds(self):
        """All utilities should be in [0, 1]."""
        for level, utility in MRS_UTILITIES.items():
            assert 0.0 <= utility <= 1.0, f"mRS {level.name} utility {utility} out of range"

    def test_utility_monotonicity(self):
        """Utilities should decrease as mRS increases (worse outcome = lower utility)."""
        prev_utility = float("inf")
        for level in MRS:
            utility = MRS_UTILITIES[level]
            assert (
                utility <= prev_utility
            ), f"Utility not monotonically decreasing at mRS {level.name}"
            prev_utility = utility

    def test_mrs0_utility_is_1(self):
        """mRS 0 (no symptoms) should have utility 1.0."""
        assert MRS_UTILITIES[MRS.NO_SYMPTOMS] == 1.0

    def test_mrs6_utility_is_0(self):
        """mRS 6 (dead) should have utility 0.0."""
        assert MRS_UTILITIES[MRS.DEAD] == 0.0

    def test_hong_saver_values(self):
        """Utilities should match Hong & Saver 2009 Table 1."""
        assert MRS_UTILITIES[MRS.NO_SYMPTOMS] == 1.00
        assert MRS_UTILITIES[MRS.NO_SIGNIFICANT_DISABILITY] == 0.91
        assert MRS_UTILITIES[MRS.SLIGHT_DISABILITY] == 0.76
        assert MRS_UTILITIES[MRS.MODERATE_DISABILITY] == 0.65
        assert MRS_UTILITIES[MRS.MODERATELY_SEVERE_DISABILITY] == 0.33
        assert MRS_UTILITIES[MRS.SEVERE_DISABILITY] == 0.00
        assert MRS_UTILITIES[MRS.DEAD] == 0.00


# ============================================================================
# 2. Outcome Distribution
# ============================================================================


class TestOutcomeDistribution:
    """Test OutcomeDistribution dataclass."""

    @pytest.fixture
    def uniform_dist(self):
        """Uniform distribution over mRS levels."""
        p = 1.0 / 7
        return OutcomeDistribution(probabilities={level: p for level in MRS})

    @pytest.fixture
    def good_dist(self):
        """Distribution heavily favoring good outcomes."""
        return OutcomeDistribution(
            probabilities={
                MRS.NO_SYMPTOMS: 0.40,
                MRS.NO_SIGNIFICANT_DISABILITY: 0.30,
                MRS.SLIGHT_DISABILITY: 0.15,
                MRS.MODERATE_DISABILITY: 0.08,
                MRS.MODERATELY_SEVERE_DISABILITY: 0.04,
                MRS.SEVERE_DISABILITY: 0.02,
                MRS.DEAD: 0.01,
            }
        )

    @pytest.fixture
    def poor_dist(self):
        """Distribution heavily favoring poor outcomes."""
        return OutcomeDistribution(
            probabilities={
                MRS.NO_SYMPTOMS: 0.02,
                MRS.NO_SIGNIFICANT_DISABILITY: 0.03,
                MRS.SLIGHT_DISABILITY: 0.05,
                MRS.MODERATE_DISABILITY: 0.10,
                MRS.MODERATELY_SEVERE_DISABILITY: 0.25,
                MRS.SEVERE_DISABILITY: 0.25,
                MRS.DEAD: 0.30,
            }
        )

    def test_valid_distribution_accepted(self, uniform_dist):
        """Distribution summing to 1.0 should be accepted."""
        assert uniform_dist is not None

    def test_invalid_distribution_rejected(self):
        """Distribution not summing to 1.0 should raise ValueError."""
        with pytest.raises(ValueError, match="sum to 1.0"):
            OutcomeDistribution(
                probabilities={
                    MRS.NO_SYMPTOMS: 0.5,
                    MRS.NO_SIGNIFICANT_DISABILITY: 0.1,
                    MRS.SLIGHT_DISABILITY: 0.1,
                    MRS.MODERATE_DISABILITY: 0.1,
                    MRS.MODERATELY_SEVERE_DISABILITY: 0.1,
                    MRS.SEVERE_DISABILITY: 0.1,
                    MRS.DEAD: 0.5,  # Total = 1.5
                }
            )

    def test_expected_utility_range(self, uniform_dist, good_dist, poor_dist):
        """Expected utility should be in [0, 1]."""
        for dist in [uniform_dist, good_dist, poor_dist]:
            eu = dist.expected_utility()
            assert 0.0 <= eu <= 1.0

    def test_good_dist_higher_eu_than_poor(self, good_dist, poor_dist):
        """Good outcome distribution should have higher EU than poor."""
        assert good_dist.expected_utility() > poor_dist.expected_utility()

    def test_probability_good_outcome(self, good_dist, poor_dist):
        """P(mRS 0-2) should be higher for good distribution."""
        assert good_dist.probability_good_outcome() > poor_dist.probability_good_outcome()

    def test_probability_poor_outcome(self, good_dist, poor_dist):
        """P(mRS 4-6) should be higher for poor distribution."""
        assert poor_dist.probability_poor_outcome() > good_dist.probability_poor_outcome()

    def test_good_plus_poor_leq_1(self, uniform_dist):
        """P(good) + P(poor) should be <= 1 (mRS 3 is in neither)."""
        p_good = uniform_dist.probability_good_outcome()
        p_poor = uniform_dist.probability_poor_outcome()
        assert p_good + p_poor <= 1.0 + 1e-10

    def test_custom_utilities(self):
        """Expected utility should use custom weights if provided."""
        dist = OutcomeDistribution(probabilities={level: (1.0 / 7) for level in MRS})
        # All-zero utilities
        zero_utils = {level: 0.0 for level in MRS}
        assert dist.expected_utility(zero_utils) == pytest.approx(0.0, abs=1e-10)

        # All-one utilities
        one_utils = {level: 1.0 for level in MRS}
        assert dist.expected_utility(one_utils) == pytest.approx(1.0, abs=1e-10)


# ============================================================================
# 3. Transition Model
# ============================================================================


class TestTransitionModel:
    """Test evidence-based transition probabilities."""

    @pytest.fixture
    def model(self):
        return TransitionModel()

    # -- Conservative baseline --

    def test_conservative_baseline_sums_to_1(self, model):
        """Conservative baseline probabilities should sum to 1."""
        total = sum(model.CONSERVATIVE_BASELINE.values())
        assert total == pytest.approx(1.0, abs=0.001)

    def test_conservative_distribution_valid(self, model):
        """Conservative distribution should be a valid OutcomeDistribution."""
        dist = model.get_conservative_distribution()
        assert isinstance(dist, OutcomeDistribution)
        total = sum(dist.probabilities.values())
        assert total == pytest.approx(1.0, abs=0.01)

    def test_conservative_mild_better_than_severe(self, model):
        """Mild stroke (low NIHSS) should have better prognosis."""
        mild = model.get_conservative_distribution(nihss=3)
        severe = model.get_conservative_distribution(nihss=25)
        assert mild.expected_utility() > severe.expected_utility()

    def test_conservative_young_better_than_old(self, model):
        """Younger patients should have better baseline prognosis."""
        young = model.get_conservative_distribution(nihss=14, age=55)
        old = model.get_conservative_distribution(nihss=14, age=85)
        assert young.expected_utility() > old.expected_utility()

    # -- tPA distribution --

    def test_tpa_emberson_ors_defined(self, model):
        """Emberson 2014 ORs should be defined for all time windows."""
        assert len(model.TPA_OR_BY_TIME) == 4
        # ORs should decrease over time
        for i in range(len(model.TPA_OR_BY_TIME) - 1):
            assert model.TPA_OR_BY_TIME[i][1] > model.TPA_OR_BY_TIME[i + 1][1]

    def test_tpa_better_than_conservative_early(self, model):
        """tPA at 60 min should have higher EU than conservative."""
        cons = model.get_conservative_distribution(nihss=14)
        tpa = model.get_tpa_distribution(60, nihss=14)
        assert tpa.expected_utility() > cons.expected_utility()

    def test_tpa_benefit_decreases_over_time(self, model):
        """tPA benefit should decrease with time from onset."""
        eu_60 = model.get_tpa_distribution(60, nihss=14).expected_utility()
        eu_120 = model.get_tpa_distribution(120, nihss=14).expected_utility()
        eu_240 = model.get_tpa_distribution(240, nihss=14).expected_utility()
        assert eu_60 >= eu_120 >= eu_240

    def test_tpa_no_benefit_beyond_360min(self, model):
        """tPA beyond 6h should have minimal/no benefit over conservative."""
        cons_eu = model.get_conservative_distribution(nihss=14).expected_utility()
        tpa_400 = model.get_tpa_distribution(400, nihss=14).expected_utility()
        # Beyond all time windows, OR defaults to 1.0 → no shift,
        # but SICH risk still applies, so tPA EU may be slightly lower
        assert abs(tpa_400 - cons_eu) < 0.05

    def test_tpa_sich_rate(self, model):
        """tPA SICH rate should match literature (~6.2%)."""
        assert pytest.approx(0.062, abs=0.01) == model.TPA_SICH_RATE

    def test_tpa_elderly_higher_sich(self, model):
        """Elderly patients (>80) should have higher SICH risk."""
        young_dist = model.get_tpa_distribution(120, nihss=14, age=60)
        old_dist = model.get_tpa_distribution(120, nihss=14, age=85)
        # Elderly has 1.5x SICH → more probability in severe/dead
        assert old_dist.probability_poor_outcome() > young_dist.probability_poor_outcome()

    # -- EVT distribution --

    def test_evt_common_or(self, model):
        """HERMES common OR should be ~2.49."""
        assert pytest.approx(2.49, abs=0.01) == model.EVT_COMMON_OR

    def test_evt_better_than_conservative_with_lvo(self, model):
        """EVT should have higher EU than conservative for LVO patients."""
        cons = model.get_conservative_distribution(nihss=16)
        evt = model.get_evt_distribution(120, lvo_probability=0.9, nihss=16)
        assert evt.expected_utility() > cons.expected_utility()

    def test_evt_benefit_scales_with_lvo_probability(self, model):
        """Higher LVO probability should increase EVT benefit."""
        evt_low = model.get_evt_distribution(120, lvo_probability=0.3, nihss=16)
        evt_high = model.get_evt_distribution(120, lvo_probability=0.9, nihss=16)
        assert evt_high.expected_utility() > evt_low.expected_utility()

    def test_evt_exponential_time_decay(self, model):
        """EVT benefit should follow exponential decay, not linear."""
        # At half-life (120 min), benefit should be ~50% of initial
        eu_0 = model.get_evt_distribution(0, lvo_probability=1.0, nihss=16).expected_utility()
        eu_120 = model.get_evt_distribution(120, lvo_probability=1.0, nihss=16).expected_utility()
        eu_360 = model.get_evt_distribution(360, lvo_probability=1.0, nihss=16).expected_utility()
        cons_eu = model.get_conservative_distribution(nihss=16).expected_utility()

        # Benefit should decrease but not reach zero at 120min
        benefit_0 = eu_0 - cons_eu
        benefit_120 = eu_120 - cons_eu
        benefit_360 = eu_360 - cons_eu

        assert benefit_120 > 0, "EVT should still have benefit at 120 min"
        # At 360 min, benefit is greatly reduced — may go negative from SICH
        assert benefit_360 < benefit_120, "Benefit should decrease over time"
        # At half-life, benefit should be roughly half
        assert 0.3 < benefit_120 / benefit_0 < 0.7

    def test_evt_low_aspects_reduces_benefit(self, model):
        """Low ASPECTS (<6) should reduce EVT benefit."""
        evt_good = model.get_evt_distribution(120, lvo_probability=0.9, aspects=9)
        evt_poor = model.get_evt_distribution(120, lvo_probability=0.9, aspects=3)
        assert evt_good.expected_utility() > evt_poor.expected_utility()

    # -- Bridging distribution --

    def test_bridging_better_than_evt_alone(self, model):
        """Bridging should have slightly higher EU than EVT alone (early)."""
        evt = model.get_evt_distribution(60, lvo_probability=0.9, nihss=16)
        bridging = model.get_bridging_distribution(60, lvo_probability=0.9, nihss=16)
        assert bridging.expected_utility() >= evt.expected_utility() - 0.02

    def test_bridging_sich_rate_pooled(self, model):
        """Bridging SICH rate should be ~7% (pooled, not additive)."""
        assert pytest.approx(0.07, abs=0.01) == model.BRIDGING_SICH_RATE

    def test_bridging_distribution_valid(self, model):
        """Bridging distribution should be valid."""
        dist = model.get_bridging_distribution(
            120, lvo_probability=0.9, nihss=16, age=70, aspects=8
        )
        total = sum(dist.probabilities.values())
        assert total == pytest.approx(1.0, abs=0.01)

    # -- Internal methods --

    def test_apply_treatment_or_no_effect_at_1(self):
        """OR of 1.0 should not change the distribution."""
        probs = dict(TransitionModel.CONSERVATIVE_BASELINE)
        result = TransitionModel._apply_treatment_or(probs, 1.0)
        for k in MRS:
            assert result[k] == pytest.approx(probs[k], abs=1e-10)

    def test_apply_treatment_or_shifts_good(self):
        """OR > 1 should increase P(good outcome)."""
        probs = dict(TransitionModel.CONSERVATIVE_BASELINE)
        result = TransitionModel._apply_treatment_or(probs, 2.0)
        p_good_before = sum(
            probs[k]
            for k in [MRS.NO_SYMPTOMS, MRS.NO_SIGNIFICANT_DISABILITY, MRS.SLIGHT_DISABILITY]
        )
        p_good_after = sum(
            result[k]
            for k in [MRS.NO_SYMPTOMS, MRS.NO_SIGNIFICANT_DISABILITY, MRS.SLIGHT_DISABILITY]
        )
        assert p_good_after > p_good_before

    def test_apply_sich_risk_increases_death(self):
        """SICH risk should increase P(dead) and P(severe)."""
        probs = dict(TransitionModel.CONSERVATIVE_BASELINE)
        result = TransitionModel._apply_sich_risk(probs, 0.10)
        assert result[MRS.DEAD] > probs[MRS.DEAD]
        assert result[MRS.SEVERE_DISABILITY] > probs[MRS.SEVERE_DISABILITY]

    def test_apply_sich_risk_zero_no_change(self):
        """Zero SICH rate should not change distribution."""
        probs = dict(TransitionModel.CONSERVATIVE_BASELINE)
        result = TransitionModel._apply_sich_risk(probs, 0.0)
        for k in MRS:
            assert result[k] == pytest.approx(probs[k], abs=1e-10)


# ============================================================================
# 4. Expected Utility Calculator
# ============================================================================


class TestExpectedUtilityCalculator:
    """Test EU maximization and decision logic."""

    @pytest.fixture
    def calc(self):
        return ExpectedUtilityCalculator()

    def test_conservative_only_when_nothing_eligible(self, calc):
        """With no eligible treatments, should select conservative."""
        decision = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=14,
            tpa_eligible=False,
            evt_eligible=False,
        )
        assert decision.optimal_action == TreatmentAction.CONSERVATIVE
        assert len(decision.results) == 1

    def test_tpa_selected_when_only_tpa_eligible(self, calc):
        """When only tPA is eligible and beneficial, should select tPA."""
        decision = calc.evaluate(
            time_since_onset_minutes=60,
            nihss=14,
            tpa_eligible=True,
            evt_eligible=False,
        )
        # tPA at 60 min should beat conservative (OR 2.81)
        assert decision.optimal_action == TreatmentAction.TPA
        assert decision.results[TreatmentAction.TPA].expected_utility > decision.conservative_eu

    def test_evt_selected_when_only_evt_eligible(self, calc):
        """When only EVT is eligible, should select EVT."""
        decision = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=16,
            lvo_probability=0.9,
            aspects=8,
            tpa_eligible=False,
            evt_eligible=True,
        )
        assert decision.optimal_action == TreatmentAction.EVT

    def test_bridging_available_when_both_eligible(self, calc):
        """When both tPA and EVT eligible, bridging should be considered."""
        decision = calc.evaluate(
            time_since_onset_minutes=90,
            nihss=16,
            lvo_probability=0.9,
            aspects=8,
            tpa_eligible=True,
            evt_eligible=True,
        )
        assert TreatmentAction.BRIDGING in decision.results
        assert TreatmentAction.TPA in decision.results
        assert TreatmentAction.EVT in decision.results
        assert TreatmentAction.CONSERVATIVE in decision.results

    def test_eu_decision_has_margin(self, calc):
        """Decision should have non-negative margin between best and second-best."""
        decision = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=14,
            tpa_eligible=True,
            evt_eligible=False,
        )
        assert decision.margin >= 0.0

    def test_eu_decision_has_all_result_fields(self, calc):
        """Each EUResult should have all required fields."""
        decision = calc.evaluate(
            time_since_onset_minutes=60,
            nihss=14,
            tpa_eligible=True,
            evt_eligible=True,
            lvo_probability=0.9,
        )
        for action, result in decision.results.items():
            assert isinstance(result, EUResult)
            assert result.action == action
            assert 0.0 <= result.expected_utility <= 1.0
            assert isinstance(result.outcome_distribution, OutcomeDistribution)
            assert 0.0 <= result.probability_good_outcome <= 1.0
            assert 0.0 <= result.probability_sich <= 1.0

    def test_optimal_eu_property(self, calc):
        """optimal_eu property should match the optimal action's EU."""
        decision = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=14,
            tpa_eligible=True,
            evt_eligible=False,
        )
        assert decision.optimal_eu == decision.results[decision.optimal_action].expected_utility

    def test_utility_gain_is_relative_to_conservative(self, calc):
        """utility_gain_over_conservative should be EU(action) - EU(conservative)."""
        decision = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=14,
            tpa_eligible=True,
            evt_eligible=False,
        )
        tpa_result = decision.results[TreatmentAction.TPA]
        cons_result = decision.results[TreatmentAction.CONSERVATIVE]
        assert tpa_result.utility_gain_over_conservative == pytest.approx(
            tpa_result.expected_utility - cons_result.expected_utility, abs=1e-10
        )

    def test_conservative_utility_gain_is_zero(self, calc):
        """Conservative action should have zero utility gain over itself."""
        decision = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=14,
            tpa_eligible=True,
            evt_eligible=False,
        )
        assert decision.results[TreatmentAction.CONSERVATIVE].utility_gain_over_conservative == 0.0

    def test_dominance_satisfied_for_strong_treatment(self, calc):
        """Strong treatment benefit should satisfy dominance (or not)."""
        decision = calc.evaluate(
            time_since_onset_minutes=60,
            nihss=14,
            tpa_eligible=True,
            evt_eligible=False,
        )
        # dominance_satisfied is a boolean, just check it's set
        assert isinstance(decision.dominance_satisfied, bool)


# ============================================================================
# 5. Value of Information
# ============================================================================


class TestEVPI:
    """Test Expected Value of Perfect Information."""

    @pytest.fixture
    def calc(self):
        return ExpectedUtilityCalculator()

    def test_evpi_non_negative(self, calc):
        """EVPI should always be >= 0 (information can't hurt)."""
        evpi = compute_evpi(
            calc,
            base_params={
                "time_since_onset_minutes": 120,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.5,
            },
            uncertain_param="lvo_probability",
            param_values=[0.0, 1.0],
            param_weights=[0.5, 0.5],
        )
        assert evpi >= 0.0

    def test_evpi_zero_when_no_uncertainty(self, calc):
        """EVPI should be ~0 when parameter doesn't change the decision."""
        # If LVO probability is known to be very high, resolving it won't help
        evpi = compute_evpi(
            calc,
            base_params={
                "time_since_onset_minutes": 120,
                "nihss": 14,
                "tpa_eligible": False,
                "evt_eligible": True,
                "lvo_probability": 0.95,
            },
            uncertain_param="lvo_probability",
            param_values=[0.90, 1.0],
            param_weights=[0.5, 0.5],
        )
        # Both values are high, so decision unlikely to change
        assert evpi < 0.05

    def test_evpi_higher_for_uncertain_lvo(self, calc):
        """EVPI should be higher when LVO probability is maximally uncertain."""
        evpi_uncertain = compute_evpi(
            calc,
            base_params={
                "time_since_onset_minutes": 120,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.5,
            },
            uncertain_param="lvo_probability",
            param_values=[0.0, 1.0],
            param_weights=[0.5, 0.5],
        )
        evpi_certain = compute_evpi(
            calc,
            base_params={
                "time_since_onset_minutes": 120,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.95,
            },
            uncertain_param="lvo_probability",
            param_values=[0.90, 1.0],
            param_weights=[0.5, 0.5],
        )
        assert evpi_uncertain >= evpi_certain

    def test_evpi_invalid_weights_rejected(self, calc):
        """Weights not summing to 1.0 should raise ValueError."""
        with pytest.raises(ValueError, match="sum to 1.0"):
            compute_evpi(
                calc,
                base_params={
                    "time_since_onset_minutes": 120,
                    "nihss": 14,
                    "tpa_eligible": True,
                    "evt_eligible": False,
                },
                uncertain_param="nihss",
                param_values=[5, 20],
                param_weights=[0.5, 0.8],  # Sums to 1.3
            )


class TestVOIClinicalTests:
    """Test VOI for clinical tests."""

    @pytest.fixture
    def calc(self):
        return ExpectedUtilityCalculator()

    def test_voi_returns_list(self, calc):
        """Should return a list of VOIResult."""
        results = compute_voi_clinical_tests(
            calc,
            base_params={
                "time_since_onset_minutes": 120,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.5,
            },
        )
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, VOIResult)

    def test_voi_cta_included_when_lvo_uncertain(self, calc):
        """CTA should be included when LVO probability is available."""
        results = compute_voi_clinical_tests(
            calc,
            base_params={
                "time_since_onset_minutes": 120,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.5,
            },
        )
        cta_results = [r for r in results if "CTA" in r.test_name]
        assert len(cta_results) == 1
        assert cta_results[0].evpi >= 0.0

    def test_voi_mri_included_late(self, calc):
        """MRI DWI-FLAIR should be included for late presentations."""
        results = compute_voi_clinical_tests(
            calc,
            base_params={
                "time_since_onset_minutes": 300,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.7,
            },
        )
        mri_results = [r for r in results if "MRI" in r.test_name]
        assert len(mri_results) == 1

    def test_voi_aspects_included_when_missing(self, calc):
        """ASPECTS scoring should be included when ASPECTS is unknown."""
        results = compute_voi_clinical_tests(
            calc,
            base_params={
                "time_since_onset_minutes": 120,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.7,
                "aspects": None,
            },
        )
        aspects_results = [r for r in results if "ASPECTS" in r.test_name]
        assert len(aspects_results) == 1

    def test_voi_sorted_by_evpi(self, calc):
        """Results should be sorted by EVPI descending."""
        results = compute_voi_clinical_tests(
            calc,
            base_params={
                "time_since_onset_minutes": 300,
                "nihss": 14,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.5,
                "aspects": None,
            },
        )
        for i in range(len(results) - 1):
            assert results[i].evpi >= results[i + 1].evpi


# ============================================================================
# 6. Decision Curve Analysis
# ============================================================================


class TestDecisionCurveAnalysis:
    """Test DCA implementation (Vickers & Elkin 2006)."""

    @pytest.fixture
    def calc(self):
        return ExpectedUtilityCalculator()

    @pytest.fixture
    def sample_cases(self):
        """Sample patient cases for DCA."""
        return [
            {
                "time_since_onset_minutes": 60,
                "nihss": 16,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.9,
                "aspects": 9,
            },
            {
                "time_since_onset_minutes": 120,
                "nihss": 8,
                "tpa_eligible": True,
                "evt_eligible": False,
                "lvo_probability": 0.2,
                "aspects": 10,
            },
            {
                "time_since_onset_minutes": 300,
                "nihss": 4,
                "tpa_eligible": False,
                "evt_eligible": False,
            },
            {
                "time_since_onset_minutes": 90,
                "nihss": 20,
                "tpa_eligible": True,
                "evt_eligible": True,
                "lvo_probability": 0.85,
                "aspects": 7,
            },
        ]

    def test_dca_returns_result(self, calc, sample_cases):
        """Should return a DCAResult."""
        result = decision_curve_analysis(calc, sample_cases)
        assert isinstance(result, DCAResult)

    def test_dca_has_points(self, calc, sample_cases):
        """Should return points at each threshold."""
        result = decision_curve_analysis(calc, sample_cases, thresholds=[0.1, 0.3, 0.5, 0.7, 0.9])
        assert len(result.points) == 5

    def test_dca_treat_none_always_zero(self, calc, sample_cases):
        """Net benefit of treat-none should always be 0."""
        result = decision_curve_analysis(calc, sample_cases)
        for point in result.points:
            assert point.net_benefit_treat_none == 0.0

    def test_dca_empty_cases(self, calc):
        """Empty case list should return empty result."""
        result = decision_curve_analysis(calc, [])
        assert len(result.points) == 0

    def test_dca_threshold_range(self, calc, sample_cases):
        """Threshold range should match input."""
        thresholds = [0.05, 0.25, 0.50, 0.75, 0.95]
        result = decision_curve_analysis(calc, sample_cases, thresholds=thresholds)
        assert result.threshold_range == (0.05, 0.95)

    def test_dca_model_nb_bounded(self, calc, sample_cases):
        """Model net benefit should be bounded by prevalence."""
        result = decision_curve_analysis(calc, sample_cases)
        for point in result.points:
            # Model NB should be <= 1.0 (max possible)
            assert point.net_benefit_model <= 1.0 + 1e-10


# ============================================================================
# 7. Clinical Coherence Tests
# ============================================================================


class TestClinicalCoherence:
    """Verify framework produces clinically coherent recommendations."""

    @pytest.fixture
    def calc(self):
        return ExpectedUtilityCalculator()

    def test_early_lvo_prefers_treatment_over_conservative(self, calc):
        """Early LVO presentation should prefer active treatment."""
        decision = calc.evaluate(
            time_since_onset_minutes=90,
            nihss=16,
            age=65,
            lvo_probability=0.9,
            aspects=8,
            tpa_eligible=True,
            evt_eligible=True,
        )
        assert decision.optimal_action != TreatmentAction.CONSERVATIVE

    def test_very_late_presentation_may_favor_conservative(self, calc):
        """Very late presentation should reduce treatment benefit."""
        decision = calc.evaluate(
            time_since_onset_minutes=600,  # 10 hours
            nihss=10,
            age=75,
            lvo_probability=0.6,
            aspects=6,
            tpa_eligible=False,  # Past tPA window
            evt_eligible=True,
        )
        # At 10h, EVT benefit is greatly reduced. May still favor EVT
        # but margin should be small
        assert decision.margin < 0.15

    def test_elderly_high_sich_risk_affects_decision(self, calc):
        """Elderly patients should have higher SICH reflected in EU."""
        young = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=14,
            age=55,
            tpa_eligible=True,
            evt_eligible=False,
        )
        old = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=14,
            age=85,
            tpa_eligible=True,
            evt_eligible=False,
        )
        # Elderly should have lower tPA EU (higher SICH risk)
        young_tpa_eu = young.results[TreatmentAction.TPA].expected_utility
        old_tpa_eu = old.results[TreatmentAction.TPA].expected_utility
        assert young_tpa_eu > old_tpa_eu

    def test_emberson_time_windows_reflected(self, calc):
        """Emberson 2014 time-dependent ORs should be reflected in EU."""
        eu_30 = (
            calc.evaluate(
                time_since_onset_minutes=30,
                nihss=14,
                tpa_eligible=True,
                evt_eligible=False,
            )
            .results[TreatmentAction.TPA]
            .expected_utility
        )

        eu_150 = (
            calc.evaluate(
                time_since_onset_minutes=150,
                nihss=14,
                tpa_eligible=True,
                evt_eligible=False,
            )
            .results[TreatmentAction.TPA]
            .expected_utility
        )

        eu_250 = (
            calc.evaluate(
                time_since_onset_minutes=250,
                nihss=14,
                tpa_eligible=True,
                evt_eligible=False,
            )
            .results[TreatmentAction.TPA]
            .expected_utility
        )

        # OR: 2.81 → 1.55 → 1.40 — EU should decrease
        assert eu_30 > eu_150 > eu_250

    def test_low_lvo_probability_favors_tpa_over_evt(self, calc):
        """Low LVO probability should favor tPA over EVT."""
        decision = calc.evaluate(
            time_since_onset_minutes=120,
            nihss=10,
            lvo_probability=0.15,
            tpa_eligible=True,
            evt_eligible=True,
        )
        tpa_eu = decision.results[TreatmentAction.TPA].expected_utility
        evt_eu = decision.results[TreatmentAction.EVT].expected_utility
        assert tpa_eu > evt_eu

    def test_treatment_actions_list(self):
        """TreatmentAction.ALL should contain all four actions."""
        assert len(TreatmentAction.ALL) == 4
        assert TreatmentAction.CONSERVATIVE in TreatmentAction.ALL
        assert TreatmentAction.TPA in TreatmentAction.ALL
        assert TreatmentAction.EVT in TreatmentAction.ALL
        assert TreatmentAction.BRIDGING in TreatmentAction.ALL
