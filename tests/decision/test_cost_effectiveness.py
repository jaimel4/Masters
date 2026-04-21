"""
Tests for cost-effectiveness analysis in decision_theory.py.

Tests QALY calculations, ICER computation, cost-effectiveness frontier,
and WTP threshold classification.
"""

import pytest

from src.stroke_engine.decision.decision_theory import (
    MRS,
    MRS_UTILITIES,
    WTP_THRESHOLD_SA_HIGH,
    WTP_THRESHOLD_SA_LOW,
    WTP_THRESHOLD_SA_MEDIUM,
    LifeExpectancyTable,
    OutcomeDistribution,
    TreatmentAction,
    TreatmentCosts,
    classify_by_wtp_threshold,
    compute_icer,
    compute_qalys,
    compute_treatment_cost,
    cost_effectiveness_frontier,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def perfect_outcome_distribution() -> OutcomeDistribution:
    """Perfect outcome: all patients have no symptoms."""
    return OutcomeDistribution(
        probabilities={
            MRS.NO_SYMPTOMS: 1.0,
            MRS.NO_SIGNIFICANT_DISABILITY: 0.0,
            MRS.SLIGHT_DISABILITY: 0.0,
            MRS.MODERATE_DISABILITY: 0.0,
            MRS.MODERATELY_SEVERE_DISABILITY: 0.0,
            MRS.SEVERE_DISABILITY: 0.0,
            MRS.DEAD: 0.0,
        }
    )


@pytest.fixture
def poor_outcome_distribution() -> OutcomeDistribution:
    """Poor outcome: all patients die."""
    return OutcomeDistribution(
        probabilities={
            MRS.NO_SYMPTOMS: 0.0,
            MRS.NO_SIGNIFICANT_DISABILITY: 0.0,
            MRS.SLIGHT_DISABILITY: 0.0,
            MRS.MODERATE_DISABILITY: 0.0,
            MRS.MODERATELY_SEVERE_DISABILITY: 0.0,
            MRS.SEVERE_DISABILITY: 0.0,
            MRS.DEAD: 1.0,
        }
    )


@pytest.fixture
def moderate_outcome_distribution() -> OutcomeDistribution:
    """Moderate outcome: mixed distribution."""
    return OutcomeDistribution(
        probabilities={
            MRS.NO_SYMPTOMS: 0.10,
            MRS.NO_SIGNIFICANT_DISABILITY: 0.15,
            MRS.SLIGHT_DISABILITY: 0.20,
            MRS.MODERATE_DISABILITY: 0.25,
            MRS.MODERATELY_SEVERE_DISABILITY: 0.15,
            MRS.SEVERE_DISABILITY: 0.10,
            MRS.DEAD: 0.05,
        }
    )


@pytest.fixture
def life_expectancy_table() -> LifeExpectancyTable:
    """Standard SA life expectancy table."""
    return LifeExpectancyTable()


@pytest.fixture
def treatment_costs() -> TreatmentCosts:
    """Standard SA treatment costs."""
    return TreatmentCosts()


# ============================================================================
# Test QALY Calculations
# ============================================================================


def test_qaly_perfect_outcome_young_patient(
    perfect_outcome_distribution: OutcomeDistribution,
    life_expectancy_table: LifeExpectancyTable,
):
    """Perfect outcome + young age = high QALYs."""
    result = compute_qalys(
        outcome_distribution=perfect_outcome_distribution,
        age=50,
        discount_rate=0.03,
        life_expectancy_table=life_expectancy_table,
    )

    # Age 50 → 30 years life expectancy
    # Perfect outcome → utility 1.0
    # Undiscounted: 1.0 * 30 = 30.0 QALYs
    assert result.life_expectancy_years == 30.0
    assert result.undiscounted_qalys == pytest.approx(30.0, abs=0.1)

    # Discounted should be lower
    assert result.discounted_qalys < result.undiscounted_qalys
    assert result.discounted_qalys > 0

    # 3% discount over 30 years
    # Discount factor ≈ 19.6
    assert result.discounted_qalys == pytest.approx(19.6, abs=1.0)


def test_qaly_poor_outcome_any_age(
    poor_outcome_distribution: OutcomeDistribution,
    life_expectancy_table: LifeExpectancyTable,
):
    """Death outcome = 0 QALYs regardless of age."""
    result = compute_qalys(
        outcome_distribution=poor_outcome_distribution,
        age=50,
        discount_rate=0.03,
        life_expectancy_table=life_expectancy_table,
    )

    assert result.undiscounted_qalys == 0.0
    assert result.discounted_qalys == 0.0


def test_qaly_moderate_outcome(
    moderate_outcome_distribution: OutcomeDistribution,
    life_expectancy_table: LifeExpectancyTable,
):
    """Moderate outcome produces intermediate QALYs."""
    result = compute_qalys(
        outcome_distribution=moderate_outcome_distribution,
        age=70,
        discount_rate=0.03,
        life_expectancy_table=life_expectancy_table,
    )

    # Age 70 → 15 years
    # Expected utility from distribution
    expected_utility = sum(
        moderate_outcome_distribution.probabilities[k] * MRS_UTILITIES[k] for k in MRS
    )

    assert result.life_expectancy_years == 15.0
    assert result.undiscounted_qalys == pytest.approx(expected_utility * 15.0, abs=0.1)
    assert result.discounted_qalys < result.undiscounted_qalys
    assert result.discounted_qalys > 0


def test_qaly_age_interpolation():
    """Life expectancy interpolates correctly between table values."""
    le_table = LifeExpectancyTable()

    # Age 55 is midpoint between 50 (30yr) and 60 (22yr)
    # Expected: (30 + 22) / 2 = 26
    le_55 = le_table.get_life_expectancy(55)
    assert le_55 == pytest.approx(26.0, abs=0.1)

    # Age 65 is midpoint between 60 (22yr) and 70 (15yr)
    # Expected: (22 + 15) / 2 = 18.5
    le_65 = le_table.get_life_expectancy(65)
    assert le_65 == pytest.approx(18.5, abs=0.1)


def test_qaly_edge_cases():
    """QALY calculation handles edge cases."""
    le_table = LifeExpectancyTable()

    # Very young: capped at 40 → 35 years
    assert le_table.get_life_expectancy(20) == 35.0

    # Very old: capped at 90 → 5 years
    assert le_table.get_life_expectancy(95) == 5.0


def test_qaly_zero_discount_rate(
    moderate_outcome_distribution: OutcomeDistribution,
):
    """Zero discount rate → undiscounted = discounted."""
    result = compute_qalys(
        outcome_distribution=moderate_outcome_distribution,
        age=60,
        discount_rate=0.0,
    )

    assert result.discounted_qalys == pytest.approx(result.undiscounted_qalys, abs=0.01)


# ============================================================================
# Test Treatment Cost Calculation
# ============================================================================


def test_treatment_cost_conservative(
    moderate_outcome_distribution: OutcomeDistribution,
    treatment_costs: TreatmentCosts,
):
    """Conservative management has lowest procedure cost."""
    cost = compute_treatment_cost(
        action=TreatmentAction.CONSERVATIVE,
        outcome_distribution=moderate_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=0.0,
    )

    # Should include conservative procedure cost + expected inpatient cost
    assert cost > treatment_costs.conservative
    assert cost < 100_000.0  # Reasonable upper bound


def test_treatment_cost_tpa(
    moderate_outcome_distribution: OutcomeDistribution,
    treatment_costs: TreatmentCosts,
):
    """tPA has moderate procedure cost."""
    cost = compute_treatment_cost(
        action=TreatmentAction.TPA,
        outcome_distribution=moderate_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=0.0,
    )

    assert cost > treatment_costs.tpa
    assert cost < 200_000.0


def test_treatment_cost_evt(
    moderate_outcome_distribution: OutcomeDistribution,
    treatment_costs: TreatmentCosts,
):
    """EVT has high procedure cost."""
    cost = compute_treatment_cost(
        action=TreatmentAction.EVT,
        outcome_distribution=moderate_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=0.0,
    )

    assert cost > treatment_costs.evt_procedure
    assert cost < 500_000.0


def test_treatment_cost_bridging(
    moderate_outcome_distribution: OutcomeDistribution,
    treatment_costs: TreatmentCosts,
):
    """Bridging is most expensive treatment."""
    cost = compute_treatment_cost(
        action=TreatmentAction.BRIDGING,
        outcome_distribution=moderate_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=0.0,
    )

    assert cost > treatment_costs.bridging
    assert cost < 500_000.0


def test_treatment_cost_with_transfer(
    moderate_outcome_distribution: OutcomeDistribution,
    treatment_costs: TreatmentCosts,
):
    """Transfer adds distance-based cost."""
    base_cost = compute_treatment_cost(
        action=TreatmentAction.TPA,
        outcome_distribution=moderate_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=0.0,
    )

    cost_with_transfer = compute_treatment_cost(
        action=TreatmentAction.TPA,
        outcome_distribution=moderate_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=100.0,
    )

    # Transfer cost = base + per_km * distance
    expected_transfer_cost = treatment_costs.transfer_base + treatment_costs.transfer_per_km * 100.0
    assert cost_with_transfer == pytest.approx(base_cost + expected_transfer_cost, abs=10.0)


def test_treatment_cost_outcome_dependent(
    perfect_outcome_distribution: OutcomeDistribution,
    poor_outcome_distribution: OutcomeDistribution,
    treatment_costs: TreatmentCosts,
):
    """Better outcomes have shorter LOS → lower inpatient cost."""
    cost_perfect = compute_treatment_cost(
        action=TreatmentAction.TPA,
        outcome_distribution=perfect_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=0.0,
    )

    cost_poor = compute_treatment_cost(
        action=TreatmentAction.TPA,
        outcome_distribution=poor_outcome_distribution,
        costs=treatment_costs,
        transfer_distance_km=0.0,
    )

    # Perfect outcome: mRS 0 → 3 days LOS, no ICU
    # Poor outcome: mRS 6 → 5 days LOS, 100% ICU
    # Poor outcome should be more expensive
    assert cost_poor > cost_perfect


# ============================================================================
# Test ICER Calculation
# ============================================================================


def test_icer_basic():
    """ICER computes correctly for standard case."""
    result = compute_icer(
        strategy_a="tPA",
        cost_a=100_000.0,
        qalys_a=10.0,
        strategy_b="conservative",
        cost_b=50_000.0,
        qalys_b=8.0,
    )

    # ICER = (100k - 50k) / (10 - 8) = 50k / 2 = 25k per QALY
    assert result.icer == pytest.approx(25_000.0, abs=1.0)
    assert result.incremental_cost == 50_000.0
    assert result.incremental_qalys == 2.0
    assert not result.dominated


def test_icer_dominance():
    """ICER identifies dominated strategies (higher cost, lower QALYs)."""
    result = compute_icer(
        strategy_a="bad_treatment",
        cost_a=200_000.0,
        qalys_a=5.0,
        strategy_b="conservative",
        cost_b=50_000.0,
        qalys_b=8.0,
    )

    assert result.dominated
    assert result.incremental_cost > 0
    assert result.incremental_qalys < 0


def test_icer_negative():
    """Negative ICER means strategy A is dominant (cheaper AND better)."""
    result = compute_icer(
        strategy_a="dominant",
        cost_a=40_000.0,
        qalys_a=12.0,
        strategy_b="conservative",
        cost_b=50_000.0,
        qalys_b=8.0,
    )

    # ICER = (40k - 50k) / (12 - 8) = -10k / 4 = -2.5k
    assert result.icer == pytest.approx(-2_500.0, abs=1.0)
    assert result.icer < 0
    assert not result.dominated


def test_icer_equal_qalys():
    """Equal QALYs → ICER is None (choose cheaper)."""
    result = compute_icer(
        strategy_a="expensive_equal",
        cost_a=100_000.0,
        qalys_a=10.0,
        strategy_b="cheap_equal",
        cost_b=50_000.0,
        qalys_b=10.0,
    )

    assert result.icer is None
    assert abs(result.incremental_qalys) < 0.001


def test_icer_zero_incremental_cost():
    """Zero incremental cost → ICER is 0 (free improvement)."""
    result = compute_icer(
        strategy_a="better",
        cost_a=50_000.0,
        qalys_a=10.0,
        strategy_b="baseline",
        cost_b=50_000.0,
        qalys_b=8.0,
    )

    # ICER = 0 / 2 = 0
    assert result.icer == pytest.approx(0.0, abs=1.0)


# ============================================================================
# Test Cost-Effectiveness Frontier
# ============================================================================


def test_frontier_single_strategy():
    """Frontier with single strategy."""
    strategies = {
        "conservative": (50_000.0, 8.0),
    }

    frontier = cost_effectiveness_frontier(strategies)

    assert len(frontier.points) == 1
    assert frontier.points[0].strategy == "conservative"
    assert frontier.points[0].icer_vs_next_cheaper is None
    assert len(frontier.dominated_strategies) == 0


def test_frontier_no_dominance():
    """Frontier with no dominated strategies (all on frontier)."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 10.0),
        "evt": (200_000.0, 12.0),
    }

    frontier = cost_effectiveness_frontier(strategies)

    assert len(frontier.points) == 3
    assert len(frontier.dominated_strategies) == 0

    # Should be ordered by increasing cost
    assert frontier.points[0].strategy == "conservative"
    assert frontier.points[1].strategy == "tPA"
    assert frontier.points[2].strategy == "evt"

    # Check ICERs
    assert frontier.points[0].icer_vs_next_cheaper is None  # Cheapest
    # tPA vs conservative: (100k - 50k) / (10 - 8) = 25k
    assert frontier.points[1].icer_vs_next_cheaper == pytest.approx(25_000.0, abs=1.0)
    # evt vs tPA: (200k - 100k) / (12 - 10) = 50k
    assert frontier.points[2].icer_vs_next_cheaper == pytest.approx(50_000.0, abs=1.0)


def test_frontier_simple_dominance():
    """Frontier excludes strategies with simple dominance."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 10.0),
        "bad": (150_000.0, 9.0),  # More expensive than tPA but worse QALYs
    }

    frontier = cost_effectiveness_frontier(strategies)

    assert len(frontier.points) == 2
    assert "bad" in frontier.dominated_strategies
    assert frontier.points[0].strategy == "conservative"
    assert frontier.points[1].strategy == "tPA"


def test_frontier_extended_dominance():
    """Frontier excludes strategies with extended dominance."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 9.0),  # ICER = 50k per QALY
        "evt": (200_000.0, 12.0),  # ICER vs tPA = 100k / 3 = 33k per QALY (better)
    }

    frontier = cost_effectiveness_frontier(strategies)

    # tPA is extended dominated because EVT has better ICER
    assert len(frontier.points) == 2
    assert "tPA" in frontier.dominated_strategies
    assert frontier.points[0].strategy == "conservative"
    assert frontier.points[1].strategy == "evt"


def test_frontier_equal_cost():
    """Frontier handles strategies with equal cost."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "option_a": (100_000.0, 10.0),
        "option_b": (100_000.0, 9.5),  # Same cost as option_a but worse QALYs
    }

    frontier = cost_effectiveness_frontier(strategies)

    assert "option_b" in frontier.dominated_strategies
    assert len(frontier.points) == 2


def test_frontier_empty():
    """Frontier handles empty strategy dict."""
    strategies = {}

    frontier = cost_effectiveness_frontier(strategies)

    assert len(frontier.points) == 0
    assert len(frontier.dominated_strategies) == 0


# ============================================================================
# Test WTP Threshold Classification
# ============================================================================


def test_wtp_threshold_low():
    """Low WTP threshold makes expensive treatments not cost-effective."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 10.0),  # ICER = 25k per QALY
        "evt": (200_000.0, 12.0),  # ICER vs tPA = 50k per QALY
    }

    # Low threshold (20k): only conservative is cost-effective
    result = classify_by_wtp_threshold(strategies, wtp_threshold=20_000.0)

    assert "conservative" in result.cost_effective_strategies
    assert "tPA" in result.not_cost_effective  # ICER 25k > 20k
    assert "evt" in result.not_cost_effective


def test_wtp_threshold_medium():
    """Medium WTP threshold makes some treatments cost-effective."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 10.0),  # ICER = 25k per QALY
        "evt": (200_000.0, 12.0),  # ICER vs tPA = 50k per QALY
    }

    # Medium threshold (40k): conservative + tPA are cost-effective
    result = classify_by_wtp_threshold(strategies, wtp_threshold=40_000.0)

    assert "conservative" in result.cost_effective_strategies
    assert "tPA" in result.cost_effective_strategies  # ICER 25k < 40k
    assert "evt" in result.not_cost_effective  # ICER 50k > 40k


def test_wtp_threshold_high():
    """High WTP threshold makes most treatments cost-effective."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 10.0),  # ICER = 25k per QALY
        "evt": (200_000.0, 12.0),  # ICER vs tPA = 50k per QALY
    }

    # High threshold (100k): all are cost-effective
    result = classify_by_wtp_threshold(strategies, wtp_threshold=100_000.0)

    assert "conservative" in result.cost_effective_strategies
    assert "tPA" in result.cost_effective_strategies
    assert "evt" in result.cost_effective_strategies


def test_wtp_optimal_by_nmb():
    """Optimal strategy is the one with highest net monetary benefit."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 10.0),
        "evt": (200_000.0, 12.0),
    }

    # At WTP = 30k per QALY:
    # NMB(conservative) = 30k * 8 - 50k = 190k
    # NMB(tPA) = 30k * 10 - 100k = 200k
    # NMB(evt) = 30k * 12 - 200k = 160k
    # Optimal: tPA

    result = classify_by_wtp_threshold(strategies, wtp_threshold=30_000.0)

    assert result.optimal_at_threshold == "tPA"


def test_wtp_dominated_not_cost_effective():
    """Dominated strategies are never cost-effective."""
    strategies = {
        "conservative": (50_000.0, 8.0),
        "tPA": (100_000.0, 10.0),
        "bad": (150_000.0, 9.0),  # Dominated
    }

    result = classify_by_wtp_threshold(strategies, wtp_threshold=1_000_000.0)

    assert "bad" in result.not_cost_effective


def test_wtp_empty_strategies():
    """WTP threshold classification handles empty strategies."""
    strategies = {}

    result = classify_by_wtp_threshold(strategies, wtp_threshold=100_000.0)

    assert len(result.cost_effective_strategies) == 0
    assert len(result.not_cost_effective) == 0
    assert result.optimal_at_threshold is None


# ============================================================================
# Test SA-Specific WTP Thresholds
# ============================================================================


def test_sa_wtp_thresholds_defined():
    """SA WTP thresholds are defined and reasonable."""
    assert WTP_THRESHOLD_SA_LOW > 0
    assert WTP_THRESHOLD_SA_MEDIUM > WTP_THRESHOLD_SA_LOW
    assert WTP_THRESHOLD_SA_HIGH > WTP_THRESHOLD_SA_MEDIUM

    # Low should be around 0.5× GDP per capita (~70k)
    assert 50_000 < WTP_THRESHOLD_SA_LOW < 100_000

    # Medium should be around 1× GDP per capita (~130k)
    assert 100_000 < WTP_THRESHOLD_SA_MEDIUM < 200_000

    # High should be around 1.5× GDP per capita (~210k)
    assert 150_000 < WTP_THRESHOLD_SA_HIGH < 300_000


# ============================================================================
# Integration Test: Full Cost-Effectiveness Analysis
# ============================================================================


def test_full_cost_effectiveness_workflow():
    """Integration test: compute costs, QALYs, frontier, and WTP classification."""
    from src.stroke_engine.decision.decision_theory import (
        TransitionModel,
        TreatmentAction,
    )

    # Setup
    transition_model = TransitionModel()
    costs = TreatmentCosts()
    age = 70

    # Get outcome distributions for each treatment
    distributions = {
        TreatmentAction.CONSERVATIVE: transition_model.get_conservative_distribution(
            nihss=15, age=age
        ),
        TreatmentAction.TPA: transition_model.get_tpa_distribution(
            time_since_onset_minutes=120.0, nihss=15, age=age
        ),
        TreatmentAction.EVT: transition_model.get_evt_distribution(
            time_since_onset_minutes=120.0, lvo_probability=0.8, nihss=15, age=age
        ),
        TreatmentAction.BRIDGING: transition_model.get_bridging_distribution(
            time_since_onset_minutes=120.0, lvo_probability=0.8, nihss=15, age=age
        ),
    }

    # Compute costs and QALYs for each
    strategies = {}
    for action, dist in distributions.items():
        cost = compute_treatment_cost(action, dist, costs)
        qaly_result = compute_qalys(dist, age=age)
        strategies[action] = (cost, qaly_result.discounted_qalys)

    # Get frontier
    frontier = cost_effectiveness_frontier(strategies)

    # Should have at least 2 non-dominated strategies
    assert len(frontier.points) >= 2

    # Conservative should always be on frontier (cheapest)
    strategies_on_frontier = [p.strategy for p in frontier.points]
    assert TreatmentAction.CONSERVATIVE in strategies_on_frontier

    # At medium SA threshold, some active treatment should be cost-effective
    wtp_result = classify_by_wtp_threshold(strategies, WTP_THRESHOLD_SA_MEDIUM)
    assert wtp_result.optimal_at_threshold is not None

    # At very low threshold, conservative might be optimal
    wtp_result_low = classify_by_wtp_threshold(strategies, WTP_THRESHOLD_SA_LOW)
    assert wtp_result_low.optimal_at_threshold is not None
