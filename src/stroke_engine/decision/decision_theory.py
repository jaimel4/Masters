"""
Formal decision-theoretic framework for stroke treatment recommendations.

Replaces the ad-hoc benefit calculations in engine.py with:
  1. mRS-based utility weights from published literature
  2. Evidence-based transition probabilities (Emberson 2014, Goyal 2016)
  3. Expected utility maximisation over treatment actions
  4. Value of information analysis
  5. Decision curve analysis (Vickers & Elkin 2006)

All utility values cite published sources. No ad-hoc constants.

For research and education only. NOT for clinical use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum

import structlog

logger = structlog.get_logger()


# ============================================================================
# 1. Outcome States (modified Rankin Scale)
# ============================================================================


class MRS(IntEnum):
    """Modified Rankin Scale — standard stroke outcome measure.

    Each level maps to a health-state utility weight.
    """

    NO_SYMPTOMS = 0
    NO_SIGNIFICANT_DISABILITY = 1
    SLIGHT_DISABILITY = 2
    MODERATE_DISABILITY = 3
    MODERATELY_SEVERE_DISABILITY = 4
    SEVERE_DISABILITY = 5
    DEAD = 6


# Published mRS utility weights.
# Source: Hong & Saver (2009), Stroke 40:3828-3833.
# WHO Global Burden of Disease disability weights mapped to mRS.
MRS_UTILITIES: dict[MRS, float] = {
    MRS.NO_SYMPTOMS: 1.00,
    MRS.NO_SIGNIFICANT_DISABILITY: 0.91,
    MRS.SLIGHT_DISABILITY: 0.76,
    MRS.MODERATE_DISABILITY: 0.65,
    MRS.MODERATELY_SEVERE_DISABILITY: 0.33,
    MRS.SEVERE_DISABILITY: 0.00,
    MRS.DEAD: 0.00,
}


# ============================================================================
# 2. Treatment Actions
# ============================================================================


class TreatmentAction:
    """Treatment actions available in acute stroke management."""

    CONSERVATIVE = "conservative"
    TPA = "tpa"
    EVT = "evt"
    BRIDGING = "bridging"  # tPA + EVT

    ALL = [CONSERVATIVE, TPA, EVT, BRIDGING]


# ============================================================================
# 3. Transition Probabilities
# ============================================================================


@dataclass
class OutcomeDistribution:
    """Probability distribution over mRS outcomes for a treatment action.

    Each entry is P(mRS = k | treatment, patient features).
    Must sum to 1.0 (within floating-point tolerance).
    """

    probabilities: dict[MRS, float]

    def __post_init__(self) -> None:
        total = sum(self.probabilities.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Outcome probabilities must sum to 1.0, got {total:.4f}")

    def expected_utility(self, utilities: dict[MRS, float] | None = None) -> float:
        """Compute E[U] = sum over k of P(mRS=k) * U(mRS=k)."""
        u = utilities or MRS_UTILITIES
        return sum(self.probabilities[k] * u[k] for k in MRS)

    def probability_good_outcome(self) -> float:
        """P(mRS 0-2) — functional independence."""
        return sum(
            self.probabilities.get(k, 0.0)
            for k in [MRS.NO_SYMPTOMS, MRS.NO_SIGNIFICANT_DISABILITY, MRS.SLIGHT_DISABILITY]
        )

    def probability_poor_outcome(self) -> float:
        """P(mRS 4-6) — severe disability or death."""
        return sum(
            self.probabilities.get(k, 0.0)
            for k in [MRS.MODERATELY_SEVERE_DISABILITY, MRS.SEVERE_DISABILITY, MRS.DEAD]
        )


class TransitionModel:
    """Evidence-based transition probabilities for stroke treatment.

    Sources:
      - Conservative: IST control arm (Sandercock 2011) + NINDS placebo
      - tPA: Emberson et al. 2014 Lancet meta-analysis (time-dependent OR)
      - EVT: Goyal et al. 2016 Lancet (HERMES pooled analysis)
      - Bridging: IMS-III, EXTEND-IA, MR CLEAN — tPA + EVT combined

    Probabilities represent population-level estimates adjusted by time
    since onset, NIHSS severity, age, and ASPECTS where applicable.
    """

    # Baseline mRS distribution for conservative management (no reperfusion).
    # Derived from NINDS placebo arm (NINDS 1995) and IST control arm.
    # For moderate-severe stroke (NIHSS 10-20).
    CONSERVATIVE_BASELINE: dict[MRS, float] = {
        MRS.NO_SYMPTOMS: 0.05,
        MRS.NO_SIGNIFICANT_DISABILITY: 0.09,
        MRS.SLIGHT_DISABILITY: 0.12,
        MRS.MODERATE_DISABILITY: 0.18,
        MRS.MODERATELY_SEVERE_DISABILITY: 0.22,
        MRS.SEVERE_DISABILITY: 0.14,
        MRS.DEAD: 0.20,
    }

    # tPA treatment effect as odds ratio for good outcome (mRS 0-1),
    # by time from onset. Source: Hacke et al. 2004 (pooled ATLANTIS, ECASS
    # and NINDS trials), adjusted odds ratios by onset-to-treatment band.
    TPA_OR_BY_TIME: list[tuple[float, float]] = [
        # (max_minutes, OR for good outcome mRS 0-1)
        (90, 2.81),  # 0-90 min
        (180, 1.55),  # 91-180 min
        (270, 1.40),  # 181-270 min (4.5h)
        (360, 1.15),  # 271-360 min (not statistically significant)
    ]

    # tPA SICH rate. Approximates the 6.4% reported by NINDS 1995; SITS-MOST
    # (Wahlgren 2007) reported 1.7% or 7.3% depending on the definition.
    TPA_SICH_RATE: float = 0.062

    # EVT treatment effect. Source: Goyal et al. 2016 (HERMES).
    # Adjusted common OR for functional improvement: 2.49 (95% CI 1.76-3.53).
    EVT_COMMON_OR: float = 2.49

    # EVT benefit decay: a modelling assumption informed by Saver et al. 2016
    # (HERMES time-to-treatment). Exponential decay, half-life 138.6 min,
    # equivalent to the 0.005/min rate used by the transfer engine
    # (transfer_logic.evt_benefit_decay_per_minute); the two must agree.
    # Both decline faster than the HERMES curve, which reported a common OR
    # of 2.79 at 3h and 1.98 at 6h (a ~207 min half-life). See the limitation
    # noted in the thesis, Section 8.3.
    EVT_DECAY_HALF_LIFE_MINUTES: float = 138.6

    # EVT procedural complication rate (~5% SICH).
    EVT_SICH_RATE: float = 0.05

    # Bridging premium: tPA + EVT is better than EVT alone.
    # Source: EXTEND-IA, MR CLEAN — bridging shows ~15% higher OR than direct EVT.
    BRIDGING_ADDITIONAL_OR: float = 1.15

    # Bridging SICH rate (~7%): not purely additive — overlapping risk.
    # Source: IMS-III, EXTEND-IA pooled rates.
    BRIDGING_SICH_RATE: float = 0.07

    def get_conservative_distribution(
        self,
        nihss: int | None = None,
        age: int | None = None,
    ) -> OutcomeDistribution:
        """Get baseline outcome distribution for conservative management.

        Adjusts the population baseline by NIHSS severity and age.
        """
        probs = dict(self.CONSERVATIVE_BASELINE)

        # Severity adjustment: higher NIHSS shifts probability toward worse outcomes
        if nihss is not None:
            if nihss < 5:
                # Mild stroke — much better prognosis
                shift = 0.15
                probs[MRS.NO_SYMPTOMS] += shift
                probs[MRS.NO_SIGNIFICANT_DISABILITY] += shift * 0.5
                probs[MRS.MODERATELY_SEVERE_DISABILITY] -= shift * 0.5
                probs[MRS.SEVERE_DISABILITY] -= shift * 0.3
                probs[MRS.DEAD] -= shift * 0.2
            elif nihss > 20:
                # Very severe — worse prognosis
                shift = 0.10
                probs[MRS.NO_SYMPTOMS] -= shift * 0.3
                probs[MRS.NO_SIGNIFICANT_DISABILITY] -= shift * 0.3
                probs[MRS.SLIGHT_DISABILITY] -= shift * 0.2
                probs[MRS.DEAD] += shift * 0.5
                probs[MRS.SEVERE_DISABILITY] += shift * 0.3

        # Age adjustment: >80 increases mortality risk
        if age is not None and age > 80:
            age_shift = 0.05
            probs[MRS.NO_SYMPTOMS] -= age_shift * 0.3
            probs[MRS.NO_SIGNIFICANT_DISABILITY] -= age_shift * 0.3
            probs[MRS.DEAD] += age_shift * 0.6

        # Clamp and renormalise
        probs = {k: max(0.0, v) for k, v in probs.items()}
        total = sum(probs.values())
        if total > 0:
            probs = {k: v / total for k, v in probs.items()}

        return OutcomeDistribution(probabilities=probs)

    def get_tpa_distribution(
        self,
        time_since_onset_minutes: float,
        nihss: int | None = None,
        age: int | None = None,
    ) -> OutcomeDistribution:
        """Get outcome distribution for tPA treatment.

        Applies time-dependent OR from Emberson 2014 to shift
        the baseline distribution toward better outcomes.
        """
        baseline = self.get_conservative_distribution(nihss=nihss, age=age)

        # Get time-dependent OR
        treatment_or = 1.0  # no benefit default
        for max_min, or_val in self.TPA_OR_BY_TIME:
            if time_since_onset_minutes <= max_min:
                treatment_or = or_val
                break

        # Apply OR to shift probability from poor to good outcomes
        probs = dict(baseline.probabilities)
        probs = self._apply_treatment_or(probs, treatment_or)

        # Account for SICH risk: some patients who would have had
        # moderate outcomes instead have severe/fatal outcomes
        sich_rate = self.TPA_SICH_RATE
        if age is not None and age > 80:
            sich_rate *= 1.5  # Increased SICH risk in elderly

        probs = self._apply_sich_risk(probs, sich_rate)

        return OutcomeDistribution(probabilities=probs)

    def get_evt_distribution(
        self,
        time_since_onset_minutes: float,
        lvo_probability: float = 1.0,
        nihss: int | None = None,
        age: int | None = None,
        aspects: int | None = None,
    ) -> OutcomeDistribution:
        """Get outcome distribution for EVT.

        Applies HERMES common OR with time decay and LVO/ASPECTS modifiers.
        """
        baseline = self.get_conservative_distribution(nihss=nihss, age=age)

        # Base OR from HERMES, modulated by LVO probability
        effective_or = 1.0 + (self.EVT_COMMON_OR - 1.0) * lvo_probability

        # Time decay (Saver 2016): benefit decreases with delay
        time_decay = math.exp(-0.693 * time_since_onset_minutes / self.EVT_DECAY_HALF_LIFE_MINUTES)
        effective_or = 1.0 + (effective_or - 1.0) * time_decay

        # ASPECTS modifier: low ASPECTS reduces benefit
        if aspects is not None and aspects < 6:
            effective_or = 1.0 + (effective_or - 1.0) * 0.6  # 40% reduction

        probs = dict(baseline.probabilities)
        probs = self._apply_treatment_or(probs, effective_or)
        probs = self._apply_sich_risk(probs, self.EVT_SICH_RATE)

        return OutcomeDistribution(probabilities=probs)

    def get_bridging_distribution(
        self,
        time_since_onset_minutes: float,
        lvo_probability: float = 1.0,
        nihss: int | None = None,
        age: int | None = None,
        aspects: int | None = None,
    ) -> OutcomeDistribution:
        """Get outcome distribution for bridging therapy (tPA + EVT).

        Slightly better than EVT alone based on meta-analyses.
        """
        baseline = self.get_conservative_distribution(nihss=nihss, age=age)

        # EVT OR with bridging premium
        evt_or = 1.0 + (self.EVT_COMMON_OR - 1.0) * lvo_probability
        time_decay = math.exp(-0.693 * time_since_onset_minutes / self.EVT_DECAY_HALF_LIFE_MINUTES)
        evt_or = 1.0 + (evt_or - 1.0) * time_decay

        if aspects is not None and aspects < 6:
            evt_or = 1.0 + (evt_or - 1.0) * 0.6

        # Bridging adds additional benefit over EVT alone
        bridging_or = evt_or * self.BRIDGING_ADDITIONAL_OR

        probs = dict(baseline.probabilities)
        probs = self._apply_treatment_or(probs, bridging_or)

        # Bridging SICH rate (~7%): overlapping risk, not purely additive
        sich_rate = self.BRIDGING_SICH_RATE
        if age is not None and age > 80:
            sich_rate *= 1.3

        probs = self._apply_sich_risk(probs, sich_rate)

        return OutcomeDistribution(probabilities=probs)

    @staticmethod
    def _apply_treatment_or(probs: dict[MRS, float], treatment_or: float) -> dict[MRS, float]:
        """Shift outcome distribution using an odds ratio for good outcome.

        Transfers probability mass from mRS 4-6 to mRS 0-2,
        proportional to the treatment OR.
        """
        if treatment_or <= 1.0:
            return probs

        # Calculate current good outcome probability (mRS 0-2)
        p_good = sum(
            probs.get(k, 0.0)
            for k in [MRS.NO_SYMPTOMS, MRS.NO_SIGNIFICANT_DISABILITY, MRS.SLIGHT_DISABILITY]
        )
        p_poor = sum(
            probs.get(k, 0.0)
            for k in [MRS.MODERATELY_SEVERE_DISABILITY, MRS.SEVERE_DISABILITY, MRS.DEAD]
        )

        if p_good <= 0 or p_poor <= 0:
            return probs

        # Convert to odds, apply OR, convert back
        odds_good = p_good / (1.0 - p_good) if p_good < 1.0 else 100.0
        new_odds = odds_good * treatment_or
        new_p_good = new_odds / (1.0 + new_odds)

        # Shift: increase good, decrease poor proportionally
        good_increase = new_p_good - p_good
        if good_increase <= 0:
            return probs

        # Distribute increase across good outcomes proportionally
        good_keys = [MRS.NO_SYMPTOMS, MRS.NO_SIGNIFICANT_DISABILITY, MRS.SLIGHT_DISABILITY]
        poor_keys = [MRS.MODERATELY_SEVERE_DISABILITY, MRS.SEVERE_DISABILITY, MRS.DEAD]

        good_total = sum(probs[k] for k in good_keys)
        poor_total = sum(probs[k] for k in poor_keys)

        result = dict(probs)
        for k in good_keys:
            share = probs[k] / good_total if good_total > 0 else 1.0 / len(good_keys)
            result[k] = probs[k] + good_increase * share

        for k in poor_keys:
            share = probs[k] / poor_total if poor_total > 0 else 1.0 / len(poor_keys)
            result[k] = probs[k] - good_increase * share

        # Clamp and renormalise
        result = {k: max(0.0, v) for k, v in result.items()}
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}

        return result

    @staticmethod
    def _apply_sich_risk(probs: dict[MRS, float], sich_rate: float) -> dict[MRS, float]:
        """Account for SICH risk by shifting probability toward death/severe.

        SICH converts some moderate-outcome patients to severe/dead.
        """
        if sich_rate <= 0:
            return probs

        result = dict(probs)

        # SICH draws from moderate outcomes (mRS 1-3) and moves to severe/dead
        source_keys = [
            MRS.NO_SIGNIFICANT_DISABILITY,
            MRS.SLIGHT_DISABILITY,
            MRS.MODERATE_DISABILITY,
        ]
        source_total = sum(result[k] for k in source_keys)

        if source_total <= 0:
            return result

        transfer = min(sich_rate, source_total * 0.5)  # Cap at half of source

        for k in source_keys:
            share = result[k] / source_total
            result[k] -= transfer * share

        # SICH outcomes: ~40% fatal, ~60% severe disability
        result[MRS.DEAD] += transfer * 0.4
        result[MRS.SEVERE_DISABILITY] += transfer * 0.6

        # Clamp and renormalise
        result = {k: max(0.0, v) for k, v in result.items()}
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}

        return result


# ============================================================================
# 4. Expected Utility Calculator
# ============================================================================


@dataclass
class EUResult:
    """Result of expected utility calculation for one treatment action."""

    action: str
    expected_utility: float
    outcome_distribution: OutcomeDistribution
    probability_good_outcome: float  # P(mRS 0-2)
    probability_sich: float
    utility_gain_over_conservative: float  # EU(action) - EU(conservative)


@dataclass
class EUDecision:
    """Complete EU-based treatment decision."""

    optimal_action: str
    results: dict[str, EUResult]
    margin: float  # EU(best) - EU(second best)
    dominance_satisfied: bool  # Does optimal dominate in all states?
    conservative_eu: float

    @property
    def optimal_eu(self) -> float:
        return self.results[self.optimal_action].expected_utility


class ExpectedUtilityCalculator:
    """Expected utility maximisation for stroke treatment decisions.

    Computes E[U(a)] = sum_s P(s|a, x) * U(s) for each treatment action a,
    where s ranges over mRS levels and x represents patient features.
    Selects a* = argmax_a E[U(a)].
    """

    def __init__(
        self,
        transition_model: TransitionModel | None = None,
        utilities: dict[MRS, float] | None = None,
    ) -> None:
        self.transitions = transition_model or TransitionModel()
        self.utilities = utilities or MRS_UTILITIES

    def evaluate(
        self,
        time_since_onset_minutes: float,
        nihss: int | None = None,
        age: int | None = None,
        lvo_probability: float | None = None,
        aspects: int | None = None,
        tpa_eligible: bool = False,
        evt_eligible: bool = False,
    ) -> EUDecision:
        """Compute EU for all eligible treatment actions and select optimal.

        Args:
            time_since_onset_minutes: Time from symptom onset.
            nihss: NIHSS score.
            age: Patient age.
            lvo_probability: Probability of large vessel occlusion (0-1).
            aspects: ASPECTS score (0-10).
            tpa_eligible: Whether patient meets tPA eligibility criteria.
            evt_eligible: Whether patient meets EVT eligibility criteria.

        Returns:
            EUDecision with optimal action and all EU calculations.
        """
        results: dict[str, EUResult] = {}

        # Always compute conservative (baseline)
        cons_dist = self.transitions.get_conservative_distribution(nihss=nihss, age=age)
        cons_eu = cons_dist.expected_utility(self.utilities)
        results[TreatmentAction.CONSERVATIVE] = EUResult(
            action=TreatmentAction.CONSERVATIVE,
            expected_utility=cons_eu,
            outcome_distribution=cons_dist,
            probability_good_outcome=cons_dist.probability_good_outcome(),
            probability_sich=0.0,
            utility_gain_over_conservative=0.0,
        )

        # tPA
        if tpa_eligible:
            tpa_dist = self.transitions.get_tpa_distribution(
                time_since_onset_minutes=time_since_onset_minutes,
                nihss=nihss,
                age=age,
            )
            tpa_eu = tpa_dist.expected_utility(self.utilities)
            sich_rate = self.transitions.TPA_SICH_RATE
            if age is not None and age > 80:
                sich_rate *= 1.5
            results[TreatmentAction.TPA] = EUResult(
                action=TreatmentAction.TPA,
                expected_utility=tpa_eu,
                outcome_distribution=tpa_dist,
                probability_good_outcome=tpa_dist.probability_good_outcome(),
                probability_sich=sich_rate,
                utility_gain_over_conservative=tpa_eu - cons_eu,
            )

        # EVT
        if evt_eligible:
            evt_dist = self.transitions.get_evt_distribution(
                time_since_onset_minutes=time_since_onset_minutes,
                lvo_probability=lvo_probability or 0.5,
                nihss=nihss,
                age=age,
                aspects=aspects,
            )
            evt_eu = evt_dist.expected_utility(self.utilities)
            results[TreatmentAction.EVT] = EUResult(
                action=TreatmentAction.EVT,
                expected_utility=evt_eu,
                outcome_distribution=evt_dist,
                probability_good_outcome=evt_dist.probability_good_outcome(),
                probability_sich=self.transitions.EVT_SICH_RATE,
                utility_gain_over_conservative=evt_eu - cons_eu,
            )

        # Bridging (tPA + EVT)
        if tpa_eligible and evt_eligible:
            bridging_dist = self.transitions.get_bridging_distribution(
                time_since_onset_minutes=time_since_onset_minutes,
                lvo_probability=lvo_probability or 0.5,
                nihss=nihss,
                age=age,
                aspects=aspects,
            )
            bridging_eu = bridging_dist.expected_utility(self.utilities)
            sich_combined = self.transitions.TPA_SICH_RATE + self.transitions.EVT_SICH_RATE * 0.5
            if age is not None and age > 80:
                sich_combined *= 1.3
            results[TreatmentAction.BRIDGING] = EUResult(
                action=TreatmentAction.BRIDGING,
                expected_utility=bridging_eu,
                outcome_distribution=bridging_dist,
                probability_good_outcome=bridging_dist.probability_good_outcome(),
                probability_sich=sich_combined,
                utility_gain_over_conservative=bridging_eu - cons_eu,
            )

        # Select optimal action
        optimal = max(results.items(), key=lambda x: x[1].expected_utility)

        # Compute margin (difference between best and second best)
        sorted_eus = sorted([r.expected_utility for r in results.values()], reverse=True)
        margin = sorted_eus[0] - sorted_eus[1] if len(sorted_eus) > 1 else 1.0

        # Check dominance: does optimal action dominate in all mRS states?
        dominance = self._check_dominance(results, optimal[0])

        return EUDecision(
            optimal_action=optimal[0],
            results=results,
            margin=margin,
            dominance_satisfied=dominance,
            conservative_eu=cons_eu,
        )

    def _check_dominance(self, results: dict[str, EUResult], optimal: str) -> bool:
        """Check if optimal action dominates all alternatives.

        Dominance means P(mRS <= k | optimal) >= P(mRS <= k | alternative)
        for all k (first-order stochastic dominance).
        """
        opt_dist = results[optimal].outcome_distribution.probabilities

        for action, result in results.items():
            if action == optimal:
                continue
            alt_dist = result.outcome_distribution.probabilities

            # Check cumulative probability from best to worst
            opt_cum = 0.0
            alt_cum = 0.0
            for k in MRS:
                opt_cum += opt_dist.get(k, 0.0)
                alt_cum += alt_dist.get(k, 0.0)
                if opt_cum < alt_cum - 0.001:  # Tolerance
                    return False

        return True


# ============================================================================
# 5. Value of Information
# ============================================================================


@dataclass
class VOIResult:
    """Value of information for a clinical test or observation."""

    test_name: str
    evpi: float  # Expected Value of Perfect Information
    description: str


def compute_evpi(
    eu_calculator: ExpectedUtilityCalculator,
    base_params: dict,
    uncertain_param: str,
    param_values: list,
    param_weights: list[float],
) -> float:
    """Compute Expected Value of Perfect Information for a parameter.

    EVPI = E_θ[max_a EU(a|θ)] - max_a E_θ[EU(a|θ)]

    The first term is the expected utility if we knew θ before deciding.
    The second term is the expected utility under current uncertainty.

    Args:
        eu_calculator: The EU calculator to use.
        base_params: Base parameters for evaluate().
        uncertain_param: Name of the uncertain parameter.
        param_values: Possible values the parameter could take.
        param_weights: Prior probability of each value (must sum to 1).

    Returns:
        EVPI >= 0. Higher means more valuable to resolve this uncertainty.
    """
    if abs(sum(param_weights) - 1.0) > 0.01:
        raise ValueError("param_weights must sum to 1.0")

    # Term 1: E_θ[max_a EU(a|θ)] — decide after observing θ
    term1 = 0.0
    for val, weight in zip(param_values, param_weights, strict=False):
        params = dict(base_params)
        params[uncertain_param] = val
        decision = eu_calculator.evaluate(**params)
        term1 += weight * decision.optimal_eu

    # Term 2: max_a E_θ[EU(a|θ)] — decide under uncertainty
    # Compute expected EU for each action across all θ values
    action_expected_eus: dict[str, float] = {}
    for val, weight in zip(param_values, param_weights, strict=False):
        params = dict(base_params)
        params[uncertain_param] = val
        decision = eu_calculator.evaluate(**params)
        for action, result in decision.results.items():
            if action not in action_expected_eus:
                action_expected_eus[action] = 0.0
            action_expected_eus[action] += weight * result.expected_utility

    term2 = max(action_expected_eus.values()) if action_expected_eus else 0.0

    return max(0.0, term1 - term2)


def compute_voi_clinical_tests(
    eu_calculator: ExpectedUtilityCalculator,
    base_params: dict,
) -> list[VOIResult]:
    """Compute VOI for standard clinical tests in stroke workup.

    Answers: "Which additional test has the highest information value?"
    Tests considered: CTA (LVO detection), MRI (tissue viability),
    CT perfusion (penumbra), and repeat BP measurement.

    Args:
        eu_calculator: The EU calculator.
        base_params: Current patient parameters.

    Returns:
        List of VOIResult sorted by EVPI (highest first).
    """
    results = []

    # VOI of CTA (resolves LVO uncertainty)
    if base_params.get("lvo_probability") is not None:
        current_lvo = base_params["lvo_probability"]
        evpi = compute_evpi(
            eu_calculator,
            base_params,
            "lvo_probability",
            param_values=[0.0, 1.0],  # LVO absent vs present
            param_weights=[1.0 - current_lvo, current_lvo],
        )
        results.append(
            VOIResult(
                test_name="CTA (LVO detection)",
                evpi=evpi,
                description=f"Resolves LVO uncertainty (current P={current_lvo:.2f})",
            )
        )

    # VOI of knowing exact onset time (for wake-up stroke / unknown onset)
    time = base_params.get("time_since_onset_minutes")
    if time is not None and time > 270:  # Beyond standard tPA window
        evpi = compute_evpi(
            eu_calculator,
            base_params,
            "time_since_onset_minutes",
            param_values=[120, 240, 360],  # 2h, 4h, 6h
            param_weights=[0.3, 0.4, 0.3],
        )
        results.append(
            VOIResult(
                test_name="MRI DWI-FLAIR mismatch (onset timing)",
                evpi=evpi,
                description="Resolves onset time uncertainty for wake-up stroke",
            )
        )

    # VOI of ASPECTS (tissue viability for EVT)
    if base_params.get("evt_eligible") and base_params.get("aspects") is None:
        evpi = compute_evpi(
            eu_calculator,
            base_params,
            "aspects",
            param_values=[3, 6, 8, 10],
            param_weights=[0.1, 0.2, 0.4, 0.3],
        )
        results.append(
            VOIResult(
                test_name="CT ASPECTS scoring",
                evpi=evpi,
                description="Resolves tissue viability uncertainty for EVT decision",
            )
        )

    results.sort(key=lambda r: r.evpi, reverse=True)
    return results


# ============================================================================
# 6. Decision Curve Analysis (Vickers & Elkin 2006)
# ============================================================================


@dataclass
class DCAPoint:
    """Single point on a decision curve."""

    threshold: float  # Probability threshold
    net_benefit_treat_all: float
    net_benefit_model: float
    net_benefit_treat_none: float  # Always 0


@dataclass
class DCAResult:
    """Decision curve analysis result."""

    points: list[DCAPoint]
    threshold_range: tuple[float, float]


def decision_curve_analysis(
    eu_calculator: ExpectedUtilityCalculator,
    cases: list[dict],
    thresholds: list[float] | None = None,
) -> DCAResult:
    """Perform decision curve analysis across a range of threshold probabilities.

    For each threshold p_t, computes net benefit of:
    - Treat all: NB = prevalence - (1 - prevalence) * p_t / (1 - p_t)
    - Model: NB = TP/N - FP/N * p_t / (1 - p_t)
    - Treat none: NB = 0

    Where "treat" means EU(treatment) > EU(conservative) by more than
    the threshold-implied utility trade-off.

    Args:
        eu_calculator: The EU calculator.
        cases: List of patient parameter dicts.
        thresholds: Probability thresholds to evaluate (default 0.01-0.99).

    Returns:
        DCAResult with net benefit at each threshold.
    """
    if thresholds is None:
        thresholds = [i / 100 for i in range(1, 100)]

    n = len(cases)
    if n == 0:
        return DCAResult(points=[], threshold_range=(0.0, 1.0))

    # Evaluate each case
    decisions = []
    for params in cases:
        decision = eu_calculator.evaluate(**params)
        treatment_beneficial = decision.optimal_action != TreatmentAction.CONSERVATIVE
        decisions.append(treatment_beneficial)

    prevalence = sum(decisions) / n

    points = []
    for pt in thresholds:
        if pt <= 0 or pt >= 1:
            continue

        odds = pt / (1.0 - pt)

        # Treat all
        nb_treat_all = prevalence - (1.0 - prevalence) * odds

        # Model-based
        tp = sum(1 for d in decisions if d) / n
        fp = sum(1 for d in decisions if not d) / n
        nb_model = tp - fp * odds

        points.append(
            DCAPoint(
                threshold=pt,
                net_benefit_treat_all=nb_treat_all,
                net_benefit_model=nb_model,
                net_benefit_treat_none=0.0,
            )
        )

    return DCAResult(
        points=points,
        threshold_range=(thresholds[0], thresholds[-1]),
    )


# ============================================================================
# 7. Cost-Effectiveness Analysis
# ============================================================================


@dataclass
class TreatmentCosts:
    """South African healthcare costs for stroke treatment (ZAR).

    All values are estimates for research purposes only.
    Sources: South African private healthcare tariffs, public hospital budgets,
    and expert consultation. Costs include medication, procedure, consumables,
    and immediate post-procedure monitoring.

    References:
      - SA Medical Schemes rate schedules (2024)
      - National Health Laboratory Service price lists
      - Stroke Foundation SA cost estimates
    """

    # Direct treatment costs (procedure + medication)
    tpa: float = 30_000.0  # Alteplase 0.9mg/kg (~R30k for 70kg patient)
    evt_procedure: float = 150_000.0  # Endovascular thrombectomy (theatre, consumables, specialist)
    bridging: float = 170_000.0  # tPA + EVT (not fully additive — shared setup/monitoring)
    conservative: float = 5_000.0  # Admission, monitoring, supportive care (first 24h)

    # Transfer costs
    transfer_base: float = 3_000.0  # Ambulance dispatch + crew + basic equipment
    transfer_per_km: float = 15.0  # Distance-based cost (fuel, maintenance, time)

    # Inpatient costs (per day)
    icu_per_day: float = 15_000.0  # Intensive care unit (ventilator, 1:1 nursing, monitoring)
    ward_per_day: float = 3_000.0  # General ward (stroke unit or medical ward)

    # Average length of stay by mRS outcome (days)
    # Source: Stroke unit audit data, adjusted for SA context
    los_by_mrs: dict[MRS, int] = field(
        default_factory=lambda: {
            MRS.NO_SYMPTOMS: 3,
            MRS.NO_SIGNIFICANT_DISABILITY: 5,
            MRS.SLIGHT_DISABILITY: 7,
            MRS.MODERATE_DISABILITY: 10,
            MRS.MODERATELY_SEVERE_DISABILITY: 14,
            MRS.SEVERE_DISABILITY: 18,
            MRS.DEAD: 5,  # Death after short ICU stay
        }
    )

    # ICU proportion by mRS (proportion of LOS in ICU vs ward)
    icu_proportion_by_mrs: dict[MRS, float] = field(
        default_factory=lambda: {
            MRS.NO_SYMPTOMS: 0.0,
            MRS.NO_SIGNIFICANT_DISABILITY: 0.2,
            MRS.SLIGHT_DISABILITY: 0.3,
            MRS.MODERATE_DISABILITY: 0.4,
            MRS.MODERATELY_SEVERE_DISABILITY: 0.6,
            MRS.SEVERE_DISABILITY: 0.8,
            MRS.DEAD: 1.0,
        }
    )


@dataclass
class LifeExpectancyTable:
    """Life expectancy by age for QALY calculations.

    Simplified table for South African population (average of male/female).
    Source: Statistics South Africa mid-year estimates (2023).

    For research purposes — does not account for comorbidities.
    """

    table: dict[int, float] = field(
        default_factory=lambda: {
            40: 35.0,
            50: 30.0,
            60: 22.0,
            70: 15.0,
            80: 9.0,
            90: 5.0,
        }
    )

    def get_life_expectancy(self, age: int) -> float:
        """Get remaining life expectancy for given age (years).

        Interpolates between table values.
        """
        if age <= 40:
            return 35.0
        if age >= 90:
            return 5.0

        # Find bracketing ages
        ages = sorted(self.table.keys())
        for i, table_age in enumerate(ages):
            if age <= table_age:
                if i == 0:
                    return self.table[table_age]

                # Linear interpolation
                lower_age = ages[i - 1]
                upper_age = table_age
                lower_le = self.table[lower_age]
                upper_le = self.table[upper_age]

                fraction = (age - lower_age) / (upper_age - lower_age)
                return lower_le + fraction * (upper_le - lower_le)

        return 5.0


@dataclass
class QALYCalculation:
    """QALY calculation result for a treatment strategy."""

    undiscounted_qalys: float
    discounted_qalys: float
    life_expectancy_years: float
    discount_rate: float


def compute_qalys(
    outcome_distribution: OutcomeDistribution,
    age: int,
    discount_rate: float = 0.03,
    life_expectancy_table: LifeExpectancyTable | None = None,
) -> QALYCalculation:
    """Compute Quality-Adjusted Life Years for an outcome distribution.

    QALYs = sum_k P(mRS=k) * U(mRS=k) * LE(age) * discount_factor

    Where:
      - U(mRS=k) is the Hong & Saver utility weight
      - LE(age) is remaining life expectancy
      - Discount factor = sum_{t=1}^{LE} (1 + r)^(-t) ≈ (1 - (1+r)^(-LE)) / r

    Args:
        outcome_distribution: Distribution over mRS outcomes
        age: Patient age (years)
        discount_rate: Annual discount rate (default 3% per WHO guidelines)
        life_expectancy_table: Life expectancy lookup (default SA table)

    Returns:
        QALYCalculation with discounted and undiscounted values
    """
    le_table = life_expectancy_table or LifeExpectancyTable()
    le = le_table.get_life_expectancy(age)

    # Undiscounted QALYs (no time preference)
    undiscounted = 0.0
    for mrs, prob in outcome_distribution.probabilities.items():
        utility = MRS_UTILITIES[mrs]
        undiscounted += prob * utility * le

    # Discounted QALYs (standard economic evaluation)
    # Discount factor: sum_{t=1}^{T} (1 + r)^{-t} = [1 - (1+r)^{-T}] / r
    if discount_rate > 0 and le > 0:
        discount_factor = (1.0 - (1.0 + discount_rate) ** (-le)) / discount_rate
    else:
        discount_factor = le

    discounted = 0.0
    for mrs, prob in outcome_distribution.probabilities.items():
        utility = MRS_UTILITIES[mrs]
        discounted += prob * utility * discount_factor

    return QALYCalculation(
        undiscounted_qalys=undiscounted,
        discounted_qalys=discounted,
        life_expectancy_years=le,
        discount_rate=discount_rate,
    )


def compute_treatment_cost(
    action: str,
    outcome_distribution: OutcomeDistribution,
    costs: TreatmentCosts | None = None,
    transfer_distance_km: float = 0.0,
) -> float:
    """Compute total cost for a treatment strategy.

    Cost = procedure_cost + expected_inpatient_cost + transfer_cost

    Inpatient cost is expected value over mRS outcomes:
      E[inpatient_cost] = sum_k P(mRS=k) * [ICU_days * ICU_rate + ward_days * ward_rate]

    Args:
        action: Treatment action (TreatmentAction.*)
        outcome_distribution: Distribution over mRS outcomes
        costs: Cost parameters (default SA estimates)
        transfer_distance_km: Transfer distance if applicable

    Returns:
        Total cost in ZAR
    """
    cost_params = costs or TreatmentCosts()

    # Procedure cost
    if action == TreatmentAction.TPA:
        procedure_cost = cost_params.tpa
    elif action == TreatmentAction.EVT:
        procedure_cost = cost_params.evt_procedure
    elif action == TreatmentAction.BRIDGING:
        procedure_cost = cost_params.bridging
    else:
        procedure_cost = cost_params.conservative

    # Transfer cost
    transfer_cost = 0.0
    if transfer_distance_km > 0:
        transfer_cost = (
            cost_params.transfer_base + cost_params.transfer_per_km * transfer_distance_km
        )

    # Expected inpatient cost
    inpatient_cost = 0.0
    for mrs, prob in outcome_distribution.probabilities.items():
        los = cost_params.los_by_mrs[mrs]
        icu_proportion = cost_params.icu_proportion_by_mrs[mrs]

        icu_days = los * icu_proportion
        ward_days = los * (1.0 - icu_proportion)

        mrs_cost = icu_days * cost_params.icu_per_day + ward_days * cost_params.ward_per_day
        inpatient_cost += prob * mrs_cost

    return procedure_cost + transfer_cost + inpatient_cost


@dataclass
class ICERResult:
    """Incremental Cost-Effectiveness Ratio calculation result."""

    strategy: str
    cost: float
    qalys: float
    incremental_cost: float  # vs comparator
    incremental_qalys: float  # vs comparator
    icer: float | None  # ZAR per QALY (None if dominated or equal QALYs)
    comparator: str
    dominated: bool  # Higher cost AND lower QALYs than some alternative


def compute_icer(
    strategy_a: str,
    cost_a: float,
    qalys_a: float,
    strategy_b: str,
    cost_b: float,
    qalys_b: float,
) -> ICERResult:
    """Compute Incremental Cost-Effectiveness Ratio comparing two strategies.

    ICER = (Cost_A - Cost_B) / (QALY_A - QALY_B)

    Convention: A is the more expensive strategy, B is the comparator.
    Negative ICER means A is dominant (cheaper AND more effective).
    Infinite/undefined ICER means equal QALYs (choose cheaper).

    Args:
        strategy_a: Name of strategy A
        cost_a: Total cost of A (ZAR)
        qalys_a: QALYs from A
        strategy_b: Name of comparator B
        cost_b: Total cost of B (ZAR)
        qalys_b: QALYs from B

    Returns:
        ICERResult with ICER and dominance flag
    """
    inc_cost = cost_a - cost_b
    inc_qalys = qalys_a - qalys_b

    # Check for dominance: A costs more but provides fewer QALYs
    dominated = inc_cost > 0 and inc_qalys < 0

    # Compute ICER
    icer = None if abs(inc_qalys) < 0.001 else inc_cost / inc_qalys

    return ICERResult(
        strategy=strategy_a,
        cost=cost_a,
        qalys=qalys_a,
        incremental_cost=inc_cost,
        incremental_qalys=inc_qalys,
        icer=icer,
        comparator=strategy_b,
        dominated=dominated,
    )


@dataclass
class CostEffectivenessPoint:
    """Single point on the cost-effectiveness frontier."""

    strategy: str
    cost: float
    qalys: float
    icer_vs_next_cheaper: float | None  # ICER compared to next cheaper non-dominated


@dataclass
class CostEffectivenessFrontier:
    """Cost-effectiveness frontier (non-dominated strategies)."""

    points: list[CostEffectivenessPoint]  # Sorted by increasing cost
    dominated_strategies: list[str]


def cost_effectiveness_frontier(
    strategies: dict[str, tuple[float, float]],
) -> CostEffectivenessFrontier:
    """Compute cost-effectiveness frontier from a set of strategies.

    The frontier consists of non-dominated strategies ordered by increasing cost.
    A strategy is dominated if there exists another with lower cost and higher QALYs,
    or if it has higher ICER than a more effective alternative (extended dominance).

    Args:
        strategies: Dict mapping strategy name -> (cost, qalys)

    Returns:
        CostEffectivenessFrontier with non-dominated strategies
    """
    if not strategies:
        return CostEffectivenessFrontier(points=[], dominated_strategies=[])

    # Sort by cost
    sorted_strategies = sorted(strategies.items(), key=lambda x: x[1][0])

    # Identify dominated strategies (simple dominance)
    non_dominated = []
    dominated = []

    for name, (cost, qalys) in sorted_strategies:
        # Check if dominated by any existing non-dominated strategy
        is_dominated = False
        for _other_name, (other_cost, other_qalys) in non_dominated:
            if (
                other_cost <= cost
                and other_qalys >= qalys
                and (other_cost < cost or other_qalys > qalys)
            ):
                is_dominated = True
                break

        if is_dominated:
            dominated.append(name)
        else:
            non_dominated.append((name, (cost, qalys)))

    # Check for extended dominance (ICER inconsistency)
    # A strategy is extended dominated if its ICER vs the previous is higher
    # than the ICER of a more effective strategy
    final_frontier = []
    for i, (name, (cost, qalys)) in enumerate(non_dominated):
        if i == 0:
            # Cheapest strategy is always on frontier
            final_frontier.append((name, cost, qalys))
        else:
            # Check if ICER is consistent (non-decreasing)
            prev_name, prev_cost, prev_qalys = final_frontier[-1]

            if qalys <= prev_qalys:
                # Equal or worse QALYs but higher cost — dominated
                dominated.append(name)
                continue

            icer = (cost - prev_cost) / (qalys - prev_qalys)

            # Check against all future strategies (if any)
            extended_dominated = False
            for j in range(i + 1, len(non_dominated)):
                future_name, (future_cost, future_qalys) = non_dominated[j]
                if future_qalys > qalys:
                    future_icer = (future_cost - cost) / (future_qalys - qalys)
                    if future_icer < icer:
                        # Future strategy has better ICER — current is extended dominated
                        extended_dominated = True
                        break

            if extended_dominated:
                dominated.append(name)
            else:
                final_frontier.append((name, cost, qalys))

    # Build frontier points with ICERs
    points = []
    for i, (name, cost, qalys) in enumerate(final_frontier):
        if i == 0:
            icer_vs_prev = None
        else:
            prev_cost = final_frontier[i - 1][1]
            prev_qalys = final_frontier[i - 1][2]
            icer_vs_prev = (cost - prev_cost) / (qalys - prev_qalys) if qalys > prev_qalys else None

        points.append(
            CostEffectivenessPoint(
                strategy=name,
                cost=cost,
                qalys=qalys,
                icer_vs_next_cheaper=icer_vs_prev,
            )
        )

    return CostEffectivenessFrontier(
        points=points,
        dominated_strategies=dominated,
    )


@dataclass
class WTPThresholdResult:
    """Classification of strategies by willingness-to-pay threshold."""

    wtp_threshold: float  # ZAR per QALY
    cost_effective_strategies: list[str]
    not_cost_effective: list[str]
    optimal_at_threshold: str | None  # Strategy with highest NMB at this WTP


def classify_by_wtp_threshold(
    strategies: dict[str, tuple[float, float]],
    wtp_threshold: float,
) -> WTPThresholdResult:
    """Classify strategies as cost-effective at a given WTP threshold.

    A strategy is cost-effective at threshold λ if its ICER vs the next cheaper
    alternative is ≤ λ. The optimal strategy is the one with highest net monetary
    benefit: NMB = λ * QALYs - Cost.

    Args:
        strategies: Dict mapping strategy name -> (cost, qalys)
        wtp_threshold: Willingness-to-pay threshold (ZAR per QALY)

    Returns:
        WTPThresholdResult with classification
    """
    if not strategies:
        return WTPThresholdResult(
            wtp_threshold=wtp_threshold,
            cost_effective_strategies=[],
            not_cost_effective=[],
            optimal_at_threshold=None,
        )

    # Compute net monetary benefit for each strategy
    nmb_by_strategy = {}
    for name, (cost, qalys) in strategies.items():
        nmb = wtp_threshold * qalys - cost
        nmb_by_strategy[name] = nmb

    # Optimal is max NMB
    optimal = max(nmb_by_strategy.items(), key=lambda x: x[1])[0]

    # Get frontier
    frontier = cost_effectiveness_frontier(strategies)

    # Classify by ICER vs threshold
    cost_effective = []
    not_cost_effective = []

    for point in frontier.points:
        if point.icer_vs_next_cheaper is None or point.icer_vs_next_cheaper <= wtp_threshold:
            cost_effective.append(point.strategy)
        else:
            not_cost_effective.append(point.strategy)

    # Dominated strategies are not cost-effective
    not_cost_effective.extend(frontier.dominated_strategies)

    return WTPThresholdResult(
        wtp_threshold=wtp_threshold,
        cost_effective_strategies=cost_effective,
        not_cost_effective=not_cost_effective,
        optimal_at_threshold=optimal,
    )


# WHO willingness-to-pay thresholds for South Africa
# Based on GDP per capita (2024 estimate ~USD 7,000 / ~ZAR 130,000)
WTP_THRESHOLD_SA_LOW = 70_000.0  # 0.5× GDP per capita (conservative)
WTP_THRESHOLD_SA_MEDIUM = 130_000.0  # 1× GDP per capita (WHO standard)
WTP_THRESHOLD_SA_HIGH = 210_000.0  # 1.5× GDP per capita (more generous)


# ============================================================================
# 8. Markov Decision Process Formulation
# ============================================================================
# Simplified MDP for research illustration — real clinical MDPs would require
# richer state spaces, domain-specific transition models, and extensive
# empirical validation. NOT for clinical use.


class NIHSSSeverityBand(str, Enum):
    """NIHSS severity categories."""

    MILD = "mild"  # <5
    MODERATE = "moderate"  # 5-15
    SEVERE = "severe"  # 16-24
    VERY_SEVERE = "very_severe"  # >24


class TimeBand(str, Enum):
    """Time since onset categories."""

    ULTRA_EARLY = "ultra_early"  # <90min
    EARLY = "early"  # 90-180min
    STANDARD = "standard"  # 180-270min
    LATE = "late"  # 270-360min
    EXTENDED = "extended"  # 360-1440min


class FacilityLevel(str, Enum):
    """Facility capability levels."""

    DISTRICT = "district"  # CT only, no tPA/EVT
    REGIONAL = "regional"  # CT + tPA, no EVT
    TERTIARY = "tertiary"  # CT + CTA + tPA + EVT


class ImagingStatus(str, Enum):
    """Imaging workup status."""

    NONE = "none"
    CT_DONE = "ct_done"
    CTA_DONE = "cta_done"
    MRI_DONE = "mri_done"


class TreatmentStatus(str, Enum):
    """Treatment delivery status."""

    UNTREATED = "untreated"
    TPA_GIVEN = "tpa_given"
    EVT_DONE = "evt_done"
    BRIDGING_DONE = "bridging_done"
    TERMINAL = "terminal"  # Final state after treatment outcome


@dataclass(frozen=True)
class StrokeMDPState:
    """State in the stroke treatment MDP.

    Attributes:
        severity: NIHSS severity band.
        time: Time since onset band.
        facility: Current facility level.
        imaging: Imaging workup status.
        treatment: Treatment status.
    """

    severity: NIHSSSeverityBand
    time: TimeBand
    facility: FacilityLevel
    imaging: ImagingStatus
    treatment: TreatmentStatus


class MDPAction(str, Enum):
    """Actions available in the stroke MDP."""

    TREAT_TPA = "treat_tpa"
    TREAT_EVT = "treat_evt"
    TREAT_BRIDGING = "treat_bridging"
    CONSERVATIVE = "conservative"
    TRANSFER = "transfer"
    IMAGE_CT = "image_ct"
    IMAGE_CTA = "image_cta"
    WAIT = "wait"


@dataclass
class MDPTransition:
    """A single state transition with probability."""

    next_state: StrokeMDPState
    probability: float
    reward: float


class StrokeMDP:
    """Markov Decision Process for stroke treatment planning.

    Models sequential decision-making where imaging, transfer, and treatment
    decisions are made over time. Time advances with each action, and
    treatment outcomes follow the TransitionModel distributions.

    State space: ~1,500 states (5 severity × 5 time × 3 facility × 4 imaging × 5 treatment)
    Action space: 8 actions (treatment, transfer, imaging, wait)

    For research illustration only. NOT for clinical use.
    """

    # Action duration in minutes
    ACTION_DURATIONS = {
        MDPAction.TREAT_TPA: 30,
        MDPAction.TREAT_EVT: 60,
        MDPAction.TREAT_BRIDGING: 90,
        MDPAction.CONSERVATIVE: 10,
        MDPAction.TRANSFER: 45,  # Average transfer time
        MDPAction.IMAGE_CT: 15,
        MDPAction.IMAGE_CTA: 30,
        MDPAction.WAIT: 15,
    }

    # Time penalties (negative reward per minute delay)
    TIME_PENALTY_PER_MINUTE = -0.001

    # Imaging costs (small negative to reflect resource use)
    IMAGING_COSTS = {
        MDPAction.IMAGE_CT: -0.05,
        MDPAction.IMAGE_CTA: -0.10,
    }

    # Transfer risk penalty (small negative for transfer complications)
    TRANSFER_PENALTY = -0.02

    def __init__(
        self,
        transition_model: TransitionModel | None = None,
        utilities: dict[MRS, float] | None = None,
        discount: float = 0.99,
    ) -> None:
        """Initialize the stroke MDP.

        Args:
            transition_model: Clinical transition model for treatment outcomes.
            utilities: mRS utility weights.
            discount: Discount factor for future rewards (0.99 = near-horizon).
        """
        self.transition_model = transition_model or TransitionModel()
        self.utilities = utilities or MRS_UTILITIES
        self.discount = discount

        # Value function V(s) and policy π(s)
        self.values: dict[StrokeMDPState, float] = {}
        self.policy: dict[StrokeMDPState, MDPAction] = {}

    def get_available_actions(self, state: StrokeMDPState) -> list[MDPAction]:
        """Get actions available in the given state."""
        if state.treatment == TreatmentStatus.TERMINAL:
            return []  # Terminal state, no actions

        actions = []

        # Imaging actions
        if state.imaging == ImagingStatus.NONE:
            actions.append(MDPAction.IMAGE_CT)
        elif state.imaging == ImagingStatus.CT_DONE:
            actions.append(MDPAction.IMAGE_CTA)

        # Treatment actions (require imaging and untreated)
        imaging_done = state.imaging in [
            ImagingStatus.CT_DONE,
            ImagingStatus.CTA_DONE,
            ImagingStatus.MRI_DONE,
        ]
        if imaging_done and state.treatment == TreatmentStatus.UNTREATED:
            # tPA available at regional/tertiary within 4.5h
            tpa_time = state.time in [TimeBand.ULTRA_EARLY, TimeBand.EARLY, TimeBand.STANDARD]
            if state.facility in [FacilityLevel.REGIONAL, FacilityLevel.TERTIARY] and tpa_time:
                actions.append(MDPAction.TREAT_TPA)

            # EVT available at tertiary within 24h (extended for posterior)
            if state.facility == FacilityLevel.TERTIARY:
                actions.append(MDPAction.TREAT_EVT)

            # Bridging available at tertiary within 4.5h
            if state.facility == FacilityLevel.TERTIARY and tpa_time:
                actions.append(MDPAction.TREAT_BRIDGING)

                # Conservative always available
                actions.append(MDPAction.CONSERVATIVE)

        # Transfer action (move to higher facility)
        if state.facility == FacilityLevel.DISTRICT:
            actions.append(MDPAction.TRANSFER)
        elif state.facility == FacilityLevel.REGIONAL and state.severity in [
            NIHSSSeverityBand.SEVERE,
            NIHSSSeverityBand.VERY_SEVERE,
        ]:
            # Transfer to tertiary for potential EVT
            actions.append(MDPAction.TRANSFER)

        # Wait action (always available if not terminal)
        actions.append(MDPAction.WAIT)

        return actions

    def transition(self, state: StrokeMDPState, action: MDPAction) -> list[MDPTransition]:
        """Get probability distribution over next states for state-action pair.

        Returns:
            List of (next_state, probability, reward) transitions.
        """
        if state.treatment == TreatmentStatus.TERMINAL:
            # Terminal state: stay in terminal with 0 reward
            return [MDPTransition(next_state=state, probability=1.0, reward=0.0)]

        # Time advances by action duration
        duration = self.ACTION_DURATIONS.get(action, 15)
        next_time = self._advance_time(state.time, duration)
        time_penalty = self.TIME_PENALTY_PER_MINUTE * duration

        # Imaging actions
        if action == MDPAction.IMAGE_CT:
            next_state = StrokeMDPState(
                severity=state.severity,
                time=next_time,
                facility=state.facility,
                imaging=ImagingStatus.CT_DONE,
                treatment=state.treatment,
            )
            reward = self.IMAGING_COSTS[action] + time_penalty
            return [MDPTransition(next_state=next_state, probability=1.0, reward=reward)]

        elif action == MDPAction.IMAGE_CTA:
            next_state = StrokeMDPState(
                severity=state.severity,
                time=next_time,
                facility=state.facility,
                imaging=ImagingStatus.CTA_DONE,
                treatment=state.treatment,
            )
            reward = self.IMAGING_COSTS[action] + time_penalty
            return [MDPTransition(next_state=next_state, probability=1.0, reward=reward)]

        # Transfer action
        elif action == MDPAction.TRANSFER:
            if state.facility == FacilityLevel.DISTRICT:
                next_facility = FacilityLevel.REGIONAL
            elif state.facility == FacilityLevel.REGIONAL:
                next_facility = FacilityLevel.TERTIARY
            else:
                next_facility = state.facility  # Can't transfer from tertiary

            next_state = StrokeMDPState(
                severity=state.severity,
                time=next_time,
                facility=next_facility,
                imaging=state.imaging,
                treatment=state.treatment,
            )
            reward = self.TRANSFER_PENALTY + time_penalty
            return [MDPTransition(next_state=next_state, probability=1.0, reward=reward)]

        # Wait action
        elif action == MDPAction.WAIT:
            next_state = StrokeMDPState(
                severity=state.severity,
                time=next_time,
                facility=state.facility,
                imaging=state.imaging,
                treatment=state.treatment,
            )
            reward = time_penalty
            return [MDPTransition(next_state=next_state, probability=1.0, reward=reward)]

        # Treatment actions: stochastic transitions to terminal states
        elif action in [
            MDPAction.TREAT_TPA,
            MDPAction.TREAT_EVT,
            MDPAction.TREAT_BRIDGING,
            MDPAction.CONSERVATIVE,
        ]:
            return self._get_treatment_transitions(state, action, next_time, time_penalty)

        return []

    def _get_treatment_transitions(
        self, state: StrokeMDPState, action: MDPAction, next_time: TimeBand, time_penalty: float
    ) -> list[MDPTransition]:
        """Get outcome distribution for treatment actions."""
        # Convert time band to minutes (use midpoint)
        time_minutes = self._time_band_to_minutes(state.time)

        # Convert severity band to NIHSS (use midpoint)
        nihss = self._severity_band_to_nihss(state.severity)

        # Get outcome distribution from transition model
        if action == MDPAction.TREAT_TPA:
            dist = self.transition_model.get_tpa_distribution(
                time_since_onset_minutes=time_minutes,
                nihss=nihss,
            )
        elif action == MDPAction.TREAT_EVT:
            dist = self.transition_model.get_evt_distribution(
                time_since_onset_minutes=time_minutes,
                nihss=nihss,
                lvo_probability=0.7,  # Assume LVO likely for EVT candidates
            )
        elif action == MDPAction.TREAT_BRIDGING:
            dist = self.transition_model.get_bridging_distribution(
                time_since_onset_minutes=time_minutes,
                nihss=nihss,
                lvo_probability=0.7,
            )
        else:  # CONSERVATIVE
            dist = self.transition_model.get_conservative_distribution(nihss=nihss)

        # Create transitions to terminal state with mRS-based rewards
        transitions = []
        for mrs, prob in dist.probabilities.items():
            # Terminal state (treatment done)
            terminal_state = StrokeMDPState(
                severity=state.severity,
                time=next_time,
                facility=state.facility,
                imaging=state.imaging,
                treatment=TreatmentStatus.TERMINAL,
            )
            # Reward is utility of outcome minus time penalty
            reward = self.utilities[mrs] + time_penalty
            transitions.append(
                MDPTransition(
                    next_state=terminal_state,
                    probability=prob,
                    reward=reward,
                )
            )

        return transitions

    def _advance_time(self, current: TimeBand, duration_minutes: int) -> TimeBand:
        """Advance time band by duration."""
        time_map = {
            TimeBand.ULTRA_EARLY: 45,
            TimeBand.EARLY: 135,
            TimeBand.STANDARD: 225,
            TimeBand.LATE: 315,
            TimeBand.EXTENDED: 900,
        }
        current_minutes = time_map[current]
        new_minutes = current_minutes + duration_minutes

        if new_minutes < 90:
            return TimeBand.ULTRA_EARLY
        elif new_minutes < 180:
            return TimeBand.EARLY
        elif new_minutes < 270:
            return TimeBand.STANDARD
        elif new_minutes < 360:
            return TimeBand.LATE
        else:
            return TimeBand.EXTENDED

    def _time_band_to_minutes(self, band: TimeBand) -> float:
        """Convert time band to minutes (midpoint)."""
        midpoints = {
            TimeBand.ULTRA_EARLY: 45.0,
            TimeBand.EARLY: 135.0,
            TimeBand.STANDARD: 225.0,
            TimeBand.LATE: 315.0,
            TimeBand.EXTENDED: 900.0,
        }
        return midpoints[band]

    def _severity_band_to_nihss(self, band: NIHSSSeverityBand) -> int:
        """Convert severity band to NIHSS score (midpoint)."""
        midpoints = {
            NIHSSSeverityBand.MILD: 3,
            NIHSSSeverityBand.MODERATE: 10,
            NIHSSSeverityBand.SEVERE: 20,
            NIHSSSeverityBand.VERY_SEVERE: 28,
        }
        return midpoints[band]

    def enumerate_states(self) -> list[StrokeMDPState]:
        """Enumerate all possible states in the MDP."""
        states = []
        for severity in NIHSSSeverityBand:
            for time in TimeBand:
                for facility in FacilityLevel:
                    for imaging in ImagingStatus:
                        for treatment in TreatmentStatus:
                            states.append(
                                StrokeMDPState(
                                    severity=severity,
                                    time=time,
                                    facility=facility,
                                    imaging=imaging,
                                    treatment=treatment,
                                )
                            )
        return states

    def solve(self, max_iterations: int = 1000, tolerance: float = 1e-4) -> None:
        """Solve MDP via value iteration.

        Computes optimal value function V*(s) and policy π*(s) = argmax_a Q(s,a).

        Args:
            max_iterations: Maximum iterations for convergence.
            tolerance: Convergence threshold (max |V_new - V_old|).
        """
        logger.info(
            "Starting MDP value iteration", max_iterations=max_iterations, tolerance=tolerance
        )

        # Initialize value function to 0
        states = self.enumerate_states()
        self.values = dict.fromkeys(states, 0.0)
        self.policy = {}

        for iteration in range(max_iterations):
            delta = 0.0
            new_values = dict(self.values)

            for state in states:
                if state.treatment == TreatmentStatus.TERMINAL:
                    # Terminal state: value is 0 (reward already received)
                    continue

                actions = self.get_available_actions(state)
                if not actions:
                    continue

                # Compute Q(s,a) for each action
                q_values = {}
                for action in actions:
                    transitions = self.transition(state, action)
                    q_value = 0.0
                    for trans in transitions:
                        # Q(s,a) = R(s,a,s') + γ * V(s')
                        q_value += trans.probability * (
                            trans.reward + self.discount * self.values[trans.next_state]
                        )
                    q_values[action] = q_value

                # Update value: V(s) = max_a Q(s,a)
                best_action = max(q_values.items(), key=lambda x: x[1])
                new_values[state] = best_action[1]
                self.policy[state] = best_action[0]

                # Track convergence
                delta = max(delta, abs(new_values[state] - self.values[state]))

            self.values = new_values

            if delta < tolerance:
                logger.info("MDP converged", iteration=iteration, delta=delta)
                break
        else:
            logger.warning("MDP did not converge", max_iterations=max_iterations, final_delta=delta)

    def get_optimal_action(self, state: StrokeMDPState) -> MDPAction | None:
        """Get optimal action for a state from the solved policy."""
        return self.policy.get(state)

    def get_state_value(self, state: StrokeMDPState) -> float:
        """Get value of a state from the solved value function."""
        return self.values.get(state, 0.0)


def compare_mdp_eu(
    mdp: StrokeMDP,
    eu_calculator: ExpectedUtilityCalculator,
    state: StrokeMDPState,
    eu_params: dict,
) -> dict:
    """Compare MDP-optimal action with EU-optimal action.

    Key insight: MDP captures sequential decisions (e.g., image first, then treat)
    while EU is a single-shot decision. MDP should prefer information-gathering
    actions when uncertainty is high.

    Args:
        mdp: Solved MDP.
        eu_calculator: EU calculator.
        state: Current MDP state.
        eu_params: Parameters for EU evaluation.

    Returns:
        Dict with:
            - mdp_action: MDP-recommended action
            - eu_decision: EU-recommended treatment
            - agreement: Whether they agree on immediate treatment
            - explanation: Human-readable explanation
    """
    mdp_action = mdp.get_optimal_action(state)
    eu_decision = eu_calculator.evaluate(**eu_params)

    # Check if MDP and EU agree
    # EU recommends treatment directly; MDP might recommend imaging/transfer first
    agreement = False
    explanation = ""

    if mdp_action in [
        MDPAction.TREAT_TPA,
        MDPAction.TREAT_EVT,
        MDPAction.TREAT_BRIDGING,
        MDPAction.CONSERVATIVE,
    ]:
        # MDP recommends immediate treatment
        mdp_treatment = {
            MDPAction.TREAT_TPA: TreatmentAction.TPA,
            MDPAction.TREAT_EVT: TreatmentAction.EVT,
            MDPAction.TREAT_BRIDGING: TreatmentAction.BRIDGING,
            MDPAction.CONSERVATIVE: TreatmentAction.CONSERVATIVE,
        }.get(mdp_action, TreatmentAction.CONSERVATIVE)

        agreement = mdp_treatment == eu_decision.optimal_action
        if agreement:
            explanation = f"Both recommend {eu_decision.optimal_action}"
        else:
            explanation = (
                f"MDP recommends {mdp_treatment}, EU recommends {eu_decision.optimal_action}"
            )
    else:
        # MDP recommends preparatory action (imaging/transfer/wait)
        agreement = False
        explanation = f"MDP recommends {mdp_action} before treatment (sequential), EU recommends {eu_decision.optimal_action} immediately (single-shot)"

    return {
        "mdp_action": mdp_action,
        "mdp_state_value": mdp.get_state_value(state),
        "eu_optimal_action": eu_decision.optimal_action,
        "eu_optimal_utility": eu_decision.optimal_eu,
        "agreement": agreement,
        "explanation": explanation,
    }


# ============================================================================
# 9. Formal Properties & Sensitivity Analysis
# ============================================================================


@dataclass
class MonotonicityTest:
    """Result of a monotonicity verification test."""

    parameter: str
    is_monotonic: bool
    counterexamples: list[dict] = field(default_factory=list)
    num_tests: int = 0
    num_violations: int = 0


@dataclass
class SensitivityResult:
    """Result of sensitivity analysis for one parameter."""

    parameter: str
    baseline_eu: float
    baseline_action: str
    perturbed_eus: dict[float, float]  # perturbation_factor -> EU
    perturbed_actions: dict[float, str]  # perturbation_factor -> action
    recommendation_changed: bool


@dataclass
class TornadoDiagramPoint:
    """One parameter's swing for tornado diagram."""

    parameter: str
    eu_low: float  # EU at -20% perturbation
    eu_high: float  # EU at +20% perturbation
    swing: float  # abs(eu_high - eu_low)


def verify_monotonicity(
    eu_calculator: ExpectedUtilityCalculator,
    num_tests: int = 100,
) -> list[MonotonicityTest]:
    """Verify monotonicity properties of the decision framework.

    Tests three monotonicity properties:
    1. NIHSS monotonicity: Increasing severity should lead to non-decreasing
       treatment intensity (conservative < tPA ≤ EVT ≤ bridging).
    2. Time monotonicity: Increasing time should lead to non-increasing
       treatment benefit (treatment EU - conservative EU should decrease).
    3. LVO monotonicity: Increasing LVO probability should lead to
       non-decreasing EVT preference.

    Args:
        eu_calculator: The EU calculator to test.
        num_tests: Number of random test cases to generate.

    Returns:
        List of MonotonicityTest results, one per property.
    """
    import random

    results = []

    # Test 1: NIHSS monotonicity
    nihss_violations = []
    nihss_tests = 0
    for _ in range(num_tests):
        time = random.uniform(60, 360)
        age = random.randint(40, 85)
        lvo_prob = random.uniform(0.5, 1.0)
        aspects = random.randint(6, 10)

        # Test increasing NIHSS: should prefer stronger treatment
        nihss_low = random.randint(4, 10)
        nihss_high = nihss_low + random.randint(5, 10)

        decision_low = eu_calculator.evaluate(
            time_since_onset_minutes=time,
            nihss=nihss_low,
            age=age,
            lvo_probability=lvo_prob,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )
        decision_high = eu_calculator.evaluate(
            time_since_onset_minutes=time,
            nihss=nihss_high,
            age=age,
            lvo_probability=lvo_prob,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )

        # Define treatment intensity ordering
        intensity = {
            TreatmentAction.CONSERVATIVE: 0,
            TreatmentAction.TPA: 1,
            TreatmentAction.EVT: 2,
            TreatmentAction.BRIDGING: 3,
        }

        # Check if monotonicity violated
        if intensity[decision_high.optimal_action] < intensity[decision_low.optimal_action]:
            nihss_violations.append(
                {
                    "nihss_low": nihss_low,
                    "nihss_high": nihss_high,
                    "action_low": decision_low.optimal_action,
                    "action_high": decision_high.optimal_action,
                    "time": time,
                    "lvo_prob": lvo_prob,
                }
            )
        nihss_tests += 1

    results.append(
        MonotonicityTest(
            parameter="NIHSS (treatment intensity)",
            is_monotonic=len(nihss_violations) == 0,
            counterexamples=nihss_violations[:5],  # Keep first 5
            num_tests=nihss_tests,
            num_violations=len(nihss_violations),
        )
    )

    # Test 2: Time monotonicity (benefit should decay)
    time_violations = []
    time_tests = 0
    for _ in range(num_tests):
        nihss = random.randint(10, 20)
        age = random.randint(40, 85)
        lvo_prob = random.uniform(0.5, 1.0)
        aspects = random.randint(6, 10)

        # Test increasing time: treatment benefit should decrease
        time_early = random.uniform(60, 180)
        time_late = time_early + random.uniform(60, 180)

        decision_early = eu_calculator.evaluate(
            time_since_onset_minutes=time_early,
            nihss=nihss,
            age=age,
            lvo_probability=lvo_prob,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )
        decision_late = eu_calculator.evaluate(
            time_since_onset_minutes=time_late,
            nihss=nihss,
            age=age,
            lvo_probability=lvo_prob,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )

        # Compute treatment benefit (best treatment EU - conservative EU)
        benefit_early = decision_early.optimal_eu - decision_early.conservative_eu
        benefit_late = decision_late.optimal_eu - decision_late.conservative_eu

        # Check if monotonicity violated (benefit should not increase with time)
        if benefit_late > benefit_early + 0.01:  # Tolerance
            time_violations.append(
                {
                    "time_early": time_early,
                    "time_late": time_late,
                    "benefit_early": benefit_early,
                    "benefit_late": benefit_late,
                    "nihss": nihss,
                    "lvo_prob": lvo_prob,
                }
            )
        time_tests += 1

    results.append(
        MonotonicityTest(
            parameter="Time (treatment benefit decay)",
            is_monotonic=len(time_violations) == 0,
            counterexamples=time_violations[:5],
            num_tests=time_tests,
            num_violations=len(time_violations),
        )
    )

    # Test 3: LVO monotonicity (EVT preference should increase)
    lvo_violations = []
    lvo_tests = 0
    for _ in range(num_tests):
        time = random.uniform(60, 300)
        nihss = random.randint(10, 20)
        age = random.randint(40, 85)
        aspects = random.randint(6, 10)

        # Test increasing LVO probability: should prefer EVT/bridging more
        lvo_low = random.uniform(0.1, 0.4)
        lvo_high = random.uniform(0.7, 1.0)

        decision_low = eu_calculator.evaluate(
            time_since_onset_minutes=time,
            nihss=nihss,
            age=age,
            lvo_probability=lvo_low,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )
        decision_high = eu_calculator.evaluate(
            time_since_onset_minutes=time,
            nihss=nihss,
            age=age,
            lvo_probability=lvo_high,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )

        # Check if EVT/bridging preference increases
        # Score: 0 = conservative, 1 = tPA, 2 = EVT, 3 = bridging
        evt_score = {
            TreatmentAction.CONSERVATIVE: 0,
            TreatmentAction.TPA: 0,  # No EVT component
            TreatmentAction.EVT: 1,
            TreatmentAction.BRIDGING: 1,
        }

        if evt_score[decision_high.optimal_action] < evt_score[decision_low.optimal_action]:
            lvo_violations.append(
                {
                    "lvo_low": lvo_low,
                    "lvo_high": lvo_high,
                    "action_low": decision_low.optimal_action,
                    "action_high": decision_high.optimal_action,
                    "time": time,
                    "nihss": nihss,
                }
            )
        lvo_tests += 1

    results.append(
        MonotonicityTest(
            parameter="LVO probability (EVT preference)",
            is_monotonic=len(lvo_violations) == 0,
            counterexamples=lvo_violations[:5],
            num_tests=lvo_tests,
            num_violations=len(lvo_violations),
        )
    )

    return results


def verify_dominance(
    eu_calculator: ExpectedUtilityCalculator,
    num_tests: int = 100,
) -> float:
    """Verify stochastic dominance of optimal actions.

    Tests whether the optimal action (by EU) also exhibits first-order
    stochastic dominance: P(mRS ≤ k | optimal) ≥ P(mRS ≤ k | alternative)
    for all k.

    Note: EU maximization does not guarantee dominance — optimal action
    may have worse probability mass in some states but compensate with
    better probability in higher-utility states.

    Args:
        eu_calculator: The EU calculator to test.
        num_tests: Number of random test cases.

    Returns:
        Fraction of cases (0-1) where dominance property holds.
    """
    import random

    dominance_count = 0
    total_count = 0

    for _ in range(num_tests):
        time = random.uniform(60, 360)
        nihss = random.randint(5, 25)
        age = random.randint(40, 90)
        lvo_prob = random.uniform(0.3, 1.0)
        aspects = random.randint(5, 10)

        decision = eu_calculator.evaluate(
            time_since_onset_minutes=time,
            nihss=nihss,
            age=age,
            lvo_probability=lvo_prob,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )

        if decision.dominance_satisfied:
            dominance_count += 1
        total_count += 1

    return dominance_count / total_count if total_count > 0 else 0.0


def verify_iia(
    eu_calculator: ExpectedUtilityCalculator,
    num_tests: int = 100,
) -> float:
    """Verify Independence of Irrelevant Alternatives (IIA).

    Tests: If action A is preferred to B with all actions available,
    removing action C should not change this preference.

    EU maximization satisfies IIA by construction (each action evaluated
    independently), but we verify empirically to check for any numerical
    or implementation issues.

    Args:
        eu_calculator: The EU calculator to test.
        num_tests: Number of random test cases.

    Returns:
        Fraction of cases (0-1) where IIA holds (should be ~1.0).
    """
    import random

    iia_hold_count = 0
    total_count = 0

    for _ in range(num_tests):
        time = random.uniform(60, 360)
        nihss = random.randint(5, 25)
        age = random.randint(40, 90)
        lvo_prob = random.uniform(0.3, 1.0)
        aspects = random.randint(5, 10)

        # Full decision with all actions
        full_decision = eu_calculator.evaluate(
            time_since_onset_minutes=time,
            nihss=nihss,
            age=age,
            lvo_probability=lvo_prob,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=True,
        )

        # Partial decision: remove bridging option
        partial_decision = eu_calculator.evaluate(
            time_since_onset_minutes=time,
            nihss=nihss,
            age=age,
            lvo_probability=lvo_prob,
            aspects=aspects,
            tpa_eligible=True,
            evt_eligible=False,  # No bridging
        )

        # Check if preference order preserved for available actions
        # If bridging was optimal in full, we can't test IIA (action removed was optimal)
        if full_decision.optimal_action == TreatmentAction.BRIDGING:
            continue

        # Check if optimal remains optimal when bridging removed
        full_eu = full_decision.results[full_decision.optimal_action].expected_utility
        partial_eu = partial_decision.results[partial_decision.optimal_action].expected_utility

        # IIA holds if the same action is optimal (within tolerance)
        if (
            full_decision.optimal_action == partial_decision.optimal_action
            or abs(full_eu - partial_eu) < 0.001
        ):
            iia_hold_count += 1

        total_count += 1

    return iia_hold_count / total_count if total_count > 0 else 1.0


def sensitivity_analysis(
    eu_calculator: ExpectedUtilityCalculator,
    base_params: dict,
    perturbation: float = 0.2,
) -> list[SensitivityResult]:
    """Perform sensitivity analysis by varying each parameter.

    Varies each model parameter ±perturbation (default ±20%) and records:
    - EU of optimal action at each perturbation level
    - Whether the recommended action changes

    Parameters varied:
    - MRS utility weights
    - tPA odds ratios (Emberson 2014)
    - EVT OR (HERMES)
    - SICH rates
    - EVT decay half-life

    Args:
        eu_calculator: The EU calculator (will be modified temporarily).
        base_params: Patient parameters for evaluation.
        perturbation: Perturbation fraction (0.2 = ±20%).

    Returns:
        List of SensitivityResult, one per parameter.
    """
    results = []

    # Baseline decision
    baseline_decision = eu_calculator.evaluate(**base_params)
    baseline_action = baseline_decision.optimal_action
    baseline_eu = baseline_decision.optimal_eu

    # Save original values
    original_utilities = dict(eu_calculator.utilities)
    original_tpa_or = list(eu_calculator.transitions.TPA_OR_BY_TIME)
    original_evt_or = eu_calculator.transitions.EVT_COMMON_OR
    original_tpa_sich = eu_calculator.transitions.TPA_SICH_RATE
    original_evt_sich = eu_calculator.transitions.EVT_SICH_RATE
    original_bridging_sich = eu_calculator.transitions.BRIDGING_SICH_RATE
    original_decay_half_life = eu_calculator.transitions.EVT_DECAY_HALF_LIFE_MINUTES

    perturbation_factors = [1.0 - perturbation, 1.0, 1.0 + perturbation]

    # 1. MRS utility weights
    for mrs_level in [
        MRS.SLIGHT_DISABILITY,
        MRS.MODERATE_DISABILITY,
        MRS.MODERATELY_SEVERE_DISABILITY,
    ]:
        perturbed_eus = {}
        perturbed_actions = {}
        changed = False

        for factor in perturbation_factors:
            eu_calculator.utilities = dict(original_utilities)
            eu_calculator.utilities[mrs_level] = original_utilities[mrs_level] * factor
            eu_calculator.utilities[mrs_level] = max(
                0.0, min(1.0, eu_calculator.utilities[mrs_level])
            )

            decision = eu_calculator.evaluate(**base_params)
            perturbed_eus[factor] = decision.optimal_eu
            perturbed_actions[factor] = decision.optimal_action
            if decision.optimal_action != baseline_action:
                changed = True

        results.append(
            SensitivityResult(
                parameter=f"MRS utility weight (level {mrs_level})",
                baseline_eu=baseline_eu,
                baseline_action=baseline_action,
                perturbed_eus=perturbed_eus,
                perturbed_actions=perturbed_actions,
                recommendation_changed=changed,
            )
        )

        # Restore
        eu_calculator.utilities = dict(original_utilities)

    # 2. tPA odds ratios
    for idx in range(len(original_tpa_or)):
        perturbed_eus = {}
        perturbed_actions = {}
        changed = False

        for factor in perturbation_factors:
            eu_calculator.transitions.TPA_OR_BY_TIME = list(original_tpa_or)
            time_bin, or_val = eu_calculator.transitions.TPA_OR_BY_TIME[idx]
            new_or = max(1.0, or_val * factor)  # OR >= 1
            eu_calculator.transitions.TPA_OR_BY_TIME[idx] = (time_bin, new_or)

            decision = eu_calculator.evaluate(**base_params)
            perturbed_eus[factor] = decision.optimal_eu
            perturbed_actions[factor] = decision.optimal_action
            if decision.optimal_action != baseline_action:
                changed = True

        results.append(
            SensitivityResult(
                parameter=f"tPA OR (time bin {idx}, ≤{original_tpa_or[idx][0]}min)",
                baseline_eu=baseline_eu,
                baseline_action=baseline_action,
                perturbed_eus=perturbed_eus,
                perturbed_actions=perturbed_actions,
                recommendation_changed=changed,
            )
        )

        # Restore
        eu_calculator.transitions.TPA_OR_BY_TIME = list(original_tpa_or)

    # 3. EVT common OR
    perturbed_eus = {}
    perturbed_actions = {}
    changed = False
    for factor in perturbation_factors:
        eu_calculator.transitions.EVT_COMMON_OR = max(1.0, original_evt_or * factor)
        decision = eu_calculator.evaluate(**base_params)
        perturbed_eus[factor] = decision.optimal_eu
        perturbed_actions[factor] = decision.optimal_action
        if decision.optimal_action != baseline_action:
            changed = True
    results.append(
        SensitivityResult(
            parameter="EVT common OR (HERMES)",
            baseline_eu=baseline_eu,
            baseline_action=baseline_action,
            perturbed_eus=perturbed_eus,
            perturbed_actions=perturbed_actions,
            recommendation_changed=changed,
        )
    )
    eu_calculator.transitions.EVT_COMMON_OR = original_evt_or

    # 4. SICH rates
    for param_name, original_val, attr_name in [
        ("tPA SICH rate", original_tpa_sich, "TPA_SICH_RATE"),
        ("EVT SICH rate", original_evt_sich, "EVT_SICH_RATE"),
        ("Bridging SICH rate", original_bridging_sich, "BRIDGING_SICH_RATE"),
    ]:
        perturbed_eus = {}
        perturbed_actions = {}
        changed = False
        for factor in perturbation_factors:
            setattr(eu_calculator.transitions, attr_name, max(0.0, min(0.3, original_val * factor)))
            decision = eu_calculator.evaluate(**base_params)
            perturbed_eus[factor] = decision.optimal_eu
            perturbed_actions[factor] = decision.optimal_action
            if decision.optimal_action != baseline_action:
                changed = True
        results.append(
            SensitivityResult(
                parameter=param_name,
                baseline_eu=baseline_eu,
                baseline_action=baseline_action,
                perturbed_eus=perturbed_eus,
                perturbed_actions=perturbed_actions,
                recommendation_changed=changed,
            )
        )
        setattr(eu_calculator.transitions, attr_name, original_val)

    # 5. EVT decay half-life
    perturbed_eus = {}
    perturbed_actions = {}
    changed = False
    for factor in perturbation_factors:
        eu_calculator.transitions.EVT_DECAY_HALF_LIFE_MINUTES = max(
            30.0, original_decay_half_life * factor
        )
        decision = eu_calculator.evaluate(**base_params)
        perturbed_eus[factor] = decision.optimal_eu
        perturbed_actions[factor] = decision.optimal_action
        if decision.optimal_action != baseline_action:
            changed = True
    results.append(
        SensitivityResult(
            parameter="EVT decay half-life (minutes)",
            baseline_eu=baseline_eu,
            baseline_action=baseline_action,
            perturbed_eus=perturbed_eus,
            perturbed_actions=perturbed_actions,
            recommendation_changed=changed,
        )
    )
    eu_calculator.transitions.EVT_DECAY_HALF_LIFE_MINUTES = original_decay_half_life

    return results


def tornado_diagram_data(
    eu_calculator: ExpectedUtilityCalculator,
    base_params: dict,
    perturbation: float = 0.2,
) -> list[TornadoDiagramPoint]:
    """Generate tornado diagram data for a patient case.

    For each parameter, computes the swing in EU when varying ±perturbation.
    Returns sorted list with largest swing first.

    Args:
        eu_calculator: The EU calculator.
        base_params: Patient parameters.
        perturbation: Perturbation fraction (0.2 = ±20%).

    Returns:
        List of TornadoDiagramPoint sorted by swing (largest first).
    """
    sensitivity_results = sensitivity_analysis(eu_calculator, base_params, perturbation)

    points = []
    for result in sensitivity_results:
        factor_low = 1.0 - perturbation
        factor_high = 1.0 + perturbation
        eu_low = result.perturbed_eus.get(factor_low, result.baseline_eu)
        eu_high = result.perturbed_eus.get(factor_high, result.baseline_eu)
        swing = abs(eu_high - eu_low)

        points.append(
            TornadoDiagramPoint(
                parameter=result.parameter,
                eu_low=eu_low,
                eu_high=eu_high,
                swing=swing,
            )
        )

    # Sort by swing (largest first)
    points.sort(key=lambda p: p.swing, reverse=True)

    return points
