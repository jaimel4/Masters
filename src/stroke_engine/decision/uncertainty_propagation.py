"""
Uncertainty propagation through stroke decision engine.

This module implements Monte Carlo simulation to propagate input uncertainties
through the decision engine's benefit calculations and treatment recommendations.

Quantifies how measurement noise, ML model uncertainty, and inter-rater variability
affect decision confidence and treatment selection stability.

Phase F of §6.5 (Decision Engine Integration).

Research / education only. NOT for clinical use.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np

from stroke_engine.core.models import StrokeCase, TreatmentRecommendation

if TYPE_CHECKING:
    from stroke_engine.decision.engine import DecisionEngine


def _inter_rater_weights(noise_scale: float) -> list[float]:
    """Weights for the {score-1, score, score+1} inter-rater model.

    At noise_scale 1.0 this is the calibrated [0.15, 0.70, 0.15]. Larger scales move
    probability mass to the off-by-one outcomes, capped at a uniform distribution.
    """
    off_by_one = min(0.15 * noise_scale, 1.0 / 3.0)
    return [off_by_one, 1.0 - 2 * off_by_one, off_by_one]


def sample_uncertain_inputs(
    case: StrokeCase,
    n_samples: int = 500,
    seed: int | None = None,
    noise_scale: float = 1.0,
    correlation: float = 0.0,
    perturb_sbp: bool = False,
) -> list[StrokeCase]:
    """
    Sample perturbed versions of a StrokeCase reflecting input uncertainty.

    Applies realistic noise models for:
    - LVO probability: Beta distribution centered on model output, spread by confidence
    - Time since onset: Gaussian noise (std=5 min, clinical recording imprecision)
    - ASPECTS: Discrete inter-rater variability {score-1, score, score+1}
    - NIHSS: Discrete inter-rater variability {score-1, score, score+1}
    - Systolic BP (optional): Gaussian noise (std=5 mmHg, cuff measurement error)

    Args:
        case: The base StrokeCase to perturb
        n_samples: Number of Monte Carlo samples to generate
        seed: Random seed for reproducibility
        noise_scale: Multiplier on all noise magnitudes (1.0 = calibrated defaults).
            Scales the LVO variance, the onset-time standard deviation, and the
            off-by-one inter-rater probability mass for ASPECTS and NIHSS. Used for
            robustness analysis of the noise models.
        correlation: In [0, 1]. Strength of a shared per-sample assessment-quality
            factor that scales all noise magnitudes together, modelling a rushed or
            inexperienced assessment degrading onset history, NIHSS and imaging
            interpretation simultaneously. 0.0 perturbs inputs independently.
        perturb_sbp: Apply measurement noise to systolic blood pressure. Off by
            default so existing behaviour is unchanged.

    Returns:
        List of StrokeCase objects with perturbed inputs
    """
    rng = np.random.default_rng(seed)
    perturbed_cases = []

    for _ in range(n_samples):
        updates = {}

        # Shared assessment-quality factor: one draw per sample, applied to every
        # input, so a poor assessment degrades all measurements together.
        if correlation > 0:
            quality = rng.lognormal(mean=0.0, sigma=correlation)
            sample_scale = noise_scale * quality
        else:
            sample_scale = noise_scale

        # 1. Perturb LVO probability
        if case.lvo_probability is not None:
            lvo_prob = case.lvo_probability
            confidence = case.model_confidence if case.model_confidence is not None else 0.7

            # Beta distribution centered on lvo_prob, spread inversely proportional to confidence
            # Use method-of-moments to get alpha, beta from mean and variance
            # Mean = lvo_prob, Var = (1-confidence) * 0.05 (heuristic variance scaling)
            variance = (1 - confidence) * 0.05 * sample_scale
            # Clamp variance to avoid numerical issues when lvo_prob near 0 or 1
            variance = min(variance, lvo_prob * (1 - lvo_prob) * 0.9)

            if lvo_prob > 0 and lvo_prob < 1 and variance > 0:
                # Beta parameters from mean and variance
                common = lvo_prob * (1 - lvo_prob) / variance - 1
                alpha = lvo_prob * common
                beta = (1 - lvo_prob) * common

                # Ensure alpha, beta >= 1 for reasonable beta distribution
                if alpha >= 1 and beta >= 1:
                    sampled_lvo = rng.beta(alpha, beta)
                else:
                    # Fall back to Gaussian with clipping
                    sampled_lvo = rng.normal(lvo_prob, np.sqrt(variance))
            else:
                # Fall back to Gaussian
                sampled_lvo = rng.normal(lvo_prob, 0.1)

            # Clamp to [0, 1]
            updates["lvo_probability"] = float(np.clip(sampled_lvo, 0.0, 1.0))

        # 2. Perturb time since onset (by modifying symptom_onset datetime)
        if case.symptom_onset is not None:
            # Add Gaussian noise with std=5 minutes
            time_noise_minutes = rng.normal(0, 5 * sample_scale)
            perturbed_onset = case.symptom_onset + timedelta(minutes=time_noise_minutes)
            # Ensure perturbed onset is not in the future
            if perturbed_onset < datetime.now():
                updates["symptom_onset"] = perturbed_onset
        elif case.last_known_well is not None:
            # Perturb last_known_well if symptom_onset unavailable
            time_noise_minutes = rng.normal(0, 5 * sample_scale)
            perturbed_lkw = case.last_known_well + timedelta(minutes=time_noise_minutes)
            if perturbed_lkw < datetime.now():
                updates["last_known_well"] = perturbed_lkw

        # 3. Perturb ASPECTS (inter-rater variability)
        if case.aspects is not None:
            # Sample from {aspects-1, aspects, aspects+1} with weights [0.15, 0.70, 0.15]
            aspects_choices = [case.aspects - 1, case.aspects, case.aspects + 1]
            weights = _inter_rater_weights(sample_scale)
            sampled_aspects = rng.choice(aspects_choices, p=weights)
            # Clamp to [0, 10]
            updates["aspects"] = int(np.clip(sampled_aspects, 0, 10))

        # 4. Perturb NIHSS (inter-rater variability)
        if case.nihss is not None:
            # Sample from {nihss-1, nihss, nihss+1} with weights [0.15, 0.70, 0.15]
            nihss_choices = [case.nihss - 1, case.nihss, case.nihss + 1]
            weights = _inter_rater_weights(sample_scale)
            sampled_nihss = rng.choice(nihss_choices, p=weights)
            # Clamp to [0, 42]
            updates["nihss"] = int(np.clip(sampled_nihss, 0, 42))

        # 5. Perturb systolic blood pressure (cuff measurement error)
        if perturb_sbp and case.sbp_mmhg is not None:
            sampled_sbp = rng.normal(case.sbp_mmhg, 5 * sample_scale)
            updates["sbp_mmhg"] = int(np.clip(round(sampled_sbp), 60, 300))

        # Create perturbed case
        perturbed = case.model_copy(update=updates)
        perturbed_cases.append(perturbed)

    return perturbed_cases


def monte_carlo_benefit_propagation(
    engine: DecisionEngine,
    case: StrokeCase,
    n_samples: int = 500,
    seed: int | None = None,
    noise_scale: float = 1.0,
    correlation: float = 0.0,
    perturb_sbp: bool = False,
) -> dict:
    """
    Run Monte Carlo simulation of benefit calculations and recommendations.

    For each perturbed case:
    1. Evaluate treatment eligibility
    2. Calculate benefit estimates for eligible treatments
    3. Select recommendation
    4. Aggregate results across samples

    Args:
        engine: The DecisionEngine instance to use for evaluation
        case: The base StrokeCase
        n_samples: Number of Monte Carlo samples
        seed: Random seed for reproducibility
        noise_scale: Multiplier on input noise magnitudes (see sample_uncertain_inputs)
        correlation: Shared assessment-quality factor strength (see sample_uncertain_inputs)
        perturb_sbp: Apply systolic blood-pressure measurement noise

    Returns:
        Dict containing:
        - mean_utilities: dict[str, float] — mean utility per treatment
        - ci_lower: dict[str, float] — 2.5th percentile per treatment
        - ci_upper: dict[str, float] — 97.5th percentile per treatment
        - std_utilities: dict[str, float] — standard deviation per treatment
        - mc_recommendations: list[TreatmentRecommendation] — recommendation per sample
        - n_samples: int
        - dominant_recommendation: TreatmentRecommendation — most common recommendation
        - recommendation_stability: float — fraction agreeing with dominant
    """
    # Generate perturbed samples
    perturbed_cases = sample_uncertain_inputs(
        case,
        n_samples=n_samples,
        seed=seed,
        noise_scale=noise_scale,
        correlation=correlation,
        perturb_sbp=perturb_sbp,
    )

    # Storage for results
    utilities_by_treatment = {
        "tpa": [],
        "evt": [],
        "bridging": [],
    }
    mc_recommendations = []

    # Evaluate each perturbed case
    for perturbed_case in perturbed_cases:
        # Check eligibility
        tpa_eligibility = engine._evaluate_tpa_eligibility(perturbed_case)
        evt_eligibility = engine._evaluate_evt_eligibility(perturbed_case)

        # Calculate benefits for eligible treatments
        sample_benefits = {}
        if tpa_eligibility.eligible:
            tpa_benefit = engine._calculate_tpa_benefit(perturbed_case)
            sample_benefits["tpa"] = tpa_benefit
            utilities_by_treatment["tpa"].append(tpa_benefit.expected_utility)
        else:
            utilities_by_treatment["tpa"].append(0.0)

        if evt_eligibility.eligible:
            evt_benefit = engine._calculate_evt_benefit(perturbed_case)
            sample_benefits["evt"] = evt_benefit
            utilities_by_treatment["evt"].append(evt_benefit.expected_utility)
        else:
            utilities_by_treatment["evt"].append(0.0)

        if tpa_eligibility.eligible and evt_eligibility.eligible:
            bridging_benefit = engine._calculate_bridging_benefit(perturbed_case)
            sample_benefits["bridging"] = bridging_benefit
            utilities_by_treatment["bridging"].append(bridging_benefit.expected_utility)
        else:
            utilities_by_treatment["bridging"].append(0.0)

        # Select recommendation for this sample
        sample_recommendation = engine._select_recommendation(
            perturbed_case, tpa_eligibility, evt_eligibility, sample_benefits
        )
        mc_recommendations.append(sample_recommendation)

    # Aggregate statistics
    mean_utilities = {k: float(np.mean(v)) for k, v in utilities_by_treatment.items()}
    ci_lower = {k: float(np.percentile(v, 2.5)) for k, v in utilities_by_treatment.items()}
    ci_upper = {k: float(np.percentile(v, 97.5)) for k, v in utilities_by_treatment.items()}
    std_utilities = {k: float(np.std(v)) for k, v in utilities_by_treatment.items()}

    # Recommendation stability
    from collections import Counter

    recommendation_counts = Counter(mc_recommendations)
    dominant_recommendation = recommendation_counts.most_common(1)[0][0]
    dominant_count = recommendation_counts[dominant_recommendation]
    recommendation_stability = dominant_count / n_samples

    return {
        "utility_samples": utilities_by_treatment,
        "mean_utilities": mean_utilities,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std_utilities": std_utilities,
        "mc_recommendations": mc_recommendations,
        "n_samples": n_samples,
        "dominant_recommendation": dominant_recommendation,
        "recommendation_stability": recommendation_stability,
    }


def check_abstention(mc_result: dict) -> bool:
    """
    Determine whether to abstain from automated decision (defer to clinician).

    Abstention criteria:
    1. Recommendation instability: <60% of MC samples agree on dominant recommendation
    2. Overlapping confidence intervals: 95% CI of dominant treatment overlaps with next-best

    Args:
        mc_result: Output from monte_carlo_benefit_propagation

    Returns:
        True if decision should be deferred to clinician (DEFER)
    """
    # Criterion 1: Low recommendation stability
    if mc_result["recommendation_stability"] < 0.6:
        return True

    # Criterion 2: Overlapping confidence intervals
    mean_utilities = mc_result["mean_utilities"]
    ci_lower = mc_result["ci_lower"]
    ci_upper = mc_result["ci_upper"]

    # Find dominant and second-best treatments by mean utility
    sorted_treatments = sorted(mean_utilities.items(), key=lambda x: x[1], reverse=True)
    if len(sorted_treatments) < 2:
        return False  # Only one treatment, no overlap possible

    dominant_treatment = sorted_treatments[0][0]
    second_best_treatment = sorted_treatments[1][0]

    # Check if 95% CIs overlap
    dominant_ci = (ci_lower[dominant_treatment], ci_upper[dominant_treatment])
    second_ci = (ci_lower[second_best_treatment], ci_upper[second_best_treatment])

    # Overlap condition: lower bound of one interval <= upper bound of the other
    overlap = dominant_ci[0] <= second_ci[1] and second_ci[0] <= dominant_ci[1]

    return overlap


def classify_confidence_tier(mc_result: dict) -> str:
    """
    Map recommendation stability to telestroke workflow confidence tier.

    Tiers guide telestroke workflow routing:
    - auto_triage: Automated decision acceptable (high confidence)
    - clinician_review: Clinician should verify decision (medium confidence)
    - specialist_referral: Route to hub specialist (low confidence)

    Args:
        mc_result: Output from monte_carlo_benefit_propagation

    Returns:
        Confidence tier string: "auto_triage", "clinician_review", or "specialist_referral"
    """
    stability = mc_result["recommendation_stability"]

    if stability >= 0.95:
        return "auto_triage"
    elif stability >= 0.80:
        return "clinician_review"
    else:
        return "specialist_referral"


def should_flag_for_specialist(mc_result: dict) -> bool:
    """
    Determine if case should be flagged as challenging/complex.

    Flagging criteria:
    1. Confidence tier is "specialist_referral" (low stability)
    2. More than 2 distinct recommendations appear in MC samples (high disagreement)
    3. Dominant recommendation is CONSERVATIVE but >20% of samples suggest active treatment

    Args:
        mc_result: Output from monte_carlo_benefit_propagation

    Returns:
        True if case should be flagged for specialist review
    """
    # Criterion 1: Low confidence tier
    tier = classify_confidence_tier(mc_result)
    if tier == "specialist_referral":
        return True

    # Criterion 2: High recommendation diversity (>2 distinct recommendations)
    from collections import Counter

    recommendation_counts = Counter(mc_result["mc_recommendations"])
    if len(recommendation_counts) > 2:
        return True

    # Criterion 3: Conservative dominant but significant active treatment suggestions
    dominant_recommendation = mc_result["dominant_recommendation"]
    if dominant_recommendation == TreatmentRecommendation.CONSERVATIVE:
        mc_recommendations = mc_result["mc_recommendations"]
        active_treatments = [
            TreatmentRecommendation.TPA_ONLY,
            TreatmentRecommendation.EVT_ONLY,
            TreatmentRecommendation.BRIDGING,
        ]
        active_count = sum(1 for rec in mc_recommendations if rec in active_treatments)
        active_fraction = active_count / len(mc_recommendations)
        if active_fraction > 0.20:
            return True

    return False
