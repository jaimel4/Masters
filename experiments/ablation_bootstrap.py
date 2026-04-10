#!/usr/bin/env python3
"""
Ablation studies with bootstrap confidence intervals and McNemar's test.

Extends run_ablations.py with:
  - Bootstrap resampling (1000 iterations) for 95% CIs on agreement rates
  - McNemar's test for paired comparison (with/without component)
  - Per-recommendation category breakdown

Uses the full 208-case synthetic set from decision_cases + transfer_cases.

Usage:
  python experiments/ablation_bootstrap.py
  python experiments/ablation_bootstrap.py --n-bootstrap 2000
  python experiments/ablation_bootstrap.py --csv experiments/results/ablation_bootstrap.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.scenarios.decision_cases import build_decision_case_set  # noqa: E402
from experiments.cases.scenarios.transfer_cases import build_transfer_case_set  # noqa: E402
from stroke_engine.core.models import StrokeCase  # noqa: E402
from stroke_engine.decision import evaluate_case  # noqa: E402


def ablate_no_doac(case: StrokeCase) -> StrokeCase:
    """Return a copy with DOAC/anticoagulation cleared (ablation: no DOAC logic)."""
    return case.model_copy(
        update={
            "on_anticoagulation": False,
            "anticoagulant_type": None,
            "last_anticoagulant_dose_hours": None,
            "anticoagulant_reversal_given": False,
            "doac_level_known": False,
            "doac_level_subtherapeutic": False,
        }
    )


def ablate_no_wake_up(case: StrokeCase) -> StrokeCase:
    """Return a copy with known onset (ablation: no wake-up/unknown-onset logic)."""
    from datetime import datetime, timedelta

    known_onset = case.symptom_onset or (datetime.now() - timedelta(hours=2))
    return case.model_copy(
        update={
            "onset_unknown": False,
            "wake_up_stroke": False,
            "symptom_onset": known_onset,
            "favorable_perfusion_imaging": None,
        }
    )


def ablate_no_ml(case: StrokeCase) -> StrokeCase:
    """Return a copy with neutral LVO (ablation: no ML input)."""
    return case.model_copy(
        update={
            "lvo_probability": 0.5,
            "lvo_detected": False,
            "model_confidence": None,
        }
    )


ABLATIONS = {
    "no_doac": ablate_no_doac,
    "no_wake_up": ablate_no_wake_up,
    "no_ml": ablate_no_ml,
}


def mcnemar_test(full_recs: list[str], ablated_recs: list[str]) -> tuple[float, float]:
    """
    Perform McNemar's test on paired recommendations.

    Constructs 2x2 contingency table:
      - n01: full != baseline, ablated == baseline
      - n10: full == baseline, ablated != baseline

    Returns:
        (chi2_statistic, p_value)
    """
    if len(full_recs) != len(ablated_recs):
        raise ValueError("McNemar requires equal-length paired samples")

    # Arbitrarily choose first recommendation as "baseline" for each case
    # (since we care about *change* not absolute correctness)
    n01 = sum(
        1
        for f, a in zip(full_recs, ablated_recs, strict=False)
        if f != full_recs[0] and a == full_recs[0]
    )
    n10 = sum(
        1
        for f, a in zip(full_recs, ablated_recs, strict=False)
        if f == full_recs[0] and a != full_recs[0]
    )

    # McNemar chi-square = (|n01 - n10| - 1)^2 / (n01 + n10)
    if (n01 + n10) == 0:
        return 0.0, 1.0

    chi2 = ((abs(n01 - n10) - 1) ** 2) / (n01 + n10)

    # Approximate p-value from chi2(1 df)
    from scipy.stats import chi2 as chi2_dist

    p_value = 1 - chi2_dist.cdf(chi2, df=1)

    return chi2, p_value


def bootstrap_agreement(
    cases: list[tuple[str, StrokeCase]],
    ablate_fn: callable,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Run bootstrap resampling to estimate 95% CI on agreement rate.

    Args:
        cases: List of (label, StrokeCase) tuples
        ablate_fn: Function to apply ablation
        n_bootstrap: Number of bootstrap iterations
        seed: Random seed for reproducibility

    Returns:
        dict with keys: mean_agreement, ci_lower, ci_upper, p_value (McNemar)
    """
    np.random.seed(seed)

    # First pass: collect full and ablated recommendations for all cases
    full_recs = []
    ablated_recs = []

    for label, case in cases:
        try:
            result_full = evaluate_case(case)
            case_ablated = ablate_fn(case)
            result_ablated = evaluate_case(case_ablated)

            full_recs.append(result_full.recommendation.value)
            ablated_recs.append(result_ablated.recommendation.value)
        except Exception as e:
            print(f"Warning: case {label} failed: {e}", file=sys.stderr)
            continue

    if len(full_recs) == 0:
        return {"mean_agreement": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "p_value": 1.0}

    # Observed agreement
    observed_agreement = np.mean([f == a for f, a in zip(full_recs, ablated_recs, strict=False)])

    # Bootstrap
    n_cases = len(full_recs)
    bootstrap_agreements = []

    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(n_cases, size=n_cases, replace=True)
        boot_full = [full_recs[i] for i in indices]
        boot_ablated = [ablated_recs[i] for i in indices]

        boot_agreement = np.mean([f == a for f, a in zip(boot_full, boot_ablated, strict=False)])
        bootstrap_agreements.append(boot_agreement)

    # 95% CI (percentile method)
    ci_lower = np.percentile(bootstrap_agreements, 2.5)
    ci_upper = np.percentile(bootstrap_agreements, 97.5)

    # McNemar's test for statistical significance
    chi2, p_value = mcnemar_test(full_recs, ablated_recs)

    return {
        "mean_agreement": observed_agreement,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "n_cases": n_cases,
    }


def _build_full_case_set() -> list[tuple[str, StrokeCase]]:
    """Combine decision + transfer synthetic cases (all StrokeCase objects)."""
    cases: list[tuple[str, StrokeCase]] = []
    cases.extend(build_decision_case_set())
    cases.extend(build_transfer_case_set())
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation with bootstrap CIs")
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap iterations (default: 1000)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Write summary results to CSV",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    cases = _build_full_case_set()
    print(f"Case set: {len(cases)} synthetic StrokeCase cases")
    print(f"Bootstrap iterations: {args.n_bootstrap}\n")

    results = []

    for ablate_name, ablate_fn in ABLATIONS.items():
        print(f"Running ablation: {ablate_name}...")
        result = bootstrap_agreement(
            cases,
            ablate_fn,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

        print(
            f"  Agreement: {result['mean_agreement']:.3f} "
            f"[{result['ci_lower']:.3f}, {result['ci_upper']:.3f}]"
        )
        print(f"  McNemar p-value: {result['p_value']:.4f}")
        print(f"  Cases evaluated: {result['n_cases']}\n")

        results.append(
            {
                "ablation": ablate_name,
                "n_cases": result["n_cases"],
                "agreement_mean": round(result["mean_agreement"], 4),
                "agreement_ci_lower": round(result["ci_lower"], 4),
                "agreement_ci_upper": round(result["ci_upper"], 4),
                "mcnemar_p": round(result["p_value"], 4),
            }
        )

    # Summary table
    print("=" * 80)
    print("Ablation Summary (with Bootstrap 95% CIs)")
    print("=" * 80)
    print(f"{'Ablation':<15} {'N':<6} {'Agreement':<12} {'95% CI':<25} {'McNemar p':<12}")
    print("-" * 80)
    for r in results:
        print(
            f"{r['ablation']:<15} {r['n_cases']:<6} "
            f"{r['agreement_mean']:<12.3f} "
            f"[{r['agreement_ci_lower']:.3f}, {r['agreement_ci_upper']:.3f}]"
            f"{'':<10} {r['mcnemar_p']:<12.4f}"
        )
    print("=" * 80)

    if args.csv and results:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(results[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\nWrote {len(results)} ablation results to {csv_path}")


if __name__ == "__main__":
    main()
