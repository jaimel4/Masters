#!/usr/bin/env python3
"""
Supplementary analyses for the SACAIR selective-deferral paper, addressing
reviewer questions that the main run (run_selective_deferral.py) does not answer:

1. Monte Carlo variability: multi-seed stability intervals and tier-flip rates,
   plus convergence across sample counts.
2. Paired comparator: P(treatment optimal) and the paired utility-difference
   distribution, versus the marginal CI-overlap rule.
3. Risk-coverage: on the target-outcome cases, which carry an a priori expected
   recommendation, does deferring low-stability cases reduce error on the rest?
4. Correlated input errors: a shared assessment-quality factor instead of
   independent perturbation.
5. Blood-pressure noise: stability across the 185 mmHg threshold when SBP is
   given a measurement-error model.

Output: experiments/results/deferral/supplementary.json

Usage (from project root):
  python experiments/run_deferral_analyses.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.builders import stroke_case  # noqa: E402
from experiments.cases.scenarios.decision_cases import (  # noqa: E402
    target_recommendation_cases,
)
from experiments.run_selective_deferral import collect_cases  # noqa: E402
from stroke_engine.decision.engine import DecisionEngine  # noqa: E402
from stroke_engine.decision.uncertainty_propagation import (  # noqa: E402
    classify_confidence_tier,
    monte_carlo_benefit_propagation,
)

SEEDS = [42, 7, 123, 2024, 31337]
OUT = _PROJECT_ROOT / "experiments" / "results" / "deferral" / "supplementary.json"


def mc_variability(engine, triples) -> dict:
    """Stability spread and tier agreement across seeds."""
    per_case = {}
    for _cat, label, case in triples:
        stabs, tiers = [], []
        for seed in SEEDS:
            mc = monte_carlo_benefit_propagation(engine, case, n_samples=500, seed=seed)
            stabs.append(mc["recommendation_stability"])
            tiers.append(classify_confidence_tier(mc))
        per_case[label] = {
            "mean": float(np.mean(stabs)),
            "sd": float(np.std(stabs)),
            "range": float(max(stabs) - min(stabs)),
            "tier_unanimous": len(set(tiers)) == 1,
            "modal_tier": Counter(tiers).most_common(1)[0][0],
        }
    sds = [v["sd"] for v in per_case.values()]
    ranges = [v["range"] for v in per_case.values()]
    unstable = [k for k, v in per_case.items() if not v["tier_unanimous"]]
    return {
        "n_seeds": len(SEEDS),
        "mean_sd_of_stability": float(np.mean(sds)),
        "max_sd_of_stability": float(max(sds)),
        "mean_range": float(np.mean(ranges)),
        "max_range": float(max(ranges)),
        "tier_unanimous_rate": 1 - len(unstable) / len(per_case),
        "cases_changing_tier": unstable,
    }


def convergence(engine, triples) -> dict:
    """Mean absolute deviation of stability from the N=2000 estimate."""
    sample_counts = [100, 250, 500, 1000, 2000]
    subset = triples[:40]
    by_n = {}
    for n in sample_counts:
        by_n[n] = [
            monte_carlo_benefit_propagation(engine, c, n_samples=n, seed=42)[
                "recommendation_stability"
            ]
            for _cat, _l, c in subset
        ]
    ref = np.array(by_n[2000])
    return {
        "n_cases": len(subset),
        "mean_abs_deviation_from_N2000": {
            str(n): float(np.mean(np.abs(np.array(v) - ref))) for n, v in by_n.items()
        },
    }


def paired_comparator(engine, triples) -> dict:
    """P(treatment optimal) and paired difference vs the marginal CI-overlap rule."""
    rows = []
    for _cat, label, case in triples:
        mc = monte_carlo_benefit_propagation(engine, case, n_samples=500, seed=42)
        u = {k: np.array(v) for k, v in mc["utility_samples"].items()}
        means = {k: float(v.mean()) for k, v in u.items()}
        order = sorted(means, key=means.get, reverse=True)
        best, second = order[0], order[1]
        diff = u[best] - u[second]
        # probability the nominally-best treatment is actually optimal per sample
        stacked = np.vstack([u[k] for k in order])
        p_best_optimal = float((np.argmax(stacked, axis=0) == 0).mean())
        ci_overlap = (
            mc["ci_lower"][best] <= mc["ci_upper"][second]
            and mc["ci_lower"][second] <= mc["ci_upper"][best]
        )
        rows.append(
            {
                "label": label,
                "p_best_optimal": p_best_optimal,
                "p_diff_gt_0": float((diff > 0).mean()),
                "mean_diff": float(diff.mean()),
                "ci_overlap_flags": bool(ci_overlap),
                "paired_flags": p_best_optimal < 0.95,
            }
        )
    n = len(rows)
    return {
        "n_cases": n,
        "ci_overlap_defer_rate": sum(r["ci_overlap_flags"] for r in rows) / n,
        "paired_defer_rate": sum(r["paired_flags"] for r in rows) / n,
        "cases_ci_flags_but_paired_confident": sum(
            r["ci_overlap_flags"] and not r["paired_flags"] for r in rows
        )
        / n,
        "mean_p_best_optimal": float(np.mean([r["p_best_optimal"] for r in rows])),
    }


def risk_coverage(engine) -> dict:
    """On a priori labelled target cases, does deferral concentrate errors?"""
    expected = {
        "tpa_only": "tpa_only",
        "evt_only": "evt_only",
        "bridging": "bridging",
        "conservative": "conservative",
    }
    rows = []
    for label, case in target_recommendation_cases():
        key = next((v for k, v in expected.items() if label.startswith(f"target_{k}")), None)
        if key is None:
            continue  # target_defer_* has no single expected therapy
        mc = monte_carlo_benefit_propagation(engine, case, n_samples=500, seed=42)
        rows.append(
            {
                "label": label,
                "expected": key,
                "predicted": mc["dominant_recommendation"].value,
                "correct": mc["dominant_recommendation"].value == key,
                "stability": mc["recommendation_stability"],
            }
        )
    rows.sort(key=lambda r: -r["stability"])
    n = len(rows)
    curve = []
    for k in range(1, n + 1):  # keep the k most stable cases
        kept = rows[:k]
        curve.append(
            {
                "coverage": k / n,
                "error_rate": 1 - sum(r["correct"] for r in kept) / k,
            }
        )
    deferred = [r for r in rows if r["stability"] < 0.80]
    retained = [r for r in rows if r["stability"] >= 0.80]
    return {
        "n_labelled_cases": n,
        "overall_error_rate": 1 - sum(r["correct"] for r in rows) / n,
        "error_rate_retained": (
            1 - sum(r["correct"] for r in retained) / len(retained) if retained else None
        ),
        "error_rate_deferred": (
            1 - sum(r["correct"] for r in deferred) / len(deferred) if deferred else None
        ),
        "n_deferred": len(deferred),
        "risk_coverage_curve": curve,
        "errors": [r["label"] for r in rows if not r["correct"]],
    }


def correlated_errors(engine, triples) -> dict:
    """Independent vs correlated (shared assessment-quality) perturbation."""
    out = {}
    for corr in [0.0, 0.3, 0.6]:
        stabs, tiers = [], Counter()
        for _cat, _l, case in triples:
            mc = monte_carlo_benefit_propagation(
                engine, case, n_samples=500, seed=42, correlation=corr
            )
            stabs.append(mc["recommendation_stability"])
            tiers[classify_confidence_tier(mc)] += 1
        out[str(corr)] = {
            "mean_stability": float(np.mean(stabs)),
            "referral_rate": tiers["specialist_referral"] / len(stabs),
            "tiers": dict(tiers),
        }
    return out


def sbp_sweep(engine) -> dict:
    """Stability across the 185 mmHg threshold, with and without SBP noise."""
    out = {}
    for perturb in [False, True]:
        pts = []
        for sbp in range(160, 211, 2):
            mc = monte_carlo_benefit_propagation(
                engine,
                stroke_case(sbp_mmhg=sbp),
                n_samples=500,
                seed=42,
                perturb_sbp=perturb,
            )
            pts.append({"sbp": sbp, "stability": mc["recommendation_stability"]})
        out["with_sbp_noise" if perturb else "without_sbp_noise"] = {
            "points": pts,
            "min_stability": min(p["stability"] for p in pts),
            "min_at_sbp": min(pts, key=lambda p: p["stability"])["sbp"],
        }
    return out


def main() -> None:
    engine = DecisionEngine()
    triples = collect_cases()
    results = {}

    print("1/5 Monte Carlo variability (5 seeds)...")
    results["mc_variability"] = mc_variability(engine, triples)
    print("2/5 convergence...")
    results["convergence"] = convergence(engine, triples)
    print("3/5 paired comparator...")
    results["paired_comparator"] = paired_comparator(engine, triples)
    print("4/5 risk-coverage + correlated errors...")
    results["risk_coverage"] = risk_coverage(engine)
    results["correlated_errors"] = correlated_errors(engine, triples)
    print("5/5 SBP sweep...")
    results["sbp_sweep"] = sbp_sweep(engine)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {OUT}\n")

    v = results["mc_variability"]
    print(
        f"MC variability: mean SD={v['mean_sd_of_stability']:.4f} max SD={v['max_sd_of_stability']:.4f}"
    )
    print(
        f"  tier unanimous across seeds: {v['tier_unanimous_rate']:.1%}  changers={v['cases_changing_tier']}"
    )
    print(f"convergence MAD vs N=2000: {results['convergence']['mean_abs_deviation_from_N2000']}")
    p = results["paired_comparator"]
    print(
        f"paired: CI-overlap defers {p['ci_overlap_defer_rate']:.1%}, paired rule defers {p['paired_defer_rate']:.1%}"
    )
    print(f"  CI flags but paired confident: {p['cases_ci_flags_but_paired_confident']:.1%}")
    r = results["risk_coverage"]
    print(
        f"risk-coverage (n={r['n_labelled_cases']}): overall err={r['overall_error_rate']:.1%} "
        f"retained={r['error_rate_retained']} deferred={r['error_rate_deferred']} errors={r['errors']}"
    )
    print(
        f"correlated: {[(k, round(x['mean_stability'],3), round(x['referral_rate'],3)) for k,x in results['correlated_errors'].items()]}"
    )
    s = results["sbp_sweep"]
    print(
        f"SBP without noise: min={s['without_sbp_noise']['min_stability']:.3f} @ {s['without_sbp_noise']['min_at_sbp']}"
    )
    print(
        f"SBP with noise:    min={s['with_sbp_noise']['min_stability']:.3f} @ {s['with_sbp_noise']['min_at_sbp']}"
    )


if __name__ == "__main__":
    main()
