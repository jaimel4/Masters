#!/usr/bin/env python3
"""
Second round of supplementary analyses for the SACAIR selective-deferral paper.

1. Hysteresis routing: evaluate (rather than merely propose) a band around the
   0.95 tier threshold that routes ambiguous cases upward, and measure whether
   tier assignment becomes stable across seeds.
2. Cheaper baselines: does a distance-to-guideline-threshold heuristic,
   recommendation entropy, a one-at-a-time local perturbation, or a much
   smaller Monte Carlo budget identify the same cases as the full N=500 run?
3. Structural uncertainty: perturb the treatment-effect odds ratios and mRS
   utility weights (not just the inputs) and test whether the resulting
   stability flags the two labelled cases that input-uncertainty missed.

Output: experiments/results/deferral/supplementary2.json

Usage (from project root):
  python experiments/run_deferral_analyses2.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.scenarios.decision_cases import (  # noqa: E402
    target_recommendation_cases,
)
from experiments.run_selective_deferral import collect_cases  # noqa: E402
from stroke_engine.decision.engine import DecisionEngine  # noqa: E402
from stroke_engine.decision.uncertainty_propagation import (  # noqa: E402
    monte_carlo_benefit_propagation,
)

SEEDS = [42, 7, 123, 2024, 31337]
OUT = _PROJECT_ROOT / "experiments" / "results" / "deferral" / "supplementary2.json"

# Guideline thresholds the engine actually branches on.
THRESHOLDS = {
    "time_minutes": [270.0, 1440.0, 90.0],  # 4.5 h, 24 h, tPA->EVT crossover
    "lvo_probability": [0.5],
    "sbp_mmhg": [185.0],
    "aspects": [6.0],
}
# Scale for normalising each distance (one "unit" of plausible measurement error)
SCALES = {"time_minutes": 5.0, "lvo_probability": 0.05, "sbp_mmhg": 5.0, "aspects": 1.0}


def tier_of(stability: float) -> str:
    if stability >= 0.95:
        return "routine"
    if stability >= 0.80:
        return "clinician"
    return "specialist"


def tier_hysteresis(stability: float, band: float = 0.02) -> str:
    """Route upward (to the more cautious tier) inside a band below each cutoff."""
    if stability >= 0.95 + band:
        return "routine"
    if stability >= 0.80 + band:
        return "clinician"
    return "specialist"


def hysteresis_eval(engine, triples) -> dict:
    """Does a hysteresis band remove the seed-dependence of tier assignment?"""
    stab = {}
    for _cat, label, case in triples:
        stab[label] = [
            monte_carlo_benefit_propagation(engine, case, n_samples=500, seed=s)[
                "recommendation_stability"
            ]
            for s in SEEDS
        ]

    def rate(fn):
        changers = [k for k, v in stab.items() if len({fn(x) for x in v}) > 1]
        return changers

    out = {}
    for name, fn in [
        ("plain_0.95", tier_of),
        ("hysteresis_band_0.01", lambda s: tier_hysteresis(s, 0.01)),
        ("hysteresis_band_0.02", lambda s: tier_hysteresis(s, 0.02)),
        (
            "relocated_0.90",
            lambda s: ("routine" if s >= 0.90 else "clinician" if s >= 0.80 else "specialist"),
        ),
        (
            "relocated_0.99",
            lambda s: ("routine" if s >= 0.99 else "clinician" if s >= 0.80 else "specialist"),
        ),
    ]:
        ch = rate(fn)
        tiers = Counter(fn(np.mean(v)) for v in stab.values())
        out[name] = {
            "n_changing_tier": len(ch),
            "change_rate": len(ch) / len(stab),
            "tier_counts_at_mean": dict(tiers),
        }
    return out


def threshold_distance(case) -> float:
    """Smallest normalised distance from any engine threshold. No engine runs."""
    ds = []
    t = case.time_since_onset_minutes
    if t is not None:
        ds += [abs(t - x) / SCALES["time_minutes"] for x in THRESHOLDS["time_minutes"]]
    if case.lvo_probability is not None:
        ds += [
            abs(case.lvo_probability - x) / SCALES["lvo_probability"]
            for x in THRESHOLDS["lvo_probability"]
        ]
    if case.sbp_mmhg is not None:
        ds += [abs(case.sbp_mmhg - x) / SCALES["sbp_mmhg"] for x in THRESHOLDS["sbp_mmhg"]]
    if case.aspects is not None:
        ds += [abs(case.aspects - x) / SCALES["aspects"] for x in THRESHOLDS["aspects"]]
    return min(ds) if ds else 99.0


def one_at_a_time(engine, case) -> float:
    """Fraction of 1-D +/-1 sigma perturbations preserving the recommendation."""
    base = engine.evaluate(case).recommendation
    variants = []
    t = case.symptom_onset
    if t is not None:
        from datetime import timedelta

        for d in (-5, 5):
            variants.append(case.model_copy(update={"symptom_onset": t + timedelta(minutes=d)}))
    if case.lvo_probability is not None:
        for d in (-0.05, 0.05):
            variants.append(
                case.model_copy(
                    update={"lvo_probability": float(np.clip(case.lvo_probability + d, 0, 1))}
                )
            )
    if case.aspects is not None:
        for d in (-1, 1):
            variants.append(
                case.model_copy(update={"aspects": int(np.clip(case.aspects + d, 0, 10))})
            )
    if case.nihss is not None:
        for d in (-1, 1):
            variants.append(case.model_copy(update={"nihss": int(np.clip(case.nihss + d, 0, 42))}))
    if case.sbp_mmhg is not None:
        for d in (-5, 5):
            variants.append(case.model_copy(update={"sbp_mmhg": int(case.sbp_mmhg + d)}))
    if not variants:
        return 1.0
    agree = sum(engine.evaluate(v).recommendation == base for v in variants)
    return agree / len(variants)


def baselines(engine, triples) -> dict:
    """Compare cheaper signals against the full N=500 stability score."""
    rows = []
    for _cat, label, case in triples:
        mc = monte_carlo_benefit_propagation(engine, case, n_samples=500, seed=42)
        s_full = mc["recommendation_stability"]
        counts = np.array(list(Counter(mc["mc_recommendations"]).values()), dtype=float)
        p = counts / counts.sum()
        entropy = float(-(p * np.log2(p)).sum())
        s_cheap = monte_carlo_benefit_propagation(engine, case, n_samples=50, seed=42)[
            "recommendation_stability"
        ]
        rows.append(
            {
                "label": label,
                "stability": s_full,
                "entropy": entropy,
                "stability_n50": s_cheap,
                "oat": one_at_a_time(engine, case),
                "threshold_distance": threshold_distance(case),
                "engine_evals_full": 500,
            }
        )

    ref = {r["label"] for r in rows if r["stability"] < 0.80}

    def top_k_set(key, k, ascending=True):
        srt = sorted(rows, key=lambda r: r[key], reverse=not ascending)
        return {r["label"] for r in srt[:k]}

    k = len(ref)
    out = {"n_referred_by_full_mc": k, "referred_labels": sorted(ref)}
    for name, key, asc in [
        ("threshold_distance", "threshold_distance", True),
        ("one_at_a_time", "oat", True),
        ("stability_n50", "stability_n50", True),
        ("entropy", "entropy", False),
    ]:
        pred = top_k_set(key, k, asc)
        out[name] = {
            "recall_of_full_mc_referrals": len(pred & ref) / k,
            "spearman_with_stability": float(
                np.corrcoef(
                    np.argsort(np.argsort([r[key] for r in rows])),
                    np.argsort(np.argsort([r["stability"] for r in rows])),
                )[0, 1]
            ),
            "engine_evals_per_case": {
                "threshold_distance": 0,
                "one_at_a_time": 10,
                "stability_n50": 50,
                "entropy": 500,
            }[name],
        }
    return out


def structural_uncertainty(engine) -> dict:
    """Perturb effect sizes and mRS utilities, not just inputs.

    Tests whether structural uncertainty flags the two labelled cases that
    input-uncertainty propagation rated highly stable.
    """
    expected = ["tpa_only", "evt_only", "bridging", "conservative"]
    labelled = []
    for label, case in target_recommendation_cases():
        key = next((k for k in expected if label.startswith(f"target_{k}")), None)
        if key:
            labelled.append((label, case, key))

    base_tm = engine._eu_calculator.transitions
    orig_tpa = list(base_tm.TPA_OR_BY_TIME)
    orig_evt = base_tm.EVT_COMMON_OR
    orig_util = dict(engine._eu_calculator.utilities)

    rng = np.random.default_rng(42)
    n = 200
    results = {}
    for label, case, key in labelled:
        recs = []
        for _ in range(n):
            # log-normal multiplicative noise on ORs (~15% CV), reflecting
            # meta-analytic confidence intervals
            f_tpa, f_evt = rng.lognormal(0, 0.15, 2)
            base_tm.TPA_OR_BY_TIME = [(t, 1 + (o - 1) * f_tpa) for t, o in orig_tpa]
            base_tm.EVT_COMMON_OR = 1 + (orig_evt - 1) * f_evt
            # jitter mRS utilities, preserving monotonicity
            u = {k: float(np.clip(v + rng.normal(0, 0.05), 0, 1)) for k, v in orig_util.items()}
            ordered = sorted(u.items(), key=lambda kv: kv[0])
            vals = np.sort([v for _, v in ordered])[::-1]
            engine._eu_calculator.utilities = {
                k: float(v) for (k, _), v in zip(ordered, vals, strict=True)
            }
            recs.append(engine.evaluate(case).recommendation.value)
        base_tm.TPA_OR_BY_TIME = list(orig_tpa)
        base_tm.EVT_COMMON_OR = orig_evt
        engine._eu_calculator.utilities = dict(orig_util)

        c = Counter(recs)
        dom, cnt = c.most_common(1)[0]
        results[label] = {
            "expected": key,
            "structural_dominant": dom,
            "structural_stability": cnt / n,
            "correct": dom == key,
        }

    errs = [k for k, v in results.items() if not v["correct"]]
    return {
        "n_samples": n,
        "per_case": results,
        "labelled_errors": errs,
        "mean_structural_stability": float(
            np.mean([v["structural_stability"] for v in results.values()])
        ),
        "structural_stability_of_errors": {k: results[k]["structural_stability"] for k in errs},
    }


def main() -> None:
    engine = DecisionEngine()
    triples = collect_cases()
    res = {}
    print("1/3 hysteresis / threshold relocation...")
    res["hysteresis"] = hysteresis_eval(engine, triples)
    print("2/3 cheaper baselines...")
    res["baselines"] = baselines(engine, triples)
    print("3/3 structural uncertainty...")
    res["structural"] = structural_uncertainty(engine)
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nWrote {OUT}\n")

    for k, v in res["hysteresis"].items():
        print(
            f"  {k:24s} tier changes across seeds: {v['n_changing_tier']:3d} ({v['change_rate']:.1%})  {v['tier_counts_at_mean']}"
        )
    b = res["baselines"]
    print(f"\nfull-MC referrals: {b['n_referred_by_full_mc']}")
    for name in ["threshold_distance", "one_at_a_time", "stability_n50", "entropy"]:
        d = b[name]
        print(
            f"  {name:20s} recall={d['recall_of_full_mc_referrals']:.2f}  rho={d['spearman_with_stability']:+.3f}  evals/case={d['engine_evals_per_case']}"
        )
    s = res["structural"]
    print(
        f"\nstructural: mean stability {s['mean_structural_stability']:.3f}; errors {s['labelled_errors']}"
    )
    print(f"  stability of those errors: {s['structural_stability_of_errors']}")


if __name__ == "__main__":
    main()
