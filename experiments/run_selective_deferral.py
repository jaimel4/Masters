#!/usr/bin/env python3
"""
Run the selective-deferral evaluation: Monte Carlo uncertainty propagation,
abstention, and confidence-tier routing over the synthetic decision case set.

For each StrokeCase (133 decision + 30 transfer = 163 cases):
1. Deterministic engine recommendation (point inputs)
2. Monte Carlo propagation of input uncertainty (N=500, seeded)
3. Recommendation stability, abstention decision, confidence tier,
   specialist flag

Output: per-case CSV + summary JSON under experiments/results/deferral/.

Usage (from project root):
  python experiments/run_selective_deferral.py
  python experiments/run_selective_deferral.py --n-samples 500 --seed 42
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.builders import stroke_case, time_ago  # noqa: E402
from experiments.cases.scenarios import decision_cases as dc  # noqa: E402
from experiments.cases.scenarios.transfer_cases import build_transfer_case_set  # noqa: E402
from stroke_engine.decision.engine import DecisionEngine, evaluate_case  # noqa: E402
from stroke_engine.decision.uncertainty_propagation import (  # noqa: E402
    check_abstention,
    classify_confidence_tier,
    monte_carlo_benefit_propagation,
    should_flag_for_specialist,
)


def _ci_overlap_only(mc: dict) -> bool:
    """Criterion 2 of check_abstention in isolation: dominant vs second-best 95% CI overlap."""
    mean_utilities = mc["mean_utilities"]
    sorted_treatments = sorted(mean_utilities.items(), key=lambda x: x[1], reverse=True)
    if len(sorted_treatments) < 2:
        return False
    dom, second = sorted_treatments[0][0], sorted_treatments[1][0]
    dom_ci = (mc["ci_lower"][dom], mc["ci_upper"][dom])
    sec_ci = (mc["ci_lower"][second], mc["ci_upper"][second])
    return dom_ci[0] <= sec_ci[1] and sec_ci[0] <= dom_ci[1]


CATEGORY_GENERATORS = {
    "time_window": dc.time_window_cases,
    "contraindications": dc.contraindication_cases,
    "doac": dc.doac_cases,
    "wake_up": dc.wake_up_cases,
    "lvo_imaging": dc.lvo_cases,
    "nihss_severity": dc.severity_spectrum,
    "borderline": dc.borderline_cases,
    "missing_data": dc.missing_data_cases,
    "demographics": dc.demographics_cases,
    "target_outcomes": dc.target_recommendation_cases,
    "egfr": dc.egfr_cases,
    "posterior_circulation": dc.posterior_circulation_cases,
}


def collect_cases() -> list[tuple[str, str, object]]:
    """Return (category, label, StrokeCase) triples for all 163 cases."""
    triples = []
    for category, generator in CATEGORY_GENERATORS.items():
        for label, case in generator():
            triples.append((category, label, case))
    for label, case in build_transfer_case_set():
        triples.append(("transfer", label, case))
    return triples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir", type=Path, default=_PROJECT_ROOT / "experiments" / "results" / "deferral"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    engine = DecisionEngine()
    triples = collect_cases()
    print(f"Evaluating {len(triples)} cases ({args.n_samples} MC samples each)...")

    rows = []
    for i, (category, label, case) in enumerate(triples):
        deterministic = evaluate_case(case)
        mc = monte_carlo_benefit_propagation(engine, case, n_samples=args.n_samples, seed=args.seed)
        rows.append(
            {
                "category": category,
                "label": label,
                "deterministic_recommendation": deterministic.recommendation.value,
                "dominant_recommendation": mc["dominant_recommendation"].value,
                "stability": round(mc["recommendation_stability"], 4),
                "n_distinct_recommendations": len(Counter(mc["mc_recommendations"])),
                "abstain": check_abstention(mc),
                "abstain_low_stability": mc["recommendation_stability"] < 0.6,
                "abstain_ci_overlap": _ci_overlap_only(mc),
                "tier": classify_confidence_tier(mc),
                "specialist_flag": should_flag_for_specialist(mc),
            }
        )
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(triples)}")

    csv_path = args.out_dir / "deferral_per_case.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Summary statistics
    by_category: dict[str, list[dict]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)

    summary = {
        "n_cases": len(rows),
        "n_samples": args.n_samples,
        "seed": args.seed,
        "overall": {
            "abstention_rate": sum(r["abstain"] for r in rows) / len(rows),
            "abstain_low_stability_rate": sum(r["abstain_low_stability"] for r in rows) / len(rows),
            "abstain_ci_overlap_rate": sum(r["abstain_ci_overlap"] for r in rows) / len(rows),
            "specialist_flag_rate": sum(r["specialist_flag"] for r in rows) / len(rows),
            "tier_counts": dict(Counter(r["tier"] for r in rows)),
            "mean_stability": sum(r["stability"] for r in rows) / len(rows),
            "dominant_matches_deterministic": sum(
                r["dominant_recommendation"] == r["deterministic_recommendation"] for r in rows
            )
            / len(rows),
        },
        "by_category": {
            cat: {
                "n": len(cat_rows),
                "abstention_rate": sum(r["abstain"] for r in cat_rows) / len(cat_rows),
                "mean_stability": sum(r["stability"] for r in cat_rows) / len(cat_rows),
                "tier_counts": dict(Counter(r["tier"] for r in cat_rows)),
                "specialist_flag_rate": sum(r["specialist_flag"] for r in cat_rows) / len(cat_rows),
            }
            for cat, cat_rows in sorted(by_category.items())
        },
    }

    json_path = args.out_dir / "deferral_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Boundary sweeps: recommendation stability along single-parameter axes.
    # Mirrors the deterministic sensitivity sweeps (experiments/run_sensitivity.py)
    # but records the MC stability signal at each point.
    print("\nRunning boundary sweeps...")
    sweeps = {
        "time_hours": [
            (h, stroke_case(symptom_onset=time_ago(hours=h)))
            for h in [x * 0.5 for x in range(1, 61)]
        ],
        "lvo_probability": [
            (p / 20, stroke_case(lvo_probability=p / 20, lvo_detected=p / 20 >= 0.5))
            for p in range(0, 21)
        ],
        "sbp_mmhg": [(sbp, stroke_case(sbp_mmhg=sbp)) for sbp in range(120, 231, 5)],
    }
    sweep_rows = []
    for sweep_name, points in sweeps.items():
        for value, case in points:
            mc = monte_carlo_benefit_propagation(
                engine, case, n_samples=args.n_samples, seed=args.seed
            )
            sweep_rows.append(
                {
                    "sweep": sweep_name,
                    "value": value,
                    "stability": round(mc["recommendation_stability"], 4),
                    "dominant_recommendation": mc["dominant_recommendation"].value,
                    "tier": classify_confidence_tier(mc),
                }
            )
        print(f"  {sweep_name}: {len(points)} points done")

    sweep_path = args.out_dir / "deferral_boundary_sweeps.csv"
    with open(sweep_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"Wrote {sweep_path}")

    print(f"\nWrote {csv_path} and {json_path}")
    print(f"Overall abstention rate: {summary['overall']['abstention_rate']:.1%}")
    print(f"Tier counts: {summary['overall']['tier_counts']}")
    for cat, stats in summary["by_category"].items():
        print(
            f"  {cat:22s} n={stats['n']:3d}  abstain={stats['abstention_rate']:.0%}  "
            f"stability={stats['mean_stability']:.3f}"
        )


if __name__ == "__main__":
    main()
