#!/usr/bin/env python3
"""
Run ablation studies: full engine vs ablated variants.

Ablations (by case modification, no engine changes):
- no_doac: clear anticoagulation/DOAC fields
- no_wake_up: clear unknown onset / wake-up; set known symptom_onset
- no_ml: set LVO probability to 0.5, lvo_detected to False

Output: summary table (per-ablation agreement %) and optional CSV.

Usage (from project root):
  python experiments/run_ablations.py
  python experiments/run_ablations.py --csv results.csv
"""

import argparse
import csv
import sys
from pathlib import Path

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.build_case_set import build_case_set  # noqa: E402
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


def run_ablations(
    cases: list[tuple[str, StrokeCase]] | list[StrokeCase],
) -> tuple[list[dict], dict]:
    """
    Run full engine and each ablation on every case.

    Accepts either a list of StrokeCase or (label, StrokeCase) tuples.
    Returns (rows for CSV, summary counts per ablation).
    """
    rows: list[dict] = []
    summary: dict[str, dict] = {name: {"agree": 0, "total": 0} for name in ABLATIONS}

    for i, item in enumerate(cases):
        if isinstance(item, tuple):
            label, case = item
        else:
            label, case = str(i), item

        try:
            result_full = evaluate_case(case)
        except Exception as e:
            print(f"Warning: {label} full run failed: {e}", file=sys.stderr)
            continue

        rec_full = result_full.recommendation.value
        conf_full = result_full.confidence
        row: dict = {
            "case_idx": i,
            "label": label,
            "rec_full": rec_full,
            "conf_full": round(conf_full, 3),
        }

        for ablate_name, ablate_fn in ABLATIONS.items():
            case_ablated = ablate_fn(case)
            try:
                result_ablated = evaluate_case(case_ablated)
            except Exception as e:
                print(f"Warning: {label} {ablate_name} failed: {e}", file=sys.stderr)
                row[f"rec_{ablate_name}"] = "ERROR"
                row[f"agree_{ablate_name}"] = False
                summary[ablate_name]["total"] += 1
                continue
            rec_ablated = result_ablated.recommendation.value
            agree = rec_full == rec_ablated
            row[f"rec_{ablate_name}"] = rec_ablated
            row[f"agree_{ablate_name}"] = agree
            summary[ablate_name]["total"] += 1
            if agree:
                summary[ablate_name]["agree"] += 1

        rows.append(row)

    return rows, summary


def _build_full_case_set() -> list[tuple[str, StrokeCase]]:
    """Combine decision + transfer synthetic cases (all StrokeCase objects)."""
    cases: list[tuple[str, StrokeCase]] = []
    cases.extend(build_decision_case_set())
    cases.extend(build_transfer_case_set())
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--csv", type=str, default="", help="Write per-case results to CSV")
    parser.add_argument("--quiet", action="store_true", help="Only print summary table")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use full 148-case synthetic set (decision + transfer) instead of original 8",
    )
    args = parser.parse_args()

    if args.full:
        cases = _build_full_case_set()
        print(f"Case set: full synthetic ({len(cases)} StrokeCase cases)")
    else:
        cases = build_case_set()
        print(f"Case set: original ({len(cases)} cases)")

    rows, summary = run_ablations(cases)

    # Summary table
    print("\nAblation summary (agreement with full engine)")
    print("-" * 60)
    for name in ABLATIONS:
        s = summary[name]
        pct = (100.0 * s["agree"] / s["total"]) if s["total"] else 0
        changed = s["total"] - s["agree"]
        print(
            f"  {name:12}  {s['agree']:3} / {s['total']:3}  ({pct:5.1f}% agree)"
            f"  [{changed} changed]"
        )
    print("-" * 60)

    # Recommendation distribution
    from collections import Counter

    rec_counts = Counter(row["rec_full"] for row in rows)
    print("\nRecommendation distribution (full engine)")
    for rec, count in rec_counts.most_common():
        print(f"  {rec:16}  {count:3}  ({100 * count / len(rows):5.1f}%)")

    if not args.quiet and rows:
        # Show cases where ablation changed the recommendation
        print("\nCases where ablation changed recommendation:")
        changes_shown = 0
        for row in rows:
            disagreements = [
                k.replace("agree_", "") for k in row if k.startswith("agree_") and not row[k]
            ]
            if disagreements and changes_shown < 20:
                label = row.get("label", row["case_idx"])
                details = []
                for abl in disagreements:
                    details.append(f"{abl}: {row['rec_full']}->{row[f'rec_{abl}']}")
                print(f"  {label:40}  {', '.join(details)}")
                changes_shown += 1
        if changes_shown == 0:
            print("  (none)")

    if args.csv and rows:
        fieldnames = (
            ["case_idx", "label", "rec_full", "conf_full"]
            + [f"rec_{n}" for n in ABLATIONS]
            + [f"agree_{n}" for n in ABLATIONS]
        )
        outpath = Path(args.csv)
        outpath.parent.mkdir(parents=True, exist_ok=True)
        with open(outpath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {outpath}")


if __name__ == "__main__":
    main()
