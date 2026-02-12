#!/usr/bin/env python3
"""
Sensitivity analysis: sweep one parameter at a time, record recommendation and confidence.

Sweeps (8 total across 3 engines):
  Decision engine: time_since_onset, nihss, sbp, lvo_probability, aspects
  Transfer engine: transfer_time
  Triage engine:   race_score, lams_score

Usage:
  python experiments/run_sensitivity.py
  python experiments/run_sensitivity.py --csv experiments/results/sensitivity.csv
"""

import argparse
import csv
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.builders import (  # noqa: E402
    lams_scores,
    race_scores,
    stroke_case,
    time_ago,
    triage_case,
)
from stroke_engine.core.models import CenterType  # noqa: E402
from stroke_engine.decision.engine import DecisionEngine  # noqa: E402
from stroke_engine.decision.transfer import TransferEngine  # noqa: E402
from stroke_engine.decision.triage import TriageEngine  # noqa: E402


def _frange(start: float, stop: float, step: float) -> list[float]:
    """Generate a list of floats from start to stop (inclusive) by step."""
    vals: list[float] = []
    v = start
    while v <= stop + step * 0.01:
        vals.append(round(v, 4))
        v += step
    return vals


# ---------------------------------------------------------------------------
# Decision engine sweeps
# ---------------------------------------------------------------------------


def sweep_time(engine: DecisionEngine) -> list[dict]:
    """Sweep onset time from 0.5h to 30h."""
    rows = []
    for hours in _frange(0.5, 30, 0.5):
        case = stroke_case(symptom_onset=time_ago(hours=hours))
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "time_hours",
                "value": hours,
                "recommendation": result.recommendation.value,
                "confidence": round(result.confidence, 3),
                "tpa_eligible": result.tpa_eligibility.eligible if result.tpa_eligibility else None,
                "evt_eligible": result.evt_eligibility.eligible if result.evt_eligibility else None,
            }
        )
    return rows


def sweep_nihss(engine: DecisionEngine) -> list[dict]:
    """Sweep NIHSS from 0 to 42."""
    rows = []
    for nihss in range(0, 43):
        case = stroke_case(nihss=nihss)
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "nihss",
                "value": nihss,
                "recommendation": result.recommendation.value,
                "confidence": round(result.confidence, 3),
                "tpa_eligible": result.tpa_eligibility.eligible if result.tpa_eligibility else None,
                "evt_eligible": result.evt_eligibility.eligible if result.evt_eligibility else None,
            }
        )
    return rows


def sweep_sbp(engine: DecisionEngine) -> list[dict]:
    """Sweep SBP from 120 to 230 mmHg."""
    rows = []
    for sbp in range(120, 231, 5):
        case = stroke_case(sbp_mmhg=sbp)
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "sbp_mmhg",
                "value": sbp,
                "recommendation": result.recommendation.value,
                "confidence": round(result.confidence, 3),
                "tpa_eligible": result.tpa_eligibility.eligible if result.tpa_eligibility else None,
                "evt_eligible": result.evt_eligibility.eligible if result.evt_eligibility else None,
            }
        )
    return rows


def sweep_lvo(engine: DecisionEngine) -> list[dict]:
    """Sweep LVO probability from 0.0 to 1.0."""
    rows = []
    for prob in _frange(0.0, 1.0, 0.05):
        case = stroke_case(
            lvo_probability=prob,
            lvo_detected=prob >= 0.5,
        )
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "lvo_probability",
                "value": prob,
                "recommendation": result.recommendation.value,
                "confidence": round(result.confidence, 3),
                "tpa_eligible": result.tpa_eligibility.eligible if result.tpa_eligibility else None,
                "evt_eligible": result.evt_eligibility.eligible if result.evt_eligibility else None,
            }
        )
    return rows


def sweep_aspects(engine: DecisionEngine) -> list[dict]:
    """Sweep ASPECTS from 0 to 10."""
    rows = []
    for aspects in range(0, 11):
        case = stroke_case(aspects=aspects)
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "aspects",
                "value": aspects,
                "recommendation": result.recommendation.value,
                "confidence": round(result.confidence, 3),
                "tpa_eligible": result.tpa_eligibility.eligible if result.tpa_eligibility else None,
                "evt_eligible": result.evt_eligibility.eligible if result.evt_eligibility else None,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Transfer engine sweep
# ---------------------------------------------------------------------------


def sweep_transfer_time(engine: TransferEngine) -> list[dict]:
    """Sweep transfer time from 0 to 300 min."""
    rows = []
    for mins in range(0, 301, 15):
        case = stroke_case(
            symptom_onset=time_ago(hours=2),
            nihss=14,
            lvo_detected=True,
            lvo_probability=0.9,
            transfer_time_minutes=mins,
            center_type=CenterType.PRIMARY,
        )
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "transfer_minutes",
                "value": mins,
                "recommendation": result.recommendation.value,
                "confidence": None,
                "tpa_eligible": None,
                "evt_eligible": None,
                "evt_benefit_after": round(result.evt_benefit_after_transfer, 3),
                "benefit_reduction_pct": round(result.benefit_reduction_pct, 1),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Triage engine sweeps
# ---------------------------------------------------------------------------

# RACE score combos that hit each total 0-9
_RACE_COMBOS = [
    (0, 0, 0, 0, 0),
    (1, 0, 0, 0, 0),
    (1, 1, 0, 0, 0),
    (1, 1, 1, 0, 0),
    (2, 1, 1, 0, 0),
    (2, 1, 1, 1, 0),
    (2, 2, 1, 1, 0),
    (2, 2, 2, 1, 0),
    (2, 2, 2, 1, 1),
    (2, 2, 2, 1, 2),
]

# LAMS score combos that hit each total 0-5
_LAMS_COMBOS = [
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
    (0, 2, 2),
    (1, 2, 2),
]


def sweep_race(engine: TriageEngine) -> list[dict]:
    """Sweep RACE score from 0 to 9."""
    rows = []
    for fp, am, lm, gd, aa in _RACE_COMBOS:
        total = fp + am + lm + gd + aa
        case = triage_case(race=race_scores(fp=fp, am=am, lm=lm, gd=gd, aa=aa))
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "race_score",
                "value": total,
                "recommendation": result.urgency.value,
                "confidence": round(result.confidence, 3),
                "tpa_eligible": None,
                "evt_eligible": None,
                "lvo_suspected": result.lvo_suspected,
                "lvo_probability": round(result.lvo_probability, 3),
            }
        )
    return rows


def sweep_lams(engine: TriageEngine) -> list[dict]:
    """Sweep LAMS score from 0 to 5."""
    rows = []
    for fd, ad, gs in _LAMS_COMBOS:
        total = fd + ad + gs
        case = triage_case(lams=lams_scores(fd=fd, ad=ad, gs=gs))
        result = engine.evaluate(case)
        rows.append(
            {
                "sweep": "lams_score",
                "value": total,
                "recommendation": result.urgency.value,
                "confidence": round(result.confidence, 3),
                "tpa_eligible": None,
                "evt_eligible": None,
                "lvo_suspected": result.lvo_suspected,
                "lvo_probability": round(result.lvo_probability, 3),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALL_SWEEPS = {
    "time_hours": sweep_time,
    "nihss": sweep_nihss,
    "sbp_mmhg": sweep_sbp,
    "lvo_probability": sweep_lvo,
    "aspects": sweep_aspects,
    "transfer_minutes": sweep_transfer_time,
    "race_score": sweep_race,
    "lams_score": sweep_lams,
}


def _print_sweep(name: str, rows: list[dict]) -> None:
    """Print a compact summary table for one sweep."""
    print(f"\n{'=' * 70}")
    print(f"  {name}")
    print(f"{'=' * 70}")

    # Detect which extra columns exist
    has_benefit = any("evt_benefit_after" in r for r in rows)
    has_lvo = any("lvo_suspected" in r for r in rows)

    if has_benefit:
        print(f"  {'Value':>8}  {'Recommendation':>20}  {'EVT benefit':>12}  {'Reduction%':>11}")
        print(f"  {'-' * 8}  {'-' * 20}  {'-' * 12}  {'-' * 11}")
        for r in rows:
            print(
                f"  {r['value']:>8}  {r['recommendation']:>20}"
                f"  {r.get('evt_benefit_after', ''):>12}"
                f"  {r.get('benefit_reduction_pct', ''):>11}"
            )
    elif has_lvo:
        print(f"  {'Value':>8}  {'Urgency':>12}  {'Conf':>6}" f"  {'LVO?':>5}  {'LVO prob':>9}")
        print(f"  {'-' * 8}  {'-' * 12}  {'-' * 6}  {'-' * 5}  {'-' * 9}")
        for r in rows:
            lvo = "yes" if r.get("lvo_suspected") else "no"
            print(
                f"  {r['value']:>8}  {r['recommendation']:>12}  {r['confidence']:>6}"
                f"  {lvo:>5}  {r.get('lvo_probability', ''):>9}"
            )
    else:
        print(f"  {'Value':>8}  {'Recommendation':>16}  {'Conf':>6}" f"  {'tPA':>5}  {'EVT':>5}")
        print(f"  {'-' * 8}  {'-' * 16}  {'-' * 6}  {'-' * 5}  {'-' * 5}")
        for r in rows:
            tpa = "yes" if r.get("tpa_eligible") else "no"
            evt = "yes" if r.get("evt_eligible") else "no"
            print(
                f"  {r['value']:>8}  {r['recommendation']:>16}  {r['confidence']:>6}"
                f"  {tpa:>5}  {evt:>5}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sensitivity analysis")
    parser.add_argument("--csv", type=str, default="", help="Write results to CSV")
    parser.add_argument(
        "--sweep",
        type=str,
        default="",
        help=f"Run only this sweep (options: {', '.join(ALL_SWEEPS)})",
    )
    args = parser.parse_args()

    decision_engine = DecisionEngine()
    transfer_engine = TransferEngine()
    triage_engine = TriageEngine()

    engine_map = {
        "time_hours": decision_engine,
        "nihss": decision_engine,
        "sbp_mmhg": decision_engine,
        "lvo_probability": decision_engine,
        "aspects": decision_engine,
        "transfer_minutes": transfer_engine,
        "race_score": triage_engine,
        "lams_score": triage_engine,
    }

    sweeps_to_run = [args.sweep] if args.sweep else list(ALL_SWEEPS)
    all_rows: list[dict] = []

    for name in sweeps_to_run:
        if name not in ALL_SWEEPS:
            print(f"Unknown sweep: {name}", file=sys.stderr)
            continue
        rows = ALL_SWEEPS[name](engine_map[name])
        all_rows.extend(rows)
        _print_sweep(name, rows)

    print(f"\nTotal sweep points: {len(all_rows)}")

    if args.csv and all_rows:
        fieldnames = [
            "sweep",
            "value",
            "recommendation",
            "confidence",
            "tpa_eligible",
            "evt_eligible",
            "evt_benefit_after",
            "benefit_reduction_pct",
            "lvo_suspected",
            "lvo_probability",
        ]
        outpath = Path(args.csv)
        outpath.parent.mkdir(parents=True, exist_ok=True)
        with open(outpath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
        print(f"Wrote {len(all_rows)} rows to {outpath}")


if __name__ == "__main__":
    main()
