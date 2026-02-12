#!/usr/bin/env python3
"""
Triage vs. full engine agreement comparison.

Creates paired cases (TriageCase + StrokeCase for the same patient),
runs both engines, and compares routing decisions.

Agreement metric: does the triage engine's LVO/routing decision match
the full engine's EVT eligibility?

Usage:
  python experiments/run_agreement.py
  python experiments/run_agreement.py --csv experiments/results/agreement.csv
"""

import argparse
import csv
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.builders import (  # noqa: E402
    race_scores,
    stroke_case,
    time_ago,
    triage_case,
)
from stroke_engine.core.models import (  # noqa: E402
    CenterType,
    StrokeCase,
    TreatmentRecommendation,
    TriageCase,
)
from stroke_engine.decision.engine import DecisionEngine  # noqa: E402
from stroke_engine.decision.triage import TriageEngine  # noqa: E402

CasePair = tuple[str, TriageCase, StrokeCase]

# Maps RACE total → approximate NIHSS (rough clinical correlation)
_RACE_TO_NIHSS = {0: 2, 1: 4, 2: 6, 3: 8, 4: 10, 5: 12, 6: 14, 7: 16, 8: 20, 9: 25}

EVT_RECS = {
    TreatmentRecommendation.EVT_ONLY,
    TreatmentRecommendation.BRIDGING,
}


def _paired(
    label: str,
    race_total: int,
    lvo_prob: float,
    lvo_detected: bool,
    onset_hours: float = 2,
    sbp: int = 160,
    aspects: int = 8,
    ich: bool = False,
    center: CenterType = CenterType.PRIMARY,
    **stroke_overrides,
) -> CasePair:
    """Build a TriageCase + StrokeCase pair for the same patient."""
    # RACE components that sum to race_total
    combos = [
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
    fp, am, lm, gd, aa = combos[min(race_total, 9)]
    nihss = _RACE_TO_NIHSS.get(race_total, 10)
    onset = time_ago(hours=onset_hours)

    tc = triage_case(
        race=race_scores(fp=fp, am=am, lm=lm, gd=gd, aa=aa),
        symptom_onset=onset,
        sbp_mmhg=sbp,
        dbp_mmhg=90,
    )
    sc = stroke_case(
        symptom_onset=onset,
        nihss=nihss,
        aspects=aspects,
        sbp_mmhg=sbp,
        lvo_probability=lvo_prob,
        lvo_detected=lvo_detected,
        ich_detected=ich,
        center_type=center,
        **stroke_overrides,
    )
    return (label, tc, sc)


def build_paired_cases() -> list[CasePair]:
    """Build ~40 paired cases spanning the clinical spectrum."""
    cases: list[CasePair] = []

    # --- True positives: high RACE + true LVO ---
    for rt in [5, 6, 7, 8, 9]:
        cases.append(_paired(f"tp_race{rt}_lvo", rt, 0.9, True))

    # Early presentation true positives
    cases.append(_paired("tp_race7_early_1h", 7, 0.9, True, onset_hours=1))
    cases.append(_paired("tp_race6_early_0.5h", 6, 0.85, True, onset_hours=0.5))

    # --- True negatives: low RACE + no LVO ---
    for rt in [0, 1, 2, 3]:
        cases.append(_paired(f"tn_race{rt}_no_lvo", rt, 0.15, False))

    # Late presentation true negatives
    cases.append(_paired("tn_race2_late_8h", 2, 0.1, False, onset_hours=8))
    cases.append(_paired("tn_race1_late_25h", 1, 0.1, False, onset_hours=25))

    # --- False positives: high RACE but no LVO on imaging ---
    for rt in [5, 6, 7]:
        cases.append(_paired(f"fp_race{rt}_no_lvo", rt, 0.2, False))

    cases.append(_paired("fp_race8_mimic", 8, 0.1, False, ich=True))

    # --- False negatives: low RACE but actual LVO ---
    for rt in [2, 3, 4]:
        cases.append(_paired(f"fn_race{rt}_lvo", rt, 0.85, True))

    cases.append(_paired("fn_race3_lvo_early", 3, 0.9, True, onset_hours=1))

    # --- Borderline RACE (4-5) with varying LVO ---
    cases.append(_paired("border_race4_lvo", 4, 0.8, True))
    cases.append(_paired("border_race4_no_lvo", 4, 0.2, False))
    cases.append(_paired("border_race5_lvo", 5, 0.85, True))
    cases.append(_paired("border_race5_no_lvo", 5, 0.15, False))

    # --- Contraindicated for tPA but EVT eligible ---
    cases.append(_paired("contra_sbp_race7_lvo", 7, 0.9, True, sbp=195))
    cases.append(_paired("contra_sbp_race2_no_lvo", 2, 0.1, False, sbp=195))

    # --- Low ASPECTS ---
    cases.append(_paired("low_aspects_race7_lvo", 7, 0.9, True, aspects=4))
    cases.append(_paired("good_aspects_race6_lvo", 6, 0.85, True, aspects=9))

    # --- Late presentation ---
    cases.append(_paired("late_race7_lvo_6h", 7, 0.85, True, onset_hours=6))
    cases.append(_paired("late_race6_lvo_12h", 6, 0.8, True, onset_hours=12))
    cases.append(_paired("late_race5_lvo_20h", 5, 0.8, True, onset_hours=20))
    cases.append(_paired("very_late_race7_30h", 7, 0.8, True, onset_hours=30))

    # --- ICH cases (triage can't detect, engine can) ---
    cases.append(_paired("ich_race6_detected", 6, 0.3, False, ich=True))
    cases.append(_paired("ich_race8_detected", 8, 0.1, False, ich=True))

    return cases


def run_agreement(
    pairs: list[CasePair],
    triage_eng: TriageEngine,
    decision_eng: DecisionEngine,
) -> list[dict]:
    """Run both engines on each pair, compute agreement."""
    rows: list[dict] = []

    for label, tc, sc in pairs:
        tr = triage_eng.evaluate(tc)
        dr = decision_eng.evaluate(sc)

        triage_evt = tr.lvo_suspected  # Triage says route to EVT centre
        engine_evt = dr.recommendation in EVT_RECS  # Engine says EVT needed

        if triage_evt and engine_evt:
            agreement = "true_positive"
        elif not triage_evt and not engine_evt:
            agreement = "true_negative"
        elif triage_evt and not engine_evt:
            agreement = "false_positive"
        else:
            agreement = "false_negative"

        rows.append(
            {
                "label": label,
                "race_score": tr.scale_score,
                "triage_urgency": tr.urgency.value,
                "triage_lvo": tr.lvo_suspected,
                "triage_lvo_prob": round(tr.lvo_probability, 3),
                "engine_rec": dr.recommendation.value,
                "engine_tpa": dr.tpa_eligibility.eligible if dr.tpa_eligibility else None,
                "engine_evt": dr.evt_eligibility.eligible if dr.evt_eligibility else None,
                "engine_conf": round(dr.confidence, 3),
                "evt_agreement": agreement,
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage vs engine agreement")
    parser.add_argument("--csv", type=str, default="", help="Write results to CSV")
    args = parser.parse_args()

    triage_eng = TriageEngine()
    decision_eng = DecisionEngine()
    pairs = build_paired_cases()
    rows = run_agreement(pairs, triage_eng, decision_eng)

    # Compute metrics
    tp = sum(1 for r in rows if r["evt_agreement"] == "true_positive")
    tn = sum(1 for r in rows if r["evt_agreement"] == "true_negative")
    fp = sum(1 for r in rows if r["evt_agreement"] == "false_positive")
    fn = sum(1 for r in rows if r["evt_agreement"] == "false_negative")
    total = len(rows)
    accuracy = (tp + tn) / total if total else 0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0
    ppv = tp / (tp + fp) if (tp + fp) else 0
    npv = tn / (tn + fn) if (tn + fn) else 0

    # Print results
    print(f"Triage vs. Full Engine Agreement ({total} paired cases)")
    print("=" * 60)
    print("\n  Confusion matrix (triage LVO routing vs engine EVT rec):")
    print("                        Engine: EVT    Engine: no EVT")
    print(f"  Triage: LVO suspected   TP={tp:3}         FP={fp:3}")
    print(f"  Triage: no LVO          FN={fn:3}         TN={tn:3}")
    print(f"\n  Accuracy:    {accuracy:.1%}  ({tp + tn}/{total})")
    print(f"  Sensitivity: {sensitivity:.1%}  (of true EVT cases, triage caught {tp}/{tp + fn})")
    print(f"  Specificity: {specificity:.1%}  (of non-EVT cases, triage correct {tn}/{tn + fp})")
    print(f"  PPV:         {ppv:.1%}  (when triage says LVO, engine agrees {tp}/{tp + fp})")
    print(f"  NPV:         {npv:.1%}  (when triage says no LVO, engine agrees {tn}/{tn + fn})")

    # Show disagreements
    disagree = [r for r in rows if r["evt_agreement"] in ("false_positive", "false_negative")]
    if disagree:
        print(f"\n  Disagreements ({len(disagree)}):")
        for r in disagree:
            direction = "OVER" if r["evt_agreement"] == "false_positive" else "UNDER"
            print(
                f"    {r['label']:35} {direction}-triage  "
                f"RACE={r['race_score']}  triage={r['triage_urgency']}  "
                f"engine={r['engine_rec']}"
            )

    if args.csv and rows:
        fieldnames = list(rows[0].keys())
        outpath = Path(args.csv)
        outpath.parent.mkdir(parents=True, exist_ok=True)
        with open(outpath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"\n  Wrote {len(rows)} rows to {outpath}")


if __name__ == "__main__":
    main()
