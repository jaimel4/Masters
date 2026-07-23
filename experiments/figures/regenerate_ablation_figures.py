#!/usr/bin/env python3
"""Regenerate the ablation figures (fig:8.1 agreement, fig:8.2 recommendation shift).

Computes the recommendation distributions and agreement rates directly from the
current decision-engine code and 163-case set (133 decision + 30 transfer), so the
figures always match the ablation numbers reported in Chapter 8. Previously these
PDFs had no committed generating script.

Run:  source .venv/bin/activate && python experiments/figures/regenerate_ablation_figures.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.cases.scenarios.decision_cases import build_decision_case_set  # noqa: E402
from experiments.cases.scenarios.transfer_cases import build_transfer_case_set  # noqa: E402
from experiments.run_ablations import ABLATIONS  # noqa: E402
from stroke_engine.decision import evaluate_case  # noqa: E402

REC_ORDER = ["bridging", "evt_only", "tpa_only", "conservative"]
REC_LABELS = {
    "bridging": "Bridging",
    "evt_only": "EVT only",
    "tpa_only": "tPA only",
    "conservative": "Conservative",
}
# Colour-blind-safe palette
COLOURS = {"full": "#0072B2", "ablated": "#D55E00"}
ABLATION_LABELS = {"no_doac": "No DOAC", "no_wake_up": "No wake-up", "no_ml": "No ML/LVO"}

OUT_DIRS = [Path("thesis/figures"), Path("experiments/figures")]


def _cases():
    cases = []
    for item in list(build_decision_case_set()) + list(build_transfer_case_set()):
        cases.append(item[1] if isinstance(item, tuple) else item)
    return cases


def compute():
    cases = _cases()
    full = Counter()
    ablated = {name: Counter() for name in ABLATIONS}
    agree = {name: 0 for name in ABLATIONS}
    for case in cases:
        rec_full = evaluate_case(case).recommendation.value
        full[rec_full] += 1
        for name, fn in ABLATIONS.items():
            rec_ab = evaluate_case(fn(case)).recommendation.value
            ablated[name][rec_ab] += 1
            if rec_ab == rec_full:
                agree[name] += 1
    n = len(cases)
    return n, full, ablated, agree


def save(fig, stem):
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_agreement(n, agree):
    names = ["no_doac", "no_wake_up", "no_ml"]
    rates = [100.0 * agree[k] / n for k in names]
    disagree = [100.0 - r for r in rates]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x, rates, color=COLOURS["full"], label="Agreement")
    ax.bar(x, disagree, bottom=rates, color=COLOURS["ablated"], label="Disagreement")
    for i, (r, d) in enumerate(zip(rates, disagree)):
        ax.text(i, r + d + 1.5, f"{d:.1f}%\nchanged", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels([ABLATION_LABELS[k] for k in names])
    ax.set_ylabel("Percentage of 163 cases")
    ax.set_ylim(0, 112)
    ax.set_title("Ablation agreement with the full engine")
    ax.legend(loc="lower left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "ablation_agreement")


def fig_shift(full, ablated):
    ab = ablated["no_ml"]
    full_vals = [full.get(r, 0) for r in REC_ORDER]
    ab_vals = [ab.get(r, 0) for r in REC_ORDER]
    x = range(len(REC_ORDER))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - w / 2 for i in x], full_vals, w, color=COLOURS["full"], label="Full engine")
    ax.bar([i + w / 2 for i in x], ab_vals, w, color=COLOURS["ablated"], label="ML/LVO removed")
    for i, (fv, av) in enumerate(zip(full_vals, ab_vals)):
        ax.text(i - w / 2, fv + 1, str(fv), ha="center", va="bottom", fontsize=9)
        ax.text(i + w / 2, av + 1, str(av), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels([REC_LABELS[r] for r in REC_ORDER])
    ax.set_ylabel("Number of cases (of 163)")
    ax.set_title("Recommendation distribution: full engine vs ML/LVO ablation")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "ablation_recommendation_shift")


def main():
    n, full, ablated, agree = compute()
    print(f"N={n}  full={dict(full)}")
    print(f"no_ml ablated={dict(ablated['no_ml'])}")
    print({k: f"{100 * agree[k] / n:.1f}% agree" for k in agree})
    fig_agreement(n, agree)
    fig_shift(full, ablated)
    print("Wrote ablation_agreement.pdf and ablation_recommendation_shift.pdf")


if __name__ == "__main__":
    main()
