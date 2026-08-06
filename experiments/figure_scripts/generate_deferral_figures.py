#!/usr/bin/env python3
"""
Generate figures for the SACAIR 2026 selective-deferral paper from
experiments/results/deferral/. All figures are designed to remain legible
in greyscale print (grey shades + hatching + line styles, no hue-dependent
encodings).

Usage (from project root):
  python experiments/figure_scripts/generate_deferral_figures.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = _PROJECT_ROOT / "experiments" / "results" / "deferral"
OUT = _PROJECT_ROOT / "papers" / "sacair2026" / "figures"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)

TIER_ORDER = ["auto_triage", "clinician_review", "specialist_referral"]
TIER_LABELS = ["Autonomous triage", "Clinician review", "Specialist referral"]
TIER_GREYS = ["#d9d9d9", "#969696", "#2b2b2b"]
TIER_HATCH = ["", "//", ""]

CATEGORY_LABELS = {
    "time_window": "Time window",
    "contraindications": "Contraindications",
    "doac": "DOAC anticoagulation",
    "wake_up": "Wake-up/unknown onset",
    "lvo_imaging": "LVO and imaging",
    "nihss_severity": "NIHSS severity",
    "borderline": "Borderline values",
    "missing_data": "Missing data",
    "demographics": "Demographics",
    "target_outcomes": "Target outcomes",
    "egfr": "eGFR/contrast",
    "posterior_circulation": "Posterior circulation",
    "transfer": "Transfer",
}


def load_per_case() -> list[dict]:
    with open(RESULTS / "deferral_per_case.csv") as f:
        return list(csv.DictReader(f))


def load_sweeps() -> list[dict]:
    with open(RESULTS / "deferral_boundary_sweeps.csv") as f:
        return list(csv.DictReader(f))


def fig_boundary_sweeps(sweeps: list[dict]) -> None:
    """Three-panel figure: stability vs onset time, LVO probability and SBP."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.3))

    time_rows = [r for r in sweeps if r["sweep"] == "time_hours"]
    t = [float(r["value"]) for r in time_rows]
    st = [float(r["stability"]) for r in time_rows]
    ax1.plot(t, st, color="black", lw=1.2, marker="o", ms=2.5)
    for boundary, label in [(4.5, "tPA window\n4.5 h"), (24.0, "EVT window\n24 h")]:
        ax1.axvline(boundary, color="#888888", ls="--", lw=0.9)
        ax1.annotate(
            label,
            xy=(boundary, 0.36),
            xytext=(boundary + 0.6, 0.36),
            fontsize=7.5,
            color="#444444",
        )
    ax1.axvline(1.5, color="#888888", ls=":", lw=0.9)
    ax1.annotate(
        "tPA$\\to$EVT\n1.5 h", xy=(1.5, 0.52), xytext=(2.0, 0.50), fontsize=7.5, color="#444444"
    )
    ax1.set_xlabel("Time since onset (h)")
    ax1.set_ylabel("Recommendation stability")
    ax1.set_ylim(0.3, 1.03)
    ax1.set_title("(a) Onset-time sweep", fontsize=9)

    lvo_rows = [r for r in sweeps if r["sweep"] == "lvo_probability"]
    p = [float(r["value"]) for r in lvo_rows]
    st = [float(r["stability"]) for r in lvo_rows]
    ax2.plot(p, st, color="black", lw=1.2, marker="s", ms=2.5)
    ax2.axvline(0.5, color="#888888", ls="--", lw=0.9)
    ax2.annotate(
        "LVO decision\nthreshold 0.5",
        xy=(0.5, 0.56),
        xytext=(0.56, 0.54),
        fontsize=7.5,
        color="#444444",
    )
    ax2.set_xlabel("LVO probability (model output)")
    ax2.set_ylabel("Recommendation stability")
    ax2.set_ylim(0.3, 1.03)
    ax2.set_title("(b) LVO-probability sweep", fontsize=9)

    # (c) SBP, with and without a measurement-error model
    import json

    sbp = json.loads((RESULTS / "supplementary.json").read_text())["sbp_sweep"]
    for key, style, lab in [
        ("without_sbp_noise", dict(ls="--", color="#999999"), "no BP noise"),
        ("with_sbp_noise", dict(ls="-", color="black"), "with BP noise"),
    ]:
        pts = sbp[key]["points"]
        ax3.plot(
            [p["sbp"] for p in pts],
            [p["stability"] for p in pts],
            lw=1.2,
            ms=2.5,
            marker=".",
            **style,
            label=lab,
        )
    ax3.axvline(185, color="#888888", ls=":", lw=0.9)
    ax3.annotate("185 mmHg", xy=(185, 0.36), xytext=(187, 0.36), fontsize=7.5, color="#444444")
    ax3.set_xlabel("Systolic BP (mmHg)")
    ax3.set_ylabel("Recommendation stability")
    ax3.set_ylim(0.3, 1.03)
    ax3.set_title("(c) Blood-pressure sweep", fontsize=9)
    ax3.legend(fontsize=6.5, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT / "boundary_stability.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_category_stability(rows: list[dict]) -> None:
    """Per-category stability strip plot with mean markers, sorted by mean."""
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(float(r["stability"]))
    cats = sorted(by_cat, key=lambda c: sum(by_cat[c]) / len(by_cat[c]))

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for i, cat in enumerate(cats):
        vals = by_cat[cat]
        ax.scatter(
            vals,
            [i] * len(vals),
            s=14,
            facecolors="none",
            edgecolors="#666666",
            linewidths=0.8,
            zorder=2,
        )
        mean = sum(vals) / len(vals)
        ax.scatter([mean], [i], s=48, marker="D", color="black", zorder=3)
    ax.axvline(0.95, color="#888888", ls=":", lw=0.9)
    ax.axvline(0.80, color="#888888", ls="--", lw=0.9)
    ax.annotate(
        "review\nthreshold", xy=(0.80, len(cats) - 0.4), fontsize=7, color="#444444", ha="right"
    )
    ax.annotate(
        "auto\nthreshold", xy=(0.95, len(cats) - 0.4), fontsize=7, color="#444444", ha="right"
    )
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([CATEGORY_LABELS[c] for c in cats], fontsize=8)
    ax.set_xlabel("Recommendation stability (open: cases; diamond: category mean)")
    ax.set_xlim(0.3, 1.02)
    fig.tight_layout()
    fig.savefig(OUT / "category_stability.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_tier_routing(rows: list[dict]) -> None:
    """Stacked horizontal bars: tier proportions per category."""
    by_cat = defaultdict(lambda: dict.fromkeys(TIER_ORDER, 0))
    for r in rows:
        by_cat[r["category"]][r["tier"]] += 1
    cats = sorted(
        by_cat,
        key=lambda c: by_cat[c]["specialist_referral"] / sum(by_cat[c].values()),
    )

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    left = [0.0] * len(cats)
    for tier, label, grey, hatch in zip(
        TIER_ORDER, TIER_LABELS, TIER_GREYS, TIER_HATCH, strict=True
    ):
        fracs = [by_cat[c][tier] / sum(by_cat[c].values()) for c in cats]
        ax.barh(
            range(len(cats)),
            fracs,
            left=left,
            color=grey,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.5,
            label=label,
        )
        left = [base + f for base, f in zip(left, fracs, strict=True)]
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([CATEGORY_LABELS[c] for c in cats], fontsize=8)
    ax.set_xlabel("Proportion of cases")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "tier_routing.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_per_case()
    sweeps = load_sweeps()
    fig_boundary_sweeps(sweeps)
    fig_category_stability(rows)
    fig_tier_routing(rows)
    for name in ["boundary_stability.pdf", "category_stability.pdf", "tier_routing.pdf"]:
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
