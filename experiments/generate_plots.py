#!/usr/bin/env python3
"""Generate Chapter 5 plots from Phase 3 results."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 11})

RESULTS = Path(__file__).parent / "results"
FIGURES = Path(__file__).parent / "figures"

REC_COLORS = {
    "evt_only": "#1f77b4",
    "tpa_only": "#ff7f0e",
    "conservative": "#7f7f7f",
    "bridging": "#2ca02c",
    "defer": "#d62728",
    "treat_and_transfer": "#1f77b4",
    "treat_in_place": "#2ca02c",
    "not_indicated": "#7f7f7f",
}
AGR_COLORS = {
    "true_positive": "#2ca02c",
    "true_negative": "#1f77b4",
    "false_positive": "#ff7f0e",
    "false_negative": "#d62728",
}


def _read_csv(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def plot_ablation_agreement(rows):
    ablations = {
        "no_doac": "DOAC Logic",
        "no_wake_up": "Wake-up/Unknown Onset",
        "no_ml": "ML/LVO Input",
    }
    pcts = {}
    for key, label in ablations.items():
        agree = sum(1 for r in rows if r[f"agree_{key}"] == "True")
        pcts[label] = 100.0 * agree / len(rows)

    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(pcts.keys())
    vals = list(pcts.values())
    colors = ["#2ca02c" if v > 95 else "#ff7f0e" if v > 50 else "#d62728" for v in vals]
    bars = ax.barh(labels, vals, color=colors, edgecolor="white", height=0.5)
    ax.axvline(100, color="black", linestyle="--", alpha=0.3)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Agreement with Full Engine (%)")
    ax.set_title("Ablation Study: Component Impact on Recommendations", fontsize=13)
    for bar, v in zip(bars, vals, strict=False):
        ax.text(v + 1, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES / "ablation_agreement.pdf", dpi=150)
    plt.close(fig)
    print("  Saved ablation_agreement.pdf")


def plot_ablation_shift(rows):
    recs_full = Counter(r["rec_full"] for r in rows)
    recs_noml = Counter(r["rec_no_ml"] for r in rows)
    cats = ["evt_only", "tpa_only", "conservative"]
    x = np.arange(len(cats))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, [recs_full.get(c, 0) for c in cats], w, label="Full Engine", color="#1f77b4")
    ax.bar(
        x + w / 2, [recs_noml.get(c, 0) for c in cats], w, label="Without ML/LVO", color="#ff7f0e"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["EVT Only", "tPA Only", "Conservative"])
    ax.set_ylabel("Number of Cases")
    ax.set_title("Recommendation Shift: ML/LVO Ablation", fontsize=13)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES / "ablation_recommendation_shift.pdf", dpi=150)
    plt.close(fig)
    print("  Saved ablation_recommendation_shift.pdf")


def plot_sensitivity_time(rows):
    data = [(float(r["value"]), r["recommendation"]) for r in rows if r["sweep"] == "time_hours"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for rec in ["tpa_only", "evt_only", "conservative"]:
        pts = [(v, rec) for v, r in data if r == rec]
        if pts:
            ax.scatter(
                [p[0] for p in pts],
                [1 if rec == "evt_only" else (2 if rec == "tpa_only" else 0) for _ in pts],
                color=REC_COLORS[rec],
                s=60,
                label=rec.replace("_", " ").title(),
                zorder=3,
            )
    ax.axvline(4.5, color="red", linestyle="--", alpha=0.6, label="tPA cutoff (4.5h)")
    ax.axvline(24, color="purple", linestyle="--", alpha=0.6, label="EVT cutoff (24h)")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Conservative", "EVT Only", "tPA Only"])
    ax.set_xlabel("Hours Since Onset")
    ax.set_title("Time Sensitivity: Treatment Recommendation vs. Onset Time", fontsize=13)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES / "sensitivity_time.pdf", dpi=150)
    plt.close(fig)
    print("  Saved sensitivity_time.pdf")


def plot_sensitivity_lvo(rows):
    data = [
        (float(r["value"]), r["recommendation"]) for r in rows if r["sweep"] == "lvo_probability"
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    for rec in ["tpa_only", "evt_only"]:
        pts = [v for v, r in data if r == rec]
        y = 1 if rec == "evt_only" else 0
        if pts:
            ax.scatter(
                pts,
                [y] * len(pts),
                color=REC_COLORS[rec],
                s=60,
                label=rec.replace("_", " ").title(),
                zorder=3,
            )
    ax.axvline(0.5, color="red", linestyle="--", alpha=0.6, label="LVO detection threshold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["tPA Only", "EVT Only"])
    ax.set_xlabel("LVO Probability")
    ax.set_title("LVO Probability Sensitivity: Treatment Recommendation", fontsize=13)
    ax.legend(loc="center right", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES / "sensitivity_lvo.pdf", dpi=150)
    plt.close(fig)
    print("  Saved sensitivity_lvo.pdf")


def plot_sensitivity_transfer(rows):
    data = [
        (float(r["value"]), float(r["evt_benefit_after"]))
        for r in rows
        if r["sweep"] == "transfer_minutes"
    ]
    xs, ys = zip(*data, strict=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between([0, 30], 0, 0.15, alpha=0.15, color="green", label="Transfer recommended")
    ax.fill_between([45, 300], 0, 0.15, alpha=0.10, color="gray", label="Not indicated")
    ax.plot(xs, ys, "o-", color="#1f77b4", markersize=5, linewidth=2, label="EVT benefit")
    ax.axhline(0.10, color="red", linestyle="--", alpha=0.6, label="Benefit threshold (0.10)")
    ax.set_xlabel("Transfer Time (minutes)")
    ax.set_ylabel("Expected EVT Benefit After Transfer")
    ax.set_title("Transfer Time Sensitivity: EVT Benefit Decay", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_xlim(-5, 305)
    ax.set_ylim(0, 0.14)
    plt.tight_layout()
    fig.savefig(FIGURES / "sensitivity_transfer.pdf", dpi=150)
    plt.close(fig)
    print("  Saved sensitivity_transfer.pdf")


def plot_agreement_confusion(rows):
    tp = sum(1 for r in rows if r["evt_agreement"] == "true_positive")
    tn = sum(1 for r in rows if r["evt_agreement"] == "true_negative")
    fp = sum(1 for r in rows if r["evt_agreement"] == "false_positive")
    fn = sum(1 for r in rows if r["evt_agreement"] == "false_negative")
    total = len(rows)
    mat = np.array([[tp, fp], [fn, tn]])
    labels = np.array(
        [
            [f"TP\n{tp}\n({100*tp/total:.0f}%)", f"FP\n{fp}\n({100*fp/total:.0f}%)"],
            [f"FN\n{fn}\n({100*fn/total:.0f}%)", f"TN\n{tn}\n({100*tn/total:.0f}%)"],
        ]
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        mat,
        annot=labels,
        fmt="",
        cmap="YlOrRd_r",
        cbar=False,
        ax=ax,
        xticklabels=["Engine: EVT", "Engine: No EVT"],
        yticklabels=["Triage:\nLVO suspected", "Triage:\nNo LVO"],
        linewidths=2,
        linecolor="white",
    )
    ax.set_title("Triage vs. Full Engine Agreement", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES / "agreement_confusion.pdf", dpi=150)
    plt.close(fig)
    print("  Saved agreement_confusion.pdf")


def plot_agreement_by_race(rows):
    scores = sorted({int(r["race_score"]) for r in rows})
    cats = ["true_positive", "true_negative", "false_positive", "false_negative"]
    cat_labels = ["True Positive", "True Negative", "False Positive", "False Negative"]
    data = {c: [] for c in cats}
    for s in scores:
        subset = [r for r in rows if int(r["race_score"]) == s]
        n = len(subset)
        for c in cats:
            data[c].append(sum(1 for r in subset if r["evt_agreement"] == c) / n if n else 0)
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(scores))
    for c, cl in zip(cats, cat_labels, strict=False):
        vals = np.array(data[c])
        ax.bar(scores, vals, bottom=bottom, label=cl, color=AGR_COLORS[c], width=0.7)
        bottom += vals
    ax.set_xticks(scores)
    ax.set_xlabel("RACE Score")
    ax.set_ylabel("Proportion")
    ax.set_title("Agreement by RACE Score", fontsize=13)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES / "agreement_by_race.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved agreement_by_race.pdf")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    abl = _read_csv("ablation_full.csv")
    sens = _read_csv("sensitivity.csv")
    agr = _read_csv("agreement.csv")
    print(
        f"Generating Chapter 5 plots ({len(abl)} ablation, {len(sens)} sensitivity, {len(agr)} agreement rows)"
    )
    plot_ablation_agreement(abl)
    plot_ablation_shift(abl)
    plot_sensitivity_time(sens)
    plot_sensitivity_lvo(sens)
    plot_sensitivity_transfer(sens)
    plot_agreement_confusion(agr)
    plot_agreement_by_race(agr)
    print(f"Done — 7 figures saved to {FIGURES}/")


if __name__ == "__main__":
    main()
