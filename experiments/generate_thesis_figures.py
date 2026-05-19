#!/usr/bin/env python3
"""
Generate four publication-quality thesis figures for Chapter 6 (Domain Adaptation)
and Chapter 7 (Federated Learning / Uncertainty Quantification).

Figures produced:
  1. thesis/figures/da_comparison.pdf
     Horizontal bar chart of CQ500 study-level AUROC per DA method.
     Caption (LaTeX): CQ500 study-level AUROC for each domain adaptation method
     evaluated against DenseNet-121 baseline (dashed line = 0.832).
     CORAL is the only method to exceed the baseline.

  2. thesis/figures/fl_convergence.pdf
     FedAvg validation AUROC over 5 communication rounds with centralised
     model 95% confidence interval band.
     Caption (LaTeX): FedAvg training convergence on RSNA validation set over
     five communication rounds. The shaded band denotes the 95% CI of the
     centralised DenseNet-121 model [0.974, 0.976].

  3. thesis/figures/selective_prediction.pdf
     Coverage--accuracy / coverage--sensitivity trade-off curve from MC Dropout
     selective prediction.
     Caption (LaTeX): Selective prediction risk--coverage trade-off.
     Retaining the 80% of cases with highest model confidence yields accuracy
     and sensitivity above 0.99 (annotated operating point).

  4. thesis/figures/confidence_tiers.pdf
     Flowchart of the three-tier recommendation stability routing scheme.
     Caption (LaTeX): Confidence-tier routing based on MC Dropout recommendation
     stability.  Cases are routed to auto-triage, clinician review, or specialist
     referral according to stability thresholds 0.95 and 0.80.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "pdf.fonttype": 42,  # embed fonts for LaTeX compatibility
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Colourblind-friendly palette (Paul Tol bright)
TEAL = "#4477AA"  # baseline / neutral
GREEN = "#228833"  # positive / improvement
AMBER = "#CCBB44"  # neutral / caution
RED = "#EE6677"  # below baseline / concern
GREY = "#AAAAAA"  # reference / shade

FIGURES_DIR = Path("/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/thesis/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1: DA AUROC comparison
# ---------------------------------------------------------------------------
def fig_da_comparison() -> Path:
    """Horizontal bar chart: CQ500 AUROC by domain-adaptation method."""

    # Data — ordered top-to-bottom as specified
    methods = [
        "CORAL",
        "Baseline",
        "TENT",
        "CoTTA",
        "DANN",
        "SHOT",
        "Finetune $N$=100",
        "Finetune $N$=50",
        "Finetune $N$=10",
    ]
    aurocs = [0.842, 0.832, 0.832, 0.832, 0.822, 0.795, 0.795, 0.767, 0.742]
    baseline = 0.832

    # Colours: green for improvement, teal for tied baseline, red for below
    bar_colours = []
    for a in aurocs:
        if a > baseline:
            bar_colours.append(GREEN)
        elif a == baseline:
            bar_colours.append(TEAL)
        else:
            bar_colours.append(RED)

    fig, ax = plt.subplots(figsize=(6, 4))

    y_pos = np.arange(len(methods))
    bars = ax.barh(
        y_pos,
        aurocs,
        color=bar_colours,
        edgecolor="white",
        linewidth=0.6,
        height=0.65,
    )

    # Baseline dashed vertical line
    ax.axvline(
        baseline,
        color=GREY,
        linestyle="--",
        linewidth=1.2,
        zorder=0,
        label=f"Baseline ({baseline:.3f})",
    )

    # Value labels at end of each bar
    for bar, val in zip(bars, aurocs, strict=False):
        offset = 0.001
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8,
            color="#333333",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods)
    ax.invert_yaxis()  # CORAL at the top

    ax.set_xlabel("CQ500 Study-Level AUROC")
    ax.set_xlim(0.72, 0.875)
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.005))

    # Legend patches
    legend_handles = [
        mpatches.Patch(facecolor=GREEN, label="Above baseline"),
        mpatches.Patch(facecolor=TEAL, label="Tied with baseline"),
        mpatches.Patch(facecolor=RED, label="Below baseline"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", framealpha=0.9)

    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    plt.tight_layout()
    out = FIGURES_DIR / "da_comparison.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 2: FL convergence curve
# ---------------------------------------------------------------------------
def fig_fl_convergence() -> Path:
    """Line plot: FedAvg AUROC over communication rounds + centralised CI band."""

    rounds = [1, 2, 3, 4, 5]
    aurocs = [0.9767, 0.9774, 0.9776, 0.9776, 0.9770]
    ci_low = 0.974
    ci_high = 0.976

    fig, ax = plt.subplots(figsize=(5, 3.5))

    # CI band first (behind line)
    ax.axhspan(
        ci_low,
        ci_high,
        alpha=0.18,
        color=TEAL,
        label="Centralised model 95% CI",
        zorder=1,
    )

    # Convergence line
    ax.plot(
        rounds,
        aurocs,
        "o-",
        color=GREEN,
        linewidth=1.8,
        markersize=5,
        markerfacecolor="white",
        markeredgewidth=1.5,
        label="FedAvg (5 clients)",
        zorder=3,
    )

    # Annotate best round
    best_idx = int(np.argmax(aurocs))
    ax.annotate(
        f"Round {rounds[best_idx]}: {aurocs[best_idx]:.4f}",
        xy=(rounds[best_idx], aurocs[best_idx]),
        xytext=(rounds[best_idx] + 0.25, aurocs[best_idx] - 0.0008),
        fontsize=8,
        arrowprops={"arrowstyle": "-|>", "color": "#444444", "lw": 0.8},
        color="#444444",
    )

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("RSNA Validation AUROC")
    ax.set_xticks(rounds)
    ax.set_xlim(0.6, 5.6)

    # Y-axis: narrow range to show variation clearly
    y_pad = 0.0015
    ax.set_ylim(min(ci_low, min(aurocs)) - y_pad, max(ci_high, max(aurocs)) + y_pad)
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.0005))

    ax.legend(loc="lower right", framealpha=0.9)
    plt.tight_layout()
    out = FIGURES_DIR / "fl_convergence.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 3: Selective prediction coverage--accuracy curve
# ---------------------------------------------------------------------------
def fig_selective_prediction() -> Path:
    """Coverage vs accuracy and sensitivity curves with clinical operating point."""

    coverage = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    accuracy = [0.948, 0.968, 0.991, 0.993, 0.995, 0.997]
    sensitivity = [0.948, 0.968, 0.989, 0.993, None, None]  # available only up to 0.7

    # For plotting, only draw sensitivity where defined
    cov_sens = [c for c, s in zip(coverage, sensitivity, strict=False) if s is not None]
    sens_vals = [s for s in sensitivity if s is not None]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    ax.plot(
        coverage,
        accuracy,
        "o-",
        color=GREEN,
        linewidth=1.8,
        markersize=5,
        markerfacecolor="white",
        markeredgewidth=1.5,
        label="Accuracy",
        zorder=3,
    )
    ax.plot(
        cov_sens,
        sens_vals,
        "s--",
        color=TEAL,
        linewidth=1.6,
        markersize=5,
        markerfacecolor="white",
        markeredgewidth=1.5,
        label="Sensitivity",
        zorder=3,
    )

    # Clinical operating point annotation at 80% coverage
    op_cov = 0.8
    op_acc = 0.991
    ax.axvline(op_cov, color=AMBER, linestyle=":", linewidth=1.2, zorder=1)
    ax.annotate(
        "Clinical\noperating\npoint",
        xy=(op_cov, op_acc),
        xytext=(op_cov + 0.05, op_acc - 0.018),
        fontsize=8,
        color="#555500",
        ha="left",
        arrowprops={"arrowstyle": "-|>", "color": AMBER, "lw": 0.9},
    )

    ax.set_xlabel("Coverage (fraction of cases retained)")
    ax.set_ylabel("Performance")
    ax.set_xlim(0.45, 1.05)
    ax.set_ylim(0.93, 1.01)
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.025))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.005))

    # Invert x so "full coverage" is on the left, "highly selective" on the right
    ax.invert_xaxis()

    ax.legend(loc="lower left", framealpha=0.9)
    plt.tight_layout()
    out = FIGURES_DIR / "selective_prediction.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 4: Confidence tier routing diagram
# ---------------------------------------------------------------------------
def fig_confidence_tiers() -> Path:
    """Matplotlib patch/arrow flowchart for three-tier recommendation routing."""

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    # -----------------------------------------------------------------------
    # Helper utilities
    # -----------------------------------------------------------------------
    def rounded_box(cx, cy, w, h, colour, text, fontsize=8.5, text_colour="white"):
        """Draw a rounded rectangle box with centred text."""
        fancy = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.08",
            facecolor=colour,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.add_patch(fancy)
        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_colour,
            zorder=4,
            linespacing=1.3,
        )

    def arrow(x1, y1, x2, y2, label="", label_side="top"):
        """Draw a thin arrow and optional label."""
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#555555",
                "lw": 0.9,
                "connectionstyle": "arc3,rad=0.0",
            },
            zorder=2,
        )
        if label:
            mx = (x1 + x2) / 2
            my = (y1 + y2) / 2
            offset = 0.18 if label_side == "top" else -0.18
            ax.text(
                mx,
                my + offset,
                label,
                ha="center",
                va="center",
                fontsize=7.5,
                color="#333333",
                zorder=5,
            )

    # -----------------------------------------------------------------------
    # Node layout  (x, y)
    # Input box
    rounded_box(
        5,
        4.2,
        3.5,
        0.7,
        "#555555",
        "MC Propagation ($N$=500)\nRecommendation Stability",
        fontsize=8,
        text_colour="white",
    )

    # Diamond-shaped decision node — approximate with a rotated square patch
    diamond = mpatches.FancyBboxPatch(
        (4.35, 2.65),
        1.3,
        0.7,
        boxstyle="round,pad=0.05",
        facecolor="#DDDDDD",
        edgecolor="#777777",
        linewidth=0.8,
        zorder=3,
    )
    ax.add_patch(diamond)
    ax.text(5, 3.0, "Stability?", ha="center", va="center", fontsize=8.5, color="#333333", zorder=4)

    # Arrow: input → decision
    arrow(5, 3.85, 5, 3.35)

    # Three outcome boxes
    # High stability (green)
    rounded_box(1.5, 1.5, 2.6, 0.75, GREEN, "Auto-triage\n(no clinician gate)", text_colour="white")

    # Mid stability (amber)
    rounded_box(
        5, 1.5, 2.6, 0.75, AMBER, "Clinician Review\n(flagged alert)", text_colour="#333300"
    )

    # Low stability (red)
    rounded_box(
        8.5, 1.5, 2.6, 0.75, RED, "Specialist Referral\n(urgent escalation)", text_colour="white"
    )

    # Arrows from decision to outcomes
    arrow(4.5, 2.65, 2.4, 1.88, label=r"$\geq 0.95$", label_side="top")
    arrow(5, 2.65, 5, 1.88, label="0.80–0.95", label_side="top")
    arrow(5.5, 2.65, 7.6, 1.88, label="$< 0.80$", label_side="top")

    # Threshold range labels under boxes
    ax.text(1.5, 0.95, "High confidence", ha="center", fontsize=7.5, color=GREEN)
    ax.text(5.0, 0.95, "Moderate confidence", ha="center", fontsize=7.5, color="#887700")
    ax.text(8.5, 0.95, "Low confidence", ha="center", fontsize=7.5, color=RED)

    plt.tight_layout()
    out = FIGURES_DIR / "confidence_tiers.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Generating thesis figures...")
    outputs = []
    outputs.append(fig_da_comparison())
    outputs.append(fig_fl_convergence())
    outputs.append(fig_selective_prediction())
    outputs.append(fig_confidence_tiers())

    print("\nDone. Files written:")
    for p in outputs:
        size_kb = p.stat().st_size // 1024
        print(f"  {p}  ({size_kb} KB)")
