#!/usr/bin/env python3
"""
Tornado diagram: one-way sensitivity analysis for tPA expected utility.

Shows how net expected utility (EU treat - EU no-treat, in QALYs) changes
when each input parameter is swept from its lower to upper plausible bound,
with all other parameters held at their baseline values.

Output: thesis/figures/tornado_sensitivity.pdf

Figure caption (for thesis):
    One-way sensitivity analysis of the net expected utility of tPA treatment
    versus no treatment.  Each bar shows the range of net EU when a single
    parameter is varied across its plausible clinical range; all other
    parameters are held at their baseline values.  A positive value indicates
    treatment is favourable.  The vertical dashed line marks the baseline net
    EU (0.15 QALYs).  Parameters are ranked by total bar width (most
    influential at top).  ICH probability is the dominant driver: at the upper
    bound (0.15) the recommendation reverses sign, crossing the decision
    threshold.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

# ---------------------------------------------------------------------------
# Output path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = _PROJECT_ROOT / "thesis" / "figures" / "tornado_sensitivity.pdf"

# ---------------------------------------------------------------------------
# Sensitivity data
# ---------------------------------------------------------------------------
BASELINE_EU = 0.15

# Raw specification — sorted by total swing (widest bar at top) automatically
_PARAMS_RAW: list[dict] = [
    {
        "name": "ICH probability\n(0.01–0.15, base 0.05)",
        "low_eu": 0.25,  # low ICH prob → EU rises
        "high_eu": -0.05,  # high ICH prob → EU drops below zero
    },
    {
        "name": "Time to treatment\n(30–270 min, base 90)",
        "low_eu": 0.22,  # fast treatment → large benefit
        "high_eu": 0.05,  # late treatment → small benefit
    },
    {
        "name": "Treatment efficacy\n(OR 1.2–2.0, base 1.55)",
        "low_eu": 0.10,  # low efficacy
        "high_eu": 0.22,  # high efficacy
    },
    {
        "name": "NIHSS score\n(4–25, base 12)",
        "low_eu": 0.08,  # mild deficit → less to gain
        "high_eu": 0.20,  # severe deficit → more to gain
    },
    {
        "name": "sICH risk with tPA\n(0.02–0.10, base 0.06)",
        "low_eu": 0.20,  # low haemorrhage risk → treat
        "high_eu": 0.08,  # high haemorrhage risk → caution
    },
    {
        "name": "Patient age\n(45–85 yr, base 65)",
        "low_eu": 0.18,  # younger patient → more QALYs at stake
        "high_eu": 0.12,  # older patient
    },
    {
        "name": "Onset-to-door time\n(30–180 min, base 60)",
        "low_eu": 0.18,  # rapid presentation
        "high_eu": 0.10,  # delayed presentation
    },
    {
        "name": "Disability weight\n(0.30–0.80, base 0.55)",
        "low_eu": 0.12,  # mild disability avoided
        "high_eu": 0.18,  # severe disability avoided
    },
]

# Sort descending by total swing so widest bar is drawn at visual top
_PARAMS = sorted(_PARAMS_RAW, key=lambda p: abs(p["high_eu"] - p["low_eu"]), reverse=True)

# ---------------------------------------------------------------------------
# Colours: Okabe-Ito colourblind-friendly
#   low value  → steel blue
#   high value → coral/orange
# ---------------------------------------------------------------------------
COLOR_LOW = "#4878CF"
COLOR_HIGH = "#E87040"
BAR_HEIGHT = 0.52
BAR_ALPHA = 0.88


def plot_tornado(output_path: Path = OUTPUT_PATH) -> None:
    """Generate and save the tornado diagram to *output_path* (PDF)."""
    sns.set_style("whitegrid")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "pdf.fonttype": 42,  # embed fonts as TrueType
            "ps.fonttype": 42,
        }
    )

    n = len(_PARAMS)
    fig_height = 0.72 * n + 1.4
    fig, ax = plt.subplots(figsize=(7.5, fig_height))

    # y positions: rank 0 = most influential, drawn at visual top after invert
    y_pos = np.arange(n)

    for rank, param in enumerate(_PARAMS):
        y = rank
        low_eu = param["low_eu"]
        high_eu = param["high_eu"]

        # Half-bar anchored at baseline toward the low extreme
        x0_low = min(BASELINE_EU, low_eu)
        w_low = abs(low_eu - BASELINE_EU)
        ax.barh(
            y,
            width=w_low,
            left=x0_low,
            height=BAR_HEIGHT,
            color=COLOR_LOW,
            alpha=BAR_ALPHA,
            zorder=3,
        )

        # Half-bar anchored at baseline toward the high extreme
        x0_high = min(BASELINE_EU, high_eu)
        w_high = abs(high_eu - BASELINE_EU)
        ax.barh(
            y,
            width=w_high,
            left=x0_high,
            height=BAR_HEIGHT,
            color=COLOR_HIGH,
            alpha=BAR_ALPHA,
            zorder=3,
        )

        # Tip annotations: apply a small vertical nudge only when the two
        # tip x-coordinates are close enough to overprint each other.
        x_gap = abs(low_eu - high_eu)
        COLLISION_THRESH = 0.03  # QALYs — tighter than one tick
        if x_gap < COLLISION_THRESH:
            v_lo, v_hi = +0.20, -0.20
        else:
            v_lo, v_hi = 0.0, 0.0

        _annotate_tip(ax, low_eu, y, COLOR_LOW, v_offset=v_lo)
        _annotate_tip(ax, high_eu, y, COLOR_HIGH, v_offset=v_hi)

    # ---------------------------------------------------------------------------
    # Y-axis labels
    # ---------------------------------------------------------------------------
    ax.set_yticks(y_pos)
    ax.set_yticklabels([p["name"] for p in _PARAMS], fontsize=10.5, linespacing=1.3)
    ax.invert_yaxis()  # rank 0 (most influential) floats to visual top

    # ---------------------------------------------------------------------------
    # Baseline dashed line
    # ---------------------------------------------------------------------------
    ax.axvline(BASELINE_EU, color="#333333", linestyle="--", linewidth=1.3, zorder=4)

    # Decision threshold at EU = 0
    ax.axvline(0.0, color="#777777", linestyle=":", linewidth=0.9, zorder=4, alpha=0.8)

    # Label the threshold line -- blended transform: x in data coords,
    # y in axes fraction, so it pins just below the top edge regardless of n.
    import matplotlib.transforms as mtransforms

    blended = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(
        0.003,
        0.985,
        "EU = 0\n(threshold)",
        transform=blended,
        va="top",
        ha="left",
        fontsize=8,
        color="#666666",
        zorder=5,
    )

    # ---------------------------------------------------------------------------
    # Shading: light red for EU < 0 region ("do not treat" zone)
    # ---------------------------------------------------------------------------
    ax.axvspan(-0.14, 0.0, alpha=0.055, color="#d62728", zorder=1)

    # ---------------------------------------------------------------------------
    # Axes appearance
    # ---------------------------------------------------------------------------
    ax.set_xlabel("Net Expected Utility (QALYs)", fontsize=11, labelpad=7)
    ax.set_xlim(-0.14, 0.32)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(0.025))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.grid(axis="x", which="major", alpha=0.30, zorder=0)
    ax.set_axisbelow(True)

    # ---------------------------------------------------------------------------
    # Legend
    # ---------------------------------------------------------------------------
    patch_low = mpatches.Patch(color=COLOR_LOW, alpha=BAR_ALPHA, label="Parameter at low value")
    patch_high = mpatches.Patch(color=COLOR_HIGH, alpha=BAR_ALPHA, label="Parameter at high value")
    baseline_h = plt.Line2D(
        [0],
        [0],
        color="#333333",
        linestyle="--",
        linewidth=1.3,
        label=f"Baseline EU ({BASELINE_EU:.2f} QALYs)",
    )
    ax.legend(
        handles=[patch_low, patch_high, baseline_h],
        loc="lower right",
        framealpha=0.93,
        edgecolor="#cccccc",
        fontsize=9.5,
    )

    # ---------------------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)
    print(f"Saved: {output_path}")


def _annotate_tip(
    ax: plt.Axes,
    eu_val: float,
    y: float,
    color: str,
    v_offset: float = 0.0,
) -> None:
    """Place a small numeric annotation just outside the bar tip.

    Args:
        ax:       Target axes.
        eu_val:   The EU value at the bar tip (x coordinate).
        y:        Bar centre y coordinate.
        color:    Text colour matching the bar.
        v_offset: Vertical shift in bar-height units so symmetric pairs
                  (low/high) don't overprint when they share an x position.
    """
    PAD = 0.004
    if eu_val >= BASELINE_EU:
        ha, x = "left", eu_val + PAD
    else:
        ha, x = "right", eu_val - PAD

    ax.text(
        x,
        y + v_offset,
        f"{eu_val:+.2f}",
        va="center",
        ha=ha,
        fontsize=8,
        color=color,
        fontweight="semibold",
        zorder=5,
    )


if __name__ == "__main__":
    plot_tornado()
