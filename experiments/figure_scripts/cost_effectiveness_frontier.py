"""Generate cost-effectiveness frontier figure for Chapter 8.

The figure plots six telestroke treatment strategies on the cost-effectiveness
plane (ZAR vs QALYs), identifies the non-dominated (efficient) frontier, and
overlays a willingness-to-pay threshold line at ZAR 50,000/QALY (approximately
one South African GDP per capita, the threshold most frequently used in SA
health-technology assessment).

Non-dominated strategies (frontier):
    Conservative -> AI-assisted triage -> tPA + transfer for EVT

Dominated strategies (plotted with hollow markers):
    Telestroke consultation only, Direct transfer to hub (drip-and-ship),
    tPA at spoke (local)

Figure caption (LaTeX):
    Cost-effectiveness plane for six telestroke treatment strategies evaluated
    from a South African healthcare-system perspective. Filled markers lie on
    the efficiency frontier; hollow markers are dominated. The dashed line
    represents a willingness-to-pay threshold of ZAR~50{,}000 per QALY gained
    (approximately one South African GDP per capita). ICERs between adjacent
    frontier strategies are annotated. ZAR = South African rand;
    QALY = quality-adjusted life-year; ICER = incremental cost-effectiveness
    ratio.

Run from repo root:
    python thesis/figures/cost_effectiveness_frontier.py
Output:
    thesis/figures/cost_effectiveness_frontier.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

matplotlib.use("Agg")

OUT = Path(__file__).with_suffix(".pdf")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
strategies = [
    # (name, cost_ZAR, effectiveness_QALYs, on_frontier)
    ("Conservative\n(no thrombolysis)", 45_000, 3.2, True),
    ("tPA at spoke\n(local)", 78_000, 4.1, False),
    ("tPA + transfer\nfor EVT", 155_000, 4.8, True),
    ("Direct transfer\nto hub", 125_000, 4.5, False),
    ("AI-assisted\ntriage", 85_000, 4.4, True),
    ("Telestroke\nconsultation only", 62_000, 3.8, False),
]

# ---------------------------------------------------------------------------
# Palette — colourblind-friendly (Wong 2011 / IBM accessible palette)
# ---------------------------------------------------------------------------
FRONTIER_COLOR = "#0077BB"  # blue  — non-dominated
DOMINATED_COLOR = "#CC3311"  # vermillion — dominated
WTP_COLOR = "#009988"  # teal — WTP line

WTP = 50_000  # ZAR per QALY

# ---------------------------------------------------------------------------
# Separate and sort
# ---------------------------------------------------------------------------
frontier_pts = sorted([(n, c, e) for n, c, e, f in strategies if f], key=lambda x: x[2])
dominated_pts = [(n, c, e) for n, c, e, f in strategies if not f]
frontier_flag = {n: f for n, c, e, f in strategies}

# ---------------------------------------------------------------------------
# Compute ICERs between adjacent frontier strategies
# ---------------------------------------------------------------------------
icer_data = []  # (arrow_tip_eff, arrow_tip_cost_k, icer_value)
for i in range(1, len(frontier_pts)):
    _, cost_prev, eff_prev = frontier_pts[i - 1]
    _, cost_curr, eff_curr = frontier_pts[i]
    delta_c = cost_curr - cost_prev
    delta_e = eff_curr - eff_prev
    icer = delta_c / delta_e if delta_e > 0 else float("inf")
    mid_e = (eff_prev + eff_curr) / 2
    mid_c = (cost_prev + cost_curr) / 2
    icer_data.append((mid_e, mid_c / 1_000, icer))

# ---------------------------------------------------------------------------
# WTP line — anchored at Conservative so slope = ZAR 50k/QALY
# cost_wtp(e) = cost_conservative + WTP * (e - eff_conservative)
# ---------------------------------------------------------------------------
eff_range = np.linspace(2.85, 5.25, 300)
wtp_line = 45 + (WTP / 1_000) * (eff_range - 3.2)  # in thousands

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 5.4))

# WTP threshold line
ax.plot(
    eff_range,
    wtp_line,
    linestyle="--",
    color=WTP_COLOR,
    linewidth=1.4,
    zorder=1,
    alpha=0.85,
)

# Efficiency frontier line
fx = [pt[2] for pt in frontier_pts]
fy = [pt[1] / 1_000 for pt in frontier_pts]
ax.plot(fx, fy, color=FRONTIER_COLOR, linewidth=1.6, linestyle="-", zorder=2, alpha=0.7)

# Dominated points (hollow)
for _, cost, eff in dominated_pts:
    ax.scatter(
        eff,
        cost / 1_000,
        marker="o",
        s=90,
        facecolors="none",
        edgecolors=DOMINATED_COLOR,
        linewidths=1.8,
        zorder=4,
    )

# Frontier points (filled)
for _, cost, eff in frontier_pts:
    ax.scatter(eff, cost / 1_000, marker="o", s=90, color=FRONTIER_COLOR, zorder=5)

# ---------------------------------------------------------------------------
# Strategy labels — absolute (data-coord) text positions.
#
# Points in data space (eff, cost_k):
#   Conservative        (3.2,  45)
#   Telestroke only     (3.8,  62)
#   tPA at spoke        (4.1,  78)
#   AI-assisted triage  (4.4,  85)
#   Direct transfer hub (4.5, 125)
#   tPA + transfer EVT  (4.8, 155)
#
# Layout decisions (avoiding all overlaps):
#   Conservative: above-right of the point, well clear of bottom spine
#   Telestroke: below-left, below the WTP line and clear of Conservative
#   tPA at spoke: left of the cluster (x<4.0), slightly above the point
#   AI-assisted: right side, below the Direct-transfer label
#   Direct transfer: right side, above AI-assisted
#   tPA + transfer EVT: above-left of the point, inside the plot
# ---------------------------------------------------------------------------
# (name, pt_eff, pt_cost_k, txt_eff, txt_cost_k, ha, va)
label_specs = [
    # Conservative: just above the dot, tight — short stub arrow
    ("Conservative\n(no thrombolysis)", 3.2, 45, 3.09, 50, "right", "bottom"),
    # Telestroke: below-left, clear of Conservative
    ("Telestroke\nconsultation only", 3.8, 62, 3.60, 43, "right", "top"),
    # tPA at spoke: left of cluster, above the WTP line
    ("tPA at spoke\n(local)", 4.1, 78, 3.82, 86, "right", "center"),
    # AI-assisted: right of point, below Direct-transfer — no overlap
    ("AI-assisted\ntriage", 4.4, 85, 4.55, 79, "left", "top"),
    # Direct transfer: right of point, above AI-assisted
    ("Direct transfer\nto hub", 4.5, 125, 4.55, 131, "left", "bottom"),
    # tPA + EVT: right of point, same height — short horizontal arrow
    ("tPA + transfer\nfor EVT", 4.8, 155, 4.90, 155, "left", "center"),
]

for name, pt_e, pt_c, tx_e, tx_c, ha, va in label_specs:
    on_frontier = frontier_flag[name]
    ax.annotate(
        name,
        xy=(pt_e, pt_c),
        xytext=(tx_e, tx_c),
        xycoords="data",
        textcoords="data",
        fontsize=9,
        ha=ha,
        va=va,
        color=FRONTIER_COLOR if on_frontier else DOMINATED_COLOR,
        arrowprops={
            "arrowstyle": "-",
            "color": "#aaaaaa",
            "lw": 0.8,
            "shrinkA": 0,
            "shrinkB": 5,
        },
        zorder=6,
    )

# ---------------------------------------------------------------------------
# ICER annotations — absolute data-coord text positions.
#
# Segment 1 midpoint: (3.8, 65k)  -> place box at (3.18, 108k)
#   — above and left of midpoint, right of the legend block, clear of labels
# Segment 2 midpoint: (4.6, 120k) -> place box at (4.12, 148k)
#   — left of Direct-transfer label, above AI-assisted
# ---------------------------------------------------------------------------
icer_box_positions = [
    (3.18, 108),  # segment 1: Conservative -> AI-assisted
    (4.12, 148),  # segment 2: AI-assisted  -> tPA+EVT
]

for i, (tip_e, tip_c, icer) in enumerate(icer_data):
    bx_e, bx_c = icer_box_positions[i]
    ax.annotate(
        f"ICER = ZAR {icer / 1_000:.0f}k/QALY",
        xy=(tip_e, tip_c),
        xytext=(bx_e, bx_c),
        xycoords="data",
        textcoords="data",
        fontsize=7.5,
        ha="center",
        va="center",
        color=FRONTIER_COLOR,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": FRONTIER_COLOR,
            "linewidth": 0.6,
            "alpha": 0.90,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": FRONTIER_COLOR,
            "lw": 0.7,
            "alpha": 0.55,
        },
        zorder=7,
    )

# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------
legend_elements = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=FRONTIER_COLOR,
        markersize=8,
        label="Non-dominated (frontier)",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor="none",
        markeredgecolor=DOMINATED_COLOR,
        markeredgewidth=1.8,
        markersize=8,
        label="Dominated strategy",
    ),
    Line2D([0], [0], linestyle="--", color=WTP_COLOR, linewidth=1.4, label="WTP = ZAR 50 000/QALY"),
]
ax.legend(
    handles=legend_elements,
    loc="upper left",
    frameon=True,
    framealpha=0.92,
    fontsize=9,
    edgecolor="#cccccc",
)

# ---------------------------------------------------------------------------
# Axes
# ---------------------------------------------------------------------------
ax.set_xlabel("Effectiveness (QALYs)", fontsize=11)
ax.set_ylabel("Cost (ZAR thousands)", fontsize=11)
ax.set_xlim(2.85, 5.25)
ax.set_ylim(20, 195)
ax.tick_params(labelsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))
ax.set_axisbelow(True)
ax.grid(True, linestyle=":", linewidth=0.6, color="#dddddd", alpha=0.9)
ax.spines[["top", "right"]].set_visible(False)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
plt.tight_layout(pad=0.8)
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print(f"wrote {OUT}")
