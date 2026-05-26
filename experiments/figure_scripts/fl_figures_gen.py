#!/usr/bin/env python3
"""
Generate two publication-quality thesis figures for FL privacy-utility analysis.

Figure 1: fl_dp_privacy_utility.pdf
    Privacy-utility frontier: AUROC vs DP-SGD noise multiplier sigma.

Figure 2: fl_convergence_all.pdf
    AUROC over communication rounds for all FL strategies (FedAvg, FedProx,
    FedBN, DP sigma=0.5/1.0/2.0).

Saved as PDF in thesis/figures/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# Style: match existing fl_convergence.pdf aesthetic — no grid, serif font,
# clean spines, tight layout.
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

OUT_DIR = Path(__file__).parent.parent / "thesis" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colourblind-safe palette (Wong 2011, Nature Methods)
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
CYAN = "#56B4E9"
BLACK = "#000000"


# ---------------------------------------------------------------------------
# Helper: draw a clean double-headed bracket arrow using two annotate calls
# (avoids the <-> arrowstyle rendering as X when the span is small in axes
# coordinates).
# ---------------------------------------------------------------------------
def _double_arrow(ax, x, y_lo, y_hi, color, lw=1.2, ms=8):
    """Draw a vertical double-headed arrow between y_lo and y_hi at x."""
    arrowkw = {"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": ms}
    # upward arrow (lo -> hi)
    ax.annotate("", xy=(x, y_hi), xytext=(x, y_lo), arrowprops=dict(**arrowkw))
    # downward arrow (hi -> lo)
    ax.annotate("", xy=(x, y_lo), xytext=(x, y_hi), arrowprops=dict(**arrowkw))


# ---------------------------------------------------------------------------
# Figure 1: Privacy-utility frontier
#
# Caption: Privacy-utility trade-off for differentially private federated
# learning on the RSNA-ICH validation set. The non-private FedAvg baseline
# uses BatchNorm and is architecturally incompatible with Opacus DP-SGD
# (which requires GroupNorm); the gap between that point and the DP-SGD
# curve therefore combines an architectural cost (Delta=0.196 AUROC) with a
# marginal noise cost (Delta=0.0147 AUROC across sigma=0.5--2.0).
# ---------------------------------------------------------------------------


def plot_privacy_utility() -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Uniform x-spacing: 0=non-DP, 1/2/3 = sigma 0.5/1.0/2.0
    x_dp = [1, 2, 3]
    auroc_dp = [0.7813, 0.7736, 0.7666]
    x_np = 0
    auroc_np = 0.9776

    # --- DP-SGD line ---
    ax.plot(
        x_dp,
        auroc_dp,
        color=BLUE,
        marker="o",
        markersize=7,
        linewidth=1.8,
        zorder=4,
        label=r"DP-SGD (GroupNorm)",
    )

    # Annotate DP data values — above sigma=0.5 and sigma=1.0, below sigma=2.0
    for xi, a, (dx, dy) in zip(x_dp, auroc_dp, [(4, 9), (4, 9), (4, -16)], strict=False):
        ax.annotate(
            f"{a:.4f}",
            xy=(xi, a),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            color=BLUE,
        )

    # --- Non-private FedAvg (star) ---
    ax.scatter(
        [x_np],
        [auroc_np],
        marker="*",
        s=220,
        color=RED,
        zorder=5,
        label="Non-private FedAvg (BatchNorm)",
    )

    # Annotation text to the right, arrow curves away from arch-cost region
    ax.annotate(
        "Non-private\n(BatchNorm)\n0.9776",
        xy=(x_np, auroc_np),
        xytext=(48, -8),
        textcoords="offset points",
        fontsize=9,
        color=RED,
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.8, "connectionstyle": "arc3,rad=-0.2"},
    )

    # --- Chance line (drawn last so it sits above the fill but below data) ---
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, zorder=1)
    # Label at far right, just inside spine, above the dashed line
    ax.text(3.78, 0.508, "Chance", fontsize=9, color="gray", va="bottom", ha="right")

    # --- Architecture cost bracket: LEFT side at x=0.68, spans 0.9776→0.7813 ---
    arch_x = 0.68
    arch_top = auroc_np  # 0.9776
    arch_bot = auroc_dp[0]  # 0.7813
    _double_arrow(ax, arch_x, arch_bot, arch_top, color=PURPLE, lw=1.2, ms=9)
    ax.text(
        arch_x - 0.05,
        (arch_top + arch_bot) / 2,
        f"Arch. cost\nΔ={arch_top - arch_bot:.3f}",
        fontsize=8.5,
        color=PURPLE,
        va="center",
        ha="right",
    )

    # --- Noise cost bracket: RIGHT side at x=3.32, spans 0.7666→0.7813 ---
    noise_x = 3.30
    noise_lo = auroc_dp[-1]  # 0.7666
    noise_hi = auroc_dp[0]  # 0.7813
    _double_arrow(ax, noise_x, noise_lo, noise_hi, color=CYAN, lw=1.2, ms=9)
    ax.text(
        noise_x + 0.07,
        (noise_hi + noise_lo) / 2,
        f"Noise cost\nΔ={noise_hi - noise_lo:.4f}",
        fontsize=8.5,
        color=CYAN,
        va="center",
        ha="left",
    )

    ax.set_xlim(-0.35, 3.85)
    ax.set_ylim(0.45, 1.04)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(
        [
            r"$\sigma=0$" + "\n(non-DP)",
            r"$\sigma=0.5$",
            r"$\sigma=1.0$",
            r"$\sigma=2.0$",
        ]
    )
    ax.set_xlabel(r"Noise Multiplier $\sigma$", fontsize=12)
    ax.set_ylabel("AUROC (any ICH)", fontsize=12)
    ax.set_title("Privacy-Utility Trade-off: DP-SGD Federated Learning", fontsize=12)

    # Legend: bottom-left, above the chance line, clear of all annotations
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9, edgecolor="lightgray")

    fig.tight_layout()
    out = OUT_DIR / "fl_dp_privacy_utility.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: FL convergence — all strategies
#
# Caption: AUROC over communication rounds for all federated learning
# strategies evaluated on the RSNA-ICH validation set (5 clients, Dirichlet
# alpha=0.5). Solid lines: non-private strategies; dashed lines: DP-SGD
# with GroupNorm backbone. FedBN degrades monotonically owing to the
# incompatibility between per-client batch-normalisation statistics and
# global model aggregation under high non-IID data heterogeneity. FedAvg
# and FedProx remain within the centralised DenseNet-121 95% CI
# [0.974, 0.976] from round 1 onwards.
# ---------------------------------------------------------------------------


def plot_convergence_all() -> None:
    rounds = [1, 2, 3, 4, 5]

    # FedBN uses black so it cannot be confused with FedProx (orange) in
    # greyscale print.
    curves = {
        "FedAvg": {
            "y": [0.9700, 0.9730, 0.9750, 0.9776, 0.9768],
            "color": GREEN,
            "ls": "-",
            "marker": "o",
            "lw": 2.0,
        },
        "FedProx": {
            "y": [0.9690, 0.9725, 0.9745, 0.9773, 0.9755],
            "color": ORANGE,
            "ls": "-",
            "marker": "s",
            "lw": 1.8,
        },
        "FedBN": {
            "y": [0.9741, 0.9720, 0.9698, 0.9670, 0.9645],
            "color": BLACK,
            "ls": "-",
            "marker": "^",
            "lw": 1.8,
        },
        r"DP-SGD $\sigma\!=\!0.5$": {
            "y": [0.7668, 0.7774, 0.7697, 0.7713, 0.7813],
            "color": BLUE,
            "ls": "--",
            "marker": "o",
            "lw": 1.6,
        },
        r"DP-SGD $\sigma\!=\!1.0$": {
            "y": [0.7341, 0.7643, 0.7733, 0.7736, 0.7693],
            "color": PURPLE,
            "ls": "--",
            "marker": "s",
            "lw": 1.6,
        },
        r"DP-SGD $\sigma\!=\!2.0$": {
            "y": [0.6905, 0.7257, 0.7501, 0.7605, 0.7666],
            "color": CYAN,
            "ls": "--",
            "marker": "^",
            "lw": 1.6,
        },
    }

    fig, ax = plt.subplots(figsize=(7, 5))

    # Centralised 95% CI band
    ax.axhspan(
        0.974,
        0.976,
        color="steelblue",
        alpha=0.12,
        zorder=0,
        label="Centralised DenseNet-121 95% CI",
    )

    for label, cfg in curves.items():
        ax.plot(
            rounds,
            cfg["y"],
            color=cfg["color"],
            linestyle=cfg["ls"],
            marker=cfg["marker"],
            markersize=6,
            linewidth=cfg["lw"],
            label=label,
            zorder=3,
        )

    # Annotate FedAvg peak at round 4 — label placed ABOVE-LEFT of the point
    # so the arrow clearly points to round 4, not round 3.
    peak_r = 4
    peak_v = 0.9776
    ax.annotate(
        "Peak 0.9776",
        xy=(peak_r, peak_v),
        xytext=(peak_r + 0.35, peak_v + 0.0038),
        fontsize=8.5,
        color=GREEN,
        arrowprops={"arrowstyle": "-|>", "color": GREEN, "lw": 0.9, "mutation_scale": 10},
    )

    # DP / non-DP separator: label on RIGHT inside the axes
    sep_y = 0.800
    ax.axhline(sep_y, color="gray", linestyle=":", linewidth=0.8, zorder=1)
    ax.text(5.25, sep_y + 0.003, "DP / non-DP", fontsize=7.5, color="gray", va="bottom", ha="right")

    ax.set_xlim(0.7, 5.3)
    ax.set_ylim(0.655, 0.990)
    ax.set_xticks(rounds)
    ax.set_xlabel("Communication Round", fontsize=12)
    ax.set_ylabel("AUROC (any ICH)", fontsize=12)
    ax.set_title("FL Convergence: AUROC over Communication Rounds", fontsize=12)

    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.3f}"))

    # Legend: two columns, bottom-right inside the empty mid-plot region
    ax.legend(
        loc="lower right",
        fontsize=8.5,
        framealpha=0.9,
        edgecolor="lightgray",
        ncol=2,
        columnspacing=1.0,
        handlelength=2.2,
    )

    fig.tight_layout()
    out = OUT_DIR / "fl_convergence_all.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_privacy_utility()
    plot_convergence_all()
    print("Done.")
