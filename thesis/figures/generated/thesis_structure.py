"""Generate the thesis-structure figure for Chapter 1.

The figure shows three parallel contribution streams (clinical engines, ML
stack, telestroke platform) flowing into integration + evaluation, with the
South African context and regulatory framing acting as constraints on the
left and right respectively.

Run from repo root:
    python thesis/figures/generated/thesis_structure.py
Output:
    thesis/figures/generated/thesis_structure.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

OUT = Path(__file__).with_suffix(".pdf")

# Palette
FG = "#1f3a5f"
BG_CONTEXT = "#fef3e2"
BG_ML = "#e8f0fb"
BG_ENGINE = "#eaf5ec"
BG_PLATFORM = "#f3e8f5"
BG_INT = "#e8e8e8"
EDGE = "#5a7ba0"


def box(ax, x, y, w, h, text, face, bold=False):
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=0.8,
            edgecolor=FG,
            facecolor=face,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=8,
        color=FG,
        fontweight="bold" if bold else "normal",
    )


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "->", "color": EDGE, "lw": 1.0},
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11)
    ax.set_aspect("equal")
    ax.axis("off")

    # Top: SA context strip
    box(
        ax,
        0.3,
        9.9,
        9.4,
        0.8,
        "South African context (Ch. 4): stroke burden, access gap, "
        "district infrastructure, connectivity, regulatory framing",
        BG_CONTEXT,
        bold=True,
    )

    # Three parallel streams
    # Stream 1: Clinical engines
    box(
        ax,
        0.3,
        8.3,
        3.0,
        1.1,
        "Clinical decision\nengines (Ch. 8)\n" "tPA / EVT / triage / transfer / CHW / follow-up",
        BG_ENGINE,
        bold=True,
    )
    box(
        ax,
        0.3,
        6.9,
        3.0,
        1.1,
        "Evidence base\n(Ch. 4, 5)\n" "AHA/ASA 2026, trials, SA guidelines",
        BG_ENGINE,
    )
    box(ax, 0.3, 5.5, 3.0, 1.1, "Synthetic case suite\n" "208 scenarios + ablations", BG_ENGINE)

    # Stream 2: ML stack
    box(
        ax,
        3.5,
        8.3,
        3.0,
        1.1,
        "ML stack\n(Ch. 6, 7)\n" "ICH + ischaemic detection",
        BG_ML,
        bold=True,
    )
    box(ax, 3.5, 6.9, 3.0, 1.1, "Foundations (Ch. 2, 3)\n" "CNNs, imaging, preprocessing", BG_ML)
    box(
        ax,
        3.5,
        5.5,
        3.0,
        1.1,
        "Domain adaptation + UQ\n(Ch. 6 sec. 6.6, 6.14)\n" "CORAL, DANN, SHOT, TENT, CoTTA",
        BG_ML,
    )

    # Stream 3: Telestroke platform
    box(
        ax,
        6.7,
        8.3,
        3.0,
        1.1,
        "Telestroke platform\n(Ch. 9)\n" "hub/spoke sessions, CT viewer",
        BG_PLATFORM,
        bold=True,
    )
    box(
        ax,
        6.7,
        6.9,
        3.0,
        1.1,
        "Offline-first PWA\n(Ch. 9)\n" "CHW triage, IndexedDB sync",
        BG_PLATFORM,
    )
    box(
        ax,
        6.7,
        5.5,
        3.0,
        1.1,
        "System architecture\n(Ch. 10)\n" "FastAPI, Supabase, CI/CD",
        BG_PLATFORM,
    )

    # Integration layer
    box(
        ax,
        1.5,
        3.7,
        7.0,
        1.1,
        "Integrated system: model + engines + telestroke + PWA",
        BG_INT,
        bold=True,
    )

    # Evaluation + Conclusion
    box(
        ax,
        1.5,
        2.1,
        7.0,
        1.1,
        "Evaluation (Ch. 11): AUROC, agreement, ablations, domain-shift,\n"
        "SA deployment implications",
        BG_INT,
        bold=True,
    )

    box(ax, 1.5, 0.6, 7.0, 1.0, "Conclusion and future work (Ch. 11)", BG_INT, bold=True)

    # Arrows: context -> three streams
    arrow(ax, 1.8, 9.9, 1.8, 9.4)
    arrow(ax, 5.0, 9.9, 5.0, 9.4)
    arrow(ax, 8.2, 9.9, 8.2, 9.4)

    # Arrows: within each stream (top -> middle -> bottom)
    for x in (1.8, 5.0, 8.2):
        arrow(ax, x, 8.3, x, 8.0)
        arrow(ax, x, 6.9, x, 6.6)

    # Streams -> integration
    arrow(ax, 1.8, 5.5, 3.0, 4.8)
    arrow(ax, 5.0, 5.5, 5.0, 4.8)
    arrow(ax, 8.2, 5.5, 7.0, 4.8)

    # Integration -> evaluation -> conclusion
    arrow(ax, 5.0, 3.7, 5.0, 3.2)
    arrow(ax, 5.0, 2.1, 5.0, 1.6)

    plt.tight_layout()
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.05)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
