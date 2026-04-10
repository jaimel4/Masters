#!/usr/bin/env python3
"""
2D sensitivity analysis: generate interaction heatmaps for decision engine.

Creates heatmap data by sweeping two parameters simultaneously:
  - NIHSS (0-42) × time since onset (0-24h)
  - NIHSS (0-42) × age (18-100 years)
  - time since onset (0-24h) × ASPECTS (0-10)

Each grid point runs through the full decision engine and records the recommendation.
Generates both CSV data and matplotlib heatmap figures for thesis.

Usage:
  python experiments/sensitivity_2d.py
  python experiments/sensitivity_2d.py --grid nihss_time --pdf experiments/figures/
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.cases.builders import stroke_case, time_ago  # noqa: E402
from stroke_engine.decision.engine import DecisionEngine  # noqa: E402

# Recommendation to numeric value (for heatmap coloring)
REC_TO_NUM = {
    "conservative": 0,
    "defer": 1,
    "tpa_only": 2,
    "evt_only": 3,
    "bridging": 4,
}

REC_LABELS = ["conservative", "defer", "tpa_only", "evt_only", "bridging"]


def grid_nihss_time(engine: DecisionEngine) -> tuple[list[dict], np.ndarray]:
    """
    Generate NIHSS (0-42) × time (0-24h) grid.

    Returns:
        (rows, matrix) where rows is list of dicts for CSV, matrix is 2D numpy array
    """
    nihss_vals = list(range(0, 43))  # 0-42
    time_vals = [0.5 * i for i in range(1, 49)]  # 0.5h to 24h in 0.5h steps

    rows = []
    matrix = np.zeros((len(time_vals), len(nihss_vals)))

    for i, hours in enumerate(time_vals):
        for j, nihss in enumerate(nihss_vals):
            case = stroke_case(
                symptom_onset=time_ago(hours=hours),
                nihss=nihss,
            )
            result = engine.evaluate(case)
            rec = result.recommendation.value

            rows.append(
                {
                    "nihss": nihss,
                    "time_hours": hours,
                    "recommendation": rec,
                    "confidence": round(result.confidence, 3),
                    "tpa_eligible": (
                        result.tpa_eligibility.eligible if result.tpa_eligibility else False
                    ),
                    "evt_eligible": (
                        result.evt_eligibility.eligible if result.evt_eligibility else False
                    ),
                }
            )
            matrix[i, j] = REC_TO_NUM.get(rec, 1)

    return rows, matrix


def grid_nihss_age(engine: DecisionEngine) -> tuple[list[dict], np.ndarray]:
    """
    Generate NIHSS (0-42) × age (18-100 years) grid.

    Returns:
        (rows, matrix) where rows is list of dicts for CSV, matrix is 2D numpy array
    """
    nihss_vals = list(range(0, 43))  # 0-42
    age_vals = list(range(18, 101))  # 18-100 years

    rows = []
    matrix = np.zeros((len(age_vals), len(nihss_vals)))

    for i, age in enumerate(age_vals):
        for j, nihss in enumerate(nihss_vals):
            case = stroke_case(
                symptom_onset=time_ago(hours=2),  # Fixed at 2h
                nihss=nihss,
                age=age,
            )
            result = engine.evaluate(case)
            rec = result.recommendation.value

            rows.append(
                {
                    "nihss": nihss,
                    "age": age,
                    "recommendation": rec,
                    "confidence": round(result.confidence, 3),
                    "tpa_eligible": (
                        result.tpa_eligibility.eligible if result.tpa_eligibility else False
                    ),
                    "evt_eligible": (
                        result.evt_eligibility.eligible if result.evt_eligibility else False
                    ),
                }
            )
            matrix[i, j] = REC_TO_NUM.get(rec, 1)

    return rows, matrix


def grid_time_aspects(engine: DecisionEngine) -> tuple[list[dict], np.ndarray]:
    """
    Generate time (0-24h) × ASPECTS (0-10) grid.

    Returns:
        (rows, matrix) where rows is list of dicts for CSV, matrix is 2D numpy array
    """
    time_vals = [0.5 * i for i in range(1, 49)]  # 0.5h to 24h in 0.5h steps
    aspects_vals = list(range(0, 11))  # 0-10

    rows = []
    matrix = np.zeros((len(aspects_vals), len(time_vals)))

    for i, aspects in enumerate(aspects_vals):
        for j, hours in enumerate(time_vals):
            case = stroke_case(
                symptom_onset=time_ago(hours=hours),
                aspects=aspects,
                nihss=12,  # Fixed at moderate severity
            )
            result = engine.evaluate(case)
            rec = result.recommendation.value

            rows.append(
                {
                    "time_hours": hours,
                    "aspects": aspects,
                    "recommendation": rec,
                    "confidence": round(result.confidence, 3),
                    "tpa_eligible": (
                        result.tpa_eligibility.eligible if result.tpa_eligibility else False
                    ),
                    "evt_eligible": (
                        result.evt_eligibility.eligible if result.evt_eligibility else False
                    ),
                }
            )
            matrix[i, j] = REC_TO_NUM.get(rec, 1)

    return rows, matrix


def plot_heatmap(
    matrix: np.ndarray,
    xlabel: str,
    ylabel: str,
    xticklabels: list,
    yticklabels: list,
    title: str,
    output_path: Path | None = None,
) -> None:
    """
    Generate thesis-ready heatmap figure.

    Args:
        matrix: 2D numpy array (rows=y-axis, cols=x-axis)
        xlabel: X-axis label
        ylabel: Y-axis label
        xticklabels: Labels for x-axis (subsampled for readability)
        yticklabels: Labels for y-axis (subsampled for readability)
        title: Figure title
        output_path: Optional path to save PDF
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Create discrete colormap for 5 recommendation categories
    from matplotlib.colors import ListedColormap

    colors = [
        "#d3d3d3",
        "#ffcc99",
        "#99ccff",
        "#ff9999",
        "#66cc99",
    ]  # gray, orange, blue, red, green
    cmap = ListedColormap(colors)

    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=4, origin="lower")

    # Set ticks (subsample for readability)
    x_step = max(1, len(xticklabels) // 20)
    y_step = max(1, len(yticklabels) // 20)
    ax.set_xticks(np.arange(0, len(xticklabels), x_step))
    ax.set_xticklabels([xticklabels[i] for i in range(0, len(xticklabels), x_step)])
    ax.set_yticks(np.arange(0, len(yticklabels), y_step))
    ax.set_yticklabels([yticklabels[i] for i in range(0, len(yticklabels), y_step)])

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Add colorbar with recommendation labels
    cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4])
    cbar.ax.set_yticklabels(REC_LABELS)
    cbar.set_label("Recommendation", fontsize=12)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        print(f"Saved figure: {output_path}")
    else:
        plt.show()

    plt.close()


GRID_FUNCTIONS = {
    "nihss_time": {
        "fn": grid_nihss_time,
        "xlabel": "NIHSS Score",
        "ylabel": "Time Since Onset (hours)",
        "title": "Decision Engine Sensitivity: NIHSS × Time",
    },
    "nihss_age": {
        "fn": grid_nihss_age,
        "xlabel": "NIHSS Score",
        "ylabel": "Age (years)",
        "title": "Decision Engine Sensitivity: NIHSS × Age",
    },
    "time_aspects": {
        "fn": grid_time_aspects,
        "xlabel": "Time Since Onset (hours)",
        "ylabel": "ASPECTS Score",
        "title": "Decision Engine Sensitivity: Time × ASPECTS",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="2D sensitivity analysis")
    parser.add_argument(
        "--grid",
        type=str,
        default="",
        help=f"Run specific grid (options: {', '.join(GRID_FUNCTIONS)}). Default: all grids.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Output directory for CSV files (default: experiments/results/)",
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default="",
        help="Output directory for PDF figures (default: experiments/figures/)",
    )
    args = parser.parse_args()

    csv_dir = Path(args.csv) if args.csv else Path("experiments/results")
    pdf_dir = Path(args.pdf) if args.pdf else Path("experiments/figures")
    csv_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    engine = DecisionEngine()

    grids_to_run = [args.grid] if args.grid else list(GRID_FUNCTIONS)

    for grid_name in grids_to_run:
        if grid_name not in GRID_FUNCTIONS:
            print(f"Unknown grid: {grid_name}", file=sys.stderr)
            continue

        print(f"\nGenerating {grid_name} grid...")
        grid_info = GRID_FUNCTIONS[grid_name]
        rows, matrix = grid_info["fn"](engine)

        # Write CSV
        csv_path = csv_dir / f"sensitivity_2d_{grid_name}.csv"
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Wrote {len(rows)} rows to {csv_path}")

        # Generate heatmap
        # Extract axis labels from first/last rows
        if grid_name == "nihss_time":
            xticklabels = list(range(0, 43))
            yticklabels = [0.5 * i for i in range(1, 49)]
        elif grid_name == "nihss_age":
            xticklabels = list(range(0, 43))
            yticklabels = list(range(18, 101))
        elif grid_name == "time_aspects":
            xticklabels = [0.5 * i for i in range(1, 49)]
            yticklabels = list(range(0, 11))
        else:
            xticklabels = []
            yticklabels = []

        pdf_path = pdf_dir / f"sensitivity_2d_{grid_name}.pdf"
        plot_heatmap(
            matrix,
            xlabel=grid_info["xlabel"],
            ylabel=grid_info["ylabel"],
            xticklabels=xticklabels,
            yticklabels=yticklabels,
            title=grid_info["title"],
            output_path=pdf_path,
        )

    print(f"\nCompleted {len(grids_to_run)} 2D sensitivity grid(s).")


if __name__ == "__main__":
    main()
