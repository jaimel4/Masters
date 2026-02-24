#!/usr/bin/env python3
"""
Unified model comparison: generate comparison table and all thesis figures.

Loads results from baseline and deep learning training, produces a unified
comparison CSV, and generates all thesis-ready figures.

Output:
    - experiments/results/model_comparison.csv
    - experiments/figures/class_distribution.pdf
    - experiments/figures/training_curves.pdf
    - experiments/figures/roc_curves.pdf
    - experiments/figures/confusion_matrices.pdf
    - experiments/figures/gradcam_samples.pdf (if model weights available)

Usage:
    python experiments/ml_training/compare_models.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
BASELINES_DIR = RESULTS_DIR / "baselines"
DEEP_DIR = RESULTS_DIR / "deep"


def load_baseline_results() -> dict[str, dict]:
    """Load all baseline model results from JSON files."""
    results = {}
    for json_file in sorted(BASELINES_DIR.glob("*_results.json")):
        model_name = json_file.stem.replace("_results", "")
        with open(json_file) as f:
            results[model_name] = json.load(f)
    return results


def load_deep_results() -> dict:
    """Load ResNet-50 training and evaluation results."""
    results = {}

    # Training results
    train_path = DEEP_DIR / "resnet50_training_results.json"
    if train_path.exists():
        with open(train_path) as f:
            results["training"] = json.load(f)

    # Evaluation results
    eval_path = DEEP_DIR / "resnet50_evaluation.json"
    if eval_path.exists():
        with open(eval_path) as f:
            results["evaluation"] = json.load(f)

    return results


def generate_comparison_csv(
    baseline_results: dict[str, dict],
    deep_results: dict,
    output_path: Path | None = None,
) -> None:
    """Generate a unified model comparison CSV.

    Args:
        baseline_results: Dict of baseline model results.
        deep_results: ResNet-50 results.
        output_path: Path for the output CSV.
    """
    if output_path is None:
        output_path = RESULTS_DIR / "model_comparison.csv"

    rows = []

    # Add baseline models
    for model_name, results in baseline_results.items():
        row = {
            "Model": model_name.replace("_", " ").title(),
            "Type": "Classical ML",
            "AUROC": results.get("test_auroc", "N/A"),
            "Sensitivity": results.get("test_sensitivity", "N/A"),
            "Specificity": results.get("test_specificity", "N/A"),
            "F1": results.get("test_f1", "N/A"),
            "Accuracy": results.get("test_accuracy", "N/A"),
            "Training Time (s)": results.get("train_time_seconds", "N/A"),
        }
        rows.append(row)

    # Add ResNet-50
    if "evaluation" in deep_results:
        eval_data = deep_results["evaluation"]
        auroc_macro = eval_data.get("auroc", {}).get("macro_avg", {}).get("auroc", "N/A")
        opt_thresh = eval_data.get("optimal_threshold", {})

        row = {
            "Model": "ResNet-50 (Multi-Window)",
            "Type": "Deep Learning",
            "AUROC": auroc_macro,
            "Sensitivity": opt_thresh.get("sensitivity", "N/A"),
            "Specificity": opt_thresh.get("specificity", "N/A"),
            "F1": opt_thresh.get("f1", "N/A"),
            "Accuracy": opt_thresh.get("accuracy", "N/A"),
            "Training Time (s)": "N/A",  # Depends on hardware
        }
        rows.append(row)

    if rows:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "Model",
            "Type",
            "AUROC",
            "Sensitivity",
            "Specificity",
            "F1",
            "Accuracy",
            "Training Time (s)",
        ]
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Saved comparison CSV to {output_path}")
    else:
        print("  No results found to compare.")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading results...")
    baseline_results = load_baseline_results()
    deep_results = load_deep_results()

    n_baselines = len(baseline_results)
    has_deep = bool(deep_results)
    print(f"  Found {n_baselines} baseline model(s), deep learning: {'yes' if has_deep else 'no'}")

    if n_baselines == 0 and not has_deep:
        print("\nNo results found. Run train_baselines.py and/or train_deep.py first.")
        print("  Or use --synthetic flag with those scripts for testing.")
        return

    # Generate comparison CSV
    print("\nGenerating comparison table...")
    generate_comparison_csv(baseline_results, deep_results)

    # Generate figures
    from experiments.ml_training.visualization import (
        plot_confusion_matrices,
        plot_roc_curves,
        plot_training_curves,
    )

    print("\nGenerating figures...")

    # 1. Training curves (if deep learning results available)
    if "training" in deep_results:
        history = deep_results["training"].get("history", {})
        if history.get("train_loss"):
            plot_training_curves(history)

    # 2. Confusion matrices
    all_model_results = {}
    for name, results in baseline_results.items():
        all_model_results[name] = results
    if "evaluation" in deep_results:
        all_model_results["resnet50"] = deep_results["evaluation"]

    if all_model_results:
        plot_confusion_matrices(all_model_results)

    # 3. ROC curves
    if all_model_results:
        plot_roc_curves(all_model_results)

    # Summary table
    print(f"\n{'='*70}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<30} {'Type':<15} {'AUROC':>8} {'Sens':>8} {'Spec':>8}")
    print("-" * 70)

    for name, results in baseline_results.items():
        display = name.replace("_", " ").title()
        print(
            f"{display:<30} {'Classical':<15} "
            f"{results.get('test_auroc', 'N/A'):>8} "
            f"{results.get('test_sensitivity', 'N/A'):>8} "
            f"{results.get('test_specificity', 'N/A'):>8}"
        )

    if "evaluation" in deep_results:
        eval_data = deep_results["evaluation"]
        auroc = eval_data.get("auroc", {}).get("macro_avg", {}).get("auroc", "N/A")
        opt = eval_data.get("optimal_threshold", {})
        print(
            f"{'ResNet-50 (Multi-Window)':<30} {'Deep Learning':<15} "
            f"{auroc:>8} "
            f"{opt.get('sensitivity', 'N/A'):>8} "
            f"{opt.get('specificity', 'N/A'):>8}"
        )

    print(f"\nFigures saved to {FIGURES_DIR}/")
    print(f"Results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
