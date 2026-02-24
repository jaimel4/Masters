#!/usr/bin/env python3
"""
Evaluation pipeline for ICH detection models.

Computes per-class AUROC, sensitivity, specificity, F1, bootstrap confidence
intervals, and clinical operating point metrics. Supports evaluation on both
the RSNA 2019 test set and the CQ500 external validation dataset.

Metrics:
    Primary: AUROC (per-class and macro-averaged)
    Secondary: Sensitivity at 90% specificity, specificity at 90% sensitivity,
               F1 at optimal threshold (Youden's J), confusion matrix
    Statistical: 95% CIs via bootstrapping (1000 resamples)

Usage:
    python experiments/ml_training/evaluate.py --model resnet50
    python experiments/ml_training/evaluate.py --model resnet50 --external
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.ml_training.datasets import LABEL_COLUMNS

RESULTS_DIR = Path(__file__).parent.parent / "results"


def compute_auroc_with_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict:
    """Compute AUROC with bootstrap confidence intervals.

    Args:
        y_true: Ground truth labels (N,) or (N, C).
        y_prob: Predicted probabilities (N,) or (N, C).
        n_bootstrap: Number of bootstrap resamples.
        confidence_level: Confidence level (e.g. 0.95 for 95% CI).
        random_seed: Random seed for reproducibility.

    Returns:
        Dict with AUROC, CI lower, CI upper for each class.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(random_seed)

    # Handle 1D (binary) and 2D (multi-label) inputs
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_prob = y_prob.reshape(-1, 1)

    n_classes = y_true.shape[1]
    alpha = 1 - confidence_level

    results = {}
    for c in range(n_classes):
        label_name = LABEL_COLUMNS[c] if c < len(LABEL_COLUMNS) else f"class_{c}"

        # Skip if only one class present
        if len(np.unique(y_true[:, c])) < 2:
            results[label_name] = {"auroc": None, "ci_lower": None, "ci_upper": None}
            continue

        # Point estimate
        auroc = roc_auc_score(y_true[:, c], y_prob[:, c])

        # Bootstrap CIs
        bootstrap_aurocs = []
        n = len(y_true)
        for _ in range(n_bootstrap):
            indices = rng.integers(0, n, size=n)
            y_t = y_true[indices, c]
            y_p = y_prob[indices, c]
            if len(np.unique(y_t)) > 1:
                bootstrap_aurocs.append(roc_auc_score(y_t, y_p))

        if bootstrap_aurocs:
            ci_lower = float(np.percentile(bootstrap_aurocs, 100 * alpha / 2))
            ci_upper = float(np.percentile(bootstrap_aurocs, 100 * (1 - alpha / 2)))
        else:
            ci_lower = ci_upper = auroc

        results[label_name] = {
            "auroc": round(auroc, 4),
            "ci_lower": round(ci_lower, 4),
            "ci_upper": round(ci_upper, 4),
        }

    # Macro average
    valid_aurocs = [r["auroc"] for r in results.values() if r["auroc"] is not None]
    results["macro_avg"] = {
        "auroc": round(np.mean(valid_aurocs), 4) if valid_aurocs else 0.0,
        "ci_lower": (
            round(
                np.mean([r["ci_lower"] for r in results.values() if r["ci_lower"] is not None]), 4
            )
            if valid_aurocs
            else 0.0
        ),
        "ci_upper": (
            round(
                np.mean([r["ci_upper"] for r in results.values() if r["ci_upper"] is not None]), 4
            )
            if valid_aurocs
            else 0.0
        ),
    }

    return results


def compute_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    method: str = "youden_j",
) -> tuple[float, dict]:
    """Find the optimal classification threshold.

    Args:
        y_true: Binary ground truth (N,).
        y_prob: Predicted probabilities (N,).
        method: Threshold selection method ("youden_j" or "f1").

    Returns:
        Tuple of (optimal threshold, metrics at that threshold).
    """
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        roc_curve,
    )

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    if method == "youden_j":
        # Youden's J = sensitivity + specificity - 1 = TPR - FPR
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
    elif method == "f1":
        # Find threshold that maximises F1
        f1_scores = []
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            f1_scores.append(f1_score(y_true, y_pred, zero_division=0))
        best_idx = np.argmax(f1_scores)
    else:
        raise ValueError(f"Unknown method: {method}")

    optimal_threshold = float(thresholds[best_idx])
    y_pred = (y_prob >= optimal_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    metrics = {
        "threshold": round(optimal_threshold, 4),
        "sensitivity": round(tp / max(tp + fn, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "confusion_matrix": cm.tolist(),
    }

    return optimal_threshold, metrics


def compute_clinical_operating_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """Compute sensitivity at 90% specificity and specificity at 90% sensitivity.

    These are clinically relevant operating points:
    - High specificity: useful for screening (few false positives)
    - High sensitivity: useful for ruling out (few false negatives)

    Args:
        y_true: Binary ground truth (N,).
        y_prob: Predicted probabilities (N,).

    Returns:
        Dict with operating point metrics.
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1 - fpr

    # Sensitivity at 90% specificity
    idx_90spec = np.argmin(np.abs(specificity - 0.90))
    sens_at_90spec = float(tpr[idx_90spec])
    thresh_90spec = float(thresholds[idx_90spec]) if idx_90spec < len(thresholds) else 0.5

    # Specificity at 90% sensitivity
    idx_90sens = np.argmin(np.abs(tpr - 0.90))
    spec_at_90sens = float(specificity[idx_90sens])
    thresh_90sens = float(thresholds[idx_90sens]) if idx_90sens < len(thresholds) else 0.5

    return {
        "sensitivity_at_90_specificity": {
            "sensitivity": round(sens_at_90spec, 4),
            "threshold": round(thresh_90spec, 4),
        },
        "specificity_at_90_sensitivity": {
            "specificity": round(spec_at_90sens, 4),
            "threshold": round(thresh_90sens, 4),
        },
    }


def evaluate_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "model",
    n_bootstrap: int = 1000,
) -> dict:
    """Full evaluation of a model's predictions.

    Computes all primary, secondary, and statistical metrics.

    Args:
        y_true: Ground truth labels (N, num_classes) or (N,) for binary.
        y_prob: Predicted probabilities (N, num_classes) or (N,) for binary.
        model_name: Name identifier for the model.
        n_bootstrap: Number of bootstrap resamples for CIs.

    Returns:
        Comprehensive evaluation results dict.
    """
    is_binary = y_true.ndim == 1 or y_true.shape[1] == 1

    # AUROC with CIs
    auroc_results = compute_auroc_with_ci(y_true, y_prob, n_bootstrap=n_bootstrap)

    # Binary metrics (for "any" label or single-class)
    if is_binary:
        y_true_bin = y_true.ravel()
        y_prob_bin = y_prob.ravel()
    else:
        y_true_bin = y_true[:, -1]  # "any" column
        y_prob_bin = y_prob[:, -1]

    # Optimal threshold
    if len(np.unique(y_true_bin)) > 1:
        threshold, threshold_metrics = compute_optimal_threshold(y_true_bin, y_prob_bin)
        clinical_ops = compute_clinical_operating_points(y_true_bin, y_prob_bin)
    else:
        threshold_metrics = {}
        clinical_ops = {}

    results = {
        "model": model_name,
        "n_samples": len(y_true),
        "auroc": auroc_results,
        "optimal_threshold": threshold_metrics,
        "clinical_operating_points": clinical_ops,
    }

    return results


def save_results(results: dict, output_path: Path) -> None:
    """Save evaluation results to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate ICH detection model")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=["resnet50", "svm", "logistic_regression", "random_forest"],
    )
    parser.add_argument(
        "--predictions", type=str, default=None, help="Path to predictions .npz file"
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--synthetic", action="store_true", help="Run evaluation on synthetic data for testing"
    )
    args = parser.parse_args()

    if args.synthetic:
        print("Running evaluation on synthetic data...")
        rng = np.random.default_rng(42)
        n = 500

        # Generate synthetic predictions
        y_true = np.zeros((n, 6), dtype=np.int32)
        y_prob = rng.random((n, 6)).astype(np.float32)

        # Make some positive
        for i in range(n):
            if rng.random() < 0.15:
                y_true[i, 5] = 1
                subtype = rng.integers(0, 5)
                y_true[i, subtype] = 1
                # Increase predicted probability for positives
                y_prob[i, 5] += 0.3
                y_prob[i, subtype] += 0.2

        y_prob = np.clip(y_prob, 0, 1)

        results = evaluate_model(y_true, y_prob, model_name=args.model, n_bootstrap=args.bootstrap)

        print(f"\nEvaluation results for {args.model}:")
        print(f"  AUROC (macro): {results['auroc']['macro_avg']['auroc']}")
        for label in LABEL_COLUMNS:
            if results["auroc"].get(label, {}).get("auroc") is not None:
                r = results["auroc"][label]
                print(f"  {label:>20}: {r['auroc']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]")

        if results["optimal_threshold"]:
            t = results["optimal_threshold"]
            print(f"\n  Optimal threshold: {t.get('threshold', 'N/A')}")
            print(f"  Sensitivity: {t.get('sensitivity', 'N/A')}")
            print(f"  Specificity: {t.get('specificity', 'N/A')}")

        output_path = RESULTS_DIR / "deep" / f"{args.model}_evaluation.json"
        save_results(results, output_path)

    elif args.predictions:
        data = np.load(args.predictions)
        y_true = data["y_true"]
        y_prob = data["y_prob"]
        results = evaluate_model(y_true, y_prob, model_name=args.model, n_bootstrap=args.bootstrap)
        output_path = RESULTS_DIR / "deep" / f"{args.model}_evaluation.json"
        save_results(results, output_path)
    else:
        print("Provide --predictions or --synthetic flag")
        sys.exit(1)


if __name__ == "__main__":
    main()
