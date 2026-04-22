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
    Calibration: ECE (pre/post temperature scaling), NLL, reliability diagram data

Temperature scaling:
    A post-hoc calibration method (Guo et al. 2017) that learns a single scalar T
    on a held-out validation set.  Calibrated probabilities are obtained by dividing
    the raw logits by T before applying sigmoid.  T > 1 softens predictions
    (reduces overconfidence); T < 1 sharpens them.  Only T and the resulting ECE
    change are saved — model weights are never modified.

    Reference:
        Guo C, Pleiss G, Sun Y, Weinberger KQ (2017). "On Calibration of Modern
        Neural Networks." ICML. https://arxiv.org/abs/1706.04599

Usage:
    python experiments/ml_training/evaluate.py --model resnet50 --synthetic
    python experiments/ml_training/evaluate.py --model resnet50 --synthetic --calibrate
    python experiments/ml_training/evaluate.py --model resnet50 --predictions test.npz \\
        --calibrate --val-predictions val.npz
"""

from __future__ import annotations

import json
import sys
import warnings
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
    patient_ids: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict:
    """Compute AUROC with bootstrap confidence intervals.

    Bootstrap resamples patients (not individual slices) to avoid
    anti-conservative CIs caused by within-patient correlation.

    Args:
        y_true: Ground truth labels (N,) or (N, C).
        y_prob: Predicted probabilities (N,) or (N, C).
        patient_ids: Patient identifiers (N,). If None, falls back to slice-level
                     resampling (not recommended for correlated data).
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

    # Build patient index for resampling
    if patient_ids is not None:
        unique_patients = np.unique(patient_ids)
        patient_to_indices = {pid: np.where(patient_ids == pid)[0] for pid in unique_patients}
    else:
        warnings.warn(
            "patient_ids=None — bootstrap will use slice-level resampling; "
            "CIs may be anti-conservatively narrow",
            UserWarning,
            stacklevel=2,
        )
        # Fallback: treat each slice as independent (not recommended)
        unique_patients = np.arange(len(y_true))
        patient_to_indices = {i: np.array([i]) for i in unique_patients}

    results = {}
    for c in range(n_classes):
        label_name = LABEL_COLUMNS[c] if c < len(LABEL_COLUMNS) else f"class_{c}"

        # Skip if only one class present
        if len(np.unique(y_true[:, c])) < 2:
            results[label_name] = {"auroc": None, "ci_lower": None, "ci_upper": None}
            continue

        # Point estimate
        auroc = roc_auc_score(y_true[:, c], y_prob[:, c])

        # Bootstrap CIs — resample PATIENTS with replacement
        bootstrap_aurocs = []
        n_patients = len(unique_patients)
        for _ in range(n_bootstrap):
            # Sample patients with replacement
            sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
            # Collect all slices for these patients
            sampled_indices = np.concatenate([patient_to_indices[pid] for pid in sampled_patients])

            y_t = y_true[sampled_indices, c]
            y_p = y_prob[sampled_indices, c]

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


def delong_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
) -> dict:
    """DeLong's test for comparing two correlated AUROCs.

    Implements the fast DeLong algorithm (Sun & Xu 2014) for testing
    whether two ROC curves differ significantly. Used to compare two models
    on the same dataset.

    Args:
        y_true: Ground truth binary labels (N,).
        y_prob_a: Predicted probabilities from model A (N,).
        y_prob_b: Predicted probabilities from model B (N,).

    Returns:
        Dict with z_statistic, p_value, auroc_a, auroc_b, auroc_diff.
    """
    from scipy.stats import norm
    from sklearn.metrics import roc_auc_score

    # Compute AUROCs
    auroc_a = roc_auc_score(y_true, y_prob_a)
    auroc_b = roc_auc_score(y_true, y_prob_b)

    # Separate positive and negative examples
    pos_mask = y_true == 1
    neg_mask = y_true == 0

    prob_a_pos = y_prob_a[pos_mask]
    prob_a_neg = y_prob_a[neg_mask]
    prob_b_pos = y_prob_b[pos_mask]
    prob_b_neg = y_prob_b[neg_mask]

    n_pos = len(prob_a_pos)
    n_neg = len(prob_a_neg)

    # Vectorised pairwise comparisons (Sun & Xu 2014 structural components).
    # V10_a[i] = proportion of negatives that model A scores lower than positive i.
    # V01_a[j] = proportion of positives that model A scores higher than negative j.
    diff_a_10 = prob_a_pos[:, None] - prob_a_neg[None, :]  # (n_pos, n_neg)
    V10_a = 0.5 * (diff_a_10 > 0).astype(float) + 0.5 * (diff_a_10 == 0).astype(float)
    V10_a = V10_a.mean(axis=1)  # (n_pos,)

    diff_a_01 = prob_a_pos[None, :] - prob_a_neg[:, None]  # (n_neg, n_pos)
    V01_a = 0.5 * (diff_a_01 > 0).astype(float) + 0.5 * (diff_a_01 == 0).astype(float)
    V01_a = V01_a.mean(axis=1)  # (n_neg,)

    diff_b_10 = prob_b_pos[:, None] - prob_b_neg[None, :]  # (n_pos, n_neg)
    V10_b = 0.5 * (diff_b_10 > 0).astype(float) + 0.5 * (diff_b_10 == 0).astype(float)
    V10_b = V10_b.mean(axis=1)  # (n_pos,)

    diff_b_01 = prob_b_pos[None, :] - prob_b_neg[:, None]  # (n_neg, n_pos)
    V01_b = 0.5 * (diff_b_01 > 0).astype(float) + 0.5 * (diff_b_01 == 0).astype(float)
    V01_b = V01_b.mean(axis=1)  # (n_neg,)

    # Variance of (AUC_a - AUC_b) via Sun & Xu (2014) eq. 11:
    #   Var[AUC_a - AUC_b] = Var[V10_a - V10_b] / n_pos + Var[V01_a - V01_b] / n_neg
    s10 = V10_a - V10_b  # (n_pos,)
    s01 = V01_a - V01_b  # (n_neg,)
    var_diff = np.var(s10, ddof=1) / n_pos + np.var(s01, ddof=1) / n_neg
    se_diff = np.sqrt(max(var_diff, 0.0))

    # Z-statistic
    z_stat = (auroc_a - auroc_b) / se_diff if se_diff > 0 else 0.0
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))  # Two-tailed test

    return {
        "z_statistic": round(float(z_stat), 4),
        "p_value": round(float(p_value), 4),
        "auroc_a": round(float(auroc_a), 4),
        "auroc_b": round(float(auroc_b), 4),
        "auroc_diff": round(float(auroc_a - auroc_b), 4),
    }


def compute_brier_score(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute Brier score (mean squared error of probabilistic predictions).

    Lower Brier scores indicate better calibrated probabilities.
    Range: [0, 1], perfect predictions = 0.

    Args:
        y_true: Ground truth binary labels (N,).
        y_prob: Predicted probabilities (N,).

    Returns:
        Brier score.
    """
    return float(np.mean((y_prob - y_true) ** 2))


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Compute Expected Calibration Error (ECE).

    ECE measures the difference between predicted probabilities and actual
    outcomes across bins. A well-calibrated model should have ECE close to 0.

    Args:
        y_true: Ground truth binary labels (N,).
        y_prob: Predicted probabilities (N,).
        n_bins: Number of equal-width bins for calibration.

    Returns:
        Dict with ece, bin_confidences, bin_accuracies, bin_counts.
    """
    # Create equal-width bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    bin_confidences = []
    bin_accuracies = []
    bin_counts = []

    ece = 0.0
    n_total = len(y_true)

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers, strict=False):
        # Find samples in this bin
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        bin_count = np.sum(in_bin)

        if bin_count > 0:
            # Average confidence in this bin
            bin_confidence = np.mean(y_prob[in_bin])
            # Average accuracy in this bin
            bin_accuracy = np.mean(y_true[in_bin])

            # Weighted contribution to ECE
            ece += (bin_count / n_total) * abs(bin_confidence - bin_accuracy)

            bin_confidences.append(float(bin_confidence))
            bin_accuracies.append(float(bin_accuracy))
            bin_counts.append(int(bin_count))
        else:
            bin_confidences.append(0.0)
            bin_accuracies.append(0.0)
            bin_counts.append(0)

    return {
        "ece": round(float(ece), 4),
        "bin_confidences": [round(x, 4) for x in bin_confidences],
        "bin_accuracies": [round(x, 4) for x in bin_accuracies],
        "bin_counts": bin_counts,
    }


def compute_nll(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-7,
) -> float:
    """Compute binary negative log-likelihood (cross-entropy) of probabilistic predictions.

    NLL is a strictly proper scoring rule: minimised only when predicted probabilities
    equal the true probabilities.  Lower values indicate better calibration and
    sharper predictions.

    Args:
        y_true: Ground truth binary labels (N,).
        y_prob: Predicted probabilities (N,).
        eps: Small constant to avoid log(0).

    Returns:
        Mean NLL per sample (nats).
    """
    p = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _prob_to_logit(prob: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Convert probabilities to logits (inverse sigmoid).

    Args:
        prob: Predicted probabilities, values in (0, 1).
        eps: Clipping value to avoid log(0).

    Returns:
        Logits array with the same shape as ``prob``.
    """
    p = np.clip(prob, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def fit_temperature(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 20.0,
    n_iter: int = 100,
    eps: float = 1e-7,
) -> float:
    """Fit a temperature scalar T by minimising NLL on a validation set.

    Uses golden-section search (pure numpy, no scipy dependency) to find the
    scalar T in [t_min, t_max] that minimises the negative log-likelihood when
    the raw logits are divided by T.

    The optimisation is over logits space:
        calibrated_prob = sigmoid(logit / T)

    Args:
        y_true: Ground truth binary labels (N,).
        y_prob: Raw (uncalibrated) predicted probabilities (N,).
        t_min: Lower bound for temperature search.
        t_max: Upper bound for temperature search.
        n_iter: Number of golden-section iterations (100 gives ~1e-15 precision).
        eps: Clipping for log stability.

    Returns:
        Optimal temperature T (float).  T > 1 means the model was overconfident;
        T < 1 means it was underconfident.
    """
    logits = _prob_to_logit(y_prob, eps=eps)
    y = y_true.astype(np.float64)

    def nll(t: float) -> float:
        p = np.clip(_sigmoid(logits / t), eps, 1.0 - eps)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    # Golden-section search over [t_min, t_max]
    phi = (np.sqrt(5.0) - 1.0) / 2.0  # 1/golden_ratio ≈ 0.618
    a, b = t_min, t_max
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    for _ in range(n_iter):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c = b - phi * (b - a)
        d = a + phi * (b - a)

    return float((a + b) / 2.0)


def apply_temperature(
    y_prob: np.ndarray,
    temperature: float,
    eps: float = 1e-7,
) -> np.ndarray:
    """Apply temperature scaling to predicted probabilities.

    Converts probabilities to logits, divides by temperature, then converts
    back to probabilities.  The shape and range of the output match the input.

    Args:
        y_prob: Raw predicted probabilities, shape (N,) or (N, C).
        temperature: Learned temperature scalar (> 0).
        eps: Clipping value for logit conversion.

    Returns:
        Temperature-scaled probabilities with the same shape as ``y_prob``.
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    logits = _prob_to_logit(y_prob, eps=eps)
    return _sigmoid(logits / temperature).astype(np.float32)


def compute_calibration_summary(
    y_true: np.ndarray,
    y_prob_raw: np.ndarray,
    val_true: np.ndarray | None = None,
    val_prob_raw: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict:
    """Compute calibration metrics before and after temperature scaling.

    Fits temperature on the validation split (val_true / val_prob_raw) and
    evaluates calibration improvement on the test split (y_true / y_prob_raw).
    If no validation data is provided, temperature is fitted on the test split
    itself (optimistic estimate — treat with caution).

    Returned dict structure::

        {
          "temperature": float,           # learned T
          "uncalibrated": {
              "ece": float,
              "nll": float,
              "bin_confidences": [...],   # reliability diagram x-axis
              "bin_accuracies":  [...],   # reliability diagram y-axis
              "bin_counts":      [...],
          },
          "calibrated": {
              "ece": float,
              "nll": float,
              "bin_confidences": [...],
              "bin_accuracies":  [...],
              "bin_counts":      [...],
          },
          "ece_improvement": float,       # positive = calibration improved
          "nll_improvement": float,
          "val_split_used": bool,         # True if separate val data provided
        }

    Args:
        y_true: Ground truth binary labels for test split (N,).
        y_prob_raw: Raw uncalibrated probabilities for test split (N,).
        val_true: Ground truth binary labels for validation split (M,).
                  If None, temperature is fitted on y_true (not recommended
                  for reporting final numbers, but safe for --synthetic mode).
        val_prob_raw: Raw probabilities for validation split (M,).
        n_bins: Number of bins for ECE / reliability diagram.

    Returns:
        Dict summarising calibration before and after temperature scaling.
    """
    # Fit temperature on val split if available, else on test split
    fit_true = val_true if val_true is not None else y_true
    fit_prob = val_prob_raw if val_prob_raw is not None else y_prob_raw
    val_split_used = val_true is not None

    temperature = fit_temperature(fit_true, fit_prob)

    # Apply temperature to test probabilities
    y_prob_cal = apply_temperature(y_prob_raw, temperature)

    # Uncalibrated metrics
    ece_raw = compute_ece(y_true, y_prob_raw, n_bins=n_bins)
    nll_raw = compute_nll(y_true, y_prob_raw)

    # Calibrated metrics
    ece_cal = compute_ece(y_true, y_prob_cal, n_bins=n_bins)
    nll_cal = compute_nll(y_true, y_prob_cal)

    return {
        "temperature": round(temperature, 6),
        "uncalibrated": {
            "ece": ece_raw["ece"],
            "nll": round(nll_raw, 6),
            "bin_confidences": ece_raw["bin_confidences"],
            "bin_accuracies": ece_raw["bin_accuracies"],
            "bin_counts": ece_raw["bin_counts"],
        },
        "calibrated": {
            "ece": ece_cal["ece"],
            "nll": round(nll_cal, 6),
            "bin_confidences": ece_cal["bin_confidences"],
            "bin_accuracies": ece_cal["bin_accuracies"],
            "bin_counts": ece_cal["bin_counts"],
        },
        "ece_improvement": round(ece_raw["ece"] - ece_cal["ece"], 6),
        "nll_improvement": round(nll_raw - nll_cal, 6),
        "val_split_used": val_split_used,
    }


def save_temperature(
    temperature: float,
    model_name: str,
    output_path: Path,
    extra_meta: dict | None = None,
) -> None:
    """Save the learned temperature value to a JSON sidecar file.

    The sidecar is written alongside the model checkpoint so it can be
    loaded by the inference pipeline to produce calibrated probabilities.

    Args:
        temperature: Learned temperature scalar.
        model_name: Model identifier (e.g. "resnet50").
        output_path: Path to write the JSON file (e.g. ``best_resnet50_temperature.json``).
        extra_meta: Optional dict of additional metadata to include.
    """
    payload: dict = {
        "model": model_name,
        "temperature": temperature,
    }
    if extra_meta:
        payload.update(extra_meta)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Temperature sidecar saved to {output_path}")


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> dict:
    """McNemar's test for comparing two classifiers.

    Tests whether two classifiers have significantly different error rates
    using the contingency table of their agreements and disagreements.

    Args:
        y_true: Ground truth binary labels (N,).
        y_pred_a: Binary predictions from classifier A (N,).
        y_pred_b: Binary predictions from classifier B (N,).

    Returns:
        Dict with statistic, p_value, n_discordant, contingency_table.
    """
    from scipy.stats import chi2

    # Build contingency table
    # Rows: A correct/incorrect, Cols: B correct/incorrect
    a_correct = (y_pred_a == y_true).astype(int)
    b_correct = (y_pred_b == y_true).astype(int)

    n_both_correct = np.sum((a_correct == 1) & (b_correct == 1))
    n_both_wrong = np.sum((a_correct == 0) & (b_correct == 0))
    n_a_correct_b_wrong = np.sum((a_correct == 1) & (b_correct == 0))
    n_a_wrong_b_correct = np.sum((a_correct == 0) & (b_correct == 1))

    contingency_table = [
        [int(n_both_correct), int(n_a_correct_b_wrong)],
        [int(n_a_wrong_b_correct), int(n_both_wrong)],
    ]

    # McNemar's statistic with continuity correction
    n_discordant = n_a_correct_b_wrong + n_a_wrong_b_correct
    if n_discordant > 0:
        statistic = (abs(n_a_correct_b_wrong - n_a_wrong_b_correct) - 1) ** 2 / n_discordant
        p_value = 1 - chi2.cdf(statistic, df=1)
    else:
        statistic = 0.0
        p_value = 1.0

    return {
        "statistic": round(float(statistic), 4),
        "p_value": round(float(p_value), 4),
        "n_discordant": int(n_discordant),
        "contingency_table": contingency_table,
    }


def evaluate_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray | None = None,
    model_name: str = "model",
    n_bootstrap: int = 1000,
    calibrate: bool = False,
    val_true: np.ndarray | None = None,
    val_prob: np.ndarray | None = None,
    n_calibration_bins: int = 10,
) -> dict:
    """Full evaluation of a model's predictions.

    Computes all primary, secondary, and statistical metrics.  When
    ``calibrate=True``, also fits temperature scaling and reports calibration
    metrics before and after scaling.

    Args:
        y_true: Ground truth labels (N, num_classes) or (N,) for binary.
        y_prob: Predicted probabilities (N, num_classes) or (N,) for binary.
        patient_ids: Patient identifiers (N,) for patient-level bootstrap resampling.
        model_name: Name identifier for the model.
        n_bootstrap: Number of bootstrap resamples for CIs.
        calibrate: If True, fit temperature scaling and include calibration
                   metrics in results.  Requires that binary predictions are
                   available (uses the ``any`` column for multi-label inputs).
        val_true: Validation-split ground truth (M,) for fitting temperature.
                  If None and calibrate=True, temperature is fitted on the test
                  split (optimistic — fine for synthetic/dev mode).
        val_prob: Validation-split probabilities (M,).  Same constraint as
                  ``val_true``.
        n_calibration_bins: Number of bins for ECE / reliability diagram.

    Returns:
        Comprehensive evaluation results dict.  When ``calibrate=True`` the
        dict includes a ``calibration`` key with pre/post ECE, NLL, reliability
        diagram data, and the learned temperature.
    """
    is_binary = y_true.ndim == 1 or y_true.shape[1] == 1

    # AUROC with CIs (patient-level bootstrap)
    auroc_results = compute_auroc_with_ci(
        y_true, y_prob, patient_ids=patient_ids, n_bootstrap=n_bootstrap
    )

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

        # Brier score
        brier = compute_brier_score(y_true_bin, y_prob_bin)

        # Precision-Recall curve
        from sklearn.metrics import average_precision_score, precision_recall_curve

        pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_true_bin, y_prob_bin)
        auprc = average_precision_score(y_true_bin, y_prob_bin)
    else:
        threshold_metrics = {}
        clinical_ops = {}
        brier = None
        pr_precision = []
        pr_recall = []
        pr_thresholds = []
        auprc = None

    results = {
        "model": model_name,
        "n_samples": len(y_true),
        "auroc": auroc_results,
        "optimal_threshold": threshold_metrics,
        "clinical_operating_points": clinical_ops,
        "brier_score": round(brier, 4) if brier is not None else None,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "pr_curve": {
            "precision": (
                [round(float(p), 4) for p in pr_precision] if len(pr_precision) > 0 else []
            ),
            "recall": [round(float(r), 4) for r in pr_recall] if len(pr_recall) > 0 else [],
            "thresholds": (
                [round(float(t), 4) for t in pr_thresholds] if len(pr_thresholds) > 0 else []
            ),
        },
    }

    # --- Temperature scaling calibration (optional) ---
    if calibrate and len(np.unique(y_true_bin)) > 1:
        # Align validation split to binary "any" column if multi-label
        val_true_bin: np.ndarray | None = None
        val_prob_bin: np.ndarray | None = None
        if val_true is not None and val_prob is not None:
            val_true_bin = val_true.ravel() if val_true.ndim == 1 else val_true[:, -1]
            val_prob_bin = val_prob.ravel() if val_prob.ndim == 1 else val_prob[:, -1]

        cal_summary = compute_calibration_summary(
            y_true_bin,
            y_prob_bin,
            val_true=val_true_bin,
            val_prob_raw=val_prob_bin,
            n_bins=n_calibration_bins,
        )
        results["calibration"] = cal_summary

    return results


def compute_sample_size_auroc(
    auroc_0: float = 0.50,
    auroc_1: float = 0.75,
    alpha: float = 0.05,
    power: float = 0.80,
    prevalence: float = 0.15,
) -> dict:
    """Compute required sample size for AUROC comparison using Obuchowski 2004.

    Estimates the number of subjects needed to detect a difference between
    two AUROC values (e.g., null hypothesis AUROC=0.5 vs alternative AUROC=0.75)
    with specified type I error rate and power.

    Reference:
        Obuchowski NA (2004). "Sample size calculations in studies of test
        accuracy." Statistical Methods in Medical Research, 13(5):397-408.

    Args:
        auroc_0: Null hypothesis AUROC (e.g., 0.5 for no discrimination).
        auroc_1: Alternative hypothesis AUROC (expected performance).
        alpha: Type I error rate (default 0.05 for 95% confidence).
        power: Statistical power (default 0.80 for 80% power).
        prevalence: Disease prevalence (fraction of positive cases).

    Returns:
        Dict with n_total, n_positive, n_negative, assumptions.
    """
    from scipy.stats import norm

    # Z-scores for alpha and power
    z_alpha = norm.ppf(1 - alpha / 2)  # Two-tailed test
    z_beta = norm.ppf(power)

    # Variance approximation for AUROC under binormal model (Hanley & McNeil 1982)
    # Var(AUROC) ≈ AUROC*(1-AUROC) / (n_pos * n_neg) * correction_factor
    # Simplified correction factor from Obuchowski 2004
    q1_0 = auroc_0 / (2 - auroc_0)
    q2_0 = 2 * auroc_0**2 / (1 + auroc_0)
    var_auroc_0 = (
        auroc_0 * (1 - auroc_0)
        + (1 - prevalence - 1) * (q1_0 - auroc_0**2)
        + (prevalence - 1) * (q2_0 - auroc_0**2)
    ) / (prevalence * (1 - prevalence))

    q1_1 = auroc_1 / (2 - auroc_1)
    q2_1 = 2 * auroc_1**2 / (1 + auroc_1)
    var_auroc_1 = (
        auroc_1 * (1 - auroc_1)
        + (1 - prevalence - 1) * (q1_1 - auroc_1**2)
        + (prevalence - 1) * (q2_1 - auroc_1**2)
    ) / (prevalence * (1 - prevalence))

    # Pooled variance for two-sample comparison
    var_pooled = (var_auroc_0 + var_auroc_1) / 2

    # Sample size formula
    effect_size = auroc_1 - auroc_0
    n_total = ((z_alpha + z_beta) ** 2 * var_pooled) / (effect_size**2)

    n_positive = int(np.ceil(n_total * prevalence))
    n_negative = int(np.ceil(n_total * (1 - prevalence)))
    n_total = int(np.ceil(n_total))

    return {
        "n_total": n_total,
        "n_positive": n_positive,
        "n_negative": n_negative,
        "assumptions": {
            "auroc_null": auroc_0,
            "auroc_alternative": auroc_1,
            "alpha": alpha,
            "power": power,
            "prevalence": prevalence,
            "effect_size": round(effect_size, 4),
        },
    }


def save_results(results: dict, output_path: Path) -> None:
    """Save evaluation results to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")


def verify_train_test_leakage(
    train_patient_ids: np.ndarray,
    test_patient_ids: np.ndarray,
) -> dict:
    """Verify no patient overlap between train and test sets.

    CRITICAL: After fixing SOP/PatientID extraction (datasets.py:295), this function
    verifies that patient-level splitting is correct and no patient appears in both
    train and test sets, which would cause data leakage and inflated performance.

    NOTE: Requires real RSNA data to run. With synthetic data, this returns a
    placeholder result.

    Args:
        train_patient_ids: Array of patient IDs in training set.
        test_patient_ids: Array of patient IDs in test set.

    Returns:
        Dict with leakage status and overlap details.
    """
    train_unique = set(train_patient_ids)
    test_unique = set(test_patient_ids)
    overlap = train_unique.intersection(test_unique)

    return {
        "has_leakage": len(overlap) > 0,
        "n_train_patients": len(train_unique),
        "n_test_patients": len(test_unique),
        "n_overlap_patients": len(overlap),
        "overlap_ids": sorted(overlap)[:10],  # First 10 for brevity
    }


def compute_subgroup_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_metadata: dict[str, dict],
    patient_ids: np.ndarray,
) -> dict:
    """Compute per-subgroup AUROC analysis by age and sex.

    Subgroup analysis is critical for detecting performance disparities across
    demographics and ensuring equitable model performance (Obermeyer et al. 2019).

    NOTE: Requires real RSNA data with patient metadata. With synthetic data,
    this function returns placeholder results.

    Args:
        y_true: Ground truth labels (N, num_classes) or (N,) for binary.
        y_prob: Predicted probabilities (N, num_classes) or (N,) for binary.
        patient_metadata: Dict mapping patient_id -> {'age': int, 'sex': str}.
        patient_ids: Patient identifiers (N,).

    Returns:
        Dict with AUROC per subgroup (age bins, sex).

    References:
        Obermeyer et al. (2019): Dissecting racial bias in an algorithm, Science.
    """
    from sklearn.metrics import roc_auc_score

    # Extract binary "any ICH" column
    if y_true.ndim > 1:
        y_true_bin = y_true[:, -1] if y_true.shape[1] > 1 else y_true[:, 0]
        y_prob_bin = y_prob[:, -1] if y_prob.shape[1] > 1 else y_prob[:, 0]
    else:
        y_true_bin = y_true
        y_prob_bin = y_prob

    results = {"overall_auroc": round(float(roc_auc_score(y_true_bin, y_prob_bin)), 4)}

    # Age subgroups
    age_bins = {"<50": [], "50-70": [], ">70": []}
    for i, pid in enumerate(patient_ids):
        meta = patient_metadata.get(str(pid), {})
        age = meta.get("age")
        if age is not None:
            if age < 50:
                age_bins["<50"].append(i)
            elif age <= 70:
                age_bins["50-70"].append(i)
            else:
                age_bins[">70"].append(i)

    results["by_age"] = {}
    for group, indices in age_bins.items():
        if len(indices) > 0 and len(np.unique(y_true_bin[indices])) > 1:
            auroc = roc_auc_score(y_true_bin[indices], y_prob_bin[indices])
            results["by_age"][group] = {
                "auroc": round(float(auroc), 4),
                "n_samples": len(indices),
            }

    # Sex subgroups
    sex_groups = {"male": [], "female": []}
    for i, pid in enumerate(patient_ids):
        meta = patient_metadata.get(str(pid), {})
        sex = meta.get("sex", "").lower()
        if sex in sex_groups:
            sex_groups[sex].append(i)

    results["by_sex"] = {}
    for group, indices in sex_groups.items():
        if len(indices) > 0 and len(np.unique(y_true_bin[indices])) > 1:
            auroc = roc_auc_score(y_true_bin[indices], y_prob_bin[indices])
            results["by_sex"][group] = {
                "auroc": round(float(auroc), 4),
                "n_samples": len(indices),
            }

    return results


def compute_per_subtype_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Compute calibration (ECE + reliability diagrams) per ICH subtype.

    Per-subtype calibration is important because a model may be well-calibrated
    on aggregate (any ICH) but poorly calibrated for rare subtypes (e.g., epidural).

    NOTE: Requires real RSNA data to produce meaningful results. With synthetic data,
    ECE values are not interpretable.

    Args:
        y_true: Ground truth labels (N, 6) for all ICH subtypes.
        y_prob: Predicted probabilities (N, 6).
        n_bins: Number of bins for ECE computation.

    Returns:
        Dict with ECE per subtype.
    """
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_prob = y_prob.reshape(-1, 1)

    results = {}
    for i, label in enumerate(LABEL_COLUMNS):
        if len(np.unique(y_true[:, i])) > 1:
            ece_result = compute_ece(y_true[:, i], y_prob[:, i], n_bins=n_bins)
            results[label] = ece_result
        else:
            results[label] = {"ece": None, "note": "single class, no calibration"}

    return results


def compute_per_subtype_confusion_matrices(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Generate confusion matrices for each ICH subtype.

    Per-subtype confusion matrices reveal misclassification patterns that are
    hidden in aggregate metrics. For example, subarachnoid may have high FN rate
    while intraventricular has high FP rate.

    NOTE: Requires real RSNA data to produce meaningful results. With synthetic data,
    confusion matrices are not interpretable.

    Args:
        y_true: Ground truth labels (N, 6) for all ICH subtypes.
        y_prob: Predicted probabilities (N, 6).
        threshold: Classification threshold (default 0.5).

    Returns:
        Dict with confusion matrix per subtype.
    """
    from sklearn.metrics import confusion_matrix

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_prob = y_prob.reshape(-1, 1)

    results = {}
    for i, label in enumerate(LABEL_COLUMNS):
        y_pred = (y_prob[:, i] >= threshold).astype(int)
        cm = confusion_matrix(y_true[:, i], y_pred)

        # Handle edge case: if only one class present
        if cm.size == 1:
            if y_true[:, i].sum() == 0:
                cm = np.array([[cm[0, 0], 0], [0, 0]])
            else:
                cm = np.array([[0, 0], [0, cm[0, 0]]])

        tn, fp, fn, tp = cm.ravel()
        results[label] = {
            "confusion_matrix": cm.tolist(),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "sensitivity": round(tp / max(tp + fn, 1), 4),
            "specificity": round(tn / max(tn + fp, 1), 4),
            "ppv": round(tp / max(tp + fp, 1), 4),
            "npv": round(tn / max(tn + fn, 1), 4),
        }

    return results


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
        "--predictions", type=str, default=None, help="Path to test predictions .npz file"
    )
    parser.add_argument(
        "--val-predictions",
        type=str,
        default=None,
        dest="val_predictions",
        help=(
            "Path to validation-split predictions .npz file used to fit temperature scaling. "
            "Required for unbiased calibration when --calibrate is set. "
            "If omitted, temperature is fitted on the test split (optimistic)."
        ),
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--synthetic", action="store_true", help="Run evaluation on synthetic data for testing"
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help=(
            "Fit temperature scaling on the validation split and report ECE / NLL "
            "before and after calibration. Saves a temperature sidecar JSON alongside "
            "the evaluation results."
        ),
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=10,
        dest="calibration_bins",
        help="Number of bins for ECE and reliability diagram (default: 10)",
    )
    args = parser.parse_args()

    if args.synthetic:
        print("Running evaluation on synthetic data...")
        rng = np.random.default_rng(42)
        n = 500

        # Generate synthetic test predictions
        y_true = np.zeros((n, 6), dtype=np.int32)
        y_prob = rng.random((n, 6)).astype(np.float32)

        for i in range(n):
            if rng.random() < 0.15:
                y_true[i, 5] = 1
                subtype = rng.integers(0, 5)
                y_true[i, subtype] = 1
                y_prob[i, 5] += 0.3
                y_prob[i, subtype] += 0.2
        y_prob = np.clip(y_prob, 0, 1)

        # Generate a small synthetic validation split for temperature fitting
        val_true: np.ndarray | None = None
        val_prob: np.ndarray | None = None
        if args.calibrate:
            n_val = 200
            val_true = np.zeros((n_val, 6), dtype=np.int32)
            val_prob = rng.random((n_val, 6)).astype(np.float32)
            for i in range(n_val):
                if rng.random() < 0.15:
                    val_true[i, 5] = 1
                    val_prob[i, 5] += 0.3
            val_prob = np.clip(val_prob, 0, 1)

        results = evaluate_model(
            y_true,
            y_prob,
            model_name=args.model,
            n_bootstrap=args.bootstrap,
            calibrate=args.calibrate,
            val_true=val_true,
            val_prob=val_prob,
            n_calibration_bins=args.calibration_bins,
        )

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

        if args.calibrate and "calibration" in results:
            _print_calibration_summary(results["calibration"])

        output_path = RESULTS_DIR / "deep" / f"{args.model}_evaluation.json"
        save_results(results, output_path)

        if args.calibrate and "calibration" in results:
            temp_path = RESULTS_DIR / "deep" / f"{args.model}_temperature.json"
            save_temperature(
                results["calibration"]["temperature"],
                model_name=args.model,
                output_path=temp_path,
                extra_meta={
                    "ece_before": results["calibration"]["uncalibrated"]["ece"],
                    "ece_after": results["calibration"]["calibrated"]["ece"],
                    "nll_before": results["calibration"]["uncalibrated"]["nll"],
                    "nll_after": results["calibration"]["calibrated"]["nll"],
                    "val_split_used": results["calibration"]["val_split_used"],
                },
            )

    elif args.predictions:
        data = np.load(args.predictions)
        y_true = data["y_true"]
        y_prob = data["y_prob"]

        val_true = val_prob = None
        if args.val_predictions:
            val_data = np.load(args.val_predictions)
            val_true = val_data["y_true"]
            val_prob = val_data["y_prob"]
        elif args.calibrate:
            print(
                "Warning: --calibrate is set but --val-predictions was not provided. "
                "Temperature will be fitted on the test split (optimistic estimate)."
            )

        results = evaluate_model(
            y_true,
            y_prob,
            model_name=args.model,
            n_bootstrap=args.bootstrap,
            calibrate=args.calibrate,
            val_true=val_true,
            val_prob=val_prob,
            n_calibration_bins=args.calibration_bins,
        )

        if args.calibrate and "calibration" in results:
            _print_calibration_summary(results["calibration"])

        output_path = RESULTS_DIR / "deep" / f"{args.model}_evaluation.json"
        save_results(results, output_path)

        if args.calibrate and "calibration" in results:
            temp_path = RESULTS_DIR / "deep" / f"{args.model}_temperature.json"
            save_temperature(
                results["calibration"]["temperature"],
                model_name=args.model,
                output_path=temp_path,
                extra_meta={
                    "ece_before": results["calibration"]["uncalibrated"]["ece"],
                    "ece_after": results["calibration"]["calibrated"]["ece"],
                    "nll_before": results["calibration"]["uncalibrated"]["nll"],
                    "nll_after": results["calibration"]["calibrated"]["nll"],
                    "val_split_used": results["calibration"]["val_split_used"],
                },
            )
    else:
        print("Provide --predictions or --synthetic flag")
        sys.exit(1)


def _print_calibration_summary(cal: dict) -> None:
    """Print a human-readable calibration summary to stdout."""
    print("\n  --- Calibration (Temperature Scaling) ---")
    print(f"  Temperature T: {cal['temperature']:.4f}")
    print(
        f"  ECE  before: {cal['uncalibrated']['ece']:.4f}  "
        f"after: {cal['calibrated']['ece']:.4f}  "
        f"(delta: {cal['ece_improvement']:+.4f})"
    )
    print(
        f"  NLL  before: {cal['uncalibrated']['nll']:.4f}  "
        f"after: {cal['calibrated']['nll']:.4f}  "
        f"(delta: {cal['nll_improvement']:+.4f})"
    )
    print(f"  Val split used for fitting: {'yes' if cal['val_split_used'] else 'no (test split)'}")


if __name__ == "__main__":
    main()
