#!/usr/bin/env python3
"""
Train classical ML baselines for ICH detection.

Trains SVM (RBF kernel), Logistic Regression (L2), and Random Forest
on handcrafted features extracted from CT slices. All models perform
binary classification: "any haemorrhage" vs normal.

Protocol:
    1. Extract ~60-dim feature vectors from each slice (brain window)
    2. Binary target: "any" label from RSNA 2019
    3. GridSearchCV with 5-fold CV on training set
    4. Retrain best params on full training set
    5. Evaluate on held-out test set

Usage:
    python experiments/ml_training/train_baselines.py
    python experiments/ml_training/train_baselines.py --subset 1000
    python experiments/ml_training/train_baselines.py --synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.ml_training.datasets import (
    create_synthetic_dataset,
)
from experiments.ml_training.features import extract_features

RESULTS_DIR = Path(__file__).parent.parent / "results" / "baselines"


def get_baseline_configs() -> dict:
    """Return GridSearchCV configurations for all baseline models."""
    return {
        "svm": {
            "model_class": "sklearn.svm.SVC",
            "param_grid": {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", "auto"],
                "kernel": ["rbf"],
                "probability": [True],
            },
            "cv_folds": 5,
        },
        "logistic_regression": {
            "model_class": "sklearn.linear_model.LogisticRegression",
            "param_grid": {
                "C": [0.01, 0.1, 1.0, 10.0],
                "penalty": ["l2"],
                "solver": ["lbfgs"],
                "max_iter": [1000],
            },
            "cv_folds": 5,
        },
        "random_forest": {
            "model_class": "sklearn.ensemble.RandomForestClassifier",
            "param_grid": {
                "n_estimators": [100, 300, 500],
                "max_depth": [10, 20, 30, None],
                "min_samples_split": [2, 5],
            },
            "cv_folds": 5,
        },
    }


def create_model(model_class_str: str):
    """Instantiate a sklearn model from its class string."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    model_map = {
        "sklearn.svm.SVC": SVC,
        "sklearn.linear_model.LogisticRegression": LogisticRegression,
        "sklearn.ensemble.RandomForestClassifier": RandomForestClassifier,
    }
    cls = model_map[model_class_str]
    return cls()


def aggregate_to_patient_level(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    patient_ids: np.ndarray,
    method: str = "max",
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate slice-level predictions to patient level.

    Args:
        y_prob: Slice-level predicted probabilities (N,).
        y_true: Slice-level ground truth labels (N,).
        patient_ids: Patient identifiers (N,).
        method: Aggregation method ("max" or "mean").

    Returns:
        Tuple of (patient-level probabilities, patient-level labels).
    """
    import pandas as pd

    df = pd.DataFrame({"patient_id": patient_ids, "y_prob": y_prob, "y_true": y_true})

    # Patient has ICH if any slice does
    agg_func = {"y_prob": method, "y_true": "max"}
    patient_df = df.groupby("patient_id").agg(agg_func).reset_index()

    return patient_df["y_prob"].values, patient_df["y_true"].values


def train_and_evaluate(
    name: str,
    config: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    patient_ids_test: np.ndarray | None = None,
) -> dict:
    """Train a single baseline model with GridSearchCV and evaluate.

    Args:
        name: Model name (e.g., "svm").
        config: Model configuration dict.
        X_train: Training features.
        y_train: Training labels (binary).
        X_test: Test features.
        y_test: Test labels (binary).
        patient_ids_test: Patient IDs for test set (for patient-level aggregation).

    Returns:
        Dict with model name, best params, and evaluation metrics.
    """
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import StandardScaler

    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"{'='*60}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # GridSearchCV
    model = create_model(config["model_class"])
    grid_search = GridSearchCV(
        model,
        config["param_grid"],
        cv=config["cv_folds"],
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
    )

    start_time = time.time()
    grid_search.fit(X_train_scaled, y_train)
    train_time = time.time() - start_time

    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best CV AUROC: {grid_search.best_score_:.4f}")
    print(f"  Training time: {train_time:.1f}s")

    # Evaluate on test set
    best_model = grid_search.best_estimator_

    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test_scaled)[:, 1]
    elif hasattr(best_model, "decision_function"):
        y_prob = best_model.decision_function(X_test_scaled)
    else:
        y_prob = best_model.predict(X_test_scaled).astype(float)

    # Aggregate to patient level if patient IDs provided
    if patient_ids_test is not None:
        print(f"  Aggregating {len(y_test)} slices to patient level...")
        y_prob_patient, y_test_patient = aggregate_to_patient_level(
            y_prob, y_test, patient_ids_test, method="max"
        )
        print(f"  Patient-level evaluation: {len(y_test_patient)} patients")
        y_prob_eval = y_prob_patient
        y_test_eval = y_test_patient
        y_pred_eval = (y_prob_patient >= 0.5).astype(int)
    else:
        y_pred_eval = best_model.predict(X_test_scaled)
        y_prob_eval = y_prob
        y_test_eval = y_test

    # Compute metrics
    auroc = roc_auc_score(y_test_eval, y_prob_eval) if len(np.unique(y_test_eval)) > 1 else 0.0
    accuracy = accuracy_score(y_test_eval, y_pred_eval)
    f1 = f1_score(y_test_eval, y_pred_eval, zero_division=0)
    cm = confusion_matrix(y_test_eval, y_pred_eval)

    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    results = {
        "model": name,
        "best_params": {k: str(v) for k, v in grid_search.best_params_.items()},
        "cv_auroc": round(grid_search.best_score_, 4),
        "test_auroc": round(auroc, 4),
        "test_accuracy": round(accuracy, 4),
        "test_f1": round(f1, 4),
        "test_sensitivity": round(sensitivity, 4),
        "test_specificity": round(specificity, 4),
        "confusion_matrix": cm.tolist(),
        "train_time_seconds": round(train_time, 1),
        "n_train": len(y_train),
        "n_test": len(y_test_eval),
        "train_positive_rate": round(y_train.mean(), 4),
        "test_positive_rate": round(y_test_eval.mean(), 4),
        "patient_level_eval": patient_ids_test is not None,
    }

    print(f"  Test AUROC: {auroc:.4f}")
    print(f"  Test Accuracy: {accuracy:.4f}")
    print(f"  Test F1: {f1:.4f}")
    print(f"  Sensitivity: {sensitivity:.4f}")
    print(f"  Specificity: {specificity:.4f}")

    return results


def run_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    patient_ids_test: np.ndarray | None = None,
) -> list[dict]:
    """Train and evaluate all baseline models.

    Args:
        X_train: Training features.
        y_train: Training labels (binary: any haemorrhage).
        X_test: Test features.
        y_test: Test labels.
        patient_ids_test: Patient IDs for test set (optional, for patient-level eval).

    Returns:
        List of result dicts, one per model.
    """
    configs = get_baseline_configs()
    all_results = []

    for name, config in configs.items():
        results = train_and_evaluate(
            name, config, X_train, y_train, X_test, y_test, patient_ids_test=patient_ids_test
        )
        all_results.append(results)

        # Save individual results
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_DIR / f"{name}_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved results to {RESULTS_DIR / f'{name}_results.json'}")

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classical ML baselines for ICH detection")
    parser.add_argument(
        "--rsna-root", type=str, default="data/rsna-ich-2019", help="Path to RSNA 2019 dataset root"
    )
    parser.add_argument(
        "--patient-splits-csv",
        type=str,
        default=None,
        dest="patient_splits_csv",
        help=(
            "Path to canonical patient splits CSV (columns: ImageId, PatientID, split). "
            "Required for real RSNA data to enable patient-level splitting. "
            "If absent, building the dataset will raise ValueError unless "
            "--synthetic is used."
        ),
    )
    parser.add_argument("--subset", type=int, default=0, help="Number of samples to use (0 = all)")
    parser.add_argument(
        "--synthetic", action="store_true", help="Use synthetic data for testing the pipeline"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.synthetic:
        print("Using synthetic data for pipeline testing...")
        n_train = max(args.subset, 200)
        n_test = n_train // 4

        images_train, labels_train = create_synthetic_dataset(
            num_samples=n_train, positive_fraction=0.15, random_seed=args.seed
        )
        images_test, labels_test = create_synthetic_dataset(
            num_samples=n_test, positive_fraction=0.15, random_seed=args.seed + 1
        )

        # Extract features
        print(f"Extracting features from {n_train} training samples...")
        X_train = np.stack([extract_features(img.numpy()) for img in images_train])
        y_train = labels_train[:, 5]  # "any" column

        print(f"Extracting features from {n_test} test samples...")
        X_test = np.stack([extract_features(img.numpy()) for img in images_test])
        y_test = labels_test[:, 5]

    else:
        # Load real RSNA dataset
        from experiments.ml_training.datasets import RSNAICHDataset, create_splits

        print(f"Loading RSNA dataset from {args.rsna_root}...")
        # This requires the RSNA dataset to be downloaded
        dataset = RSNAICHDataset(
            root=args.rsna_root,
            patient_splits_csv=args.patient_splits_csv,
        )

        if len(dataset) == 0:
            print("Error: No samples found. Use --synthetic for testing.")
            sys.exit(1)

        splits = create_splits(dataset.labels_df)

        train_ds = RSNAICHDataset(
            root=args.rsna_root,
            patient_ids=splits["train"],
            patient_splits_csv=args.patient_splits_csv,
        )
        test_ds = RSNAICHDataset(
            root=args.rsna_root,
            patient_ids=splits["test"],
            patient_splits_csv=args.patient_splits_csv,
        )

        n_train = min(args.subset, len(train_ds)) if args.subset > 0 else len(train_ds)
        n_test = min(args.subset // 4, len(test_ds)) if args.subset > 0 else len(test_ds)

        print(f"Extracting features from {n_train} training samples...")
        X_train = np.stack([extract_features(train_ds[i][0].numpy()) for i in range(n_train)])
        y_train = np.array([train_ds[i][1][5].item() for i in range(n_train)])

        print(f"Extracting features from {n_test} test samples...")
        X_test = np.stack([extract_features(test_ds[i][0].numpy()) for i in range(n_test)])
        y_test = np.array([test_ds[i][1][5].item() for i in range(n_test)])

        # Extract patient IDs for patient-level evaluation
        patient_ids_test = np.array([test_ds.samples[i]["patient_id"] for i in range(n_test)])

    print(f"\nTrain: {len(y_train)} samples ({y_train.mean():.1%} positive)")
    print(f"Test:  {len(y_test)} samples ({y_test.mean():.1%} positive)")
    print(f"Feature dimension: {X_train.shape[1]}")

    # Train all baselines
    if "patient_ids_test" in locals():
        all_results = run_baselines(
            X_train, y_train, X_test, y_test, patient_ids_test=patient_ids_test
        )
    else:
        all_results = run_baselines(X_train, y_train, X_test, y_test)

    # Print summary
    print(f"\n{'='*60}")
    print("BASELINE COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<25} {'AUROC':>8} {'Sens':>8} {'Spec':>8} {'F1':>8}")
    print("-" * 60)
    for r in all_results:
        print(
            f"{r['model']:<25} {r['test_auroc']:>8.4f} "
            f"{r['test_sensitivity']:>8.4f} {r['test_specificity']:>8.4f} "
            f"{r['test_f1']:>8.4f}"
        )


if __name__ == "__main__":
    main()
