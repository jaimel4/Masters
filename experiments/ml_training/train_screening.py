#!/usr/bin/env python3
"""
Train ML models for stroke risk screening.

Dataset: Kaggle stroke prediction dataset (5110 samples, 12 features)
Models: Logistic Regression, Random Forest, Gradient Boosting, SVM, XGBoost
Evaluation: Stratified 5-fold CV with AUROC, accuracy, Brier score, sensitivity, specificity

Usage:
    python experiments/ml_training/train_screening.py --save-results
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)


def load_data(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and preprocess Kaggle stroke prediction dataset."""
    df = pd.read_csv(data_path)

    print(f"Dataset shape: {df.shape}")
    print(f"Stroke prevalence: {df['stroke'].mean():.4f} ({df['stroke'].sum()}/{len(df)})")
    print(f"Missing values:\n{df.isnull().sum()}")

    # Drop ID column
    df = df.drop(columns=["id"])

    # Target
    y = df["stroke"]

    # Features
    X = df.drop(columns=["stroke"])

    # Handle missing BMI - impute with median
    X["bmi"] = X["bmi"].fillna(X["bmi"].median())

    # Encode categorical variables
    # Gender: Male=1, Female=0, Other=0 (only 1 sample)
    X["gender"] = X["gender"].map({"Male": 1, "Female": 0, "Other": 0})

    # Ever married: Yes=1, No=0
    X["ever_married"] = X["ever_married"].map({"Yes": 1, "No": 0})

    # Work type: one-hot encode
    work_dummies = pd.get_dummies(X["work_type"], prefix="work", drop_first=True)
    X = pd.concat([X, work_dummies], axis=1)
    X = X.drop(columns=["work_type"])

    # Residence type: Urban=1, Rural=0
    X["Residence_type"] = X["Residence_type"].map({"Urban": 1, "Rural": 0})

    # Smoking status: one-hot encode
    smoking_dummies = pd.get_dummies(X["smoking_status"], prefix="smoking", drop_first=True)
    X = pd.concat([X, smoking_dummies], axis=1)
    X = X.drop(columns=["smoking_status"])

    print(f"\nFeatures after preprocessing: {X.shape[1]}")
    print(f"Feature names: {X.columns.tolist()}")

    return X, y


def train_model_cv(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train model with stratified k-fold cross-validation."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Metrics per fold
    aucs = []
    accs = []
    briers = []
    sensitivities = []
    specificities = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Train
        model.fit(X_train_scaled, y_train)

        # Predict probabilities
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_val_scaled)[:, 1]
        else:
            # SVM decision function
            y_proba = model.decision_function(X_val_scaled)
            # Normalize to [0, 1]
            y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())

        # Predict classes
        y_pred = model.predict(X_val_scaled)

        # Metrics
        auc = roc_auc_score(y_val, y_proba)
        acc = accuracy_score(y_val, y_pred)
        brier = brier_score_loss(y_val, y_proba)

        # Sensitivity and specificity
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        aucs.append(auc)
        accs.append(acc)
        briers.append(brier)
        sensitivities.append(sensitivity)
        specificities.append(specificity)

        print(
            f"  Fold {fold+1}: AUC={auc:.4f}, Acc={acc:.4f}, Brier={brier:.4f}, "
            f"Sens={sensitivity:.4f}, Spec={specificity:.4f}"
        )

    # Aggregate results
    results = {
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs)),
        "auroc_ci": [
            float(np.percentile(aucs, 2.5)),
            float(np.percentile(aucs, 97.5)),
        ],
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "brier_mean": float(np.mean(briers)),
        "brier_std": float(np.std(briers)),
        "sensitivity_mean": float(np.mean(sensitivities)),
        "sensitivity_std": float(np.std(sensitivities)),
        "specificity_mean": float(np.mean(specificities)),
        "specificity_std": float(np.std(specificities)),
    }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-path", type=Path, default=Path("data/screening/healthcare-dataset-stroke-data.csv")
    )
    parser.add_argument("--save-results", action="store_true", help="Save results JSON")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    print("=" * 80)
    print("Stroke Risk Screening ML Training")
    print("=" * 80)

    # Load data
    X, y = load_data(args.data_path)

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=args.random_state,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=args.random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=args.random_state,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            probability=True,
            random_state=args.random_state,
            class_weight="balanced",
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=args.random_state,
            scale_pos_weight=(y == 0).sum() / (y == 1).sum(),  # Handle imbalance
            eval_metric="logloss",
        ),
    }

    # Train each model
    results = {}
    for name, model in models.items():
        print(f"\n{name}")
        print("-" * 40)
        res = train_model_cv(model, X, y, n_splits=5, random_state=args.random_state)
        results[name] = res

        print("\nCross-validation results:")
        print(
            f"  AUROC: {res['auroc_mean']:.4f} ± {res['auroc_std']:.4f} "
            f"[{res['auroc_ci'][0]:.4f}, {res['auroc_ci'][1]:.4f}]"
        )
        print(f"  Accuracy: {res['accuracy_mean']:.4f} ± {res['accuracy_std']:.4f}")
        print(f"  Brier Score: {res['brier_mean']:.4f} ± {res['brier_std']:.4f}")
        print(f"  Sensitivity: {res['sensitivity_mean']:.4f} ± {res['sensitivity_std']:.4f}")
        print(f"  Specificity: {res['specificity_mean']:.4f} ± {res['specificity_std']:.4f}")

    # Save results
    if args.save_results:
        output_dir = Path("experiments/results/screening")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "ml_results.json"

        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n✓ Results saved to {output_file}")

    # Summary table
    print("\n" + "=" * 80)
    print("Summary Table")
    print("=" * 80)
    print(f"{'Model':<25} {'AUROC':<20} {'Accuracy':<12} {'Brier':<12}")
    print("-" * 80)
    for name, res in results.items():
        auroc_str = f"{res['auroc_mean']:.4f} [{res['auroc_ci'][0]:.4f}, {res['auroc_ci'][1]:.4f}]"
        acc_str = f"{res['accuracy_mean']:.4f}"
        brier_str = f"{res['brier_mean']:.4f}"
        print(f"{name:<25} {auroc_str:<20} {acc_str:<12} {brier_str:<12}")
    print("=" * 80)


if __name__ == "__main__":
    main()
