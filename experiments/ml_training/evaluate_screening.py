#!/usr/bin/env python3
"""
Generate evaluation figures for stroke risk screening ML models.

Generates:
    - ROC curves for all models
    - Feature importance (top features)
    - Calibration curves

Usage:
    python experiments/ml_training/evaluate_screening.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Set publication-quality matplotlib settings
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 12,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    }
)


def load_and_preprocess_data(data_path: Path) -> tuple[pd.DataFrame, pd.Series, list]:
    """Load and preprocess Kaggle stroke prediction dataset."""
    df = pd.read_csv(data_path)

    # Drop ID column
    df = df.drop(columns=["id"])

    # Target
    y = df["stroke"]

    # Features
    X = df.drop(columns=["stroke"])

    # Handle missing BMI
    X["bmi"] = X["bmi"].fillna(X["bmi"].median())

    # Encode categorical variables
    X["gender"] = X["gender"].map({"Male": 1, "Female": 0, "Other": 0})
    X["ever_married"] = X["ever_married"].map({"Yes": 1, "No": 0})

    # Work type: one-hot encode
    work_dummies = pd.get_dummies(X["work_type"], prefix="work", drop_first=True)
    X = pd.concat([X, work_dummies], axis=1)
    X = X.drop(columns=["work_type"])

    # Residence type
    X["Residence_type"] = X["Residence_type"].map({"Urban": 1, "Rural": 0})

    # Smoking status: one-hot encode
    smoking_dummies = pd.get_dummies(X["smoking_status"], prefix="smoking", drop_first=True)
    X = pd.concat([X, smoking_dummies], axis=1)
    X = X.drop(columns=["smoking_status"])

    feature_names = X.columns.tolist()

    return X, y, feature_names


def plot_roc_curves(models_data: dict[str, dict[str, np.ndarray]], output_path: Path):
    """Plot ROC curves for all models on a single plot."""
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for idx, (name, data) in enumerate(models_data.items()):
        fpr = data["fpr"]
        tpr = data["tpr"]
        roc_auc = data["auc"]

        ax.plot(fpr, tpr, lw=2, color=colors[idx], label=f"{name} (AUC = {roc_auc:.3f})")

    # Diagonal reference line
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves: Stroke Risk Screening Models")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    plt.savefig(output_path, format="pdf", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✓ ROC curves saved to {output_path}")


def plot_feature_importance(
    feature_names: list,
    lr_model: LogisticRegression,
    rf_model: RandomForestClassifier,
    output_path: Path,
    top_n: int = 12,
):
    """Plot feature importance from Logistic Regression coefficients and Random Forest."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Logistic Regression coefficients
    lr_coefs = lr_model.coef_[0]
    lr_importance = np.abs(lr_coefs)
    lr_sorted_idx = np.argsort(lr_importance)[-top_n:]

    axes[0].barh(
        [feature_names[i] for i in lr_sorted_idx],
        lr_importance[lr_sorted_idx],
        color="#1f77b4",
    )
    axes[0].set_xlabel("Absolute Coefficient")
    axes[0].set_title("Logistic Regression Feature Importance")
    axes[0].grid(True, alpha=0.3, linestyle="--", axis="x")

    # Random Forest feature importance
    rf_importance = rf_model.feature_importances_
    rf_sorted_idx = np.argsort(rf_importance)[-top_n:]

    axes[1].barh(
        [feature_names[i] for i in rf_sorted_idx],
        rf_importance[rf_sorted_idx],
        color="#ff7f0e",
    )
    axes[1].set_xlabel("Mean Decrease in Impurity")
    axes[1].set_title("Random Forest Feature Importance")
    axes[1].grid(True, alpha=0.3, linestyle="--", axis="x")

    plt.tight_layout()
    plt.savefig(output_path, format="pdf", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✓ Feature importance plot saved to {output_path}")


def plot_calibration_curves(models_data: dict[str, dict[str, np.ndarray]], output_path: Path):
    """Plot calibration curves for all models."""
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for idx, (name, data) in enumerate(models_data.items()):
        y_true = data["y_true"]
        y_proba = data["y_proba"]

        # Calibration curve with 10 bins
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_proba, n_bins=10, strategy="uniform"
        )

        ax.plot(
            mean_predicted_value,
            fraction_of_positives,
            marker="o",
            lw=2,
            color=colors[idx],
            label=name,
        )

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Calibration")

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves: Stroke Risk Screening Models")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    plt.savefig(output_path, format="pdf", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✓ Calibration curves saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-path", type=Path, default=Path("data/screening/healthcare-dataset-stroke-data.csv")
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    print("=" * 80)
    print("Stroke Risk Screening ML Evaluation")
    print("=" * 80)

    # Load data
    X, y, feature_names = load_and_preprocess_data(args.data_path)

    # Train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.random_state, stratify=y
    )

    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=args.random_state, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=args.random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=args.random_state
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", probability=True, random_state=args.random_state, class_weight="balanced"
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=args.random_state,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss",
        ),
    }

    # Train models and collect predictions
    models_data = {}
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)

        # Get probabilities
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            # SVM decision function
            y_proba = model.decision_function(X_test_scaled)
            y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)

        models_data[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": roc_auc,
            "y_true": y_test.values,
            "y_proba": y_proba,
        }

        trained_models[name] = model

    # Create output directories
    fig_dir_exp = Path("experiments/figures")
    fig_dir_thesis = Path("thesis/figures")
    fig_dir_exp.mkdir(parents=True, exist_ok=True)
    fig_dir_thesis.mkdir(parents=True, exist_ok=True)

    # Plot ROC curves
    roc_path_exp = fig_dir_exp / "screening_roc.pdf"
    roc_path_thesis = fig_dir_thesis / "screening_roc.pdf"
    plot_roc_curves(models_data, roc_path_exp)
    plot_roc_curves(models_data, roc_path_thesis)

    # Plot feature importance
    feat_path_exp = fig_dir_exp / "screening_feature_importance.pdf"
    feat_path_thesis = fig_dir_thesis / "screening_feature_importance.pdf"
    plot_feature_importance(
        feature_names,
        trained_models["Logistic Regression"],
        trained_models["Random Forest"],
        feat_path_exp,
    )
    plot_feature_importance(
        feature_names,
        trained_models["Logistic Regression"],
        trained_models["Random Forest"],
        feat_path_thesis,
    )

    # Plot calibration curves
    cal_path_exp = fig_dir_exp / "screening_calibration.pdf"
    cal_path_thesis = fig_dir_thesis / "screening_calibration.pdf"
    plot_calibration_curves(models_data, cal_path_exp)
    plot_calibration_curves(models_data, cal_path_thesis)

    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
