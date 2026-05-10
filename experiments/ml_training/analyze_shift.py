#!/usr/bin/env python3
"""Domain-shift analysis for RSNA (source) vs CQ500 (target).

Consumes feature NPZs produced by the Kaggle extraction notebook
(experiments/notebooks/phase-b-shift/extract_features.ipynb) and produces:

  - KL divergence / Jensen-Shannon divergence of HU-intensity distributions
  - Wasserstein-1 distance of HU-intensity distributions
  - Label shift (prevalence delta per subtype)
  - A-distance (proxy) via a logistic-regression domain classifier on
    DenseNet-121 penultimate features
  - 2D t-SNE embedding of penultimate features coloured by domain

Outputs:
  experiments/results/shift_analysis.json
  experiments/figures/shift_hu_histograms.pdf
  experiments/figures/shift_tsne.pdf
  experiments/figures/shift_label_prevalence.pdf

Usage:
    python experiments/ml_training/analyze_shift.py \\
        --rsna-npz experiments/results/rsna_shift_features.npz \\
        --cq500-npz experiments/results/cq500_shift_features.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

LABEL_COLUMNS = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    return float(np.sum(p * np.log(p / q)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def histogram_pmf(samples: np.ndarray, bins: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(samples, bins=bins, density=False)
    total = hist.sum()
    return hist / total if total > 0 else hist.astype(float)


def a_distance(feat_src: np.ndarray, feat_tgt: np.ndarray, seed: int = 0) -> dict:
    """Ben-David A-distance proxy: 2 * (1 - 2*err) from a domain classifier."""
    X = np.concatenate([feat_src, feat_tgt], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(len(feat_src)), np.ones(len(feat_tgt))]).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", n_jobs=1)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    err = 1.0 - acc
    a_dist = 2.0 * (1.0 - 2.0 * err)
    return {
        "classifier_accuracy": float(acc),
        "error": float(err),
        "a_distance": float(max(0.0, a_dist)),
    }


def plot_hu_histograms(rsna_hu: np.ndarray, cq500_hu: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(-100, 200, 80)
    ax.hist(
        rsna_hu,
        bins=bins,
        density=True,
        alpha=0.55,
        label=f"RSNA (n={len(rsna_hu):,})",
        color="#1f77b4",
    )
    ax.hist(
        cq500_hu,
        bins=bins,
        density=True,
        alpha=0.55,
        label=f"CQ500 (n={len(cq500_hu):,})",
        color="#d62728",
    )
    ax.set_xlabel("Hounsfield Units (brain window, −100 to 200)")
    ax.set_ylabel("Density")
    ax.set_title("HU Intensity Distribution: RSNA vs CQ500")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_tsne(
    feat_src: np.ndarray, feat_tgt: np.ndarray, out: Path, max_per_domain: int = 2000, seed: int = 0
) -> None:
    rng = np.random.default_rng(seed)
    idx_s = rng.choice(len(feat_src), size=min(max_per_domain, len(feat_src)), replace=False)
    idx_t = rng.choice(len(feat_tgt), size=min(max_per_domain, len(feat_tgt)), replace=False)
    X = np.concatenate([feat_src[idx_s], feat_tgt[idx_t]], axis=0).astype(np.float32)
    domain = np.concatenate([np.zeros(len(idx_s)), np.ones(len(idx_t))])

    tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca", learning_rate="auto")
    emb = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        emb[domain == 0, 0], emb[domain == 0, 1], s=6, alpha=0.5, color="#1f77b4", label="RSNA"
    )
    ax.scatter(
        emb[domain == 1, 0], emb[domain == 1, 1], s=6, alpha=0.5, color="#d62728", label="CQ500"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("t-SNE of DenseNet-121 Features (penultimate, 1024-d)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_label_prevalence(rsna_prev: dict, cq500_prev: dict, out: Path) -> None:
    labels = list(rsna_prev.keys())
    x = np.arange(len(labels))
    r = [rsna_prev[k] for k in labels]
    c = [cq500_prev[k] for k in labels]

    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.38
    ax.bar(x - w / 2, r, w, label="RSNA", color="#1f77b4")
    ax.bar(x + w / 2, c, w, label="CQ500", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Prevalence")
    ax.set_title("Label Prevalence: RSNA vs CQ500")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--rsna-npz", type=Path, default=root / "experiments/results/rsna_shift_features.npz"
    )
    ap.add_argument(
        "--cq500-npz", type=Path, default=root / "experiments/results/cq500_shift_features.npz"
    )
    ap.add_argument("--fig-dir", type=Path, default=root / "experiments/figures")
    ap.add_argument(
        "--out-json", type=Path, default=root / "experiments/results/shift_analysis.json"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not args.rsna_npz.exists() or not args.cq500_npz.exists():
        raise SystemExit(
            f"Missing NPZ input(s):\n  rsna: {args.rsna_npz} "
            f"(exists={args.rsna_npz.exists()})\n  cq500: {args.cq500_npz} "
            f"(exists={args.cq500_npz.exists()})\n"
            "Run the Kaggle notebook extract_features.ipynb first."
        )

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    rsna = np.load(args.rsna_npz, allow_pickle=True)
    cq500 = np.load(args.cq500_npz, allow_pickle=True)

    rsna_feat = rsna["features"].astype(np.float32)
    cq500_feat = cq500["features"].astype(np.float32)
    rsna_hu = rsna["hu_samples"].astype(np.float32).ravel()
    cq500_hu = cq500["hu_samples"].astype(np.float32).ravel()
    rsna_lab = rsna["labels"]
    cq500_lab = cq500["labels"]

    # HU divergences
    bins = np.linspace(-100, 200, 80)
    p_rsna = histogram_pmf(rsna_hu, bins)
    p_cq = histogram_pmf(cq500_hu, bins)
    hu = {
        "kl_rsna_to_cq500": kl_divergence(p_rsna, p_cq),
        "kl_cq500_to_rsna": kl_divergence(p_cq, p_rsna),
        "jensen_shannon": js_divergence(p_rsna, p_cq),
        "wasserstein_1": float(wasserstein_distance(rsna_hu, cq500_hu)),
        "rsna_mean": float(rsna_hu.mean()),
        "cq500_mean": float(cq500_hu.mean()),
        "rsna_std": float(rsna_hu.std()),
        "cq500_std": float(cq500_hu.std()),
    }

    # Label shift
    rsna_cols = list(rsna["label_cols"]) if "label_cols" in rsna.files else LABEL_COLUMNS
    cq500_cols = list(cq500["label_cols"]) if "label_cols" in cq500.files else LABEL_COLUMNS

    # CQ500 is single-channel (any-ICH binary); RSNA is multi-label (6 subtypes).
    # Compare only the "any" channel which is present in both.
    if cq500_lab.ndim == 1:
        cq500_cols = ["any"]
        cq500_lab_2d = cq500_lab.reshape(-1, 1)
    else:
        cq500_lab_2d = cq500_lab

    shared = [c for c in rsna_cols if c in cq500_cols]
    rsna_prev = {c: float(rsna_lab[:, rsna_cols.index(c)].mean()) for c in shared}
    cq500_prev = {c: float(cq500_lab_2d[:, cq500_cols.index(c)].mean()) for c in shared}
    label_shift = {
        c: {"rsna": rsna_prev[c], "cq500": cq500_prev[c], "delta": cq500_prev[c] - rsna_prev[c]}
        for c in shared
    }

    # A-distance from features
    a = a_distance(rsna_feat, cq500_feat, seed=args.seed)

    # Figures
    plot_hu_histograms(rsna_hu, cq500_hu, args.fig_dir / "shift_hu_histograms.pdf")
    plot_label_prevalence(rsna_prev, cq500_prev, args.fig_dir / "shift_label_prevalence.pdf")
    plot_tsne(rsna_feat, cq500_feat, args.fig_dir / "shift_tsne.pdf", seed=args.seed)

    summary = {
        "n_rsna": int(len(rsna_feat)),
        "n_cq500": int(len(cq500_feat)),
        "feature_dim": int(rsna_feat.shape[1]),
        "hu_divergence": hu,
        "label_shift": label_shift,
        "a_distance": a,
        "seed": args.seed,
    }
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nWrote: {args.out_json}")
    print(f"Figures in: {args.fig_dir}")


if __name__ == "__main__":
    main()
