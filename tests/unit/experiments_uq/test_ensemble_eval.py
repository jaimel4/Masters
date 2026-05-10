"""Tests for :mod:`experiments.uq.ensemble_eval`.

Small, focused tests that do not require real model checkpoints:
  * ``per_seed_auroc`` + ``ensemble_auroc`` match the reference sklearn
    implementation on hand-constructed data.
  * ``selective_prediction_curve`` monotonically increases accuracy as
    coverage shrinks in a synthetic "easy-hard" partition.
  * ``study_level_from_slice_probs`` max-aggregates per study before AUROC
    and reports a distinct ensemble AUROC.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.uq.ensemble_eval import (
    ensemble_auroc,
    per_seed_auroc,
    selective_prediction_curve,
    study_level_from_slice_probs,
)


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_per_seed_and_ensemble_auroc_match_sklearn():
    rng = _rng()
    # 200 samples, 4 seeds with increasing quality.
    labels = rng.integers(0, 2, size=200).astype(np.float32)
    probs_per_seed = {
        42: np.clip(labels * 0.4 + rng.normal(0.3, 0.25, size=200), 0, 1).astype(np.float32),
        123: np.clip(labels * 0.6 + rng.normal(0.2, 0.2, size=200), 0, 1).astype(np.float32),
        789: np.clip(labels * 0.7 + rng.normal(0.15, 0.15, size=200), 0, 1).astype(np.float32),
        1024: np.clip(labels * 0.8 + rng.normal(0.1, 0.1, size=200), 0, 1).astype(np.float32),
    }

    from sklearn.metrics import roc_auc_score

    seeded = per_seed_auroc(probs_per_seed, labels)
    for s, p in probs_per_seed.items():
        assert seeded[s] == pytest.approx(roc_auc_score(labels, p))

    mean_probs = np.mean(np.stack(list(probs_per_seed.values()), axis=0), axis=0)
    assert ensemble_auroc(probs_per_seed, labels) == pytest.approx(
        roc_auc_score(labels, mean_probs)
    )


def test_ensemble_auroc_none_on_single_class():
    labels = np.zeros(50, dtype=np.float32)
    probs_per_seed = {42: np.zeros(50, dtype=np.float32)}
    assert ensemble_auroc(probs_per_seed, labels) is None
    assert per_seed_auroc(probs_per_seed, labels) == {}


def test_selective_prediction_monotone_accuracy():
    """Synthetic partition: half the samples are 'easy' (seeds agree), half
    'hard' (seeds diverge and models are often wrong). Coverage shrinking
    to the easy half should push accuracy toward 1.0.
    """
    n_easy, n_hard = 100, 100
    labels = np.concatenate([np.ones(n_easy), np.zeros(n_hard)]).astype(np.float32)

    # Easy: all seeds output ~0.9 for positives (correct, low std).
    easy_probs = np.tile(np.full((1, n_easy), 0.9, dtype=np.float32), (4, 1))
    # Hard: each seed outputs a random value in [0.2, 0.8] — high std, wrong half the time.
    rng = _rng()
    hard_probs = rng.uniform(0.2, 0.8, size=(4, n_hard)).astype(np.float32)

    stacked = np.concatenate([easy_probs, hard_probs], axis=1)  # (4, 200)
    probs_per_seed = {42: stacked[0], 123: stacked[1], 789: stacked[2], 1024: stacked[3]}

    curve = selective_prediction_curve(probs_per_seed, labels)
    # Smallest threshold keeps only easy samples (std≈0) — accuracy should be 1.0.
    smallest = min(curve, key=lambda r: r["std_threshold"])
    assert smallest["coverage"] == pytest.approx(0.5, abs=0.02)
    assert smallest["accuracy"] == pytest.approx(1.0)
    # Largest threshold keeps everyone — accuracy is ~0.75 (easy all correct + hard random).
    largest = max(curve, key=lambda r: r["std_threshold"])
    assert largest["coverage"] == pytest.approx(1.0)
    assert largest["accuracy"] < smallest["accuracy"]


def test_study_level_aggregates_via_max():
    # Two studies, 3 slices each.
    # A (label=1): seed probs escalate across slices; max per seed ≈ 0.9.
    # B (label=0): low probs across slices; max ≈ 0.2.
    probs_per_seed = {
        42: np.array([0.1, 0.2, 0.9, 0.1, 0.15, 0.2], dtype=np.float32),
        123: np.array([0.05, 0.3, 0.85, 0.05, 0.1, 0.15], dtype=np.float32),
        789: np.array([0.2, 0.25, 0.95, 0.1, 0.15, 0.18], dtype=np.float32),
        1024: np.array([0.1, 0.2, 0.8, 0.08, 0.12, 0.22], dtype=np.float32),
    }
    labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.float32)
    study_names = ["A", "A", "A", "B", "B", "B"]

    out = study_level_from_slice_probs(probs_per_seed, labels, study_names)
    assert out["n_studies"] == 2
    assert out["n_positive"] == 1
    # All 4 seeds cleanly separate the studies at study level → AUROC 1.0.
    assert out["ensemble_auroc"] == pytest.approx(1.0)
    for s in probs_per_seed:
        assert out["per_seed_auroc"][str(s)] == pytest.approx(1.0)
    # Ensemble disagreement non-negative.
    assert out["mean_disagreement"] >= 0.0
