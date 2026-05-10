"""Tests for :func:`stroke_engine.ml.da.eval_utils.evaluate_study_level`.

Verify that the study-level evaluator:
  (a) produces the same AUROC as the reference Ch6 notebook protocol on
      a hand-constructed example where per-slice AUROC would differ,
  (b) gives the same answer regardless of slice ordering within a study,
  (c) raises when study_names length mismatches loader output,
  (d) uses ``max`` aggregation by default.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.da.eval_utils import evaluate_study_level


class _FixedModel(nn.Module):
    """Deterministic model that returns pre-set logits per sample.

    Input batch is expected to be (N, 1) with each element an integer index
    into ``logits_by_index``. This avoids modelling an actual CNN while
    giving us full control over the per-slice scores.
    """

    def __init__(self, logits_by_index: torch.Tensor):
        super().__init__()
        self.register_buffer("table", logits_by_index)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        idx = x.long().view(-1)
        return self.table[idx]


def _make_loader(slice_indices: list[int], labels: list[list[float]]) -> DataLoader:
    images = torch.tensor(slice_indices, dtype=torch.float32).view(-1, 1)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    ds = TensorDataset(images, labels_t)
    return DataLoader(ds, batch_size=3, shuffle=False)


def test_study_level_aggregation_matches_ch6_protocol():
    """Hand-built scenario where slice-level and study-level AUROC differ.

    Two studies, 3 slices each:
        study A (label=1): slice logits [−3, −3, +5]  → max prob ≈ 0.993
        study B (label=0): slice logits [−4, −4, −4]  → max prob ≈ 0.018

    Per-slice AUROC would penalise study A's two low-scoring slices as
    false negatives. Study-level max aggregation correctly scores A > B.
    """
    # 6 slice indices: 0..5
    logits = torch.tensor(
        [
            [0, 0, 0, 0, 0, -3],  # A slice 1
            [0, 0, 0, 0, 0, -3],  # A slice 2
            [0, 0, 0, 0, 0, 5],  # A slice 3 (bleed)
            [0, 0, 0, 0, 0, -4],  # B slice 1
            [0, 0, 0, 0, 0, -4],  # B slice 2
            [0, 0, 0, 0, 0, -4],  # B slice 3
        ],
        dtype=torch.float32,
    )
    model = _FixedModel(logits)
    loader = _make_loader(
        slice_indices=[0, 1, 2, 3, 4, 5],
        labels=[
            [0, 0, 0, 0, 0, 1],  # A positive
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0],  # B negative
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
    )
    study_names = ["A", "A", "A", "B", "B", "B"]

    metrics = evaluate_study_level(
        model=model, loader=loader, study_names=study_names, device="cpu"
    )

    # Two studies, one positive (A), one negative (B). Max-aggregated probs
    # put A well above B, so AUROC = 1.0 at study level.
    assert metrics["n_studies"] == 2
    assert metrics["n_positive"] == 1
    assert metrics["auroc_any"] == pytest.approx(1.0, abs=1e-6)


def test_study_level_invariant_to_slice_order_within_study():
    """Shuffling slice order within each study must not change the metric."""
    logits = torch.tensor(
        [
            [0, 0, 0, 0, 0, -3],
            [0, 0, 0, 0, 0, -3],
            [0, 0, 0, 0, 0, 5],
            [0, 0, 0, 0, 0, -4],
            [0, 0, 0, 0, 0, -4],
            [0, 0, 0, 0, 0, -4],
        ],
        dtype=torch.float32,
    )
    model = _FixedModel(logits)
    labels_A = [0, 0, 0, 0, 0, 1]
    labels_B = [0, 0, 0, 0, 0, 0]

    # Re-order A: put bleed slice first
    loader = _make_loader(
        slice_indices=[2, 0, 1, 3, 4, 5],
        labels=[labels_A, labels_A, labels_A, labels_B, labels_B, labels_B],
    )
    study_names = ["A", "A", "A", "B", "B", "B"]
    metrics = evaluate_study_level(model=model, loader=loader, study_names=study_names)
    assert metrics["auroc_any"] == pytest.approx(1.0, abs=1e-6)


def test_raises_on_study_names_length_mismatch():
    logits = torch.zeros(3, 6)
    model = _FixedModel(logits)
    loader = _make_loader(
        slice_indices=[0, 1, 2],
        labels=[[0, 0, 0, 0, 0, 0]] * 3,
    )
    with pytest.raises(ValueError, match="study_names length"):
        evaluate_study_level(model=model, loader=loader, study_names=["A", "A"])


def test_mean_aggregation_differs_from_max():
    """Sanity check: mean-aggregation gives a different answer on a study
    where one slice is very positive and the rest are very negative.
    """
    # Study A has one strong positive (+5) and two strong negatives (−5).
    # Study B has three mild negatives (−1).
    # Max: A ≈ 0.993 > B ≈ 0.269  → AUROC 1.0
    # Mean: A ≈ (0.993 + 0.007 + 0.007) / 3 ≈ 0.336; B ≈ 0.269 → still A>B.
    # Use a case where means flip: A all near zero + one big, B moderate.
    logits = torch.tensor(
        [
            [0, 0, 0, 0, 0, 5.0],
            [0, 0, 0, 0, 0, -5.0],
            [0, 0, 0, 0, 0, -5.0],
            [0, 0, 0, 0, 0, 0.5],
            [0, 0, 0, 0, 0, 0.5],
            [0, 0, 0, 0, 0, 0.5],
        ],
        dtype=torch.float32,
    )
    model = _FixedModel(logits)
    loader = _make_loader(
        slice_indices=[0, 1, 2, 3, 4, 5],
        labels=[[0, 0, 0, 0, 0, 1]] * 3 + [[0, 0, 0, 0, 0, 0]] * 3,
    )
    names = ["A"] * 3 + ["B"] * 3

    max_m = evaluate_study_level(model=model, loader=loader, study_names=names, aggregation="max")
    loader2 = _make_loader(
        slice_indices=[0, 1, 2, 3, 4, 5],
        labels=[[0, 0, 0, 0, 0, 1]] * 3 + [[0, 0, 0, 0, 0, 0]] * 3,
    )
    mean_m = evaluate_study_level(
        model=model, loader=loader2, study_names=names, aggregation="mean"
    )

    # Max-aggregated: A's +5 slice puts it above B. AUROC = 1.
    assert max_m["auroc_any"] == pytest.approx(1.0)
    # Mean-aggregated: A's mean ≈ (0.993 + 0.007 + 0.007)/3 ≈ 0.336; B's mean ≈ 0.622.
    # So B > A under mean -> AUROC flips to 0.
    assert mean_m["auroc_any"] == pytest.approx(0.0)
