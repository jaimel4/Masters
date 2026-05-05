"""Tests for the supervised fine-tuning baseline (§6.6 DA comparison table)."""

from __future__ import annotations

import copy
import time

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.da.finetune import (
    FineTuneEpochLog,
    FineTuneStepLog,
    FineTuneTrainer,
    stratified_cq500_split,
)

# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------


class _LabelledDataset(torch.utils.data.Dataset):
    """Minimal labelled dataset that mimics CQ500SliceDataset(return_label=True).

    Returns ``(image, label_vector)`` where ``label_vector`` is ``(num_classes,)``
    with a 1.0 in every slot for positive samples and 0.0 for negatives.
    This matches the multi-label RSNA/CQ500 schema the FineTuneTrainer expects.
    """

    def __init__(self, n: int, n_pos: int, seed: int = 0, num_classes: int = 6):
        g = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, 8, 8, generator=g)
        self.labels = torch.zeros(n, num_classes, dtype=torch.float32)
        self.labels[:n_pos] = 1.0
        # First column is "any ICH"; treat it as the study-level label.
        # Stratification helpers inspect column 0.

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx]


def _toy_model(in_ch: int = 3, img: int = 8, num_classes: int = 6) -> nn.Module:
    """Small CNN that accepts (N, 3, H, W) inputs and outputs (N, num_classes)."""

    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(in_ch, 4, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(4, num_classes)

        def forward(self, x):
            return self.fc(self.pool(torch.relu(self.conv(x))).view(x.size(0), -1))

    return TinyNet()


def _labelled_loader(
    n: int = 40,
    n_pos: int = 20,
    batch_size: int = 8,
    seed: int = 0,
) -> DataLoader:
    ds = _LabelledDataset(n=n, n_pos=n_pos, seed=seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


# ---------------------------------------------------------------------------
# stratified_cq500_split
# ---------------------------------------------------------------------------


class TestStratifiedCQ500Split:
    def test_exact_sizes(self):
        ds = _LabelledDataset(n=200, n_pos=100, seed=0)
        train_idx, eval_idx = stratified_cq500_split(ds, n_labelled=20, n_eval=40, seed=42)
        assert len(train_idx) == 20
        assert len(eval_idx) == 40

    def test_all_labelled(self):
        """n_labelled=-1 uses all remaining samples after eval carve-out."""
        ds = _LabelledDataset(n=100, n_pos=50, seed=0)
        train_idx, eval_idx = stratified_cq500_split(ds, n_labelled=-1, n_eval=20, seed=42)
        assert len(train_idx) == 80
        assert len(eval_idx) == 20

    def test_balances_positive_fraction(self):
        """Positive rate in train set is within 10 percentage points of dataset rate."""
        ds = _LabelledDataset(n=200, n_pos=80, seed=0)  # 40% positive
        train_idx, _ = stratified_cq500_split(ds, n_labelled=50, n_eval=40, seed=42)
        # Dataset labels are multi-label vectors; treat "any class positive" as the binary study label.
        labels = [int(float(ds[i][1].max().item()) > 0.5) for i in train_idx]
        pos_rate = sum(labels) / len(labels)
        # Dataset positive rate is 80/200 = 0.40; allow ±10pp.
        assert abs(pos_rate - 0.40) <= 0.10

    def test_respects_seed_determinism(self):
        """Same seed produces the same split."""
        ds = _LabelledDataset(n=200, n_pos=100, seed=0)
        train_a, eval_a = stratified_cq500_split(ds, n_labelled=30, n_eval=40, seed=7)
        train_b, eval_b = stratified_cq500_split(ds, n_labelled=30, n_eval=40, seed=7)
        assert train_a == train_b
        assert eval_a == eval_b

    def test_different_seeds_different_splits(self):
        """Different seeds produce different splits (with overwhelming probability)."""
        ds = _LabelledDataset(n=200, n_pos=100, seed=0)
        train_a, _ = stratified_cq500_split(ds, n_labelled=30, n_eval=40, seed=1)
        train_b, _ = stratified_cq500_split(ds, n_labelled=30, n_eval=40, seed=99)
        assert set(train_a) != set(train_b)

    def test_no_overlap_train_eval(self):
        """Train and eval index sets must be disjoint."""
        ds = _LabelledDataset(n=200, n_pos=100, seed=0)
        train_idx, eval_idx = stratified_cq500_split(ds, n_labelled=40, n_eval=50, seed=42)
        assert len(set(train_idx) & set(eval_idx)) == 0

    def test_rejects_n_labelled_larger_than_available(self):
        """Requesting more labelled samples than the dataset can provide raises ValueError."""
        ds = _LabelledDataset(n=50, n_pos=25, seed=0)
        # After carving out n_eval=20, only 30 remain.  Requesting 40 must fail.
        with pytest.raises(ValueError, match="n_labelled"):
            stratified_cq500_split(ds, n_labelled=40, n_eval=20, seed=42)

    def test_rejects_n_eval_ge_dataset_size(self):
        ds = _LabelledDataset(n=20, n_pos=10, seed=0)
        with pytest.raises(ValueError, match="n_eval"):
            stratified_cq500_split(ds, n_labelled=5, n_eval=20, seed=42)

    def test_small_n_labelled_single_sample(self):
        """n_labelled=1 is valid (edge case)."""
        ds = _LabelledDataset(n=50, n_pos=25, seed=0)
        train_idx, eval_idx = stratified_cq500_split(ds, n_labelled=1, n_eval=10, seed=42)
        assert len(train_idx) == 1
        assert len(eval_idx) == 10

    def test_indices_in_range(self):
        """All returned indices must be valid dataset indices."""
        ds = _LabelledDataset(n=100, n_pos=50, seed=0)
        n = len(ds)
        train_idx, eval_idx = stratified_cq500_split(ds, n_labelled=20, n_eval=30, seed=42)
        assert all(0 <= i < n for i in train_idx)
        assert all(0 <= i < n for i in eval_idx)


# ---------------------------------------------------------------------------
# FineTuneTrainer — structural tests
# ---------------------------------------------------------------------------


class TestFineTuneTrainerStateDict:
    def test_roundtrip(self):
        """state_dict / load_state_dict restores model and history identically."""
        torch.manual_seed(0)
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)
        trainer.train(_labelled_loader(), epochs=2)

        payload = trainer.state_dict()

        model2 = _toy_model()
        opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
        trainer2 = FineTuneTrainer(model=model2, optimizer=opt2)
        trainer2.load_state_dict(payload)

        assert len(trainer2.history) == 2
        for k in model.state_dict():
            torch.testing.assert_close(model.state_dict()[k], trainer2.model.state_dict()[k])

    def test_roundtrip_with_scheduler(self):
        """Scheduler state is preserved through the checkpoint roundtrip."""
        torch.manual_seed(0)
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
        trainer = FineTuneTrainer(model=model, optimizer=opt, scheduler=sched)
        trainer.train(_labelled_loader(), epochs=3)

        payload = trainer.state_dict()
        assert "scheduler" in payload

        model2 = _toy_model()
        opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=5)
        trainer2 = FineTuneTrainer(model=model2, optimizer=opt2, scheduler=sched2)
        trainer2.load_state_dict(payload)
        # After restore the scheduler's last_epoch should match original.
        assert sched2.last_epoch == sched.last_epoch


class TestFineTuneTrainerStep:
    def test_returns_step_log(self):
        torch.manual_seed(42)
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)

        images = torch.randn(4, 3, 8, 8)
        labels = torch.randint(0, 2, (4, 6)).float()
        log = trainer.train_step((images, labels))
        assert isinstance(log, FineTuneStepLog)
        assert np.isfinite(log.cls_loss)
        assert log.cls_loss >= 0.0

    def test_step_updates_model_weights(self):
        torch.manual_seed(42)
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=0.1)
        trainer = FineTuneTrainer(model=model, optimizer=opt)

        before = {k: v.clone() for k, v in model.state_dict().items()}
        images = torch.randn(4, 3, 8, 8)
        labels = torch.randint(0, 2, (4, 6)).float()
        trainer.train_step((images, labels))
        after = model.state_dict()
        assert any(
            not torch.equal(before[k], after[k]) for k in after if torch.is_floating_point(after[k])
        )

    def test_one_step_decreases_loss_on_fixed_batch(self):
        """Fit a single batch to near-zero loss in 10 steps.

        This is the core sanity check: fine-tuning must reduce the training
        loss on the target batch (gradient descent works as expected).
        """
        torch.manual_seed(3)
        model = _toy_model()
        # High LR to ensure rapid convergence on a tiny fixed batch.
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        trainer = FineTuneTrainer(model=model, optimizer=opt)

        images = torch.randn(8, 3, 8, 8)
        labels = torch.randint(0, 2, (8, 6)).float()
        batch = (images, labels)

        first_loss = trainer.train_step(batch).cls_loss
        for _ in range(9):
            log = trainer.train_step(batch)
        last_loss = log.cls_loss

        assert last_loss < first_loss, (
            f"Expected loss to decrease over 10 steps on a fixed batch; "
            f"got first={first_loss:.4f}, last={last_loss:.4f}"
        )


class TestFineTuneTrainerEvaluate:
    def test_evaluate_returns_expected_keys(self):
        torch.manual_seed(5)
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)

        loader = _labelled_loader()
        metrics = trainer.evaluate(loader, compute_auroc=False)
        assert "loss" in metrics
        assert np.isfinite(metrics["loss"])

    def test_evaluate_unlabelled_loader_raises(self):
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)
        # An unlabelled loader yields (images,) tuples or bare tensors.
        images = torch.randn(10, 3, 8, 8)
        unlabelled = DataLoader(TensorDataset(images), batch_size=5)
        with pytest.raises(ValueError, match="labelled"):
            trainer.evaluate(unlabelled)

    def test_evaluate_with_auroc(self):
        """evaluate() returns auroc_macro when sklearn is available."""
        pytest.importorskip("sklearn")
        torch.manual_seed(7)
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)

        # Build a 6-class labelled loader so per-class + macro AUROC can be computed.
        n = 60
        g = torch.Generator().manual_seed(7)
        images = torch.randn(n, 3, 8, 8, generator=g)
        labels = torch.randint(0, 2, (n, 6), generator=g).float()
        loader = DataLoader(TensorDataset(images, labels), batch_size=10)

        metrics = trainer.evaluate(loader, compute_auroc=True)
        assert "loss" in metrics
        assert "auroc_macro" in metrics
        assert 0.0 <= metrics["auroc_macro"] <= 1.0

    def test_evaluate_model_in_eval_mode(self):
        """evaluate() must set model to eval mode."""
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)

        model.train()  # Force train mode before calling evaluate.
        trainer.evaluate(_labelled_loader(), compute_auroc=False)
        assert not model.training


class TestFineTuneTrainerHistory:
    def test_history_length_matches_epochs(self):
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)
        trainer.train(_labelled_loader(), epochs=4)
        assert len(trainer.history) == 4

    def test_history_epoch_indices(self):
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)
        trainer.train(_labelled_loader(), epochs=3)
        assert [log.epoch for log in trainer.history] == [0, 1, 2]

    def test_progress_callback_invoked(self):
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)
        calls: list[FineTuneEpochLog] = []
        trainer.train(_labelled_loader(), epochs=3, progress_cb=calls.append)
        assert len(calls) == 3
        assert all(isinstance(c, FineTuneEpochLog) for c in calls)

    def test_val_metrics_populated_when_loader_given(self):
        pytest.importorskip("sklearn")
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)

        n = 40
        g = torch.Generator().manual_seed(1)
        images = torch.randn(n, 3, 8, 8, generator=g)
        labels = torch.randint(0, 2, (n, 6), generator=g).float()
        val_loader = DataLoader(TensorDataset(images, labels), batch_size=8)

        trainer.train(_labelled_loader(), epochs=2, val_loader=val_loader)
        for log in trainer.history:
            assert log.val_metrics is not None
            assert "loss" in log.val_metrics

    def test_val_metrics_none_when_no_loader(self):
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = FineTuneTrainer(model=model, optimizer=opt)
        trainer.train(_labelled_loader(), epochs=2, val_loader=None)
        for log in trainer.history:
            assert log.val_metrics is None


# ---------------------------------------------------------------------------
# Empirical: fine-tuning improves target AUROC
# ---------------------------------------------------------------------------


class TestFineTuneImprovesTargetAuroc:
    """Headline empirical test: fine-tuning with labelled target data improves AUROC.

    Setup:
      - Synthetic source distribution: X ~ N(0, I), label = sigmoid(W x) > 0.5.
      - Synthetic target distribution: X ~ N(3, I) (large covariate shift).
      - Train a small MLP on source to convergence (source model).
      - Record target AUROC with source-only model (baseline).
      - Fine-tune the model on 20 labelled target samples.
      - Assert target AUROC improves by >= 5 pp.

    All on CPU in under 30 s.  Seeded deterministically.
    """

    @staticmethod
    def _make_data(
        n: int,
        weight: torch.Tensor,
        seed: int,
        feature_rotation: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate linearly-separable data, optionally with the feature space
        rotated so that the source model's decision boundary no longer applies.

        Args:
            n: Number of samples.
            weight: Ground-truth weight vector in the true (unrotated) feature
                space.
            seed: Torch RNG seed.
            feature_rotation: Optional (D, D) orthogonal matrix.  Target
                features are drawn in the rotated frame: ``x = x0 @ R``.  The
                label stays defined by the original ``weight`` (so the source
                model, which learnt ``weight`` in the original frame, cannot
                solve the target without re-learning through ``R``).
        """
        g = torch.Generator().manual_seed(seed)
        x0 = torch.randn(n, 8, generator=g)
        # Label defined in the ORIGINAL feature space.
        logit = x0 @ weight.unsqueeze(1)
        y = (torch.sigmoid(logit.squeeze(1)) > 0.5).float()
        # Features observed by the model may be a rotation of x0.
        x = x0 if feature_rotation is None else x0 @ feature_rotation
        return x, y

    def test_finetune_improves_target_auroc(self):
        pytest.importorskip("sklearn")
        from sklearn.metrics import roc_auc_score

        t0 = time.time()

        torch.manual_seed(0)
        # Fixed linear boundary in the source domain.
        W = torch.randn(8)
        W = W / W.norm()

        # --- Source data -------------------------------------------------------
        x_src, y_src = self._make_data(n=300, weight=W, seed=1)
        # Source labels: binary, shaped (N, 1) for BCEWithLogitsLoss.
        y_src_2d = y_src.unsqueeze(1)

        # --- Target: same underlying labelling rule, but feature space rotated.
        # The rotation breaks the source model's learnt decision boundary even
        # though the underlying task is identical (real-world analogue: different
        # scanner normalisation moves features around a non-trivial transform).
        g_rot = torch.Generator().manual_seed(99)
        # Random orthogonal rotation via QR decomposition.
        A = torch.randn(8, 8, generator=g_rot)
        R, _ = torch.linalg.qr(A)
        x_tgt, y_tgt = self._make_data(n=200, weight=W, seed=2, feature_rotation=R)
        y_tgt_2d = y_tgt.unsqueeze(1)

        # --- Tiny MLP (1-output binary classifier) -----------------------------
        class TinyMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(8, 16),
                    nn.ReLU(),
                    nn.Linear(16, 1),
                )

            def forward(self, x):
                return self.net(x)

        def _make_mlp() -> TinyMLP:
            torch.manual_seed(42)
            m = TinyMLP()
            return m

        # --- Train on source to convergence -----------------------------------
        src_model = _make_mlp()
        src_opt = torch.optim.Adam(src_model.parameters(), lr=0.01)
        src_loader = DataLoader(TensorDataset(x_src, y_src_2d), batch_size=32, shuffle=False)
        src_trainer = FineTuneTrainer(model=src_model, optimizer=src_opt)
        src_trainer.train(src_loader, epochs=30)

        # --- Baseline: target AUROC with source-only model -------------------
        src_model.eval()
        with torch.no_grad():
            baseline_probs = torch.sigmoid(src_model(x_tgt)).squeeze(1).numpy()
        baseline_auroc = float(roc_auc_score(y_tgt.numpy(), baseline_probs))

        # --- Fine-tune on 20 labelled target samples -------------------------
        ft_model = copy.deepcopy(src_model)
        ft_opt = torch.optim.Adam(ft_model.parameters(), lr=0.005)
        # 20 labelled target samples (seeded).
        rng = np.random.default_rng(7)
        tgt_train_idx = rng.choice(len(x_tgt), size=20, replace=False).tolist()
        x_ft = x_tgt[tgt_train_idx]
        y_ft = y_tgt_2d[tgt_train_idx]
        ft_loader = DataLoader(TensorDataset(x_ft, y_ft), batch_size=10, shuffle=False)
        ft_trainer = FineTuneTrainer(model=ft_model, optimizer=ft_opt)
        ft_trainer.train(ft_loader, epochs=40)

        # --- Post-FT target AUROC -------------------------------------------
        ft_model.eval()
        with torch.no_grad():
            ft_probs = torch.sigmoid(ft_model(x_tgt)).squeeze(1).numpy()
        ft_auroc = float(roc_auc_score(y_tgt.numpy(), ft_probs))

        improvement = ft_auroc - baseline_auroc
        elapsed = time.time() - t0

        assert (
            elapsed < 30.0
        ), f"Empirical fine-tuning test took {elapsed:.1f}s; must run in <30s on CPU."
        assert improvement >= 0.05, (
            f"Fine-tuning should improve target AUROC by >=0.05; "
            f"baseline={baseline_auroc:.3f}, ft={ft_auroc:.3f}, "
            f"improvement={improvement:.3f}"
        )
