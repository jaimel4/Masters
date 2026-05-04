"""Tests for Deep CORAL (Sun & Saenko, 2016)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.da.coral import (
    CORALEpochLog,
    CORALLoss,
    CORALStepLog,
    CORALTrainer,
    FeatureHook,
    coral_loss,
    flatten_features,
)

# ---------------------------------------------------------------------------
# coral_loss
# ---------------------------------------------------------------------------


class TestCORALLoss:
    def test_same_distribution_near_zero(self):
        """Two samples drawn from the same distribution give near-zero loss."""
        torch.manual_seed(0)
        x = torch.randn(200, 32)
        y = torch.randn(200, 32)
        loss = coral_loss(x, y)
        assert loss.item() < 0.01

    def test_different_distribution_positive(self):
        """Different covariances give strictly positive loss."""
        torch.manual_seed(1)
        x = torch.randn(200, 16)
        y = torch.randn(200, 16) * 5.0 + 3.0  # scaled + shifted
        assert coral_loss(x, y).item() > 0.1

    def test_zero_when_identical(self):
        """Identical feature batches => zero CORAL loss."""
        x = torch.randn(50, 8)
        loss = coral_loss(x, x)
        assert loss.item() == pytest.approx(0.0, abs=1e-10)

    def test_symmetric(self):
        """coral_loss(a, b) == coral_loss(b, a)."""
        torch.manual_seed(2)
        a = torch.randn(50, 16)
        b = torch.randn(80, 16) * 2
        assert coral_loss(a, b).item() == pytest.approx(coral_loss(b, a).item(), rel=1e-5)

    def test_1d_input_raises(self):
        with pytest.raises(ValueError, match="2D"):
            coral_loss(torch.randn(10), torch.randn(10, 5))

    def test_3d_input_raises(self):
        with pytest.raises(ValueError, match="2D"):
            coral_loss(torch.randn(10, 5, 3), torch.randn(10, 5, 3))

    def test_feature_dim_mismatch_raises(self):
        with pytest.raises(ValueError, match="Feature dim mismatch"):
            coral_loss(torch.randn(5, 8), torch.randn(5, 16))

    def test_too_few_samples_raises(self):
        with pytest.raises(ValueError, match=">= 2"):
            coral_loss(torch.randn(1, 8), torch.randn(5, 8))

    def test_requires_grad_flow(self):
        """Loss should backprop into source features."""
        src = torch.randn(20, 8, requires_grad=True)
        tgt = torch.randn(20, 8)
        loss = coral_loss(src, tgt)
        loss.backward()
        assert src.grad is not None
        assert torch.any(src.grad != 0)

    def test_normalisation_independent_of_d(self):
        """L/d^2 scaling keeps loss magnitude comparable across feature dims."""
        torch.manual_seed(3)
        loss_16 = coral_loss(torch.randn(200, 16), torch.randn(200, 16) * 3)
        torch.manual_seed(3)
        loss_64 = coral_loss(torch.randn(200, 64), torch.randn(200, 64) * 3)
        # Not strictly equal (random seeds differ post-broadcast), but within
        # an order of magnitude.
        assert 0.1 < (loss_16 / loss_64).item() < 10.0


class TestCORALLossModule:
    def test_module_applies_weight(self):
        torch.manual_seed(4)
        src = torch.randn(50, 8)
        tgt = torch.randn(50, 8) * 4
        raw = coral_loss(src, tgt).item()
        loss_mod = CORALLoss(weight=2.5)
        assert loss_mod(src, tgt).item() == pytest.approx(raw * 2.5, rel=1e-5)

    def test_zero_weight_returns_zero(self):
        loss_mod = CORALLoss(weight=0.0)
        src = torch.randn(30, 8)
        tgt = torch.randn(30, 8) * 3
        assert loss_mod(src, tgt).item() == 0.0

    def test_negative_weight_raises(self):
        with pytest.raises(ValueError, match="weight"):
            CORALLoss(weight=-1.0)


# ---------------------------------------------------------------------------
# FeatureHook
# ---------------------------------------------------------------------------


class TestFeatureHook:
    def test_captures_submodule_output(self):
        model = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 6))
        # Name nested child "1" (ReLU); its output is (N, 16).
        with FeatureHook(model, "1") as hook:
            out = model(torch.randn(4, 10))
            assert hook.features is not None
            assert hook.features.shape == (4, 16)
            # Sanity: ReLU output == first-layer linear's positive part.
            assert torch.all(hook.features >= 0)
        assert out.shape == (4, 6)

    def test_hook_removed_on_exit(self):
        model = nn.Sequential(nn.Linear(10, 5))
        hook = FeatureHook(model, "0")
        with hook:
            pass
        # After exit, _handle must be None so no future hooks fire.
        assert hook._handle is None

    def test_missing_module_raises(self):
        model = nn.Sequential(nn.Linear(10, 5))
        with pytest.raises(AttributeError, match="submodule"):
            FeatureHook(model, "does_not_exist")

    def test_nested_attribute_path(self):
        """Dotted path walks nested modules."""

        class Nested(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Sequential(nn.Linear(10, 8))

            def forward(self, x):
                return self.block(x)

        model = Nested()
        with FeatureHook(model, "block.0") as hook:
            model(torch.randn(2, 10))
            assert hook.features is not None
            assert hook.features.shape == (2, 8)


# ---------------------------------------------------------------------------
# flatten_features
# ---------------------------------------------------------------------------


class TestFlattenFeatures:
    def test_2d_passthrough(self):
        x = torch.randn(5, 8)
        torch.testing.assert_close(flatten_features(x), x)

    def test_4d_global_avg_pool(self):
        x = torch.randn(4, 16, 7, 7)
        out = flatten_features(x)
        assert out.shape == (4, 16)
        torch.testing.assert_close(out, x.mean(dim=(2, 3)))

    def test_3d_global_avg_pool(self):
        x = torch.randn(3, 32, 5)
        out = flatten_features(x)
        assert out.shape == (3, 32)

    def test_5d_raises(self):
        with pytest.raises(ValueError, match="Unexpected"):
            flatten_features(torch.randn(2, 3, 4, 5, 6))


# ---------------------------------------------------------------------------
# CORALTrainer
# ---------------------------------------------------------------------------


def _toy_model(in_dim: int = 10, hidden: int = 16, num_classes: int = 6) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, num_classes),
    )


def _source_loader(
    n: int = 40,
    in_dim: int = 10,
    num_classes: int = 6,
    batch_size: int = 10,
    seed: int = 0,
) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g)
    y = torch.randint(0, 2, (n, num_classes), generator=g).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def _target_loader(
    n: int = 40, in_dim: int = 10, batch_size: int = 10, seed: int = 1, scale: float = 3.0
) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g) * scale  # domain shift
    return DataLoader(TensorDataset(x), batch_size=batch_size)


class TestCORALTrainer:
    def test_rejects_negative_coral_weight(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        with pytest.raises(ValueError, match="coral_weight"):
            CORALTrainer(model, "1", opt, coral_weight=-1)

    def test_rejects_negative_warmup(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        with pytest.raises(ValueError, match="warmup_epochs"):
            CORALTrainer(model, "1", opt, coral_weight=1, warmup_epochs=-1)

    def test_warmup_schedule(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = CORALTrainer(model, "1", opt, coral_weight=4.0, warmup_epochs=4)
        # Epoch 0 -> 1/4; epoch 1 -> 2/4; epoch 3 -> 4/4; epoch 10 -> final.
        assert trainer._current_coral_weight(0) == 1.0
        assert trainer._current_coral_weight(1) == 2.0
        assert trainer._current_coral_weight(3) == 4.0
        assert trainer._current_coral_weight(10) == 4.0

    def test_warmup_zero_returns_final_immediately(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = CORALTrainer(model, "1", opt, coral_weight=5.0, warmup_epochs=0)
        assert trainer._current_coral_weight(0) == 5.0

    def test_train_step_returns_log_with_finite_losses(self):
        torch.manual_seed(42)
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        trainer = CORALTrainer(model, "1", opt, coral_weight=1.0)

        src_x = torch.randn(8, 10)
        src_y = torch.randint(0, 2, (8, 6)).float()
        tgt_x = torch.randn(8, 10) * 2.0

        log = trainer.train_step((src_x, src_y), tgt_x)
        assert isinstance(log, CORALStepLog)
        assert np.isfinite(log.cls_loss)
        assert np.isfinite(log.coral_loss)
        assert np.isfinite(log.total_loss)
        # total >= cls (coral term non-negative)
        assert log.total_loss >= log.cls_loss - 1e-6

    def test_train_step_updates_model(self):
        torch.manual_seed(42)
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
        trainer = CORALTrainer(model, "1", opt, coral_weight=0.5)

        before = {k: v.clone() for k, v in model.state_dict().items()}
        trainer.train_step(
            (torch.randn(8, 10), torch.randint(0, 2, (8, 6)).float()),
            torch.randn(8, 10) * 2,
        )
        after = model.state_dict()
        assert any(
            not torch.equal(before[k], after[k]) for k in after if torch.is_floating_point(after[k])
        )

    def test_train_epoch_returns_log(self):
        torch.manual_seed(42)
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        trainer = CORALTrainer(model, "1", opt, coral_weight=1.0)
        log = trainer.train_epoch(_source_loader(), _target_loader(), epoch_index=0)
        assert isinstance(log, CORALEpochLog)
        assert log.n_source_batches == 4
        assert log.n_target_batches == 4

    def test_train_cycles_shorter_target_loader(self):
        """When target loader has fewer batches, it's recycled."""
        torch.manual_seed(42)
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        trainer = CORALTrainer(model, "1", opt, coral_weight=1.0)

        # Source has 4 batches, target only 2 (should cycle).
        src_loader = _source_loader(n=40, batch_size=10)
        tgt_loader = _target_loader(n=20, batch_size=10)
        log = trainer.train_epoch(src_loader, tgt_loader, epoch_index=0)
        assert log.n_source_batches == 4
        assert log.n_target_batches == 4  # cycled

    def test_full_train_records_history(self):
        torch.manual_seed(42)
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        trainer = CORALTrainer(model, "1", opt, coral_weight=0.5, warmup_epochs=2)
        trainer.train(_source_loader(), _target_loader(), epochs=3)
        assert len(trainer.history) == 3
        assert [log.epoch for log in trainer.history] == [0, 1, 2]

    def test_training_reduces_classification_loss(self):
        """Over a few epochs on easy synthetic data, cls_loss should drop."""
        torch.manual_seed(7)
        model = _toy_model()
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        trainer = CORALTrainer(model, "1", opt, coral_weight=0.1)
        history = trainer.train(
            _source_loader(n=120, batch_size=16, seed=0),
            _target_loader(n=80, batch_size=16, seed=1, scale=3.0),
            epochs=5,
        )
        assert history[-1].cls_loss < history[0].cls_loss

    def test_coral_reduces_feature_divergence(self):
        """Deep CORAL should reduce the CORAL loss over training vs no-DA."""
        torch.manual_seed(12)
        model_a = _toy_model()
        model_b = copy.deepcopy(model_a)

        opt_a = torch.optim.Adam(model_a.parameters(), lr=0.05)
        opt_b = torch.optim.Adam(model_b.parameters(), lr=0.05)

        # Trainer A uses CORAL; Trainer B does not (coral_weight=0).
        trainer_a = CORALTrainer(model_a, "1", opt_a, coral_weight=5.0)
        trainer_b = CORALTrainer(model_b, "1", opt_b, coral_weight=0.0)

        src = _source_loader(n=120, batch_size=16, seed=0)
        tgt = _target_loader(n=120, batch_size=16, seed=1, scale=3.0)

        trainer_a.train(src, tgt, epochs=5)
        trainer_b.train(src, tgt, epochs=5)

        # Measure final feature divergence on the same target batches.
        model_a.eval()
        model_b.eval()
        all_src = torch.cat([x for x, _ in src], dim=0)
        all_tgt = torch.cat([x for (x,) in tgt], dim=0)

        with FeatureHook(model_a, "1") as h:
            _ = model_a(all_src)
            sa = flatten_features(h.features).detach()
            _ = model_a(all_tgt)
            ta = flatten_features(h.features).detach()
        with FeatureHook(model_b, "1") as h:
            _ = model_b(all_src)
            sb = flatten_features(h.features).detach()
            _ = model_b(all_tgt)
            tb = flatten_features(h.features).detach()

        coral_a = coral_loss(sa, ta).item()
        coral_b = coral_loss(sb, tb).item()
        assert coral_a < coral_b

    def test_evaluate_on_labeled_loader(self):
        torch.manual_seed(5)
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = CORALTrainer(model, "1", opt, coral_weight=1.0)
        metrics = trainer.evaluate(_source_loader(), compute_auroc=False)
        assert "loss" in metrics
        assert np.isfinite(metrics["loss"])

    def test_evaluate_unlabeled_raises(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = CORALTrainer(model, "1", opt, coral_weight=1.0)
        with pytest.raises(ValueError, match="labelled"):
            trainer.evaluate(_target_loader())

    def test_state_dict_roundtrip(self):
        torch.manual_seed(0)
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = CORALTrainer(model, "1", opt, coral_weight=1.0)
        trainer.train(_source_loader(), _target_loader(), epochs=1)

        payload = trainer.state_dict()
        model2 = _toy_model()
        opt2 = torch.optim.SGD(model2.parameters(), lr=0.01)
        trainer2 = CORALTrainer(model2, "1", opt2, coral_weight=1.0)
        trainer2.load_state_dict(payload)

        assert len(trainer2.history) == 1
        for k in model.state_dict():
            torch.testing.assert_close(model.state_dict()[k], trainer2.model.state_dict()[k])

    def test_progress_callback_invoked(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = CORALTrainer(model, "1", opt, coral_weight=1.0)
        calls: list[CORALEpochLog] = []
        trainer.train(
            _source_loader(),
            _target_loader(),
            epochs=2,
            progress_cb=calls.append,
        )
        assert len(calls) == 2
        assert all(isinstance(c, CORALEpochLog) for c in calls)


# Import copy at module level (used inside tests).
import copy  # noqa: E402
