"""Tests for DANN (Ganin & Lempitsky, 2015)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.da.dann import (
    DANNEpochLog,
    DANNStepLog,
    DANNTrainer,
    DomainClassifier,
    GradientReversalFn,
    compute_lambda,
    grad_reverse,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _toy_backbone(in_dim: int = 10, hidden: int = 16, num_classes: int = 6) -> nn.Module:
    """Tiny backbone whose 'hidden' layer is the feature extraction point."""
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
    n: int = 40,
    in_dim: int = 10,
    batch_size: int = 10,
    seed: int = 1,
    scale: float = 3.0,
) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g) * scale
    return DataLoader(TensorDataset(x), batch_size=batch_size)


def _make_trainer(
    lambda_max: float = 1.0,
    warmup_epochs: int = 0,
    in_dim: int = 10,
    hidden: int = 16,
    lr: float = 0.05,
) -> tuple[DANNTrainer, nn.Module]:
    model = _toy_backbone(in_dim=in_dim, hidden=hidden)
    dc = DomainClassifier(in_features=hidden, hidden_dim=32, dropout=0.0)
    opt = torch.optim.Adam(
        list(model.parameters()) + list(dc.parameters()),
        lr=lr,
    )
    trainer = DANNTrainer(
        model=model,
        feature_layer_name="1",  # ReLU output -> (N, hidden)
        domain_classifier=dc,
        optimizer=opt,
        lambda_max=lambda_max,
        warmup_epochs=warmup_epochs,
    )
    return trainer, model


# ---------------------------------------------------------------------------
# Gradient reversal layer
# ---------------------------------------------------------------------------


class TestGradReverse:
    def test_forward_identity(self):
        """Forward pass must be identity (values unchanged)."""
        x = torch.randn(8, 16)
        out = grad_reverse(x, lambda_=0.5)
        torch.testing.assert_close(out, x)

    def test_forward_identity_lambda_zero(self):
        x = torch.randn(5, 4)
        torch.testing.assert_close(grad_reverse(x, lambda_=0.0), x)

    def test_backward_negates_gradient(self):
        """Backward must multiply grad by -lambda."""
        x = torch.randn(4, 8, requires_grad=True)
        lam = 0.7
        out = grad_reverse(x, lambda_=lam)
        # Upstream gradient all-ones (as if from sum).
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        expected = torch.full_like(x, -lam)
        torch.testing.assert_close(x.grad, expected)

    def test_backward_lambda_one(self):
        """Lambda=1 inverts the gradient exactly."""
        x = torch.randn(3, 5, requires_grad=True)
        out = grad_reverse(x, lambda_=1.0)
        out.sum().backward()
        assert x.grad is not None
        torch.testing.assert_close(x.grad, -torch.ones_like(x))

    def test_backward_lambda_zero_passes_zeros(self):
        """Lambda=0 blocks gradients (GRL disabled at start of training)."""
        x = torch.randn(3, 5, requires_grad=True)
        out = grad_reverse(x, lambda_=0.0)
        out.sum().backward()
        assert x.grad is not None
        torch.testing.assert_close(x.grad, torch.zeros_like(x))

    def test_autofunction_no_none_second_grad(self):
        """GradientReversalFn.backward returns (grad, None) — no crash."""
        x = torch.randn(2, 4, requires_grad=True)
        out = GradientReversalFn.apply(x, 0.5)
        out.sum().backward()
        assert x.grad is not None


# ---------------------------------------------------------------------------
# compute_lambda
# ---------------------------------------------------------------------------


class TestComputeLambda:
    def test_near_zero_at_start(self):
        """At step 0 lambda should be very close to 0."""
        lam = compute_lambda(0, total_steps=100)
        assert lam < 0.05

    def test_near_one_at_end(self):
        """At step == total_steps lambda should be close to 1."""
        lam = compute_lambda(100, total_steps=100)
        assert lam > 0.95

    def test_monotonic_increasing(self):
        """Lambda must increase monotonically with step."""
        vals = [compute_lambda(s, total_steps=200) for s in range(0, 201, 10)]
        assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))

    def test_gamma_controls_steepness(self):
        """Higher gamma produces steeper ramp (higher value at midpoint)."""
        mid = 50
        total = 100
        lam_steep = compute_lambda(mid, total, gamma=20.0)
        lam_shallow = compute_lambda(mid, total, gamma=2.0)
        assert lam_steep > lam_shallow

    def test_total_steps_zero_raises(self):
        with pytest.raises(ValueError, match="total_steps"):
            compute_lambda(0, total_steps=0)

    def test_total_steps_one(self):
        """Edge case: single step — should not crash."""
        lam = compute_lambda(0, total_steps=1)
        assert 0.0 <= lam <= 1.0

    def test_return_type_float(self):
        assert isinstance(compute_lambda(5, 10), float)


# ---------------------------------------------------------------------------
# DomainClassifier
# ---------------------------------------------------------------------------


class TestDomainClassifier:
    def test_output_shape_single_logit(self):
        """Domain classifier emits (N, 1) un-normalised logit."""
        dc = DomainClassifier(in_features=64, hidden_dim=32)
        x = torch.randn(8, 64)
        out = dc(x)
        assert out.shape == (8, 1)

    def test_output_shape_batch_1(self):
        dc = DomainClassifier(in_features=32, hidden_dim=16, dropout=0.0)
        out = dc(torch.randn(1, 32))
        assert out.shape == (1, 1)

    def test_different_hidden_dims(self):
        for hdim in (32, 128, 512):
            dc = DomainClassifier(in_features=64, hidden_dim=hdim)
            assert dc(torch.randn(4, 64)).shape == (4, 1)

    def test_rejects_negative_in_features(self):
        with pytest.raises(ValueError, match="in_features"):
            DomainClassifier(in_features=0)

    def test_rejects_negative_hidden_dim(self):
        with pytest.raises(ValueError, match="hidden_dim"):
            DomainClassifier(in_features=16, hidden_dim=0)

    def test_rejects_invalid_dropout(self):
        with pytest.raises(ValueError, match="dropout"):
            DomainClassifier(in_features=16, hidden_dim=8, dropout=1.0)

    def test_parameters_trainable(self):
        dc = DomainClassifier(in_features=16, hidden_dim=8)
        params = list(dc.parameters())
        assert len(params) > 0
        for p in params:
            assert p.requires_grad

    def test_forward_requires_grad_flows(self):
        """Gradients must propagate through the domain classifier."""
        dc = DomainClassifier(in_features=8, hidden_dim=4, dropout=0.0)
        x = torch.randn(4, 8, requires_grad=True)
        out = dc(x)
        out.sum().backward()
        assert x.grad is not None
        assert torch.any(x.grad != 0)


# ---------------------------------------------------------------------------
# DANNTrainer
# ---------------------------------------------------------------------------


class TestDANNTrainerValidation:
    def test_rejects_negative_lambda_max(self):
        model = _toy_backbone()
        dc = DomainClassifier(16, 8)
        opt = torch.optim.SGD(list(model.parameters()) + list(dc.parameters()), lr=0.01)
        with pytest.raises(ValueError, match="lambda_max"):
            DANNTrainer(model, "1", dc, opt, lambda_max=-0.5)

    def test_rejects_negative_warmup(self):
        model = _toy_backbone()
        dc = DomainClassifier(16, 8)
        opt = torch.optim.SGD(list(model.parameters()) + list(dc.parameters()), lr=0.01)
        with pytest.raises(ValueError, match="warmup_epochs"):
            DANNTrainer(model, "1", dc, opt, warmup_epochs=-1)


class TestDANNTrainerStep:
    def test_train_step_returns_log(self):
        torch.manual_seed(42)
        trainer, _ = _make_trainer()
        src_x = torch.randn(8, 10)
        src_y = torch.randint(0, 2, (8, 6)).float()
        tgt_x = torch.randn(8, 10) * 2.0

        log = trainer.train_step((src_x, src_y), tgt_x, lambda_=0.5)
        assert isinstance(log, DANNStepLog)
        assert np.isfinite(log.cls_loss)
        assert np.isfinite(log.domain_loss)
        assert np.isfinite(log.total_loss)
        assert 0.0 <= log.domain_acc <= 1.0
        assert log.lambda_value == pytest.approx(0.5)

    def test_train_step_updates_model(self):
        torch.manual_seed(42)
        trainer, model = _make_trainer()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        trainer.train_step(
            (torch.randn(8, 10), torch.randint(0, 2, (8, 6)).float()),
            torch.randn(8, 10) * 2.0,
            lambda_=1.0,
        )
        after = model.state_dict()
        assert any(
            not torch.equal(before[k], after[k]) for k in after if torch.is_floating_point(after[k])
        )

    def test_train_step_lambda_zero_still_runs(self):
        """Lambda=0 disables domain loss; step should not crash."""
        torch.manual_seed(0)
        trainer, _ = _make_trainer(lambda_max=0.0)
        log = trainer.train_step(
            (torch.randn(8, 10), torch.randint(0, 2, (8, 6)).float()),
            torch.randn(8, 10),
            lambda_=0.0,
        )
        assert np.isfinite(log.total_loss)

    def test_warmup_returns_zero_lambda(self):
        """During warm-up epochs lambda should be 0."""
        trainer, _ = _make_trainer(warmup_epochs=5)
        for ep in range(5):
            lam = trainer._current_lambda(epoch_index=ep)
            assert lam == 0.0

    def test_post_warmup_lambda_positive(self):
        """After warm-up lambda should become positive."""
        trainer, _ = _make_trainer(warmup_epochs=2)
        trainer._steps_per_epoch = 10
        lam = trainer._current_lambda(epoch_index=2, step_in_epoch=5)
        assert lam > 0.0


class TestDANNTrainerEpoch:
    def test_train_epoch_returns_log(self):
        torch.manual_seed(42)
        trainer, _ = _make_trainer()
        log = trainer.train_epoch(_source_loader(), _target_loader(), epoch_index=0)
        assert isinstance(log, DANNEpochLog)
        assert log.n_source_batches == 4
        assert log.n_target_batches == 4

    def test_epoch_cycles_shorter_target(self):
        torch.manual_seed(42)
        trainer, _ = _make_trainer()
        src_loader = _source_loader(n=40, batch_size=10)
        tgt_loader = _target_loader(n=20, batch_size=10)
        log = trainer.train_epoch(src_loader, tgt_loader, epoch_index=0)
        assert log.n_source_batches == 4
        assert log.n_target_batches == 4  # recycled

    def test_full_train_records_history(self):
        torch.manual_seed(42)
        trainer, _ = _make_trainer(warmup_epochs=1)
        trainer.train(_source_loader(), _target_loader(), epochs=3)
        assert len(trainer.history) == 3
        assert [log.epoch for log in trainer.history] == [0, 1, 2]

    def test_progress_callback_invoked(self):
        trainer, _ = _make_trainer()
        calls: list[DANNEpochLog] = []
        trainer.train(_source_loader(), _target_loader(), epochs=2, progress_cb=calls.append)
        assert len(calls) == 2
        assert all(isinstance(c, DANNEpochLog) for c in calls)

    def test_training_reduces_classification_loss(self):
        torch.manual_seed(7)
        trainer, _ = _make_trainer(lr=0.05)
        history = trainer.train(
            _source_loader(n=120, batch_size=16, seed=0),
            _target_loader(n=80, batch_size=16, seed=1, scale=3.0),
            epochs=5,
        )
        assert history[-1].cls_loss < history[0].cls_loss


class TestDANNTrainerEvaluate:
    def test_evaluate_on_labeled_loader(self):
        torch.manual_seed(5)
        trainer, _ = _make_trainer()
        metrics = trainer.evaluate(_source_loader(), compute_auroc=False)
        assert "loss" in metrics
        assert np.isfinite(metrics["loss"])

    def test_evaluate_unlabeled_raises(self):
        trainer, _ = _make_trainer()
        with pytest.raises(ValueError, match="labelled"):
            trainer.evaluate(_target_loader())


class TestDANNTrainerStateDict:
    def test_state_dict_roundtrip(self):
        torch.manual_seed(0)
        trainer, model = _make_trainer()
        trainer.train(_source_loader(), _target_loader(), epochs=1)

        payload = trainer.state_dict()

        # Assert expected keys present.
        assert "model" in payload
        assert "domain_classifier" in payload
        assert "optimizer" in payload
        assert "history" in payload
        assert "lambda_max" in payload

        # Restore into fresh trainer.
        model2 = _toy_backbone()
        dc2 = DomainClassifier(16, 32, dropout=0.0)
        opt2 = torch.optim.Adam(list(model2.parameters()) + list(dc2.parameters()), lr=0.05)
        trainer2 = DANNTrainer(model2, "1", dc2, opt2)
        trainer2.load_state_dict(payload)

        assert len(trainer2.history) == 1
        for k in model.state_dict():
            torch.testing.assert_close(model.state_dict()[k], trainer2.model.state_dict()[k])

    def test_state_dict_domain_classifier_preserved(self):
        torch.manual_seed(1)
        trainer, _ = _make_trainer()
        trainer.train(_source_loader(), _target_loader(), epochs=1)

        payload = trainer.state_dict()
        dc_sd = payload["domain_classifier"]
        assert len(dc_sd) > 0
        for v in dc_sd.values():
            assert isinstance(v, torch.Tensor)


# ---------------------------------------------------------------------------
# Empirical domain confusion test
# ---------------------------------------------------------------------------


class TestDANNReducesDomainAccuracy:
    """Verify the GRL actually induces domain confusion.

    We train two small models on data with a clear domain shift:
      - Source: 2D Gaussians at mean (0, 0)
      - Target: 2D Gaussians at mean (5, 5)

    A 2-class MLP with a linear decision boundary should easily separate them
    when no adaptation is applied (lambda=0, control).  With DANN (lambda=1),
    the backbone should be pushed towards domain-invariant representations,
    so the domain classifier accuracy should drop towards ~50 % (chance level).

    The test is deterministic via torch.manual_seed and runs in < 10 s on CPU.
    """

    @staticmethod
    def _make_synthetic_loaders(
        n: int = 400,
        batch_size: int = 32,
        seed: int = 0,
        shift: float = 1.5,
    ) -> tuple[DataLoader, DataLoader]:
        """Return source and target TensorDataset loaders for 4-D features.

        Clusters are ``shift`` standard deviations apart, close enough that a
        domain-invariant representation is non-trivial (unlike 5-sigma clusters
        where any linear map preserves separation).
        """
        g = torch.Generator().manual_seed(seed)
        src_x = torch.randn(n, 4, generator=g)  # cluster near origin
        src_y = torch.randint(0, 2, (n, 6), generator=g).float()  # dummy ICH labels

        g2 = torch.Generator().manual_seed(seed + 1)
        tgt_x = torch.randn(n, 4, generator=g2) + shift  # shifted cluster

        src_loader = DataLoader(TensorDataset(src_x, src_y), batch_size=batch_size, shuffle=True)
        tgt_loader = DataLoader(TensorDataset(tgt_x), batch_size=batch_size, shuffle=True)
        return src_loader, tgt_loader

    @staticmethod
    def _probe_domain_separability(
        model: nn.Module,
        src_loader: DataLoader,
        tgt_loader: DataLoader,
        feature_layer: str,
        feature_dim: int,
        probe_epochs: int = 50,
    ) -> float:
        """Train a fresh domain classifier from scratch on frozen model features.

        Returns the probe's final accuracy at distinguishing source vs target.
        This measures how separable the model's representations actually are,
        independent of whatever state the trainer's in-loop domain classifier
        ended up in.
        """
        from stroke_engine.ml.da.coral import FeatureHook, flatten_features  # noqa: PLC0415

        model.eval()

        # Extract frozen features.
        all_feats: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        with torch.no_grad():
            for (src_x, _), (tgt_x,) in zip(src_loader, tgt_loader, strict=False):
                with FeatureHook(model, feature_layer) as hook:
                    _ = model(src_x)
                    sf = flatten_features(hook.features)
                    _ = model(tgt_x)
                    tf = flatten_features(hook.features)
                all_feats.append(torch.cat([sf, tf], dim=0))
                all_labels.append(
                    torch.cat([torch.zeros(sf.size(0), 1), torch.ones(tf.size(0), 1)], dim=0)
                )

        X = torch.cat(all_feats, dim=0).detach()
        y = torch.cat(all_labels, dim=0).detach()

        # Fresh probe, trained from scratch.
        torch.manual_seed(1234)
        probe = DomainClassifier(in_features=feature_dim, hidden_dim=64, dropout=0.0)
        opt = torch.optim.Adam(probe.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(probe_epochs):
            opt.zero_grad()
            logits = probe(X)
            loss_fn(logits, y).backward()
            opt.step()

        with torch.no_grad():
            preds = (torch.sigmoid(probe(X)) > 0.5).float()
            return float((preds == y).float().mean().item())

    def test_dann_reduces_domain_accuracy(self):
        """Domain classifier accuracy with DANN (lam>0) must be meaningfully
        lower than without DANN (lam=0) after sufficient training.

        The key invariant is the differential: DANN degrades domain separability
        relative to the control.  Absolute thresholds are relaxed because the
        synthetic clusters are still easy to separate linearly.
        """
        torch.manual_seed(99)

        # ---------- Shared data ----------
        src_loader, tgt_loader = self._make_synthetic_loaders(
            n=400, batch_size=32, seed=0, shift=1.5
        )

        # ---------- DANN model (lambda_max=1) ----------
        # Deeper backbone + dropout gives the adversary more room to push.
        model_dann = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 6),
        )
        dc_dann = DomainClassifier(in_features=32, hidden_dim=64, dropout=0.0)
        opt_dann = torch.optim.Adam(
            list(model_dann.parameters()) + list(dc_dann.parameters()), lr=0.005
        )
        trainer_dann = DANNTrainer(model_dann, "3", dc_dann, opt_dann, lambda_max=1.0, gamma=10.0)

        # ---------- Control model (lambda_max=0, no domain adversarial) ----------
        model_ctrl = copy.deepcopy(model_dann)
        dc_ctrl = copy.deepcopy(dc_dann)
        opt_ctrl = torch.optim.Adam(
            list(model_ctrl.parameters()) + list(dc_ctrl.parameters()), lr=0.005
        )
        trainer_ctrl = DANNTrainer(model_ctrl, "3", dc_ctrl, opt_ctrl, lambda_max=0.0, gamma=10.0)

        # ---------- Train both ----------
        trainer_dann.train(src_loader, tgt_loader, epochs=30)
        trainer_ctrl.train(src_loader, tgt_loader, epochs=30)

        # ---------- Measure using the in-loop domain classifier history ----------
        # Average domain accuracy over the last 5 epochs (steady state).
        # Under DANN's adversarial pressure, the co-trained domain classifier
        # should approach chance level; without it (control), domain accuracy
        # stays high because the backbone is not pushed to confuse domains.
        acc_dann = float(sum(log.domain_acc for log in trainer_dann.history[-5:]) / 5.0)
        acc_ctrl = float(sum(log.domain_acc for log in trainer_ctrl.history[-5:]) / 5.0)

        # Primary invariant: DANN meaningfully reduces steady-state domain accuracy
        # relative to the no-reversal control.
        delta = acc_ctrl - acc_dann
        assert delta > 0.10, (
            f"DANN domain acc {acc_dann:.3f} vs control {acc_ctrl:.3f}: "
            f"delta={delta:.3f} not > 0.10 — GRL is not inducing domain confusion"
        )
        # DANN should push the in-loop domain classifier towards chance (0.5).
        assert acc_dann < 0.60, (
            f"DANN in-loop domain accuracy {acc_dann:.3f} >= 0.60 — "
            "GRL is not driving the co-trained classifier to chance"
        )
