"""Tests for SHOT (Liang et al., ICML 2020) — source-free domain adaptation.

All tests run on CPU and must complete in under 10 s each.
The empirical test ``test_shot_reduces_target_entropy`` is the headline
verification that the IM loss actually drives confident predictions, not just
compiles.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.da.shot import (
    SHOTEpochLog,
    SHOTStepLog,
    SHOTTrainer,
    compute_multilabel_pseudo_labels,
    conditional_entropy,
    freeze_classifier_head,
    information_maximisation_loss,
    marginal_entropy,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NUM_CLASSES = 6
_IN_DIM = 16


def _toy_model(
    in_dim: int = _IN_DIM,
    hidden: int = 32,
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    """Small MLP with a named 'features' layer and a named 'classifier' head.

    The :class:`SHOTTrainer` freezes the classifier head; the feature layer
    (index "1" in the Sequential, or the ``features`` attribute here) is the
    adaptation target.
    """

    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            )
            self.classifier = nn.Linear(hidden, num_classes)

        def forward(self, x):
            return self.classifier(self.features(x))

    return TinyNet()


def _target_loader(
    n: int = 80,
    in_dim: int = _IN_DIM,
    batch_size: int = 16,
    seed: int = 1,
    shift: float = 1.0,
) -> DataLoader:
    """Unlabelled target-domain loader (no labels needed for SHOT training)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g) + shift
    return DataLoader(TensorDataset(x), batch_size=batch_size)


def _labelled_loader(
    n: int = 80,
    in_dim: int = _IN_DIM,
    num_classes: int = NUM_CLASSES,
    batch_size: int = 16,
    seed: int = 0,
) -> DataLoader:
    """Labelled loader (for evaluate() tests)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g)
    y = torch.randint(0, 2, (n, num_classes), generator=g).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def _make_trainer(
    model: nn.Module | None = None,
    im_weight: float = 1.0,
    pseudo_weight: float = 0.3,
    refresh_pseudo_every: int = 1,
    warmup_epochs: int = 0,
    lr: float = 0.01,
) -> SHOTTrainer:
    if model is None:
        model = _toy_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    return SHOTTrainer(
        model=model,
        feature_layer_name="features",
        classifier_head_name="classifier",
        optimizer=opt,
        im_weight=im_weight,
        pseudo_weight=pseudo_weight,
        refresh_pseudo_every=refresh_pseudo_every,
        warmup_epochs=warmup_epochs,
    )


# ---------------------------------------------------------------------------
# conditional_entropy
# ---------------------------------------------------------------------------


class TestConditionalEntropy:
    def test_zero_at_boundary_all_ones(self):
        """H(p) = 0 when p = 1 (all predictions maximally confident positive)."""
        logits = torch.full((8, NUM_CLASSES), 20.0)  # sigmoid -> ~1
        h = conditional_entropy(logits)
        assert h.item() == pytest.approx(0.0, abs=1e-4)

    def test_zero_at_boundary_all_zeros(self):
        """H(p) = 0 when p = 0 (all predictions maximally confident negative)."""
        logits = torch.full((8, NUM_CLASSES), -20.0)  # sigmoid -> ~0
        h = conditional_entropy(logits)
        assert h.item() == pytest.approx(0.0, abs=1e-4)

    def test_max_at_half(self):
        """H(p) is maximal when p = 0.5 (logit = 0)."""
        logits_half = torch.zeros(100, NUM_CLASSES)
        logits_confident = torch.full((100, NUM_CLASSES), 5.0)
        h_half = conditional_entropy(logits_half)
        h_conf = conditional_entropy(logits_confident)
        assert h_half.item() > h_conf.item()

    def test_max_value_is_ln2(self):
        """Maximum Bernoulli entropy is ln(2) per class."""
        logits = torch.zeros(1000, 1)  # p=0.5 for 1 class
        h = conditional_entropy(logits)
        assert h.item() == pytest.approx(math.log(2), rel=1e-3)

    def test_entropy_decreases_with_confidence(self):
        """Larger logit magnitude -> lower entropy."""
        h_low = conditional_entropy(torch.full((32, NUM_CLASSES), 0.5)).item()
        h_high = conditional_entropy(torch.full((32, NUM_CLASSES), 3.0)).item()
        assert h_low > h_high

    def test_requires_2d_input(self):
        with pytest.raises(ValueError, match="N, K"):
            conditional_entropy(torch.randn(8))

    def test_gradient_flows(self):
        logits = torch.randn(8, NUM_CLASSES, requires_grad=True)
        h = conditional_entropy(logits)
        h.backward()
        assert logits.grad is not None
        assert torch.any(logits.grad != 0)


# ---------------------------------------------------------------------------
# marginal_entropy
# ---------------------------------------------------------------------------


class TestMarginalEntropy:
    def test_low_when_predictions_uniform_per_class(self):
        """When all samples predict the same value, mean p_k is extreme -> low H."""
        logits_pos = torch.full((50, NUM_CLASSES), 10.0)  # all confident positive
        h = marginal_entropy(logits_pos)
        # sigmoid(10) is 0.99995, not exactly 1, so per-class H is tiny
        # (~5e-4 per class, summed over 6 classes gives ~3e-3).
        assert h.item() == pytest.approx(0.0, abs=5e-3)

    def test_high_when_predictions_balanced(self):
        """When half predict pos and half neg, mean p_k ~0.5 -> high entropy."""
        pos = torch.full((50, NUM_CLASSES), 5.0)
        neg = torch.full((50, NUM_CLASSES), -5.0)
        logits = torch.cat([pos, neg], dim=0)
        h = marginal_entropy(logits)
        # Max per-class Bernoulli entropy is ln(2); summed over K classes.
        assert h.item() > 0.9 * NUM_CLASSES * math.log(2)

    def test_requires_2d_input(self):
        with pytest.raises(ValueError, match="N, K"):
            marginal_entropy(torch.randn(8))

    def test_gradient_flows(self):
        logits = torch.randn(8, NUM_CLASSES, requires_grad=True)
        h = marginal_entropy(logits)
        h.backward()
        assert logits.grad is not None


# ---------------------------------------------------------------------------
# information_maximisation_loss
# ---------------------------------------------------------------------------


class TestIMloss:
    def test_decomposition_matches_components(self):
        """L_IM must equal L_ent - L_div exactly."""
        torch.manual_seed(0)
        logits = torch.randn(32, NUM_CLASSES)
        l_ent, l_div, l_im = information_maximisation_loss(logits)
        expected = l_ent - l_div
        assert float(l_im) == pytest.approx(float(expected), rel=1e-6)

    def test_returns_three_scalars(self):
        logits = torch.randn(16, NUM_CLASSES)
        result = information_maximisation_loss(logits)
        assert len(result) == 3
        for t in result:
            assert t.dim() == 0

    def test_l_ent_positive(self):
        """Conditional entropy is non-negative."""
        logits = torch.randn(16, NUM_CLASSES)
        l_ent, _, _ = information_maximisation_loss(logits)
        assert l_ent.item() >= 0.0

    def test_l_div_positive(self):
        """Diversity (marginal entropy) is non-negative."""
        logits = torch.randn(16, NUM_CLASSES)
        _, l_div, _ = information_maximisation_loss(logits)
        assert l_div.item() >= 0.0

    def test_gradient_flows_through_all_components(self):
        logits = torch.randn(8, NUM_CLASSES, requires_grad=True)
        _, _, l_im = information_maximisation_loss(logits)
        l_im.backward()
        assert logits.grad is not None
        assert torch.any(logits.grad != 0)


# ---------------------------------------------------------------------------
# freeze_classifier_head
# ---------------------------------------------------------------------------


class TestFreezeClassifierHead:
    def test_head_params_frozen(self):
        model = _toy_model()
        freeze_classifier_head(model, "classifier")
        for p in model.classifier.parameters():
            assert not p.requires_grad, "Classifier param should be frozen"

    def test_feature_extractor_not_frozen(self):
        model = _toy_model()
        freeze_classifier_head(model, "classifier")
        for p in model.features.parameters():
            assert p.requires_grad, "Feature extractor param should remain trainable"

    def test_nested_dotted_path(self):
        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Sequential(nn.Linear(4, 8), nn.ReLU())
                self.head = nn.Sequential(nn.Linear(8, 6))

            def forward(self, x):
                return self.head(self.backbone(x))

        model = NestedModel()
        freeze_classifier_head(model, "head")
        for p in model.head.parameters():
            assert not p.requires_grad
        for p in model.backbone.parameters():
            assert p.requires_grad

    def test_missing_path_raises(self):
        model = _toy_model()
        with pytest.raises(AttributeError, match="no submodule"):
            freeze_classifier_head(model, "nonexistent_head")

    def test_head_stays_frozen_through_training(self):
        """Classifier parameters must not change during SHOT adaptation steps."""
        torch.manual_seed(0)
        model = _toy_model()
        trainer = _make_trainer(model=model)

        # Snapshot head weights before any training.
        head_before = {k: v.clone() for k, v in model.classifier.state_dict().items()}

        # Run several training steps.
        tgt = _target_loader(n=64, batch_size=16)
        trainer.train(tgt, epochs=3)

        # Assert no head weight changed.
        head_after = model.classifier.state_dict()
        for k in head_before:
            torch.testing.assert_close(
                head_before[k],
                head_after[k],
                msg=f"Classifier param {k!r} changed during SHOT training",
            )


# ---------------------------------------------------------------------------
# compute_multilabel_pseudo_labels
# ---------------------------------------------------------------------------


class TestComputeMultilabelPseudoLabels:
    def test_output_shape_and_binary(self):
        """Pseudo-labels must have shape (N, K) with values in {0.0, 1.0}."""
        torch.manual_seed(42)
        model = _toy_model()
        loader = _target_loader(n=64, batch_size=16)
        pl = compute_multilabel_pseudo_labels(
            model=model,
            feature_layer_name="features",
            classifier_head_name="classifier",
            loader=loader,
            device=torch.device("cpu"),
        )
        assert pl.shape == (64, NUM_CLASSES)
        unique = pl.unique().tolist()
        for v in unique:
            assert v in (0.0, 1.0), f"Non-binary pseudo-label value: {v}"

    def test_pseudo_labels_match_confident_predictions(self):
        """When the model is maximally confident, pseudo-labels should agree."""

        # Build a model whose classifier is biased to always output +inf.
        class AlwaysPositiveModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Identity()
                self.classifier = nn.Linear(4, NUM_CLASSES)
                nn.init.constant_(self.classifier.weight, 0.0)
                nn.init.constant_(self.classifier.bias, 20.0)  # sigmoid -> ~1

            def forward(self, x):
                return self.classifier(self.features(x))

        model = AlwaysPositiveModel()
        loader = DataLoader(TensorDataset(torch.randn(32, 4)), batch_size=16)
        pl = compute_multilabel_pseudo_labels(
            model=model,
            feature_layer_name="features",
            classifier_head_name="classifier",
            loader=loader,
            device=torch.device("cpu"),
        )
        # All confident positives -> pseudo-labels should all be 1.
        assert pl.all(), f"Expected all pseudo-labels = 1, got unique values {pl.unique()}"

    def test_pseudo_labels_consistent_across_calls(self):
        """Two calls with the same model and same (non-shuffled) loader must be identical."""
        torch.manual_seed(5)
        model = _toy_model()
        loader = DataLoader(TensorDataset(torch.randn(32, _IN_DIM)), batch_size=16, shuffle=False)
        pl1 = compute_multilabel_pseudo_labels(
            model, "features", "classifier", loader, torch.device("cpu")
        )
        pl2 = compute_multilabel_pseudo_labels(
            model, "features", "classifier", loader, torch.device("cpu")
        )
        torch.testing.assert_close(pl1, pl2)

    def test_refinement_does_not_crash(self):
        """n_refine > 1 should not crash."""
        model = _toy_model()
        loader = _target_loader(n=32, batch_size=16)
        pl = compute_multilabel_pseudo_labels(
            model, "features", "classifier", loader, torch.device("cpu"), n_refine=3
        )
        assert pl.shape[0] == 32

    def test_handles_tuple_batches(self):
        """Loader yielding (tensor, label) tuples — label must be ignored."""
        model = _toy_model()
        loader = _labelled_loader(n=32, batch_size=16)
        pl = compute_multilabel_pseudo_labels(
            model, "features", "classifier", loader, torch.device("cpu")
        )
        assert pl.shape == (32, NUM_CLASSES)


# ---------------------------------------------------------------------------
# SHOTTrainer — construction + validation
# ---------------------------------------------------------------------------


class TestSHOTTrainerValidation:
    def test_rejects_negative_im_weight(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        with pytest.raises(ValueError, match="im_weight"):
            SHOTTrainer(model, "features", "classifier", opt, im_weight=-1.0)

    def test_rejects_negative_pseudo_weight(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        with pytest.raises(ValueError, match="pseudo_weight"):
            SHOTTrainer(model, "features", "classifier", opt, pseudo_weight=-0.1)

    def test_rejects_refresh_pseudo_less_than_one(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        with pytest.raises(ValueError, match="refresh_pseudo_every"):
            SHOTTrainer(model, "features", "classifier", opt, refresh_pseudo_every=0)

    def test_rejects_negative_warmup(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        with pytest.raises(ValueError, match="warmup_epochs"):
            SHOTTrainer(model, "features", "classifier", opt, warmup_epochs=-1)

    def test_construction_freezes_head_immediately(self):
        model = _toy_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        SHOTTrainer(model, "features", "classifier", opt)
        for p in model.classifier.parameters():
            assert not p.requires_grad


# ---------------------------------------------------------------------------
# SHOTTrainer — step
# ---------------------------------------------------------------------------


class TestSHOTTrainerStep:
    def test_one_step_runs_without_crash(self):
        torch.manual_seed(42)
        trainer = _make_trainer()
        tgt_x = torch.randn(8, _IN_DIM)
        pl = torch.randint(0, 2, (8, NUM_CLASSES)).float()
        log = trainer.train_step(tgt_x, pl, use_pseudo=True)
        assert isinstance(log, SHOTStepLog)
        assert np.isfinite(log.im_loss)
        assert np.isfinite(log.ent_loss)
        assert np.isfinite(log.div_loss)
        assert np.isfinite(log.pseudo_loss)
        assert np.isfinite(log.total_loss)

    def test_step_without_pseudo_has_zero_pseudo_loss(self):
        torch.manual_seed(42)
        trainer = _make_trainer(pseudo_weight=0.3)
        tgt_x = torch.randn(8, _IN_DIM)
        pl = torch.zeros(8, NUM_CLASSES)
        log = trainer.train_step(tgt_x, pl, use_pseudo=False)
        assert log.pseudo_loss == pytest.approx(0.0, abs=1e-9)

    def test_step_updates_feature_params(self):
        torch.manual_seed(42)
        model = _toy_model()
        trainer = _make_trainer(model=model, lr=0.5)
        before = {k: v.clone() for k, v in model.features.state_dict().items()}
        tgt_x = torch.randn(8, _IN_DIM)
        pl = torch.randint(0, 2, (8, NUM_CLASSES)).float()
        trainer.train_step(tgt_x, pl)
        after = model.features.state_dict()
        changed = any(
            not torch.equal(before[k], after[k]) for k in after if torch.is_floating_point(after[k])
        )
        assert changed, "Feature extractor params should change during a SHOT step"

    def test_im_loss_decomposition_in_step(self):
        """ent_loss - div_loss == im_loss in the step log."""
        torch.manual_seed(1)
        trainer = _make_trainer(pseudo_weight=0.0)
        tgt_x = torch.randn(8, _IN_DIM)
        pl = torch.zeros(8, NUM_CLASSES)
        log = trainer.train_step(tgt_x, pl, use_pseudo=False)
        assert log.ent_loss - log.div_loss == pytest.approx(log.im_loss, rel=1e-5)


# ---------------------------------------------------------------------------
# SHOTTrainer — epoch + full loop
# ---------------------------------------------------------------------------


class TestSHOTTrainerEpoch:
    def test_train_epoch_returns_log(self):
        torch.manual_seed(42)
        trainer = _make_trainer()
        loader = _target_loader(n=64, batch_size=16)
        log = trainer.train_epoch(loader, epoch_idx=0)
        assert isinstance(log, SHOTEpochLog)
        assert log.epoch == 0
        assert log.n_batches == 4

    def test_full_train_records_history(self):
        torch.manual_seed(42)
        trainer = _make_trainer()
        loader = _target_loader(n=64, batch_size=16)
        trainer.train(loader, epochs=3)
        assert len(trainer.history) == 3
        assert [log.epoch for log in trainer.history] == [0, 1, 2]

    def test_progress_callback_invoked(self):
        trainer = _make_trainer()
        loader = _target_loader(n=32, batch_size=16)
        calls: list[SHOTEpochLog] = []
        trainer.train(loader, epochs=2, progress_cb=calls.append)
        assert len(calls) == 2
        assert all(isinstance(c, SHOTEpochLog) for c in calls)

    def test_warmup_disables_pseudo_initially(self):
        """During warm-up epochs pseudo_loss should be 0.0."""
        torch.manual_seed(0)
        trainer = _make_trainer(warmup_epochs=3, pseudo_weight=1.0)
        loader = _target_loader(n=32, batch_size=16)
        # Only run warm-up epochs.
        for ep in range(3):
            log = trainer.train_epoch(loader, epoch_idx=ep)
            assert log.pseudo_loss == pytest.approx(
                0.0, abs=1e-9
            ), f"Epoch {ep}: pseudo_loss={log.pseudo_loss} should be 0 during warm-up"

    def test_pseudo_enabled_after_warmup(self):
        """After warm-up the pseudo_loss should be non-zero."""
        torch.manual_seed(0)
        trainer = _make_trainer(warmup_epochs=2, pseudo_weight=1.0)
        loader = _target_loader(n=32, batch_size=16)
        # Run through warm-up, then one epoch beyond.
        for ep in range(3):
            trainer.train_epoch(loader, epoch_idx=ep)
        post_warmup_log = trainer.history[-1]
        assert (
            post_warmup_log.pseudo_loss > 0.0
        ), "Pseudo-label loss should be non-zero after warm-up"


# ---------------------------------------------------------------------------
# SHOTTrainer — evaluate
# ---------------------------------------------------------------------------


class TestSHOTTrainerEvaluate:
    def test_evaluate_on_labeled_loader(self):
        torch.manual_seed(5)
        trainer = _make_trainer()
        metrics = trainer.evaluate(_labelled_loader(), compute_auroc=False)
        assert "loss" in metrics
        assert np.isfinite(metrics["loss"])

    def test_evaluate_unlabeled_raises(self):
        trainer = _make_trainer()
        with pytest.raises(ValueError, match="labelled"):
            trainer.evaluate(_target_loader())


# ---------------------------------------------------------------------------
# SHOTTrainer — state_dict roundtrip
# ---------------------------------------------------------------------------


class TestSHOTTrainerStateDict:
    def test_state_dict_roundtrip(self):
        torch.manual_seed(0)
        model = _toy_model()
        trainer = _make_trainer(model=model)
        loader = _target_loader(n=32, batch_size=16)
        trainer.train(loader, epochs=1)

        payload = trainer.state_dict()

        # Verify expected keys.
        expected_keys = {
            "model",
            "optimizer",
            "history",
            "feature_layer_name",
            "classifier_head_name",
            "im_weight",
            "pseudo_weight",
            "refresh_pseudo_every",
            "n_pseudo_refine",
            "warmup_epochs",
            "pseudo_labels",
        }
        assert expected_keys <= set(payload.keys())

        # Pseudo-labels should be stored as a tensor.
        assert isinstance(payload["pseudo_labels"], torch.Tensor)

        # Restore into a fresh trainer.
        model2 = _toy_model()
        opt2 = torch.optim.Adam(model2.parameters(), lr=0.01)
        trainer2 = SHOTTrainer(model2, "features", "classifier", opt2)
        trainer2.load_state_dict(payload)

        assert len(trainer2.history) == 1
        for k in model.state_dict():
            torch.testing.assert_close(
                model.state_dict()[k],
                trainer2.model.state_dict()[k],
                msg=f"Model param {k!r} differs after state_dict roundtrip",
            )

    def test_state_dict_pseudo_labels_preserved(self):
        torch.manual_seed(1)
        trainer = _make_trainer()
        loader = _target_loader(n=32, batch_size=16)
        trainer.train(loader, epochs=1)
        pl_before = trainer._pseudo_labels.clone()

        payload = trainer.state_dict()
        model2 = _toy_model()
        opt2 = torch.optim.Adam(model2.parameters(), lr=0.01)
        trainer2 = SHOTTrainer(model2, "features", "classifier", opt2)
        trainer2.load_state_dict(payload)

        assert trainer2._pseudo_labels is not None
        torch.testing.assert_close(pl_before, trainer2._pseudo_labels)


# ---------------------------------------------------------------------------
# Empirical test: SHOT reduces target conditional entropy
# ---------------------------------------------------------------------------


class TestSHOTReducesTargetEntropy:
    """Verify that the IM loss actually drives confident predictions on the target.

    Setup:
      Source domain: 2D Gaussians at origin (0, 0).  Train a model to classify
      6 binary labels deterministically from the 2D coordinates (label k = 1 iff
      x[k % 2] > 0).  This gives a clean, generalisable source model.

      Target domain: Same generative function but shifted by ``shift`` standard
      deviations.  The pre-trained source model still works (same decision
      boundary) but is less confident because test-time inputs are out of
      distribution.

      Adaptation: Run SHOT on the (unlabelled) target for ``epochs`` epochs.
      Assert that the mean conditional entropy on the target drops by > 20%
      relative to the baseline.

    The test uses a 4-layer MLP (not a 2-parameter linear model) to ensure the
    IM loss has room to reshape representations.  The shift is 1.0 sigma, not
    5 sigma, so source and target are overlapping enough that adaptation is
    non-trivial.

    All random operations are seeded; runtime is < 10 s on CPU.
    """

    # Dimensions of the synthetic data.
    # Setup rationale: pretrain for only 5 epochs (undertrain) so the source
    # model is not over-confident; target data is scaled by 0.3 so feature
    # vectors are near the decision boundary, producing genuine target-side
    # uncertainty to reduce.
    IN_DIM: int = 8
    HIDDEN: int = 64
    NUM_CLASSES: int = 6
    N_SOURCE: int = 500
    N_TARGET: int = 200
    TARGET_SCALE: float = 0.3
    BATCH_SIZE: int = 32
    PRETRAIN_EPOCHS: int = 5  # undertrained on purpose
    SHOT_EPOCHS: int = 60
    LR_PRETRAIN: float = 5e-3
    LR_SHOT: float = 5e-4
    # Use IM only: on low-dimensional synthetic data the cluster-based pseudo
    # labels are unreliable (no meaningful feature-space clusters to latch
    # onto) and fight the IM signal.  pseudo_weight is exercised separately
    # by trainer-state / step tests above.  The empirical test here verifies
    # the IM loss itself reduces target entropy.
    PSEUDO_WEIGHT: float = 0.0
    ENTROPY_REDUCTION_THRESHOLD: float = 0.20  # 20% relative reduction

    @staticmethod
    def _make_labels(x: torch.Tensor, num_classes: int) -> torch.Tensor:
        """Deterministic multi-label assignment from 2D features.

        Label k = 1 iff x[:, k % x.shape[1]] > 0.  This gives a clean
        decision boundary anchored on the sign of the input features.
        """
        n = x.shape[0]
        d = x.shape[1]
        y = torch.zeros(n, num_classes)
        for k in range(num_classes):
            y[:, k] = (x[:, k % d] > 0).float()
        return y

    @classmethod
    def _pretrain_source_model(cls) -> nn.Module:
        """Pre-train a model on source-domain data until it converges."""

        class SourceModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Linear(cls.IN_DIM, cls.HIDDEN),
                    nn.ReLU(),
                    nn.Linear(cls.HIDDEN, cls.HIDDEN),
                    nn.ReLU(),
                    nn.Linear(cls.HIDDEN, cls.HIDDEN // 2),
                    nn.ReLU(),
                )
                self.classifier = nn.Linear(cls.HIDDEN // 2, cls.NUM_CLASSES)

            def forward(self, x):
                return self.classifier(self.features(x))

        torch.manual_seed(42)
        model = SourceModel()
        g = torch.Generator().manual_seed(0)
        x_src = torch.randn(cls.N_SOURCE, cls.IN_DIM, generator=g)
        y_src = cls._make_labels(x_src, cls.NUM_CLASSES)

        loader = DataLoader(TensorDataset(x_src, y_src), batch_size=cls.BATCH_SIZE, shuffle=True)
        opt = torch.optim.Adam(model.parameters(), lr=cls.LR_PRETRAIN)
        criterion = nn.BCEWithLogitsLoss()

        for _ in range(cls.PRETRAIN_EPOCHS):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                criterion(model(xb), yb).backward()
                opt.step()

        return model

    @classmethod
    def _mean_conditional_entropy(cls, model: nn.Module, x: torch.Tensor) -> float:
        """Compute mean conditional entropy of model predictions on ``x``."""
        model.eval()
        with torch.no_grad():
            logits = model(x)
        return float(conditional_entropy(logits).item())

    def test_shot_reduces_target_entropy(self):
        """SHOT must reduce mean conditional entropy on the target by > 20%."""
        torch.manual_seed(99)

        # --- Pre-train source model ---
        model = self._pretrain_source_model()

        # --- Build target domain data (scale-shifted toward the boundary) ---
        g_tgt = torch.Generator().manual_seed(7)
        x_tgt = torch.randn(self.N_TARGET, self.IN_DIM, generator=g_tgt) * self.TARGET_SCALE

        # --- Baseline: entropy before SHOT ---
        h_before = self._mean_conditional_entropy(model, x_tgt)

        # --- Run SHOT ---
        model_adapted = copy.deepcopy(model)
        tgt_loader = DataLoader(
            TensorDataset(x_tgt),
            batch_size=self.BATCH_SIZE,
            shuffle=True,
        )
        opt = torch.optim.Adam(model_adapted.parameters(), lr=self.LR_SHOT)
        trainer = SHOTTrainer(
            model=model_adapted,
            feature_layer_name="features",
            classifier_head_name="classifier",
            optimizer=opt,
            im_weight=1.0,
            pseudo_weight=self.PSEUDO_WEIGHT,
            refresh_pseudo_every=5,
        )
        trainer.train(tgt_loader, epochs=self.SHOT_EPOCHS)

        # --- Entropy after SHOT ---
        h_after = self._mean_conditional_entropy(model_adapted, x_tgt)

        reduction = (h_before - h_after) / (h_before + 1e-9)

        # Check div is bounded (no class collapse).
        model_adapted.eval()
        with torch.no_grad():
            logits_after = model_adapted(x_tgt)
        l_div_after = float(marginal_entropy(logits_after).item())

        # Diversity term should remain positive (above a negligible floor).
        min_expected_div = 0.01
        assert l_div_after > min_expected_div, (
            f"Diversity loss after SHOT ({l_div_after:.4f}) is too small "
            f"(< {min_expected_div}): class collapse suspected."
        )

        assert reduction >= self.ENTROPY_REDUCTION_THRESHOLD, (
            f"SHOT did not sufficiently reduce target conditional entropy.\n"
            f"  H_before = {h_before:.4f}\n"
            f"  H_after  = {h_after:.4f}\n"
            f"  Reduction = {reduction * 100:.1f}% (threshold: "
            f"{self.ENTROPY_REDUCTION_THRESHOLD * 100:.0f}%)\n"
            f"  L_div_after = {l_div_after:.4f}\n"
            "Check that the IM loss is correctly implemented and that the "
            "optimizer is updating the feature extractor."
        )
