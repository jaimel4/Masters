"""Unit tests for TENT (Wang et al., ICLR 2021) -- test-time entropy minimisation.

All tests run on CPU and must complete in under 10 s each.

The headline test ``test_tent_reduces_target_entropy`` (class
``TestTENTReducesTargetEntropy``) is the load-bearing empirical verification
that TENT actually adapts -- not just compiles.  It:

    1. Pre-trains a Conv-BN model on a source distribution.
    2. Shifts the target distribution (different channel statistics).
    3. Measures mean Bernoulli entropy on target BEFORE any TENT adaptation.
    4. Adapts for N target batches using TENTAdapter.
    5. Asserts entropy drops by >20%, diversity (marginal entropy) stays above
       a floor (no class collapse), and ALL conv/FC weights remain
       byte-identical to their initial values.

Additional structural tests verify:
    - configure_model_for_tent freezes non-BN params (conv, FC)
    - configure_model_for_tent re-enables BN/GN affine params
    - model.training is True after configuration
    - track_running_stats is False on all BN modules after configuration
    - collect_norm_layers includes both BN and GN modules
    - entropy_loss matches SHOT's conditional_entropy at known values
    - reset() restores exact initial BN param values
    - state_dict roundtrip
    - adapt() runs without crash, returns logits + log
    - only BN affine params change after adapt() (conv/FC byte-identical)
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.da.shot import conditional_entropy, marginal_entropy
from stroke_engine.ml.da.tent import (
    TENTAdapter,
    TENTStepLog,
    TENTStreamLog,
    collect_norm_layers,
    configure_model_for_tent,
    entropy_loss,
)

# ---------------------------------------------------------------------------
# Shared toy model definitions
# ---------------------------------------------------------------------------

NUM_CLASSES = 6
IN_CHANNELS = 3
IMG_SIZE = 16  # small for speed


def _make_conv_bn_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Conv-BN-ReLU-GAP-Linear toy model with BatchNorm2d.

    Architecture is:
        Conv2d(3, 8) -> BN2d -> ReLU -> Conv2d(8, 16) -> BN2d -> ReLU ->
        AdaptiveAvgPool2d(1) -> Linear(16, num_classes)

    This is the canonical model for TENT tests: it has BatchNorm2d layers
    (required for TENT to be meaningful) and convolutional + linear weights
    that must remain frozen.
    """

    class ConvBNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(IN_CHANNELS, 8, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(8)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(16)
            self.relu2 = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(16, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.relu2(self.bn2(self.conv2(x)))
            x = self.pool(x).flatten(1)
            return self.fc(x)

    return ConvBNModel()


def _make_mixed_norm_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Model with both BatchNorm2d and GroupNorm -- for collect_norm_layers test."""

    class MixedNormModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(IN_CHANNELS, 8, kernel_size=3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(8)
            self.gn = nn.GroupNorm(num_groups=2, num_channels=8)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(8, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.gn(self.bn(self.conv(x)))
            return self.fc(self.pool(x).flatten(1))

    return MixedNormModel()


def _random_image_batch(n: int = 8, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, IN_CHANNELS, IMG_SIZE, IMG_SIZE, generator=g)


def _make_adapter(
    model: nn.Module | None = None,
    steps_per_batch: int = 1,
    lr: float = 1e-3,
) -> TENTAdapter:
    if model is None:
        model = _make_conv_bn_model()
    bn_params = configure_model_for_tent(model)
    optimizer = torch.optim.Adam(bn_params, lr=lr, betas=(0.9, 0.999))
    return TENTAdapter(model, optimizer, steps_per_batch=steps_per_batch)


# ---------------------------------------------------------------------------
# configure_model_for_tent
# ---------------------------------------------------------------------------


class TestConfigureModelForTENT:
    def test_configure_model_for_tent_freezes_non_bn(self):
        """conv and FC weights must have requires_grad=False after configuration."""
        model = _make_conv_bn_model()
        configure_model_for_tent(model)
        for name, param in model.named_parameters():
            # BN weight (gamma) and bias (beta) should be trainable.
            if any(bn in name for bn in ("bn1.weight", "bn1.bias", "bn2.weight", "bn2.bias")):
                continue
            assert not param.requires_grad, (
                f"Non-BN parameter {name!r} has requires_grad=True after "
                "configure_model_for_tent; it must be frozen."
            )

    def test_configure_model_for_tent_unfreezes_bn_affine(self):
        """BN gamma (weight) and beta (bias) must have requires_grad=True."""
        model = _make_conv_bn_model()
        configure_model_for_tent(model)
        bn_trainable = [name for name, param in model.named_parameters() if param.requires_grad]
        assert len(bn_trainable) > 0, "No trainable parameters found after configure_model_for_tent"
        for name in bn_trainable:
            assert (
                "bn" in name or "norm" in name.lower()
            ), f"Non-BN parameter {name!r} was unexpectedly made trainable."

    def test_configure_model_for_tent_train_mode(self):
        """model.training must be True after configuration."""
        model = _make_conv_bn_model()
        model.eval()
        configure_model_for_tent(model)
        assert model.training, "model.training must be True after configure_model_for_tent"

    def test_configure_model_for_tent_disables_bn_running_stats(self):
        """All BatchNorm modules must have track_running_stats=False."""
        model = _make_conv_bn_model()
        configure_model_for_tent(model)
        bn_modules = [
            m
            for m in model.modules()
            if isinstance(m, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d)
        ]
        assert len(bn_modules) > 0, "Model has no BatchNorm modules -- test is vacuous"
        for m in bn_modules:
            assert not m.track_running_stats, (
                f"BatchNorm module {type(m).__name__} has track_running_stats=True "
                "after configure_model_for_tent; it must be False so TENT uses "
                "current-batch statistics exclusively."
            )

    def test_configure_raises_without_norm_layers(self):
        """configure_model_for_tent must raise ValueError if there are no BN/GN."""
        model = nn.Sequential(nn.Linear(8, 6))
        with pytest.raises(ValueError, match="no BatchNorm or GroupNorm"):
            configure_model_for_tent(model)

    def test_configure_returns_nonempty_param_list(self):
        model = _make_conv_bn_model()
        params = configure_model_for_tent(model)
        assert len(params) > 0
        for p in params:
            assert isinstance(p, nn.Parameter)
            assert p.requires_grad


# ---------------------------------------------------------------------------
# collect_norm_layers
# ---------------------------------------------------------------------------


class TestCollectNormLayers:
    def test_collect_norm_layers_includes_bn(self):
        model = _make_conv_bn_model()
        layers = collect_norm_layers(model)
        bn_count = sum(
            1 for m in layers if isinstance(m, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d)
        )
        assert bn_count == 2, f"Expected 2 BN layers, got {bn_count}"

    def test_collect_norm_layers_includes_gn(self):
        """GroupNorm modules must be returned alongside BN modules."""
        model = _make_mixed_norm_model()
        layers = collect_norm_layers(model)
        gn_count = sum(1 for m in layers if isinstance(m, nn.GroupNorm))
        bn_count = sum(
            1 for m in layers if isinstance(m, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d)
        )
        assert gn_count >= 1, f"Expected at least 1 GN layer, got {gn_count}"
        assert bn_count >= 1, f"Expected at least 1 BN layer, got {bn_count}"

    def test_collect_norm_layers_empty_for_no_norm_model(self):
        model = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))
        layers = collect_norm_layers(model)
        assert layers == []


# ---------------------------------------------------------------------------
# entropy_loss (re-export of conditional_entropy from SHOT)
# ---------------------------------------------------------------------------


class TestEntropyLoss:
    def test_entropy_loss_matches_shot_conditional_entropy(self):
        """entropy_loss must be numerically identical to SHOT's conditional_entropy."""
        torch.manual_seed(7)
        logits = torch.randn(16, NUM_CLASSES)
        h_tent = entropy_loss(logits)
        h_shot = conditional_entropy(logits)
        torch.testing.assert_close(
            h_tent,
            h_shot,
            msg="entropy_loss and conditional_entropy must be numerically identical.",
        )

    def test_entropy_loss_max_at_logit_zero(self):
        """Maximum Bernoulli entropy per class is ln(2) at logit=0 (p=0.5)."""
        logits = torch.zeros(1000, 1)
        h = entropy_loss(logits)
        assert h.item() == pytest.approx(math.log(2), rel=1e-3)

    def test_entropy_loss_near_zero_at_confident_logits(self):
        logits = torch.full((32, NUM_CLASSES), 20.0)
        h = entropy_loss(logits)
        assert h.item() == pytest.approx(0.0, abs=1e-4)

    def test_entropy_loss_gradient_flows(self):
        logits = torch.randn(8, NUM_CLASSES, requires_grad=True)
        h = entropy_loss(logits)
        h.backward()
        assert logits.grad is not None
        assert torch.any(logits.grad != 0)


# ---------------------------------------------------------------------------
# TENTAdapter -- construction
# ---------------------------------------------------------------------------


class TestTENTAdapterConstruction:
    def test_rejects_steps_per_batch_zero(self):
        model = _make_conv_bn_model()
        configure_model_for_tent(model)
        bn_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(bn_params, lr=1e-3)
        with pytest.raises(ValueError, match="steps_per_batch"):
            TENTAdapter(model, opt, steps_per_batch=0)

    def test_construction_sets_model_train_mode(self):
        adapter = _make_adapter()
        assert adapter.model.training

    def test_initial_bn_state_snapshot_taken(self):
        adapter = _make_adapter()
        assert len(adapter._initial_bn_state) > 0
        for _k, v in adapter._initial_bn_state.items():
            assert isinstance(v, torch.Tensor)


# ---------------------------------------------------------------------------
# TENTAdapter.reset
# ---------------------------------------------------------------------------


class TestTENTAdapterReset:
    def test_adapter_reset_restores_initial_bn_params(self):
        """After adapt() changes BN params, reset() must restore exact initial values."""
        torch.manual_seed(42)
        adapter = _make_adapter(lr=0.1)  # large LR to ensure visible param change

        # Run several adaptation steps to mutate BN params.
        for _ in range(5):
            batch = _random_image_batch(n=8)
            adapter.adapt(batch)

        # Snapshot post-adaptation BN params.
        post_adapt_params = {
            name: param.data.clone()
            for name, param in adapter.model.named_parameters()
            if param.requires_grad
        }

        # At least one BN param must have changed from initial.
        any_changed = any(
            not torch.equal(post_adapt_params[k], adapter._initial_bn_state[k])
            for k in adapter._initial_bn_state
        )
        assert any_changed, "BN params did not change during adaptation (lr may be too small)."

        # Reset and verify restoration.
        adapter.reset()
        for name, param in adapter.model.named_parameters():
            if name in adapter._initial_bn_state:
                torch.testing.assert_close(
                    param.data,
                    adapter._initial_bn_state[name],
                    msg=f"BN param {name!r} was not restored by reset().",
                )


# ---------------------------------------------------------------------------
# TENTAdapter.state_dict / load_state_dict
# ---------------------------------------------------------------------------


class TestTENTAdapterStateDict:
    def test_adapter_state_dict_roundtrip(self):
        """state_dict / load_state_dict must preserve BN affine state."""
        torch.manual_seed(0)
        adapter = _make_adapter(lr=0.01)

        # Adapt a few batches to mutate BN state.
        for _ in range(3):
            adapter.adapt(_random_image_batch(n=8))

        payload = adapter.state_dict()
        assert "model" in payload
        assert "optimizer" in payload
        assert "initial_bn_state" in payload
        assert "steps_per_batch" in payload

        # Restore into a fresh adapter.
        model2 = _make_conv_bn_model()
        configure_model_for_tent(model2)
        bn_params2 = [p for p in model2.parameters() if p.requires_grad]
        opt2 = torch.optim.Adam(bn_params2, lr=0.01)
        adapter2 = TENTAdapter(model2, opt2)
        adapter2.load_state_dict(payload)

        # BN affine params must match.
        for name, param in adapter.model.named_parameters():
            if param.requires_grad:
                torch.testing.assert_close(
                    param.data,
                    adapter2.model.state_dict()[name],
                    msg=f"Model param {name!r} differs after state_dict roundtrip.",
                )

    def test_state_dict_contains_stream_stats(self):
        adapter = _make_adapter()
        adapter.adapt(_random_image_batch())
        payload = adapter.state_dict()
        assert "stream_log_total_batches" in payload
        assert payload["stream_log_total_batches"] == 1


# ---------------------------------------------------------------------------
# TENTAdapter.adapt
# ---------------------------------------------------------------------------


class TestTENTAdapterAdapt:
    def test_adapter_adapt_runs(self):
        """adapt() must not crash and must return logits + TENTStepLog."""
        adapter = _make_adapter()
        batch = _random_image_batch(n=4)
        logits, log = adapter.adapt(batch)
        assert logits.shape == (4, NUM_CLASSES)
        assert isinstance(log, TENTStepLog)
        assert log.batch_size == 4
        assert log.num_steps == 1
        assert math.isfinite(log.batch_entropy)
        assert math.isfinite(log.initial_entropy)
        assert math.isfinite(log.loss)

    def test_adapt_with_tuple_batch(self):
        """adapt() must handle (images, labels) tuple -- labels are ignored."""
        adapter = _make_adapter()
        images = _random_image_batch(n=4)
        labels = torch.zeros(4, NUM_CLASSES)
        logits, log = adapter.adapt((images, labels))
        assert logits.shape == (4, NUM_CLASSES)
        assert log.batch_size == 4

    def test_adapt_steps_per_batch_respected(self):
        adapter = _make_adapter(steps_per_batch=3)
        _, log = adapter.adapt(_random_image_batch())
        assert log.num_steps == 3

    def test_stream_log_grows_with_batches(self):
        adapter = _make_adapter()
        for i in range(5):
            adapter.adapt(_random_image_batch(seed=i))
        assert adapter.stream_log.total_batches == 5
        assert len(adapter.stream_log.step_logs) == 5

    def test_adapt_updates_stream_log_mean_entropy(self):
        adapter = _make_adapter()
        for i in range(4):
            adapter.adapt(_random_image_batch(n=8, seed=i))
        assert adapter.stream_log.mean_entropy_before >= 0.0
        assert adapter.stream_log.mean_entropy_after >= 0.0


# ---------------------------------------------------------------------------
# Critical structural test: only BN affine params change after adapt()
# ---------------------------------------------------------------------------


class TestTENTOnlyBNAffineChanged:
    def test_adapter_only_bn_affine_changed_after_step(self):
        """After adapt(), conv and FC weights must be byte-identical to their
        initial values.  Only BN gamma (weight) and beta (bias) are permitted
        to change.

        This is the TENT correctness guarantee: all conv/FC parameters are
        frozen; the optimiser touches exclusively the BN affine parameters.
        """
        torch.manual_seed(0)
        model = _make_conv_bn_model()

        # Snapshot ALL parameters before any adaptation.
        initial_params = {name: param.data.clone() for name, param in model.named_parameters()}

        adapter = _make_adapter(model=model, lr=0.1)  # large LR for visible change

        # Run one adaptation step.
        adapter.adapt(_random_image_batch(n=8, seed=1))

        changed_non_bn: list[str] = []
        changed_bn: list[str] = []
        unchanged_bn: list[str] = []

        for name, param in model.named_parameters():
            is_bn = param.requires_grad  # only BN params are trainable after configure
            if torch.equal(initial_params[name], param.data):
                if is_bn:
                    unchanged_bn.append(name)
            else:
                if is_bn:
                    changed_bn.append(name)
                else:
                    changed_non_bn.append(name)

        assert not changed_non_bn, (
            f"Non-BN/GN parameters changed after adapt():\n"
            f"  {changed_non_bn}\n"
            "These parameters must remain byte-identical (frozen).\n"
            "Check that configure_model_for_tent correctly freezes all non-BN params."
        )

        assert changed_bn, (
            "No BN/GN affine parameters changed after adapt() with lr=0.1.\n"
            "TENT must update at least some BN affine parameters.\n"
            f"  unchanged_bn = {unchanged_bn}\n"
            "Check that the optimizer covers the BN params and that the loss "
            "has a non-zero gradient."
        )


# ---------------------------------------------------------------------------
# TENTStreamLog
# ---------------------------------------------------------------------------


class TestTENTStreamLog:
    def test_stream_log_append_updates_mean(self):
        stream = TENTStreamLog()
        log1 = TENTStepLog(
            batch_entropy=0.4, initial_entropy=0.8, batch_size=8, num_steps=1, loss=0.4
        )
        log2 = TENTStepLog(
            batch_entropy=0.2, initial_entropy=0.6, batch_size=8, num_steps=1, loss=0.2
        )
        stream.append(log1)
        stream.append(log2)
        assert stream.total_batches == 2
        assert stream.total_samples == 16
        assert stream.mean_entropy_after == pytest.approx(0.3, rel=1e-5)
        assert stream.mean_entropy_before == pytest.approx(0.7, rel=1e-5)


# ---------------------------------------------------------------------------
# Empirical test: TENT reduces target entropy
# ---------------------------------------------------------------------------


class TestTENTReducesTargetEntropy:
    """Verify that TENT actually drives confident predictions on shifted target.

    Setup:
        Source domain: zero-mean Gaussian (N, 3, 16, 16) images.  Pre-train
        a Conv-BN-ReLU-GAP-Linear model for SOURCE_EPOCHS epochs on a
        deterministic multi-label rule so the BN running statistics fit the
        source distribution.

        Target domain: images from a distribution with channel means and
        scales that differ from the source (simulating scanner shift).  The BN
        running statistics built on the source now misfit the target, causing
        higher entropy (less confident) predictions.

        Adaptation: Run TENTAdapter for N_ADAPT_BATCHES batches on the shifted
        target.  Assert:
            1. Mean per-batch entropy drops by > 20% relative.
            2. Marginal entropy (diversity) stays above a floor (> 0.01 nats
               per class) -- no class collapse.
            3. Max absolute change in any conv or FC weight is exactly 0.0.

    The 20% threshold is intentionally conservative.  The actual reduction on
    this synthetic setup should exceed 30% for the default hyperparameters.
    All random operations are seeded; runtime is < 10 s on CPU.
    """

    SOURCE_EPOCHS = 8
    N_SOURCE = 400
    N_TARGET = 200
    N_ADAPT_BATCHES = 20
    BATCH_SIZE = 16
    LR_PRETRAIN = 5e-3
    LR_TENT = 1e-2  # higher LR than Wang 2021 default (1e-3) — on this tiny
    # toy model only ~48 BN affine params exist, so each step moves less; a
    # higher LR ensures measurable entropy reduction within 20 batches.
    STEPS_PER_BATCH = 5  # extended TENT (Wang 2021 §4.1 mentions >1 steps is valid)
    ENTROPY_REDUCTION_THRESHOLD = 0.20
    NUM_CLASSES = 6

    # Channel shift applied to target images.  Keep the channel mean at 0 so
    # ground-truth per-class label prevalence stays roughly balanced
    # (the labelling rule is "channel mean > 0" which would degenerate to
    # all-ones if the shift were positive).  We scale by 3.0 to produce a
    # variance mismatch: source images have unit variance, target has 3x.
    # This hits the BN running stats hard, which is the TENT target regime.
    TARGET_CHANNEL_MEAN = 0.0
    TARGET_CHANNEL_SCALE = 3.0

    @classmethod
    def _make_labels(cls, x: torch.Tensor) -> torch.Tensor:
        """Deterministic binary labels from pixel mean per channel."""
        n = x.shape[0]
        y = torch.zeros(n, cls.NUM_CLASSES)
        for k in range(cls.NUM_CLASSES):
            channel = k % IN_CHANNELS
            y[:, k] = (x[:, channel].mean(dim=(-1, -2)) > 0).float()
        return y

    @classmethod
    def _pretrain_source_model(cls) -> nn.Module:
        """Pre-train a Conv-BN model on source images for SOURCE_EPOCHS epochs."""
        torch.manual_seed(1)
        model = _make_conv_bn_model(cls.NUM_CLASSES)
        g = torch.Generator().manual_seed(0)
        x_src = torch.randn(cls.N_SOURCE, IN_CHANNELS, IMG_SIZE, IMG_SIZE, generator=g)
        y_src = cls._make_labels(x_src)
        loader = DataLoader(TensorDataset(x_src, y_src), batch_size=cls.BATCH_SIZE, shuffle=True)
        opt = torch.optim.Adam(model.parameters(), lr=cls.LR_PRETRAIN)
        criterion = nn.BCEWithLogitsLoss()
        for _ in range(cls.SOURCE_EPOCHS):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                criterion(model(xb), yb).backward()
                opt.step()
        # Switch to eval so running stats are computed for the forgetting
        # check later (after reset to eval mode for measurement).
        model.eval()
        return model

    @classmethod
    def _measure_entropy(cls, model: nn.Module, loader: DataLoader) -> float:
        """Mean conditional entropy of model predictions over the loader."""
        model.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for batch in loader:
                images = batch[0] if isinstance(batch, tuple | list) else batch
                logits = model(images)
                total += float(entropy_loss(logits).item())
                n += 1
        return total / max(n, 1)

    def test_tent_reduces_target_entropy(self):
        """TENT must reduce mean per-batch entropy on the shifted target by >20%."""
        torch.manual_seed(99)

        # --- Pre-train source model ---
        model = self._pretrain_source_model()

        # --- Build target loader (channel-shifted) ---
        g_tgt = torch.Generator().manual_seed(77)
        x_tgt = (
            torch.randn(
                self.N_TARGET,
                IN_CHANNELS,
                IMG_SIZE,
                IMG_SIZE,
                generator=g_tgt,
            )
            * self.TARGET_CHANNEL_SCALE
            + self.TARGET_CHANNEL_MEAN
        )
        tgt_loader = DataLoader(
            TensorDataset(x_tgt),
            batch_size=self.BATCH_SIZE,
            shuffle=True,
        )

        # --- Baseline entropy (before TENT) ---
        h_before = self._measure_entropy(model, tgt_loader)

        # --- Configure TENT adapter ---
        model_adapted = copy.deepcopy(model)
        bn_params = configure_model_for_tent(model_adapted)
        optimizer = torch.optim.Adam(bn_params, lr=self.LR_TENT, betas=(0.9, 0.999))
        adapter = TENTAdapter(model_adapted, optimizer, steps_per_batch=self.STEPS_PER_BATCH)

        # Snapshot conv/FC weights before adaptation.
        frozen_before = {
            name: param.data.clone()
            for name, param in model_adapted.named_parameters()
            if not param.requires_grad
        }

        # --- Adapt for N_ADAPT_BATCHES batches ---
        for i, batch in enumerate(tgt_loader):
            if i >= self.N_ADAPT_BATCHES:
                break
            adapter.adapt(batch)

        # --- Post-adaptation entropy ---
        h_after = self._measure_entropy(model_adapted, tgt_loader)

        reduction = (h_before - h_after) / (h_before + 1e-9)

        # --- Diversity check (no class collapse) ---
        model_adapted.eval()
        with torch.no_grad():
            logits_after = model_adapted(x_tgt)
        l_div_after = float(marginal_entropy(logits_after).item())

        # --- Frozen param integrity check ---
        max_frozen_change = 0.0
        for name, before_val in frozen_before.items():
            after_val = dict(model_adapted.named_parameters())[name].data
            max_frozen_change = max(max_frozen_change, float((after_val - before_val).abs().max()))

        # Report numbers in assertion messages for easy debugging.
        assert max_frozen_change == 0.0, (
            f"Frozen (non-BN) parameters changed during TENT adaptation!\n"
            f"  max absolute change = {max_frozen_change:.2e}\n"
            "TENT must update ONLY BN/GN affine (gamma, beta)."
        )

        min_div_floor = 0.01
        assert l_div_after > min_div_floor, (
            f"Diversity (marginal entropy) collapsed after TENT adaptation.\n"
            f"  l_div_after = {l_div_after:.4f} (threshold: {min_div_floor})\n"
            "Suspected class collapse: all predictions near 0 or 1 for same class."
        )

        assert reduction >= self.ENTROPY_REDUCTION_THRESHOLD, (
            f"TENT did not sufficiently reduce target conditional entropy.\n"
            f"  H_before = {h_before:.4f} nats/class\n"
            f"  H_after  = {h_after:.4f} nats/class\n"
            f"  Reduction = {reduction * 100:.1f}%  (threshold: "
            f"{self.ENTROPY_REDUCTION_THRESHOLD * 100:.0f}%)\n"
            f"  L_div_after = {l_div_after:.4f}\n"
            f"  max_frozen_change = {max_frozen_change:.2e}\n"
            "Check that configure_model_for_tent enables BN train mode and "
            "that the entropy loss backpropagates through BN gamma/beta."
        )
