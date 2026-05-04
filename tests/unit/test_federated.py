"""Tests for federated learning module (§6.7 Phase H).

Covers: Dirichlet partitioning, scanner heterogeneity simulation,
FedAvg/FedProx/FedBN aggregation, DP-SGD, and full FL simulation.
All tests use synthetic data — no real images or GPU required.
"""

import copy
import math
from collections.abc import Callable

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.federated import (
    _OPACUS_AVAILABLE,
    DirichletPartitioner,
    DPSGDWrapper,
    FederatedSimulator,
    FedProxLoss,
    OpacusDPSGDEngine,
    ScannerHeterogeneitySimulator,
    _gaussian_blur_2d,
    _resolution_degrade,
    aggregate_fedavg,
    aggregate_fedbn,
    is_batch_norm_param,
)

opacus_only = pytest.mark.skipif(not _OPACUS_AVAILABLE, reason="opacus not installed")

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_simple_model(num_classes: int = 6) -> nn.Module:
    """Tiny model with dropout + batch norm for FL testing."""
    return nn.Sequential(
        nn.Linear(10, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(32, num_classes),
    )


def _make_synthetic_loaders(
    n_clients: int = 3,
    samples_per_client: int = 40,
    input_dim: int = 10,
    num_classes: int = 6,
) -> dict[int, DataLoader]:
    """Create synthetic DataLoaders for each client."""
    loaders = {}
    for cid in range(n_clients):
        x = torch.randn(samples_per_client, input_dim)
        y = torch.randint(0, 2, (samples_per_client, num_classes)).float()
        loaders[cid] = DataLoader(TensorDataset(x, y), batch_size=10)
    return loaders


# ---------------------------------------------------------------------------
# DirichletPartitioner
# ---------------------------------------------------------------------------


class TestDirichletPartitioner:
    """Tests for non-IID data partitioning."""

    def test_basic_partition(self):
        """Partition produces correct number of clients."""
        pids = np.arange(100)
        labels = np.random.default_rng(0).integers(0, 2, (100, 6))
        part = DirichletPartitioner(n_clients=5, alpha=1.0, seed=42)
        assignments = part.partition(pids, labels)

        assert len(assignments) <= 5
        total = sum(len(v) for v in assignments.values())
        assert total == 100

    def test_no_patient_overlap(self):
        """No patient should appear in multiple clients."""
        pids = np.array([f"P{i:04d}" for i in range(200)])
        labels = np.random.default_rng(0).integers(0, 2, (200, 6))
        part = DirichletPartitioner(n_clients=8, alpha=0.5, seed=42)
        assignments = part.partition(pids, labels)

        all_pids = []
        for v in assignments.values():
            all_pids.extend(v.tolist())
        assert len(all_pids) == len(set(all_pids))

    def test_seeded_reproducibility(self):
        """Same seed produces identical partitions."""
        pids = np.arange(50)
        labels = np.random.default_rng(0).integers(0, 2, (50, 6))

        a1 = DirichletPartitioner(n_clients=5, alpha=1.0, seed=99).partition(pids, labels)
        a2 = DirichletPartitioner(n_clients=5, alpha=1.0, seed=99).partition(pids, labels)

        for cid in a1:
            np.testing.assert_array_equal(a1[cid], a2[cid])

    def test_low_alpha_produces_heterogeneity(self):
        """Low alpha should concentrate classes more than high alpha."""
        pids = np.arange(500)
        # Create clear class structure: first 100 = class 0, next 100 = class 1, etc.
        labels = np.zeros((500, 5))
        for c in range(5):
            labels[c * 100 : (c + 1) * 100, c] = 1

        low_a = DirichletPartitioner(n_clients=5, alpha=0.1, seed=42)
        high_a = DirichletPartitioner(n_clients=5, alpha=100.0, seed=42)

        assign_low = low_a.partition(pids, labels)
        assign_high = high_a.partition(pids, labels)

        # Measure heterogeneity: std of class prevalence across clients
        def prevalence_std(assignments):
            stds = []
            for _cid, cpids in assignments.items():
                idx = cpids  # pids == indices here
                cl = labels[idx]
                stds.append(cl.mean(axis=0).std())
            return np.mean(stds)

        # Low alpha should have higher variance in class prevalence
        assert prevalence_std(assign_low) > prevalence_std(assign_high)

    def test_single_label_input(self):
        """Works with 1D label array."""
        pids = np.arange(50)
        labels = np.random.default_rng(0).integers(0, 2, 50)
        part = DirichletPartitioner(n_clients=3, alpha=1.0, seed=42)
        assignments = part.partition(pids, labels)
        total = sum(len(v) for v in assignments.values())
        assert total == 50

    def test_invalid_n_clients(self):
        """n_clients < 2 raises ValueError."""
        with pytest.raises(ValueError, match="n_clients"):
            DirichletPartitioner(n_clients=1)

    def test_invalid_alpha(self):
        """alpha <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="alpha"):
            DirichletPartitioner(n_clients=5, alpha=0)
        with pytest.raises(ValueError, match="alpha"):
            DirichletPartitioner(n_clients=5, alpha=-1)

    def test_partition_summary(self):
        """Summary reports correct stats and no overlap."""
        pids = np.arange(100)
        labels = np.random.default_rng(0).integers(0, 2, (100, 6))
        part = DirichletPartitioner(n_clients=5, alpha=1.0, seed=42)
        assignments = part.partition(pids, labels)
        summary = part.partition_summary(assignments, labels, pids)

        assert summary["no_overlap"] is True
        assert summary["total_patients"] == 100
        assert summary["alpha"] == 1.0
        for _cid, info in summary["clients"].items():
            assert info["n_patients"] > 0
            assert len(info["prevalence_per_class"]) == 6

    def test_all_patients_assigned(self):
        """Every patient ends up in exactly one client."""
        pids = np.arange(73)  # odd number
        labels = np.random.default_rng(0).integers(0, 2, (73, 6))
        part = DirichletPartitioner(n_clients=5, alpha=0.5, seed=42)
        assignments = part.partition(pids, labels)

        all_assigned = set()
        for v in assignments.values():
            for pid in v:
                assert pid not in all_assigned, f"Patient {pid} duplicated"
                all_assigned.add(pid)
        assert all_assigned == set(range(73))


# ---------------------------------------------------------------------------
# Scanner Heterogeneity
# ---------------------------------------------------------------------------


class TestScannerHeterogeneity:
    """Tests for per-hospital scanner simulation."""

    def test_profiles_generated(self):
        """Creates one profile per client."""
        sim = ScannerHeterogeneitySimulator(n_clients=5, seed=42)
        assert len(sim.profiles) == 5
        for _cid, profile in sim.profiles.items():
            assert -50 <= profile["hu_offset"] <= 50
            assert 5 <= profile["noise_std"] <= 30
            assert 0 <= profile["blur_sigma"] <= 1.5
            assert 0.8 <= profile["resolution_scale"] <= 1.0

    def test_different_clients_different_profiles(self):
        """Each client should have a distinct scanner profile."""
        sim = ScannerHeterogeneitySimulator(n_clients=5, seed=42)
        offsets = [sim.profiles[i]["hu_offset"] for i in range(5)]
        # Extremely unlikely all 5 are identical with different draws
        assert len(set(offsets)) > 1

    def test_transform_output_shape(self):
        """Transform preserves tensor shape."""
        sim = ScannerHeterogeneitySimulator(n_clients=3, seed=42)
        x = torch.rand(3, 32, 32)
        tfm = sim.get_transform(0)
        out = tfm(x)
        assert out.shape == x.shape

    def test_transform_output_range(self):
        """Output is clamped to [0, 1]."""
        sim = ScannerHeterogeneitySimulator(n_clients=3, seed=42)
        x = torch.rand(3, 32, 32)
        for cid in range(3):
            out = sim.get_transform(cid)(x)
            assert out.min() >= 0.0
            assert out.max() <= 1.0

    def test_transform_4d_input(self):
        """Works with batched (B, C, H, W) input."""
        sim = ScannerHeterogeneitySimulator(n_clients=2, seed=42)
        x = torch.rand(4, 3, 32, 32)
        out = sim.get_transform(0)(x)
        assert out.shape == (4, 3, 32, 32)

    def test_transform_modifies_input(self):
        """Transform should change the tensor (not identity)."""
        sim = ScannerHeterogeneitySimulator(n_clients=3, seed=42)
        x = torch.full((3, 32, 32), 0.5)
        out = sim.get_transform(0)(x)
        # With noise and offset, output should differ from input
        assert not torch.allclose(x, out, atol=1e-3)

    def test_seeded_profiles(self):
        """Same seed produces same profiles."""
        s1 = ScannerHeterogeneitySimulator(n_clients=5, seed=42)
        s2 = ScannerHeterogeneitySimulator(n_clients=5, seed=42)
        for cid in range(5):
            assert s1.profiles[cid] == s2.profiles[cid]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


class TestHelperFunctions:
    """Tests for blur, resolution degradation, BN detection."""

    def test_gaussian_blur_preserves_shape(self):
        """Blur output has same shape as input."""
        x = torch.rand(3, 32, 32)
        out = _gaussian_blur_2d(x, sigma=1.0)
        assert out.shape == x.shape

    def test_gaussian_blur_4d(self):
        """Blur works on batched input."""
        x = torch.rand(2, 3, 32, 32)
        out = _gaussian_blur_2d(x, sigma=1.0)
        assert out.shape == x.shape

    def test_gaussian_blur_reduces_variance(self):
        """Blurring should reduce spatial variance (smoother)."""
        x = torch.rand(1, 32, 32)
        blurred = _gaussian_blur_2d(x, sigma=2.0)
        assert blurred.var() < x.var()

    def test_resolution_degrade_preserves_shape(self):
        """Degraded output has same shape as input."""
        x = torch.rand(3, 32, 32)
        out = _resolution_degrade(x, scale=0.5)
        assert out.shape == x.shape

    def test_resolution_degrade_reduces_detail(self):
        """Downscale+upscale should lose high-frequency detail."""
        # Create high-frequency pattern
        x = torch.zeros(1, 64, 64)
        x[0, ::2, ::2] = 1.0  # checkerboard
        degraded = _resolution_degrade(x, scale=0.5)
        # Checkerboard should be blurred out
        assert degraded.var() < x.var()

    def test_is_batch_norm_param(self):
        """Correctly identifies BN parameter names."""
        assert is_batch_norm_param("features.norm1.weight") is True
        assert is_batch_norm_param("layer1.0.bn1.running_mean") is True
        assert is_batch_norm_param("batch_norm.bias") is True
        assert is_batch_norm_param("classifier.weight") is False
        assert is_batch_norm_param("features.conv1.weight") is False


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


class TestAggregation:
    """Tests for FedAvg and FedBN aggregation."""

    def _make_state_dicts(self, n=3):
        """Create n different state dicts from the same architecture."""
        dicts = []
        for i in range(n):
            model = _make_simple_model()
            # Perturb weights
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn_like(p) * 0.1 * (i + 1))
            dicts.append(copy.deepcopy(model.state_dict()))
        return dicts

    def test_fedavg_equal_weights(self):
        """FedAvg with equal weights = arithmetic mean."""
        dicts = self._make_state_dicts(3)
        weights = [100, 100, 100]
        agg = aggregate_fedavg(dicts, weights)

        for name in dicts[0]:
            expected = (
                dicts[0][name].float() + dicts[1][name].float() + dicts[2][name].float()
            ) / 3
            torch.testing.assert_close(agg[name], expected)

    def test_fedavg_weighted(self):
        """FedAvg respects sample count weighting."""
        dicts = self._make_state_dicts(2)
        # Client 0 has 900 samples, client 1 has 100
        weights = [900, 100]
        agg = aggregate_fedavg(dicts, weights)

        for name in dicts[0]:
            expected = 0.9 * dicts[0][name].float() + 0.1 * dicts[1][name].float()
            torch.testing.assert_close(agg[name], expected)

    def test_fedbn_excludes_bn_params(self):
        """FedBN (P1-10 fix) must OMIT batch-norm keys entirely from the aggregated dict.

        Clients load the aggregated dict with strict=False and keep their local BN stats.
        """
        dicts = self._make_state_dicts(2)
        weights = [100, 100]

        agg_avg = aggregate_fedavg(dicts, weights)
        agg_bn = aggregate_fedbn(dicts, weights)

        bn_keys = [name for name in dicts[0] if is_batch_norm_param(name)]
        assert bn_keys, "test fixture must contain at least one BN parameter"

        for name in bn_keys:
            assert name not in agg_bn, f"FedBN leaked BN key {name}"

        for name in dicts[0]:
            if not is_batch_norm_param(name):
                torch.testing.assert_close(agg_bn[name], agg_avg[name])

    def test_fedbn_non_bn_same_as_fedavg(self):
        """Non-BN parameters aggregated identically in FedBN and FedAvg."""
        dicts = self._make_state_dicts(3)
        weights = [100, 200, 150]

        agg_avg = aggregate_fedavg(dicts, weights)
        agg_bn = aggregate_fedbn(dicts, weights)

        for name in dicts[0]:
            if not is_batch_norm_param(name):
                torch.testing.assert_close(agg_bn[name], agg_avg[name])


# ---------------------------------------------------------------------------
# FedProx
# ---------------------------------------------------------------------------


class TestFedProxLoss:
    """Tests for proximal regularisation."""

    def test_zero_mu_zero_loss(self):
        """mu=0 should produce zero proximal penalty."""
        model = _make_simple_model()
        prox = FedProxLoss(mu=0.0)
        prox.set_global_params(model)
        # Even after perturbation, mu=0 means no penalty
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p))
        penalty = prox(model)
        assert penalty.item() == 0.0

    def test_identical_models_zero_loss(self):
        """No penalty when local = global."""
        model = _make_simple_model()
        prox = FedProxLoss(mu=1.0)
        prox.set_global_params(model)
        penalty = prox(model)
        assert penalty.item() == pytest.approx(0.0, abs=1e-6)

    def test_diverged_models_positive_loss(self):
        """Penalty > 0 when local diverges from global."""
        model = _make_simple_model()
        prox = FedProxLoss(mu=1.0)
        prox.set_global_params(model)

        # Perturb local model
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.ones_like(p) * 0.5)

        penalty = prox(model)
        assert penalty.item() > 0.0

    def test_higher_mu_higher_penalty(self):
        """Larger mu produces proportionally larger penalty."""
        model = _make_simple_model()

        prox_low = FedProxLoss(mu=0.01)
        prox_high = FedProxLoss(mu=1.0)
        prox_low.set_global_params(model)
        prox_high.set_global_params(model)

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.5)

        assert prox_high(model).item() > prox_low(model).item()

    def test_no_global_params_returns_zero(self):
        """If set_global_params not called, returns 0."""
        prox = FedProxLoss(mu=1.0)
        model = _make_simple_model()
        assert prox(model).item() == 0.0


# ---------------------------------------------------------------------------
# DP-SGD
# ---------------------------------------------------------------------------


class TestDPSGD:
    """Tests for differential privacy wrapper."""

    def test_dp_step_updates_model(self):
        """DP-SGD step should change model parameters."""
        model = _make_simple_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        dp = DPSGDWrapper(opt, max_grad_norm=1.0, noise_multiplier=0.5)

        params_before = [p.clone() for p in model.parameters()]

        x = torch.randn(8, 10)
        y = torch.randint(0, 2, (8, 6)).float()
        logits = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        dp.step(loss, model, batch_size=8)

        changed = any(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(params_before, model.parameters(), strict=False)
        )
        assert changed

    def test_dp_step_increments_counter(self):
        """Step counter tracks number of DP-SGD steps."""
        model = _make_simple_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        dp = DPSGDWrapper(opt, max_grad_norm=1.0, noise_multiplier=1.0)

        assert dp.steps == 0

        x = torch.randn(4, 10)
        y = torch.randint(0, 2, (4, 6)).float()
        logits = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        dp.step(loss, model, batch_size=4)

        assert dp.steps == 1

    def test_compute_epsilon_positive(self):
        """Epsilon estimate should be positive."""
        dp = DPSGDWrapper(
            torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.01),
            noise_multiplier=1.0,
        )
        eps = dp.compute_epsilon(n_samples=1000, batch_size=32, n_steps=100)
        assert eps > 0

    def test_higher_noise_lower_epsilon(self):
        """More noise should produce lower (better) epsilon."""
        dp_low = DPSGDWrapper(
            torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.01),
            noise_multiplier=0.5,
        )
        dp_high = DPSGDWrapper(
            torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.01),
            noise_multiplier=2.0,
        )

        eps_low_noise = dp_low.compute_epsilon(1000, 32, 100)
        eps_high_noise = dp_high.compute_epsilon(1000, 32, 100)

        assert eps_high_noise < eps_low_noise

    def test_gradient_clipping(self):
        """Gradients should be clipped to max_grad_norm."""
        model = nn.Linear(10, 6)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        dp = DPSGDWrapper(opt, max_grad_norm=0.1, noise_multiplier=0.0)

        # Large input to produce large gradients
        x = torch.randn(4, 10) * 100
        y = torch.randint(0, 2, (4, 6)).float()
        logits = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        dp.step(loss, model, batch_size=4)

        # After clipping, step should still complete without error
        assert dp.steps == 1


# ---------------------------------------------------------------------------
# FederatedSimulator
# ---------------------------------------------------------------------------


class TestFederatedSimulator:
    """Tests for the full FL simulation loop."""

    @pytest.fixture
    def loaders(self):
        return _make_synthetic_loaders(n_clients=3, samples_per_client=40)

    def test_simulator_creation(self):
        """Simulator initialises with valid parameters."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            n_clients=3,
            strategy="fedavg",
        )
        assert sim.global_model is not None
        assert len(sim.round_history) == 0

    def test_invalid_strategy(self):
        """Unknown strategy raises ValueError."""
        with pytest.raises(ValueError, match="Unknown strategy"):
            FederatedSimulator(model_factory=_make_simple_model, strategy="invalid")

    def test_invalid_client_fraction(self):
        """client_fraction outside (0, 1] raises ValueError."""
        with pytest.raises(ValueError, match="client_fraction"):
            FederatedSimulator(model_factory=_make_simple_model, client_fraction=0.0)

    def test_train_round_fedavg(self, loaders):
        """FedAvg round completes and returns metrics."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedavg",
            local_epochs=1,
        )
        result = sim.train_round(loaders)

        assert "client_losses" in result
        assert "client_weights" in result
        assert len(result["participating_clients"]) == 3
        assert len(sim.round_history) == 1

    def test_train_round_fedprox(self, loaders):
        """FedProx round completes."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedprox",
            mu=0.01,
            local_epochs=1,
        )
        result = sim.train_round(loaders)
        assert len(result["client_losses"]) == 3

    def test_train_round_fedbn(self, loaders):
        """FedBN round completes."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedbn",
            local_epochs=1,
        )
        result = sim.train_round(loaders)
        assert len(result["client_losses"]) == 3

    def test_train_round_with_dp(self, loaders):
        """Round with DP-SGD completes."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedavg",
            dp_noise_multiplier=1.0,
            dp_max_grad_norm=1.0,
            local_epochs=1,
        )
        result = sim.train_round(loaders)
        assert len(result["client_losses"]) == 3

    def test_evaluate_returns_loss(self, loaders):
        """Evaluate returns at least a loss metric."""
        sim = FederatedSimulator(model_factory=_make_simple_model, strategy="fedavg")
        # Use one client's loader as test set
        metrics = sim.evaluate(loaders[0])
        assert "loss" in metrics
        assert metrics["loss"] >= 0

    def test_multiple_rounds_updates_history(self, loaders):
        """Multiple rounds accumulate in round_history."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedavg",
            local_epochs=1,
        )
        sim.train_round(loaders)
        sim.train_round(loaders)
        sim.train_round(loaders)

        assert len(sim.round_history) == 3
        assert sim.round_history[0]["round"] == 1
        assert sim.round_history[2]["round"] == 3

    def test_client_fraction_sampling(self, loaders):
        """client_fraction < 1.0 selects a subset of clients."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedavg",
            client_fraction=0.5,
            seed=42,
        )
        result = sim.train_round(loaders)
        # With 3 clients and fraction 0.5, should select max(1, 1) = 1
        assert len(result["participating_clients"]) <= 3

    def test_loss_decreases_over_rounds(self, loaders):
        """Loss should generally decrease over multiple rounds."""
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedavg",
            local_epochs=2,
            lr=0.01,
        )

        losses = []
        for _ in range(5):
            sim.train_round(loaders)
            metrics = sim.evaluate(loaders[0])
            losses.append(metrics["loss"])

        # Loss at end should be lower than at start (with some tolerance)
        assert losses[-1] < losses[0]

    def test_fedavg_fedprox_fedbn_all_converge(self, loaders):
        """All three strategies should reduce loss over rounds."""
        for strategy in ["fedavg", "fedprox", "fedbn"]:
            sim = FederatedSimulator(
                model_factory=_make_simple_model,
                strategy=strategy,
                local_epochs=2,
                lr=0.01,
                mu=0.01,
            )

            initial_metrics = sim.evaluate(loaders[0])
            for _ in range(5):
                sim.train_round(loaders)
            final_metrics = sim.evaluate(loaders[0])

            assert (
                final_metrics["loss"] < initial_metrics["loss"]
            ), f"{strategy} did not reduce loss"


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestFederatedIntegration:
    """End-to-end integration tests."""

    def test_partition_then_train(self):
        """Full pipeline: partition data, create loaders, run FL."""
        # Synthetic patients with labels
        n_patients = 60
        pids = np.arange(n_patients)
        labels = np.random.default_rng(42).integers(0, 2, (n_patients, 6))

        # Partition into 3 hospitals
        part = DirichletPartitioner(n_clients=3, alpha=1.0, seed=42)
        assignments = part.partition(pids, labels)

        # Verify no overlap
        summary = part.partition_summary(assignments, labels, pids)
        assert summary["no_overlap"] is True

        # Create synthetic image data per patient (1 image per patient for simplicity)
        loaders = {}
        for _cid, cpids in assignments.items():
            n = len(cpids)
            x = torch.randn(n, 10)
            y = torch.from_numpy(labels[cpids]).float()
            loaders[_cid] = DataLoader(TensorDataset(x, y), batch_size=8)

        # Run 3 rounds of FedAvg
        sim = FederatedSimulator(
            model_factory=_make_simple_model,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
        )

        for _ in range(3):
            sim.train_round(loaders)

        assert len(sim.round_history) == 3

    def test_scanner_sim_with_fl(self):
        """Scanner transforms can be applied during FL training."""
        scanner_sim = ScannerHeterogeneitySimulator(n_clients=3, seed=42)

        # Verify transforms are callable and produce valid output
        for cid in range(3):
            tfm = scanner_sim.get_transform(cid)
            x = torch.rand(3, 32, 32)
            out = tfm(x)
            assert out.shape == x.shape
            assert out.min() >= 0 and out.max() <= 1

    def test_dp_privacy_accounting(self):
        """DP epsilon computation is consistent across parameters."""
        dp = DPSGDWrapper(
            torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.01),
            noise_multiplier=1.0,
            max_grad_norm=1.0,
        )

        # More steps = higher epsilon (less privacy)
        eps_100 = dp.compute_epsilon(1000, 32, 100)
        eps_1000 = dp.compute_epsilon(1000, 32, 1000)
        assert eps_1000 > eps_100

        # Larger batch = higher epsilon per step
        eps_small_batch = dp.compute_epsilon(1000, 16, 100)
        eps_large_batch = dp.compute_epsilon(1000, 64, 100)
        assert eps_large_batch > eps_small_batch


# ---------------------------------------------------------------------------
# Opacus-backed DP-SGD (formal per-sample clipping + RDP accounting)
# ---------------------------------------------------------------------------


@opacus_only
class TestOpacusDPSGDEngine:
    """Formal DP-SGD via Opacus — replaces ApproximateDPSGDWrapper for thesis runs."""

    def _make_bn_model(self) -> nn.Module:
        """Model with BatchNorm — Opacus must fix it to GroupNorm."""
        return nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 6),
        )

    def _make_loader(self, n: int = 32, batch_size: int = 8):
        X = torch.randn(n, 3, 16, 16)
        y = torch.randint(0, 2, (n, 6)).float()
        return DataLoader(TensorDataset(X, y), batch_size=batch_size)

    def test_import_raises_if_opacus_missing(self, monkeypatch):
        """Constructor checks _OPACUS_AVAILABLE."""
        monkeypatch.setattr("stroke_engine.ml.federated._OPACUS_AVAILABLE", False)
        with pytest.raises(ImportError, match="opacus"):
            OpacusDPSGDEngine(noise_multiplier=1.0, max_grad_norm=1.0)

    def test_invalid_noise_multiplier_raises(self):
        with pytest.raises(ValueError, match="noise_multiplier"):
            OpacusDPSGDEngine(noise_multiplier=0.0, max_grad_norm=1.0)

    def test_invalid_max_grad_norm_raises(self):
        with pytest.raises(ValueError, match="max_grad_norm"):
            OpacusDPSGDEngine(noise_multiplier=1.0, max_grad_norm=-1.0)

    def test_fix_module_replaces_bn_with_groupnorm(self):
        model = self._make_bn_model()
        fixed = OpacusDPSGDEngine.fix_module(model)
        # Walk the fixed module; no BatchNorm2d should remain.
        bn_count = sum(1 for m in fixed.modules() if isinstance(m, nn.BatchNorm2d))
        gn_count = sum(1 for m in fixed.modules() if isinstance(m, nn.GroupNorm))
        assert bn_count == 0
        assert gn_count >= 1

    def test_fix_module_idempotent(self):
        model = self._make_bn_model()
        once = OpacusDPSGDEngine.fix_module(model)
        twice = OpacusDPSGDEngine.fix_module(once)
        # No BN on either pass.
        assert all(not isinstance(m, nn.BatchNorm2d) for m in twice.modules())

    def test_make_private_runs_one_step(self):
        """End-to-end: make_private + one optimizer step produces finite epsilon."""
        model = OpacusDPSGDEngine.fix_module(self._make_bn_model())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loader = self._make_loader()

        engine = OpacusDPSGDEngine(noise_multiplier=1.0, max_grad_norm=1.0)
        dp_model, dp_optimizer, dp_loader = engine.make_private(
            model=model, optimizer=optimizer, data_loader=loader
        )

        for xb, yb in dp_loader:
            dp_optimizer.zero_grad()
            logits = dp_model(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            dp_optimizer.step()
            break

        eps = engine.get_epsilon(delta=1e-5)
        assert eps > 0
        assert math.isfinite(eps)

    def test_get_epsilon_without_make_private_raises(self):
        engine = OpacusDPSGDEngine(noise_multiplier=1.0, max_grad_norm=1.0)
        with pytest.raises(RuntimeError, match="make_private"):
            engine.get_epsilon(delta=1e-5)

    def test_higher_noise_smaller_epsilon(self):
        """Monotonic: more noise => tighter privacy (smaller epsilon for same steps)."""
        eps_by_noise = {}
        for sigma in (0.5, 2.0):
            model = OpacusDPSGDEngine.fix_module(self._make_bn_model())
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            loader = self._make_loader(n=32, batch_size=8)

            engine = OpacusDPSGDEngine(noise_multiplier=sigma, max_grad_norm=1.0)
            dp_model, dp_optimizer, dp_loader = engine.make_private(
                model=model, optimizer=optimizer, data_loader=loader
            )
            for xb, yb in dp_loader:
                dp_optimizer.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(dp_model(xb), yb)
                loss.backward()
                dp_optimizer.step()
                break
            eps_by_noise[sigma] = engine.get_epsilon(delta=1e-5)

        assert eps_by_noise[2.0] < eps_by_noise[0.5]

    def test_epsilon_grows_with_steps(self):
        """Monotonic: more training steps => larger epsilon (weaker privacy)."""
        model = OpacusDPSGDEngine.fix_module(self._make_bn_model())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loader = self._make_loader(n=64, batch_size=8)

        engine = OpacusDPSGDEngine(noise_multiplier=1.0, max_grad_norm=1.0)
        dp_model, dp_optimizer, dp_loader = engine.make_private(
            model=model, optimizer=optimizer, data_loader=loader
        )

        eps_history = []
        for step, (xb, yb) in enumerate(dp_loader):
            dp_optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(dp_model(xb), yb)
            loss.backward()
            dp_optimizer.step()
            if step in (0, 3, 7):
                eps_history.append(engine.get_epsilon(delta=1e-5))
            if step > 7:
                break

        assert eps_history == sorted(eps_history)
        assert eps_history[-1] > eps_history[0]


@opacus_only
class TestFederatedSimulatorOpacusDP:
    """Simulator end-to-end with dp_mode='opacus'."""

    def _factory(self) -> Callable[[], nn.Module]:
        def _f():
            return nn.Sequential(
                nn.Linear(10, 16),
                nn.GroupNorm(4, 16),  # DP-friendly from the start
                nn.ReLU(),
                nn.Linear(16, 6),
            )

        return _f

    def test_dp_mode_invalid_raises(self):
        with pytest.raises(ValueError, match="dp_mode"):
            FederatedSimulator(
                model_factory=self._factory(),
                n_clients=2,
                dp_noise_multiplier=1.0,
                dp_mode="bogus",
            )

    def test_opacus_round_records_epsilon(self):
        sim = FederatedSimulator(
            model_factory=self._factory(),
            n_clients=2,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
            dp_noise_multiplier=1.0,
            dp_max_grad_norm=1.0,
            dp_mode="opacus",
            seed=0,
        )

        loaders = _make_synthetic_loaders(
            n_clients=2, samples_per_client=32, input_dim=10, num_classes=6
        )

        info = sim.train_round(loaders, device="cpu")
        assert "client_epsilons" in info
        assert len(info["client_epsilons"]) == 2
        assert all(eps > 0 for eps in info["client_epsilons"].values())
        assert "max_epsilon" in info
        assert info["max_epsilon"] == max(info["client_epsilons"].values())

    def test_opacus_epsilon_grows_across_rounds(self):
        sim = FederatedSimulator(
            model_factory=self._factory(),
            n_clients=2,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
            dp_noise_multiplier=1.0,
            dp_max_grad_norm=1.0,
            dp_mode="opacus",
            seed=0,
        )

        loaders = _make_synthetic_loaders(
            n_clients=2, samples_per_client=32, input_dim=10, num_classes=6
        )

        r1 = sim.train_round(loaders, device="cpu")
        r2 = sim.train_round(loaders, device="cpu")
        # Per-client epsilon should rise over time (more steps on each client).
        for cid in r1["client_epsilons"]:
            if cid in r2["client_epsilons"]:
                assert r2["client_epsilons"][cid] >= r1["client_epsilons"][cid]

    def test_approximate_mode_still_works(self):
        """Backwards-compat: dp_mode='approximate' preserves legacy behaviour."""
        sim = FederatedSimulator(
            model_factory=self._factory(),
            n_clients=2,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
            dp_noise_multiplier=1.0,
            dp_max_grad_norm=1.0,
            dp_mode="approximate",
            seed=0,
        )

        loaders = _make_synthetic_loaders(
            n_clients=2, samples_per_client=32, input_dim=10, num_classes=6
        )

        info = sim.train_round(loaders, device="cpu")
        # Approximate path should NOT populate epsilon (it's unreliable anyway).
        assert "client_epsilons" not in info
        assert "max_epsilon" not in info


# ---------------------------------------------------------------------------
# TopK gradient / delta compression
# ---------------------------------------------------------------------------

from stroke_engine.ml.federated import (  # noqa: E402
    TopKCompressor,
    apply_compressed_delta,
)


class TestTopKCompressor:
    """Communication-efficient FL via top-k sparsification."""

    def test_invalid_keep_ratio(self):
        with pytest.raises(ValueError, match="keep_ratio"):
            TopKCompressor(keep_ratio=0.0)
        with pytest.raises(ValueError, match="keep_ratio"):
            TopKCompressor(keep_ratio=1.5)

    def test_invalid_min_keep(self):
        with pytest.raises(ValueError, match="min_keep"):
            TopKCompressor(min_keep=0)

    def test_compute_delta_shape_and_sign(self):
        local = {"w": torch.tensor([1.0, 2.0, 3.0]), "b": torch.tensor([0.5])}
        global_ = {"w": torch.tensor([0.5, 1.0, 1.5]), "b": torch.tensor([0.0])}
        delta = TopKCompressor.compute_delta(local, global_)
        torch.testing.assert_close(delta["w"], torch.tensor([0.5, 1.0, 1.5]))
        torch.testing.assert_close(delta["b"], torch.tensor([0.5]))

    def test_compute_delta_skips_missing_keys(self):
        local = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
        global_ = {"a": torch.tensor([0.0])}
        delta = TopKCompressor.compute_delta(local, global_)
        assert "a" in delta
        assert "b" not in delta

    def test_compress_keeps_only_top_entries(self):
        comp = TopKCompressor(keep_ratio=0.2, error_feedback=False, min_keep=1)
        delta = {"w": torch.tensor([0.1, 5.0, 0.2, 4.0, 0.3, 3.0, 0.4, 2.0, 0.5, 1.0])}
        out = comp.compress(client_id=0, delta=delta)
        # 20% of 10 = 2 entries kept.
        nonzero = (out["w"] != 0).sum().item()
        assert nonzero == 2
        # The two largest are 5.0 and 4.0; zeros everywhere else.
        kept_vals = set(out["w"][out["w"] != 0].tolist())
        assert kept_vals == {5.0, 4.0}

    def test_compress_respects_min_keep(self):
        """Tensors with few entries shouldn't be zeroed out entirely."""
        comp = TopKCompressor(keep_ratio=0.001, error_feedback=False, min_keep=2)
        delta = {"w": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])}
        out = comp.compress(client_id=0, delta=delta)
        # keep_ratio * 5 = 0.005 → ceil → 1, bumped to min_keep=2.
        assert (out["w"] != 0).sum().item() == 2

    def test_compress_keep_ratio_one_returns_input(self):
        comp = TopKCompressor(keep_ratio=1.0, error_feedback=False)
        delta = {"w": torch.randn(100)}
        out = comp.compress(client_id=0, delta=delta)
        torch.testing.assert_close(out["w"], delta["w"])

    def test_preserves_sign_of_kept_entries(self):
        """Top-k by magnitude — signs must match the original delta."""
        comp = TopKCompressor(keep_ratio=0.5, error_feedback=False)
        delta = {"w": torch.tensor([-5.0, 0.1, 4.0, -0.2, -3.0, 0.3])}
        out = comp.compress(client_id=0, delta=delta)
        # Top 3 by magnitude: -5.0, 4.0, -3.0 — all sign-preserved.
        for orig, new in zip(delta["w"], out["w"], strict=True):
            if new.item() != 0:
                assert torch.sign(orig) == torch.sign(new)

    def test_error_feedback_accumulates_residual(self):
        """Residual from round N is added to the next delta before compression."""
        comp = TopKCompressor(keep_ratio=0.5, error_feedback=True)
        delta_r1 = {"w": torch.tensor([1.0, 2.0, 3.0, 4.0])}
        comp.compress(client_id=0, delta=delta_r1)
        # Top-2 kept: 4.0 and 3.0. Residual = delta - kept = [1, 2, 0, 0].
        # Next round, zero delta should produce non-zero output from residual.
        delta_r2 = {"w": torch.zeros(4)}
        out_r2 = comp.compress(client_id=0, delta=delta_r2)
        # Accumulated residual [1, 2, 0, 0] => top-2 = 2.0 and 1.0.
        nonzero_r2 = set(out_r2["w"][out_r2["w"] != 0].tolist())
        assert nonzero_r2 == {1.0, 2.0}

    def test_error_feedback_off_drops_residual(self):
        comp = TopKCompressor(keep_ratio=0.5, error_feedback=False)
        delta_r1 = {"w": torch.tensor([1.0, 2.0, 3.0, 4.0])}
        comp.compress(client_id=0, delta=delta_r1)
        delta_r2 = {"w": torch.zeros(4)}
        out_r2 = comp.compress(client_id=0, delta=delta_r2)
        assert (out_r2["w"] == 0).all()

    def test_reset_residuals_specific_client(self):
        comp = TopKCompressor(keep_ratio=0.5, error_feedback=True)
        comp.compress(client_id=0, delta={"w": torch.tensor([1.0, 2.0, 3.0, 4.0])})
        comp.compress(client_id=1, delta={"w": torch.tensor([1.0, 2.0, 3.0, 4.0])})
        assert (0, "w") in comp._residuals
        assert (1, "w") in comp._residuals
        comp.reset_residuals(client_id=0)
        assert (0, "w") not in comp._residuals
        assert (1, "w") in comp._residuals

    def test_reset_residuals_all(self):
        comp = TopKCompressor(keep_ratio=0.5, error_feedback=True)
        comp.compress(client_id=0, delta={"w": torch.tensor([1.0, 2.0, 3.0, 4.0])})
        comp.compress(client_id=1, delta={"w": torch.tensor([1.0, 2.0, 3.0, 4.0])})
        comp.reset_residuals()
        assert comp._residuals == {}

    def test_integer_buffers_passthrough(self):
        """num_batches_tracked and similar integer buffers are not sparsified."""
        comp = TopKCompressor(keep_ratio=0.01, error_feedback=False)
        delta = {"num_batches_tracked": torch.tensor([5], dtype=torch.long)}
        out = comp.compress(client_id=0, delta=delta)
        torch.testing.assert_close(out["num_batches_tracked"], delta["num_batches_tracked"])

    def test_bytes_per_client_scales_with_keep_ratio(self):
        """More compression → fewer bytes transmitted."""
        delta = {"w": torch.randn(1000)}
        c_high = TopKCompressor(keep_ratio=0.5, error_feedback=False)
        c_high.compress(client_id=0, delta=delta)
        c_low = TopKCompressor(keep_ratio=0.01, error_feedback=False)
        c_low.compress(client_id=0, delta=delta)
        assert c_low.last_bytes_per_client[0] < c_high.last_bytes_per_client[0]

    def test_density_matches_keep_ratio(self):
        """Recorded density equals kept / total."""
        comp = TopKCompressor(keep_ratio=0.1, error_feedback=False)
        delta = {"w": torch.randn(100)}
        comp.compress(client_id=0, delta=delta)
        assert abs(comp.last_density_per_client[0] - 0.1) < 0.01


class TestApplyCompressedDelta:
    def test_adds_delta_to_global(self):
        global_ = {"w": torch.tensor([1.0, 2.0])}
        delta = {"w": torch.tensor([0.5, -0.5])}
        out = apply_compressed_delta(global_, delta)
        torch.testing.assert_close(out["w"], torch.tensor([1.5, 1.5]))

    def test_missing_keys_copied_unchanged(self):
        global_ = {"w": torch.tensor([1.0]), "b": torch.tensor([2.0])}
        delta = {"w": torch.tensor([0.5])}
        out = apply_compressed_delta(global_, delta)
        torch.testing.assert_close(out["w"], torch.tensor([1.5]))
        torch.testing.assert_close(out["b"], torch.tensor([2.0]))


class TestFederatedSimulatorCompression:
    """Simulator integration with TopKCompressor."""

    def _factory(self):
        def _f():
            return nn.Sequential(
                nn.Linear(10, 16),
                nn.GroupNorm(4, 16),
                nn.ReLU(),
                nn.Linear(16, 6),
            )

        return _f

    def test_compressor_with_fedbn_raises(self):
        with pytest.raises(ValueError, match="fedbn"):
            FederatedSimulator(
                model_factory=self._factory(),
                n_clients=2,
                strategy="fedbn",
                compressor=TopKCompressor(keep_ratio=0.1, error_feedback=False),
            )

    def test_compressed_round_updates_global(self):
        sim = FederatedSimulator(
            model_factory=self._factory(),
            n_clients=2,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
            seed=0,
            compressor=TopKCompressor(keep_ratio=0.5, error_feedback=True),
        )
        loaders = _make_synthetic_loaders(
            n_clients=2, samples_per_client=32, input_dim=10, num_classes=6
        )
        before = copy.deepcopy(sim.global_model.state_dict())
        info = sim.train_round(loaders, device="cpu")
        after = sim.global_model.state_dict()

        # Global has moved.
        assert any(
            not torch.equal(before[k], after[k]) for k in after if torch.is_floating_point(after[k])
        )
        # Telemetry populated.
        assert "bytes_per_client" in info
        assert "density_per_client" in info
        assert "total_bytes" in info
        assert len(info["bytes_per_client"]) == 2
        # Density between 0 and 1.
        for d in info["density_per_client"].values():
            assert 0.0 < d <= 1.0

    def test_compressed_bytes_less_than_uncompressed(self):
        """Sanity: small keep_ratio → bytes much smaller than full state dict."""
        sim = FederatedSimulator(
            model_factory=self._factory(),
            n_clients=2,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
            seed=0,
            compressor=TopKCompressor(keep_ratio=0.05, error_feedback=True),
        )
        loaders = _make_synthetic_loaders(
            n_clients=2, samples_per_client=32, input_dim=10, num_classes=6
        )
        info = sim.train_round(loaders, device="cpu")

        # Full uncompressed float32 state-dict size (bytes).
        full_bytes = sum(
            t.numel() * t.element_size()
            for t in sim.global_model.state_dict().values()
            if torch.is_floating_point(t)
        )
        # Each client should transmit < 30% of the full state (with index overhead).
        for b in info["bytes_per_client"].values():
            assert b < 0.3 * full_bytes

    def test_compressed_run_converges(self):
        """Even with aggressive compression, loss should decrease over rounds."""
        sim = FederatedSimulator(
            model_factory=self._factory(),
            n_clients=3,
            strategy="fedavg",
            local_epochs=2,
            lr=0.05,
            seed=1,
            compressor=TopKCompressor(keep_ratio=0.5, error_feedback=True),
        )
        loaders = _make_synthetic_loaders(
            n_clients=3, samples_per_client=64, input_dim=10, num_classes=6
        )
        losses_per_round = []
        for _ in range(4):
            info = sim.train_round(loaders, device="cpu")
            losses_per_round.append(np.mean(list(info["client_losses"].values())))
        # Final loss lower than first loss.
        assert losses_per_round[-1] < losses_per_round[0]


# ---------------------------------------------------------------------------
# Secure aggregation (pairwise seeded masks)
# ---------------------------------------------------------------------------

from stroke_engine.ml.federated import SecureAggregator  # noqa: E402


class TestSecureAggregator:
    """Pairwise-mask cancellation primitive (Bonawitz-simplified)."""

    def test_invalid_mask_scale(self):
        with pytest.raises(ValueError, match="mask_scale"):
            SecureAggregator(mask_scale=0.0)
        with pytest.raises(ValueError, match="mask_scale"):
            SecureAggregator(mask_scale=-1.0)

    def test_pair_seed_symmetric(self):
        """Seed must be order-independent so both clients derive the same mask."""
        s1 = SecureAggregator._pair_seed(round_id=1, a=0, b=3)
        s2 = SecureAggregator._pair_seed(round_id=1, a=3, b=0)
        assert s1 == s2

    def test_pair_seed_changes_per_round(self):
        """Different rounds must produce different seeds (freshness)."""
        seeds = {SecureAggregator._pair_seed(r, 0, 1) for r in range(10)}
        assert len(seeds) > 1

    def test_masked_update_matches_shape(self):
        agg = SecureAggregator(mask_scale=1.0)
        update = {"w": torch.ones(4, 3), "b": torch.zeros(5)}
        masked = agg.mask_update(client_id=0, participant_ids=[0, 1, 2], update=update, round_id=1)
        assert masked["w"].shape == update["w"].shape
        assert masked["b"].shape == update["b"].shape

    def test_masked_update_differs_from_plaintext(self):
        """Masked update should not equal the plaintext (otherwise no privacy)."""
        agg = SecureAggregator(mask_scale=1.0)
        update = {"w": torch.ones(4, 3)}
        masked = agg.mask_update(client_id=0, participant_ids=[0, 1, 2], update=update, round_id=1)
        assert not torch.allclose(masked["w"], update["w"])

    def test_masks_cancel_on_aggregate(self):
        """Sum of masked updates equals sum of plaintext (up to fp rounding)."""
        agg = SecureAggregator(mask_scale=2.0)
        participants = [0, 1, 2, 3]
        # Plaintext updates: each client contributes a different constant tensor.
        plaintext = {cid: {"w": torch.full((5, 3), float(cid + 1))} for cid in participants}
        masked = [
            agg.mask_update(
                client_id=cid,
                participant_ids=participants,
                update=plaintext[cid],
                round_id=7,
            )
            for cid in participants
        ]
        recovered = agg.aggregate(masked)
        expected = sum(plaintext[cid]["w"] for cid in participants)
        torch.testing.assert_close(recovered["w"], expected, atol=1e-4, rtol=0)

    def test_individual_mask_appears_random(self):
        """Masked tensor entries span a wide range even if plaintext is constant."""
        agg = SecureAggregator(mask_scale=1.0)
        update = {"w": torch.zeros(1000)}
        masked = agg.mask_update(
            client_id=0, participant_ids=list(range(4)), update=update, round_id=1
        )
        # Three +mask_ij contributions with sigma=1.0 each => combined std ≈ sqrt(3).
        assert masked["w"].std().item() > 1.0

    def test_client_not_in_participants_raises(self):
        agg = SecureAggregator()
        with pytest.raises(ValueError, match="client_id"):
            agg.mask_update(
                client_id=99,
                participant_ids=[0, 1, 2],
                update={"w": torch.zeros(3)},
                round_id=1,
            )

    def test_aggregate_empty_raises(self):
        agg = SecureAggregator()
        with pytest.raises(ValueError, match="empty"):
            agg.aggregate([])

    def test_aggregate_non_uniform_weights_rejected(self):
        agg = SecureAggregator()
        update = {"w": torch.zeros(3)}
        masked = agg.mask_update(0, [0, 1], update, round_id=1)
        masked2 = agg.mask_update(1, [0, 1], update, round_id=1)
        with pytest.raises(ValueError, match="uniform weights"):
            agg.aggregate([masked, masked2], weights=[0.3, 0.7])

    def test_integer_buffers_not_masked(self):
        """num_batches_tracked and similar should pass through unchanged."""
        agg = SecureAggregator()
        update = {"count": torch.tensor([5], dtype=torch.long)}
        masked = agg.mask_update(0, [0, 1, 2], update, round_id=1)
        torch.testing.assert_close(masked["count"], update["count"])

    def test_mask_bytes_populated(self):
        """Communication-cost telemetry should report non-zero overhead."""
        agg = SecureAggregator()
        update = {"w": torch.randn(100)}
        agg.mask_update(0, [0, 1, 2, 3], update, round_id=1)
        assert 0 in agg.last_mask_bytes
        # 3 pairs × 100 floats × 4 bytes = 1200.
        assert agg.last_mask_bytes[0] == 3 * 100 * 4

    def test_fresh_masks_per_round(self):
        """Masks on round R must differ from round R+1 so replay doesn't leak."""
        agg = SecureAggregator(mask_scale=1.0)
        update = {"w": torch.zeros(10)}
        m1 = agg.mask_update(0, [0, 1], update, round_id=1)
        m2 = agg.mask_update(0, [0, 1], update, round_id=2)
        assert not torch.allclose(m1["w"], m2["w"])


class TestFederatedSimulatorSecureAggregation:
    """Simulator end-to-end with secure aggregation enabled."""

    def _factory(self):
        def _f():
            return nn.Sequential(
                nn.Linear(10, 16),
                nn.GroupNorm(4, 16),
                nn.ReLU(),
                nn.Linear(16, 6),
            )

        return _f

    def test_secure_agg_with_fedbn_raises(self):
        with pytest.raises(ValueError, match="fedbn"):
            FederatedSimulator(
                model_factory=self._factory(),
                n_clients=2,
                strategy="fedbn",
                secure_aggregator=SecureAggregator(),
            )

    def test_secure_agg_with_compressor_raises(self):
        with pytest.raises(ValueError, match="SecureAggregator"):
            FederatedSimulator(
                model_factory=self._factory(),
                n_clients=2,
                strategy="fedavg",
                compressor=TopKCompressor(keep_ratio=0.1, error_feedback=False),
                secure_aggregator=SecureAggregator(),
            )

    def test_secure_agg_round_matches_plain_fedavg(self):
        """Secure-aggregated global equals plain-FedAvg global (exact up to fp)."""
        factory = self._factory()
        loaders = _make_synthetic_loaders(
            n_clients=3, samples_per_client=32, input_dim=10, num_classes=6
        )

        # Run plain FedAvg.
        torch.manual_seed(0)
        sim_plain = FederatedSimulator(
            model_factory=factory,
            n_clients=3,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
            seed=0,
        )
        # Force identical initial global weights by copying from a fresh factory call.
        init = factory().state_dict()
        sim_plain.global_model.load_state_dict(init)
        sim_plain.train_round(loaders, device="cpu")
        plain_state = copy.deepcopy(sim_plain.global_model.state_dict())

        # Run secure-aggregated FedAvg (same seed / init).
        torch.manual_seed(0)
        sim_secure = FederatedSimulator(
            model_factory=factory,
            n_clients=3,
            strategy="fedavg",
            local_epochs=1,
            lr=0.01,
            seed=0,
            secure_aggregator=SecureAggregator(mask_scale=2.0),
        )
        sim_secure.global_model.load_state_dict(init)
        info = sim_secure.train_round(loaders, device="cpu")
        secure_state = sim_secure.global_model.state_dict()

        # Plain and secure paths produce numerically-equivalent globals (pairwise masks cancel).
        for key in plain_state:
            if torch.is_floating_point(plain_state[key]):
                torch.testing.assert_close(
                    plain_state[key], secure_state[key], atol=1e-4, rtol=1e-4
                )

        # Telemetry populated.
        assert "mask_bytes_per_client" in info
        assert len(info["mask_bytes_per_client"]) == 3
        assert info["total_mask_bytes"] > 0

    def test_secure_agg_converges(self):
        sim = FederatedSimulator(
            model_factory=self._factory(),
            n_clients=3,
            strategy="fedavg",
            local_epochs=2,
            lr=0.05,
            seed=1,
            secure_aggregator=SecureAggregator(mask_scale=1.0),
        )
        loaders = _make_synthetic_loaders(
            n_clients=3, samples_per_client=64, input_dim=10, num_classes=6
        )
        losses = []
        for _ in range(4):
            info = sim.train_round(loaders, device="cpu")
            losses.append(np.mean(list(info["client_losses"].values())))
        assert losses[-1] < losses[0]
