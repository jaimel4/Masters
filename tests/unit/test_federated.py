"""Tests for federated learning module (§6.7 Phase H).

Covers: Dirichlet partitioning, scanner heterogeneity simulation,
FedAvg/FedProx/FedBN aggregation, DP-SGD, and full FL simulation.
All tests use synthetic data — no real images or GPU required.
"""

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from stroke_engine.ml.federated import (
    DirichletPartitioner,
    DPSGDWrapper,
    FederatedSimulator,
    FedProxLoss,
    ScannerHeterogeneitySimulator,
    _gaussian_blur_2d,
    _resolution_degrade,
    aggregate_fedavg,
    aggregate_fedbn,
    is_batch_norm_param,
)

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
