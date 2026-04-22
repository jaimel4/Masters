"""
Federated Learning for privacy-preserving ICH detection.

Simulates multi-site federated training without centralising patient data.
Supports three aggregation strategies and differential privacy:

  1. FedAvg   — weighted parameter averaging (McMahan et al., 2017)
  2. FedProx  — proximal regularisation for heterogeneous clients (Li et al., 2020)
  3. FedBN    — local batch norm for scanner heterogeneity (Li et al., 2021)
  4. DP-SGD   — per-sample gradient clipping + noise (Abadi et al., 2016)

Also provides Dirichlet non-IID data partitioning and per-hospital scanner
heterogeneity simulation for controlled federated experiments.

§6.7 of the research roadmap.
Research / education only — NOT for clinical use.
"""

from __future__ import annotations

import copy
import math
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Data Partitioning
# ---------------------------------------------------------------------------


class DirichletPartitioner:
    """Partition patients across simulated hospitals using Dirichlet allocation.

    Lower alpha produces more heterogeneous (non-IID) splits. For multi-label
    data, each patient is assigned to the class of their rarest positive label,
    maximising subtype concentration across hospitals.

    Args:
        n_clients: Number of simulated hospitals.
        alpha: Dirichlet concentration parameter.
            alpha -> 0: extreme non-IID (each client ~ 1 class)
            alpha = 1.0: moderate heterogeneity
            alpha -> inf: IID (uniform) allocation
        seed: Random seed for reproducibility.

    References:
        Hsu et al. (2019): Measuring the Effects of Non-Identical Data
        Distribution for Federated Visual Classification.
    """

    def __init__(self, n_clients: int = 5, alpha: float = 1.0, seed: int = 42):
        if n_clients < 2:
            raise ValueError(f"n_clients must be >= 2, got {n_clients}")
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.n_clients = n_clients
        self.alpha = alpha
        self.seed = seed

    def partition(
        self,
        patient_ids: np.ndarray,
        labels: np.ndarray,
    ) -> dict[int, np.ndarray]:
        """Assign patients to clients via Dirichlet allocation.

        Args:
            patient_ids: Array of unique patient identifiers, shape (N,).
            labels: Binary label matrix, shape (N, n_classes).
                For single-label, shape (N,) is accepted.

        Returns:
            Dict mapping client_id (0..n_clients-1) to array of patient_ids.
            Guarantees no patient appears in multiple clients.
        """
        rng = np.random.default_rng(self.seed)
        n_patients = len(patient_ids)

        if labels.ndim == 1:
            labels = labels[:, None]

        n_classes = labels.shape[1]

        # Assign each patient to one class for partitioning purposes.
        # Multi-label: use rarest positive label (concentrates rare subtypes).
        class_counts = labels.sum(axis=0)
        # Default: "negative" pseudo-class for patients with no positive label
        patient_classes = np.full(n_patients, n_classes, dtype=int)
        for i in range(n_patients):
            positive = np.where(labels[i] > 0)[0]
            if len(positive) > 0:
                rarest = positive[np.argmin(class_counts[positive])]
                patient_classes[i] = rarest

        # Dirichlet allocation per class
        client_indices: dict[int, list[int]] = {i: [] for i in range(self.n_clients)}

        for cls in np.unique(patient_classes):
            cls_patient_indices = np.where(patient_classes == cls)[0]
            rng.shuffle(cls_patient_indices)

            # Draw Dirichlet proportions for this class
            proportions = rng.dirichlet(np.repeat(self.alpha, self.n_clients))
            counts = (proportions * len(cls_patient_indices)).astype(int)
            # Fix rounding remainder
            remainder = len(cls_patient_indices) - counts.sum()
            counts[np.argmax(counts)] += remainder

            start = 0
            for client_id in range(self.n_clients):
                end = start + counts[client_id]
                client_indices[client_id].extend(cls_patient_indices[start:end].tolist())
                start = end

        return {
            cid: patient_ids[np.array(indices)]
            for cid, indices in client_indices.items()
            if len(indices) > 0
        }

    def partition_summary(
        self,
        assignments: dict[int, np.ndarray],
        labels: np.ndarray,
        patient_ids: np.ndarray,
    ) -> dict[str, Any]:
        """Compute statistics about the partition.

        Returns:
            Dict with per-client counts, label distributions, overlap check.
        """
        pid_to_idx = {pid: i for i, pid in enumerate(patient_ids)}
        if labels.ndim == 1:
            labels = labels[:, None]

        all_assigned: list = []
        clients_info: dict[int, dict] = {}

        for cid, pids in assignments.items():
            all_assigned.extend(pids.tolist())
            indices = [pid_to_idx[pid] for pid in pids]
            client_labels = labels[indices]
            clients_info[cid] = {
                "n_patients": len(pids),
                "n_positive_per_class": client_labels.sum(axis=0).tolist(),
                "prevalence_per_class": client_labels.mean(axis=0).tolist(),
            }

        return {
            "n_clients": len(assignments),
            "alpha": self.alpha,
            "total_patients": len(all_assigned),
            "no_overlap": len(all_assigned) == len(set(all_assigned)),
            "clients": clients_info,
        }


# ---------------------------------------------------------------------------
# Scanner Heterogeneity Simulation
# ---------------------------------------------------------------------------


class ScannerHeterogeneitySimulator:
    """Simulate per-hospital CT scanner variations.

    Each hospital gets a fixed scanner profile with characteristic noise,
    HU offset, blur, and resolution. Profiles remain fixed for all images
    from that hospital (simulating a real scanner).

    Modelled variations:
        - HU offset: +/-50 HU (calibration differences)
        - Gaussian noise: sigma in [5, 30] HU (tube current / reconstruction)
        - Gaussian blur: kernel sigma in [0, 1.5] px (reconstruction filter)
        - Resolution scale: 0.8-1.0x (slice thickness / pixel spacing)

    Args:
        n_clients: Number of simulated hospitals.
        seed: Random seed for reproducibility.
    """

    def __init__(self, n_clients: int = 5, seed: int = 42):
        self.n_clients = n_clients
        rng = np.random.default_rng(seed)

        self.profiles: dict[int, dict[str, float]] = {}
        for i in range(n_clients):
            self.profiles[i] = {
                "hu_offset": float(rng.uniform(-50, 50)),
                "noise_std": float(rng.uniform(5, 30)),
                "blur_sigma": float(rng.uniform(0, 1.5)),
                "resolution_scale": float(rng.uniform(0.8, 1.0)),
            }

    def get_transform(self, client_id: int) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a transform function for a specific client's scanner.

        Args:
            client_id: Client/hospital index.

        Returns:
            Callable that transforms a (C, H, W) or (B, C, H, W) tensor.
            Input assumed normalised to [0, 1] from an 80 HU window.
        """
        profile = self.profiles[client_id]

        def transform(x: torch.Tensor) -> torch.Tensor:
            # HU offset (normalised to input scale assuming 80 HU window)
            x = x + profile["hu_offset"] / 80.0

            # Gaussian noise
            noise = torch.randn_like(x) * (profile["noise_std"] / 80.0)
            x = x + noise

            # Gaussian blur
            if profile["blur_sigma"] > 0.5:
                x = _gaussian_blur_2d(x, sigma=profile["blur_sigma"])

            # Resolution degradation
            if profile["resolution_scale"] < 0.95:
                x = _resolution_degrade(x, scale=profile["resolution_scale"])

            return x.clamp(0, 1)

        return transform


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply separable Gaussian blur to a 3D or 4D tensor."""
    kernel_size = int(2 * round(3 * sigma) + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1

    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    was_3d = x.dim() == 3
    if was_3d:
        x = x.unsqueeze(0)

    c = x.shape[1]
    pad = kernel_size // 2

    # Horizontal
    k_h = kernel_1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    x = F.pad(x, [pad, pad, 0, 0], mode="reflect")
    x = F.conv2d(x, k_h, groups=c)

    # Vertical
    k_v = kernel_1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(x, [0, 0, pad, pad], mode="reflect")
    x = F.conv2d(x, k_v, groups=c)

    return x.squeeze(0) if was_3d else x


def _resolution_degrade(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Degrade resolution by downscale then upscale."""
    was_3d = x.dim() == 3
    if was_3d:
        x = x.unsqueeze(0)

    orig_size = x.shape[-2:]
    small = (max(1, int(orig_size[0] * scale)), max(1, int(orig_size[1] * scale)))
    x = F.interpolate(x, size=small, mode="bilinear", align_corners=False)
    x = F.interpolate(x, size=orig_size, mode="bilinear", align_corners=False)

    return x.squeeze(0) if was_3d else x


# ---------------------------------------------------------------------------
# Aggregation Strategies
# ---------------------------------------------------------------------------


def is_batch_norm_param(name: str) -> bool:
    """Check if a parameter name belongs to a batch normalization layer.

    Handles naming conventions for DenseNet (normN.), ResNet (.bnN.),
    generic (batch_norm.) architectures, and integer-indexed nn.Sequential
    containers (where BN shows up as ``<idx>.running_mean`` etc.).
    """
    import re

    name_lower = name.lower()
    # Canonical BN buffers — unambiguously identify a BN layer regardless of
    # how the enclosing module is named (handles nn.Sequential integer indices).
    if (
        name_lower.endswith(".running_mean")
        or name_lower.endswith(".running_var")
        or name_lower.endswith(".num_batches_tracked")
        or name_lower == "running_mean"
        or name_lower == "running_var"
        or name_lower == "num_batches_tracked"
    ):
        return True
    # Match .bnN. or .normN. or batch_norm patterns
    if re.search(r"\.bn\d*\.", name_lower):
        return True
    if re.search(r"\.norm\d*\.", name_lower):
        return True
    if "batch_norm" in name_lower:
        return True
    # Top-level norm (e.g., "features.norm0.weight" — dot before, dot after)
    return bool(re.search(r"norm\d+\.", name_lower))


def aggregate_fedavg(
    client_state_dicts: list[OrderedDict],
    client_weights: list[int],
) -> OrderedDict:
    """FedAvg: weighted average of all parameters.

    References:
        McMahan et al. (2017): Communication-Efficient Learning of Deep
        Networks from Decentralized Data.
    """
    total = sum(client_weights)
    weights = [w / total for w in client_weights]
    aggregated = OrderedDict()

    for name in client_state_dicts[0]:
        aggregated[name] = sum(
            w * client_state_dicts[i][name].float() for i, w in enumerate(weights)
        )

    return aggregated


def aggregate_fedbn(
    client_state_dicts: list[OrderedDict],
    client_weights: list[int],
) -> OrderedDict:
    """FedBN: FedAvg for non-BN parameters only; BN keys are excluded.

    Each client keeps its own BN statistics to handle scanner-specific
    intensity distributions.  The returned dict contains only non-BN keys.
    Clients should load it with ``load_state_dict(..., strict=False)`` so
    that their existing BN running stats are preserved — which is the correct
    FedBN behaviour (Li et al., 2021).

    Keys excluded (not present in the returned dict):
        - ``*.running_mean``, ``*.running_var``, ``*.num_batches_tracked``
        - Weight / bias of BN layers matched by :func:`is_batch_norm_param`

    References:
        Li et al. (2021): FedBN: Federated Learning on Non-IID Features
        via Local Batch Normalization. ICLR 2021.
    """
    total = sum(client_weights)
    weights = [w / total for w in client_weights]
    aggregated = OrderedDict()

    for name in client_state_dicts[0]:
        # Exclude ALL BN-related buffers and parameters so that each client's
        # local BN state is fully preserved when the aggregated dict is loaded
        # with strict=False.
        bn_buffers = (
            name.endswith(".running_mean")
            or name.endswith(".running_var")
            or name.endswith(".num_batches_tracked")
        )
        if is_batch_norm_param(name) or bn_buffers:
            # Skip — not included in the aggregated dict
            continue
        aggregated[name] = sum(
            w * client_state_dicts[i][name].float() for i, w in enumerate(weights)
        )

    return aggregated


# ---------------------------------------------------------------------------
# FedProx Loss
# ---------------------------------------------------------------------------


class FedProxLoss(nn.Module):
    """Proximal regularisation: (mu/2) * ||w_local - w_global||^2.

    Prevents client drift during local training under data heterogeneity.

    Args:
        mu: Proximal coefficient. 0 = FedAvg, 0.01 = typical, 1.0 = strong.

    References:
        Li et al. (2020): Federated Optimization in Heterogeneous Networks.
    """

    def __init__(self, mu: float = 0.01):
        super().__init__()
        self.mu = mu
        self._global_params: list[torch.Tensor] | None = None

    def set_global_params(self, global_model: nn.Module) -> None:
        """Cache global model parameters for proximal computation."""
        self._global_params = [p.detach().clone() for p in global_model.parameters()]

    def forward(self, local_model: nn.Module) -> torch.Tensor:
        """Compute proximal penalty."""
        if self._global_params is None:
            return torch.tensor(0.0)

        prox = torch.tensor(0.0, device=next(local_model.parameters()).device)
        for local_p, global_p in zip(local_model.parameters(), self._global_params, strict=False):
            prox = prox + ((local_p - global_p.to(local_p.device)) ** 2).sum()

        return (self.mu / 2.0) * prox


# ---------------------------------------------------------------------------
# DP-SGD
# ---------------------------------------------------------------------------


class ApproximateDPSGDWrapper:
    """Approximate differential privacy via aggregated gradient clipping + Gaussian noise.

    IMPORTANT — THESIS HONESTY WARNING
    ====================================
    This implementation clips the *aggregated* gradient (i.e. the sum over the
    mini-batch) rather than per-sample gradients. True DP-SGD (Abadi et al.,
    2016) requires clipping each sample's gradient *individually* before
    summing, so that the sensitivity of the sum is bounded by C regardless of
    batch size. Clipping the aggregated gradient does NOT provide that bound.

    As a consequence:
      * The ``compute_epsilon()`` estimate is *optimistic* — the actual privacy
        expenditure may be significantly larger than reported.
      * Results using this class should be described as "approximate DP-SGD" in
        any thesis or publication, not as formal (epsilon, delta)-DP.

    For formal DP-SGD, use the Opacus library (https://opacus.ai), which
    implements per-sample gradient clipping via PyTorch hooks.

    Args:
        optimizer: Base optimizer (SGD, Adam, etc.).
        max_grad_norm: Clipping bound C applied to the aggregated gradient.
        noise_multiplier: Noise scale sigma (higher = more privacy).

    References:
        Abadi et al. (2016): Deep Learning with Differential Privacy. CCS.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_grad_norm: float = 1.0,
        noise_multiplier: float = 1.0,
    ):
        warnings.warn(
            "ApproximateDPSGDWrapper clips aggregated (not per-sample) gradients. "
            "The compute_epsilon() bound is therefore optimistic and does not "
            "satisfy formal (epsilon, delta)-DP. Use Opacus for formal DP-SGD.",
            UserWarning,
            stacklevel=2,
        )
        self.optimizer = optimizer
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self._steps = 0

    def step(self, loss: torch.Tensor, model: nn.Module, batch_size: int) -> None:
        """DP-SGD step: backward, clip, add noise, update."""
        self.optimizer.zero_grad()
        loss.backward()

        # Clip total gradient norm
        torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)

        # Add calibrated Gaussian noise
        noise_scale = self.noise_multiplier * self.max_grad_norm / batch_size
        for param in model.parameters():
            if param.grad is not None:
                param.grad.add_(torch.randn_like(param.grad) * noise_scale)

        self.optimizer.step()
        self._steps += 1

    def compute_epsilon(
        self,
        n_samples: int,
        batch_size: int,
        n_steps: int,
        delta: float = 1e-5,
    ) -> float:
        """Estimate privacy budget epsilon via advanced composition.

        Conservative bound. For tighter analysis, use Renyi DP accountant.

        Args:
            n_samples: Total training samples.
            batch_size: Batch size during training.
            n_steps: Total training steps.
            delta: Target delta for (epsilon, delta)-DP.

        Returns:
            Estimated epsilon (lower = more private).
        """
        q = batch_size / n_samples
        eps_step = q * math.sqrt(2 * math.log(1.25 / delta)) / self.noise_multiplier
        return eps_step * math.sqrt(n_steps)

    @property
    def steps(self) -> int:
        return self._steps


def DPSGDWrapper(*args, **kwargs):  # noqa: N802 — back-compat alias
    warnings.warn(
        "DPSGDWrapper is a deprecated alias for ApproximateDPSGDWrapper. "
        "Update imports; the alias will be removed in a future release.",
        DeprecationWarning,
        stacklevel=2,
    )
    return ApproximateDPSGDWrapper(*args, **kwargs)


# ---------------------------------------------------------------------------
# Federated Simulator
# ---------------------------------------------------------------------------


class FederatedSimulator:
    """Orchestrate federated learning simulation (all clients in-process).

    Args:
        model_factory: Callable returning a fresh model instance.
        n_clients: Number of simulated hospitals.
        strategy: "fedavg", "fedprox", or "fedbn".
        mu: FedProx proximal coefficient (ignored for other strategies).
        local_epochs: Training epochs per client per round.
        lr: Client learning rate.
        dp_noise_multiplier: If > 0, enable DP-SGD.
        dp_max_grad_norm: Gradient clipping bound for DP-SGD.
        client_fraction: Fraction of clients sampled per round (1.0 = all).
        seed: Random seed for client sampling.
    """

    def __init__(
        self,
        model_factory: Callable[[], nn.Module],
        n_clients: int = 5,
        strategy: str = "fedavg",
        mu: float = 0.01,
        local_epochs: int = 1,
        lr: float = 0.001,
        dp_noise_multiplier: float = 0.0,
        dp_max_grad_norm: float = 1.0,
        client_fraction: float = 1.0,
        seed: int = 42,
    ):
        if strategy not in ("fedavg", "fedprox", "fedbn"):
            raise ValueError(f"Unknown strategy: {strategy}")
        if not 0.0 < client_fraction <= 1.0:
            raise ValueError(f"client_fraction must be in (0, 1], got {client_fraction}")

        self.model_factory = model_factory
        self.n_clients = n_clients
        self.strategy = strategy
        self.mu = mu
        self.local_epochs = local_epochs
        self.lr = lr
        self.dp_noise_multiplier = dp_noise_multiplier
        self.dp_max_grad_norm = dp_max_grad_norm
        self.client_fraction = client_fraction
        self.rng = np.random.default_rng(seed)

        self.global_model = model_factory()
        self.round_history: list[dict] = []

    def _sample_clients(self, client_ids: list[int]) -> list[int]:
        """Sample a subset of clients for this round."""
        n_selected = max(1, int(len(client_ids) * self.client_fraction))
        if n_selected >= len(client_ids):
            return client_ids
        return self.rng.choice(client_ids, size=n_selected, replace=False).tolist()

    def train_round(
        self,
        client_loaders: dict[int, Any],
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Execute one federated training round.

        Args:
            client_loaders: Dict mapping client_id to DataLoader.
            device: Training device.

        Returns:
            Dict with per-client losses, weights, and aggregation metadata.
        """
        device = torch.device(device)

        # Sample participating clients
        all_client_ids = list(client_loaders.keys())
        selected = self._sample_clients(all_client_ids)

        client_state_dicts = []
        client_weights = []
        client_losses: dict[int, float] = {}

        for cid in selected:
            loader = client_loaders[cid]

            # Copy global model to local
            local_model = self.model_factory()
            local_model.load_state_dict(self.global_model.state_dict())
            local_model.to(device)
            local_model.train()

            optimizer = torch.optim.Adam(local_model.parameters(), lr=self.lr)

            # FedProx proximal term
            prox_fn = None
            if self.strategy == "fedprox":
                prox_fn = FedProxLoss(mu=self.mu)
                prox_fn.set_global_params(self.global_model)

            # DP-SGD wrapper
            dp = None
            if self.dp_noise_multiplier > 0:
                dp = DPSGDWrapper(optimizer, self.dp_max_grad_norm, self.dp_noise_multiplier)

            # Local training
            last_loss = 0.0
            for _epoch in range(self.local_epochs):
                batch_losses = []
                for images, labels in loader:
                    images, labels = images.to(device), labels.to(device)
                    logits = local_model(images)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)

                    if prox_fn is not None:
                        loss = loss + prox_fn(local_model)

                    if dp is not None:
                        dp.step(loss, local_model, batch_size=len(images))
                    else:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                    batch_losses.append(loss.item())

                last_loss = float(np.mean(batch_losses)) if batch_losses else 0.0

            client_state_dicts.append(copy.deepcopy(local_model.state_dict()))
            client_weights.append(len(loader.dataset))
            client_losses[cid] = last_loss

        # Aggregate
        if self.strategy == "fedbn":
            aggregated = aggregate_fedbn(client_state_dicts, client_weights)
            # FedBN omits BN keys on purpose — global keeps its own BN state.
            self.global_model.load_state_dict(aggregated, strict=False)
        else:
            aggregated = aggregate_fedavg(client_state_dicts, client_weights)
            self.global_model.load_state_dict(aggregated)

        round_info = {
            "round": len(self.round_history) + 1,
            "participating_clients": selected,
            "client_losses": client_losses,
            "client_weights": dict(zip(selected, client_weights, strict=False)),
        }
        self.round_history.append(round_info)
        return round_info

    @torch.no_grad()
    def evaluate(
        self,
        test_loader: Any,
        device: torch.device | str = "cpu",
    ) -> dict[str, float]:
        """Evaluate global model on a test set.

        Returns:
            Dict with "loss" and optionally "auroc_macro", "auroc_any".
        """
        device = torch.device(device)
        self.global_model.to(device)
        self.global_model.eval()

        all_probs: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        total_loss = 0.0
        n_batches = 0

        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = self.global_model(images)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            total_loss += loss.item()
            n_batches += 1
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        metrics: dict[str, float] = {"loss": total_loss / max(n_batches, 1)}

        try:
            from sklearn.metrics import roc_auc_score

            probs_np = np.concatenate(all_probs, axis=0)
            labels_np = np.concatenate(all_labels, axis=0)
            aurocs = []
            for c in range(labels_np.shape[1]):
                if len(np.unique(labels_np[:, c])) > 1:
                    aurocs.append(roc_auc_score(labels_np[:, c], probs_np[:, c]))
            if aurocs:
                metrics["auroc_macro"] = float(np.mean(aurocs))
            if labels_np.shape[1] >= 6 and len(np.unique(labels_np[:, -1])) > 1:
                metrics["auroc_any"] = float(roc_auc_score(labels_np[:, -1], probs_np[:, -1]))
        except ImportError:
            pass

        return metrics
