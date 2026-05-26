"""
Federated Learning for privacy-preserving ICH detection.

Simulates multi-site federated training without centralising patient data.
Supports three aggregation strategies and two DP variants:

  1. FedAvg          — weighted parameter averaging (McMahan et al., 2017)
  2. FedProx         — proximal regularisation for heterogeneous clients
                       (Li et al., 2020)
  3. FedBN           — local batch norm for scanner heterogeneity
                       (Li et al., 2021)
  4a. OpacusDPSGDEngine — formal per-sample DP-SGD with RDP accountant
                          (Abadi et al., 2016; Mironov, 2017; Opacus/
                          Yousefpour et al., 2021). RECOMMENDED for thesis runs.
  4b. ApproximateDPSGDWrapper — aggregate-gradient clipping (NOT formal DP;
                                kept for backwards compatibility only).
  5.  TopKCompressor       — communication-efficient sparse updates with
                             error feedback (Aji & Heafield, 2017; Lin et al.,
                             2018; Karimireddy et al., 2019).
  6.  SecureAggregator     — pairwise-masked aggregation so the server never
                             sees individual client updates (Bonawitz et al.,
                             2017; simplified — no DH or Shamir sharing).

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

try:
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator

    _OPACUS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dep
    PrivacyEngine = None  # type: ignore[assignment]
    ModuleValidator = None  # type: ignore[assignment]
    _OPACUS_AVAILABLE = False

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
# Gradient / Delta Compression (communication-efficient FL)
# ---------------------------------------------------------------------------


class TopKCompressor:
    """Top-k sparsification for client -> server model deltas.

    Compresses each client's post-training parameter delta (``w_local - w_global``)
    by keeping only the k largest-magnitude entries per tensor and zeroing the
    rest.  Optionally maintains a per-parameter error-feedback buffer so that
    suppressed components accumulate and are re-introduced in subsequent rounds,
    which is required for convergence guarantees in non-convex FL training
    (Karimireddy et al., 2019).

    Standard FL compression baseline; sparsity ``k`` is expressed as the
    fraction of entries retained (e.g. ``keep_ratio=0.01`` keeps the top 1 %).

    Usage::

        compressor = TopKCompressor(keep_ratio=0.01, error_feedback=True)
        delta = compressor.compute_delta(local_state, global_state)
        sparse_delta = compressor.compress(client_id=0, delta=delta)
        # ... server aggregates sparse_deltas and applies to global model ...

    References:
        Aji & Heafield (2017): Sparse Communication for Distributed Gradient
            Descent. EMNLP.
        Lin et al. (2018): Deep Gradient Compression (DGC). ICLR.
        Karimireddy et al. (2019): Error Feedback Fixes SignSGD and Other
            Gradient Compression Schemes. ICML.

    Args:
        keep_ratio: Fraction of entries to keep per tensor (0 < r <= 1).
            E.g. 0.01 => top 1 %.  Smaller = more compression.
        error_feedback: If True, accumulate the suppressed residuals per
            client-param and add them to the next delta before compression
            (memory term).  Required for non-convex convergence proofs.
        min_keep: Minimum number of entries to keep per tensor regardless of
            ``keep_ratio`` (avoids zeroing tensors with very few parameters).
    """

    def __init__(
        self,
        keep_ratio: float = 0.01,
        error_feedback: bool = True,
        min_keep: int = 1,
    ):
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        if min_keep < 1:
            raise ValueError(f"min_keep must be >= 1, got {min_keep}")
        self.keep_ratio = keep_ratio
        self.error_feedback = error_feedback
        self.min_keep = min_keep
        # Per-(client_id, param_name) residual buffers for error feedback.
        self._residuals: dict[tuple[int, str], torch.Tensor] = {}
        # Per-client telemetry for communication-cost reporting.
        self._last_bytes: dict[int, int] = {}
        self._last_density: dict[int, float] = {}

    @staticmethod
    def compute_delta(
        local_state: dict[str, torch.Tensor],
        global_state: dict[str, torch.Tensor],
    ) -> OrderedDict:
        """Compute per-parameter deltas ``local - global`` for float tensors."""
        delta: OrderedDict = OrderedDict()
        for name, local_val in local_state.items():
            if name not in global_state:
                continue
            if not torch.is_floating_point(local_val):
                # Integer buffers (e.g. num_batches_tracked) are copied as-is.
                delta[name] = local_val.detach().clone() - global_state[name].detach()
            else:
                delta[name] = local_val.detach().float() - global_state[name].detach().float()
        return delta

    def compress(
        self,
        client_id: int,
        delta: dict[str, torch.Tensor],
    ) -> OrderedDict:
        """Sparsify delta by top-k; update error-feedback residuals; log bytes."""
        compressed: OrderedDict = OrderedDict()
        total_entries = 0
        kept_entries = 0
        bytes_sent = 0

        for name, tensor in delta.items():
            if not torch.is_floating_point(tensor):
                # Integer buffers pass through (cheap; not compressible).
                compressed[name] = tensor.clone()
                bytes_sent += tensor.numel() * tensor.element_size()
                total_entries += tensor.numel()
                kept_entries += tensor.numel()
                continue

            # Inject error-feedback residual accumulated across prior rounds.
            key = (client_id, name)
            corrected = tensor.clone()
            if self.error_feedback and key in self._residuals:
                corrected = corrected + self._residuals[key]

            flat = corrected.flatten()
            n = flat.numel()
            k = max(self.min_keep, int(math.ceil(n * self.keep_ratio)))
            k = min(k, n)

            if k >= n:
                sparse = corrected.clone()
                residual = torch.zeros_like(corrected)
            else:
                # Take the top-k by magnitude.
                _, topk_idx = torch.topk(flat.abs(), k=k, largest=True, sorted=False)
                mask = torch.zeros_like(flat, dtype=torch.bool)
                mask[topk_idx] = True
                mask = mask.view_as(corrected)
                sparse = torch.where(mask, corrected, torch.zeros_like(corrected))
                residual = corrected - sparse

            compressed[name] = sparse

            if self.error_feedback:
                self._residuals[key] = residual.detach()

            total_entries += n
            kept_entries += k
            # Wire cost model: k values + k int32 indices.
            bytes_sent += k * tensor.element_size() + k * 4

        self._last_bytes[client_id] = bytes_sent
        self._last_density[client_id] = kept_entries / total_entries if total_entries else 0.0
        return compressed

    def reset_residuals(self, client_id: int | None = None) -> None:
        """Drop error-feedback residuals (call on convergence or client reset)."""
        if client_id is None:
            self._residuals.clear()
        else:
            self._residuals = {k: v for k, v in self._residuals.items() if k[0] != client_id}

    @property
    def last_bytes_per_client(self) -> dict[int, int]:
        """Bytes transmitted by each client in the most recent ``compress`` call."""
        return dict(self._last_bytes)

    @property
    def last_density_per_client(self) -> dict[int, float]:
        """Fraction of entries kept per client in the most recent ``compress`` call."""
        return dict(self._last_density)


def apply_compressed_delta(
    global_state: dict[str, torch.Tensor],
    aggregated_delta: dict[str, torch.Tensor],
) -> OrderedDict:
    """Add an aggregated sparse delta to the global state dict.

    Used by the server after combining (e.g., averaging) compressed deltas from
    participating clients to produce the next global model.
    """
    updated: OrderedDict = OrderedDict()
    for name, val in global_state.items():
        if name in aggregated_delta:
            delta = aggregated_delta[name]
            if torch.is_floating_point(val):
                updated[name] = val.detach().float() + delta.detach().float()
            else:
                updated[name] = (val.detach() + delta.detach()).to(val.dtype)
        else:
            updated[name] = val.clone()
    return updated


# ---------------------------------------------------------------------------
# Secure Aggregation (Bonawitz-style pairwise masking, simplified)
# ---------------------------------------------------------------------------


class SecureAggregator:
    """Pairwise seeded-mask secure aggregation over a set of clients.

    Implements the core cancellation primitive from Bonawitz et al. (2017).
    For every unordered pair ``{i, j}`` of participating clients, a shared
    pseudorandom seed produces a mask ``m_ij``.  Client ``i`` adds ``+m_ij``
    to its update if ``i < j`` and subtracts ``m_ij`` otherwise.  When all
    masked updates are summed server-side, every ``+m_ij`` cancels with its
    matching ``-m_ij`` and the plaintext aggregate is recovered exactly:

        sum_i (u_i + sum_{j != i} sign(j-i) * m_ij) = sum_i u_i.

    Individually, each masked update is indistinguishable from random noise,
    so the server cannot inspect any single client's contribution.

    SIMPLIFICATIONS / THESIS HONESTY
    ================================
    This implementation omits three components of the full Bonawitz protocol
    because they are protocol-engineering rather than ML research:

    1. **Diffie-Hellman key agreement** — pairwise seeds are derived from a
       deterministic hash ``(round_id, client_i, client_j)``.  A deployed
       system must use DH to derive per-pair secrets privately.
    2. **Shamir secret sharing** — the real protocol distributes shares of
       each client's masking seed so that the server can recover from client
       dropouts (a dropped client's mask would otherwise leave uncancelled
       residue in the sum).  This simulator requires all participating
       clients to complete the round.
    3. **Double-masking for dropout resilience** — each client also adds a
       self-mask that is secret-shared; surviving clients help the server
       subtract self-masks of dropped clients.

    For the MSc thesis this class serves as a functional placeholder that
    demonstrates the aggregation primitive and is correctly integrated with
    the simulator; any claims about dropout resilience or real-world privacy
    against malicious servers must be qualified accordingly.

    References:
        Bonawitz et al. (2017): Practical Secure Aggregation for Privacy-
            Preserving Machine Learning. CCS.

    Args:
        mask_scale: Standard deviation of the Gaussian mask.  Larger values
            provide higher individual-update entropy but add more
            floating-point noise; aggregation is exact up to fp rounding.
        dtype: Tensor dtype used for mask generation (defaults to float32).
    """

    def __init__(
        self,
        mask_scale: float = 1.0,
        dtype: torch.dtype = torch.float32,
    ):
        if mask_scale <= 0:
            raise ValueError(f"mask_scale must be > 0, got {mask_scale}")
        self.mask_scale = mask_scale
        self.dtype = dtype
        self._last_mask_bytes: dict[int, int] = {}
        self._last_round_id: int | None = None

    @staticmethod
    def _pair_seed(round_id: int, a: int, b: int) -> int:
        """Deterministic per-pair seed (order-independent, per round)."""
        lo, hi = (a, b) if a <= b else (b, a)
        # Fit into 32-bit unsigned range for torch.Generator.
        h = hash((round_id, lo, hi)) & 0xFFFFFFFF
        return int(h)

    def _mask_for(
        self,
        round_id: int,
        a: int,
        b: int,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Generate the shared PRG mask for client-pair (a, b) at this round."""
        seed = self._pair_seed(round_id, a, b)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        return torch.randn(shape, generator=gen, dtype=self.dtype) * self.mask_scale

    def mask_update(
        self,
        client_id: int,
        participant_ids: list[int],
        update: dict[str, torch.Tensor],
        round_id: int,
    ) -> OrderedDict:
        """Apply pairwise masks to one client's update.

        For each peer ``j != client_id``:
          - if ``client_id < j``: add the pair mask (+m)
          - if ``client_id > j``: subtract the pair mask (-m)

        Returns the masked update (same shape / dtype as input).
        """
        if client_id not in participant_ids:
            raise ValueError(f"client_id {client_id} not in participant_ids {participant_ids}")
        self._last_round_id = round_id
        masked: OrderedDict = OrderedDict()
        overhead = 0

        for name, tensor in update.items():
            if not torch.is_floating_point(tensor):
                masked[name] = tensor.clone()
                continue
            accum = tensor.detach().clone().to(self.dtype)
            for peer in participant_ids:
                if peer == client_id:
                    continue
                mask = self._mask_for(round_id, client_id, peer, tuple(tensor.shape))
                mask = mask.to(accum.device)
                sign = 1.0 if client_id < peer else -1.0
                accum = accum + sign * mask
                overhead += mask.numel() * mask.element_size()
            masked[name] = accum.to(tensor.dtype)

        self._last_mask_bytes[client_id] = overhead
        return masked

    def aggregate(
        self,
        masked_updates: list[dict[str, torch.Tensor]],
        weights: list[float] | None = None,
    ) -> OrderedDict:
        """Sum (or weighted-sum) the masked updates; pairwise masks cancel.

        With uniform weights of 1, the output equals the sum of the plaintext
        updates (up to floating-point rounding).  With arbitrary weights the
        masks do *not* cancel exactly — the protocol requires equal weighting
        for exact recovery, so non-uniform weights are rejected.
        """
        if not masked_updates:
            raise ValueError("masked_updates is empty")
        if weights is not None and not all(abs(w - weights[0]) < 1e-9 for w in weights):
            raise ValueError(
                "SecureAggregator.aggregate requires uniform weights — "
                "pairwise masks only cancel under equal summation."
            )
        w = 1.0 if weights is None else float(weights[0])

        aggregated: OrderedDict = OrderedDict()
        for name in masked_updates[0]:
            if not torch.is_floating_point(masked_updates[0][name]):
                aggregated[name] = masked_updates[0][name].clone()
                continue
            stacked = torch.stack([u[name].to(self.dtype) for u in masked_updates], dim=0)
            aggregated[name] = (stacked.sum(dim=0) * w).to(masked_updates[0][name].dtype)
        return aggregated

    @property
    def last_mask_bytes(self) -> dict[int, int]:
        """Bytes of per-pair mask material generated per client in the last round."""
        return dict(self._last_mask_bytes)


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


class OpacusDPSGDEngine:
    """Formal (epsilon, delta)-DP training via Opacus per-sample gradient clipping.

    Wraps a (model, optimizer, data_loader) triple using ``opacus.PrivacyEngine``
    so that each per-sample gradient is clipped to ``max_grad_norm`` before
    being aggregated with calibrated Gaussian noise (noise multiplier sigma).
    The Renyi DP accountant tracks the realised privacy budget across steps.

    Batch normalisation is replaced with group normalisation via
    ``ModuleValidator.fix`` — BN violates per-sample gradient computation
    because it mixes information across the batch.

    Usage inside a federated client loop::

        engine = OpacusDPSGDEngine(noise_multiplier=1.0, max_grad_norm=1.0)
        dp_model, dp_optimizer, dp_loader = engine.make_private(
            model=local_model, optimizer=local_optimizer, data_loader=client_loader
        )
        # ... train with dp_optimizer.step() as usual ...
        eps = engine.get_epsilon(delta=1e-5)

    References:
        Abadi et al. (2016): Deep Learning with Differential Privacy. CCS.
        Opacus (Yousefpour et al., 2021): https://opacus.ai

    Args:
        noise_multiplier: Noise scale sigma (larger = stronger privacy).
        max_grad_norm: Per-sample gradient norm clipping bound C.
        secure_mode: Use cryptographically secure RNG (slower; set True for
            production runs, False for research experiments).
    """

    def __init__(
        self,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
        secure_mode: bool = False,
    ):
        if not _OPACUS_AVAILABLE:
            raise ImportError(
                "OpacusDPSGDEngine requires the 'opacus' package. Install with "
                "`pip install opacus>=1.4` or fall back to ApproximateDPSGDWrapper "
                "(which does not provide formal DP guarantees)."
            )
        if noise_multiplier <= 0:
            raise ValueError(f"noise_multiplier must be > 0, got {noise_multiplier}")
        if max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.secure_mode = secure_mode
        self._privacy_engine: PrivacyEngine | None = None

    @staticmethod
    def fix_module(model: nn.Module) -> nn.Module:
        """Replace BN layers with GroupNorm to satisfy Opacus constraints.

        Returns a new module with the same structure but DP-compatible.
        Idempotent — safe to call multiple times.
        """
        if not _OPACUS_AVAILABLE:
            raise ImportError("opacus is not installed")
        errors = ModuleValidator.validate(model, strict=False)
        if errors:
            model = ModuleValidator.fix(model)
        # Opacus backward hooks are incompatible with inplace ReLU —
        # fix both nn.ReLU modules AND functional F.relu(inplace=True)
        # in torchvision DenseNet's forward method.
        for module in model.modules():
            if isinstance(module, nn.ReLU) and module.inplace:
                module.inplace = False
        # Patch DenseNet forward which uses F.relu(features, inplace=True)
        import types

        import torch.nn.functional as F  # noqa: N812

        def _find_densenet(m: nn.Module):
            """Find any torchvision DenseNet submodule."""
            from torchvision.models.densenet import DenseNet

            for sub in m.modules():
                if isinstance(sub, DenseNet):
                    return sub
            return None

        densenet = _find_densenet(model)
        if densenet is not None:

            def _safe_forward(self, x):
                features = self.features(x)
                out = F.relu(features, inplace=False)
                out = F.adaptive_avg_pool2d(out, (1, 1))
                out = torch.flatten(out, 1)
                out = self.classifier(out)
                return out

            densenet.forward = types.MethodType(_safe_forward, densenet)
        return model

    def make_private(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        data_loader: Any,
    ) -> tuple[nn.Module, torch.optim.Optimizer, Any]:
        """Attach PrivacyEngine to the (model, optimizer, loader) triple.

        Caller must have already fixed BN layers (via ``fix_module``) OR have
        a DP-compatible architecture. The returned objects should be used in
        place of the originals during training.

        Returns:
            (dp_model, dp_optimizer, dp_data_loader) — wrapped for DP-SGD.
        """
        self._privacy_engine = PrivacyEngine(secure_mode=self.secure_mode)
        dp_model, dp_optimizer, dp_loader = self._privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=self.noise_multiplier,
            max_grad_norm=self.max_grad_norm,
        )
        return dp_model, dp_optimizer, dp_loader

    def get_epsilon(self, delta: float = 1e-5) -> float:
        """Return the realised (epsilon, delta)-DP budget via RDP accounting.

        Raises:
            RuntimeError: if ``make_private`` has not been called.
        """
        if self._privacy_engine is None:
            raise RuntimeError(
                "Call make_private(...) before get_epsilon() — no steps accounted for yet."
            )
        return float(self._privacy_engine.get_epsilon(delta=delta))

    @property
    def privacy_engine(self) -> PrivacyEngine | None:
        """Expose the underlying Opacus PrivacyEngine for advanced use."""
        return self._privacy_engine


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
        dp_mode: ``"opacus"`` (formal per-sample DP via Opacus + RDP accountant,
            recommended) or ``"approximate"`` (legacy aggregate-gradient clipping,
            NOT formal DP — kept for back-compat only).
        client_fraction: Fraction of clients sampled per round (1.0 = all).
        seed: Random seed for client sampling.
        delta: Target delta for (epsilon, delta)-DP accounting (Opacus mode).
        compressor: Optional :class:`TopKCompressor` (or compatible) used to
            sparsify client-to-server model deltas.  When set, aggregation
            runs in delta-space (FedAvg/FedProx only; FedBN is incompatible
            and raises at construction).
        secure_aggregator: Optional :class:`SecureAggregator` that applies
            pairwise seeded masks to each client's delta before summation,
            so the server never sees plaintext updates.  Requires delta-space
            aggregation (FedAvg/FedProx only).  Mutually exclusive with
            ``compressor``; combining compression with masking is a separate
            research direction.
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
        dp_mode: str = "opacus",
        client_fraction: float = 1.0,
        seed: int = 42,
        delta: float = 1e-5,
        compressor: TopKCompressor | None = None,
        secure_aggregator: SecureAggregator | None = None,
    ):
        if strategy not in ("fedavg", "fedprox", "fedbn"):
            raise ValueError(f"Unknown strategy: {strategy}")
        if dp_mode not in ("opacus", "approximate"):
            raise ValueError(f"dp_mode must be 'opacus' or 'approximate', got {dp_mode!r}")
        if not 0.0 < client_fraction <= 1.0:
            raise ValueError(f"client_fraction must be in (0, 1], got {client_fraction}")
        if dp_noise_multiplier > 0 and dp_mode == "opacus" and not _OPACUS_AVAILABLE:
            raise ImportError(
                "dp_mode='opacus' requires the 'opacus' package. Install with "
                "`pip install opacus>=1.4` or set dp_mode='approximate' (not formal DP)."
            )
        if compressor is not None and strategy == "fedbn":
            # FedBN excludes BN keys from aggregation; mixing that exclusion
            # with delta-space compression risks silently dropping BN updates
            # from compressed paths.  Require an explicit design decision.
            raise ValueError(
                "TopKCompressor is incompatible with strategy='fedbn'. "
                "Use 'fedavg' or 'fedprox' for compressed runs."
            )
        if secure_aggregator is not None and strategy == "fedbn":
            raise ValueError(
                "SecureAggregator is incompatible with strategy='fedbn' "
                "(BN keys are excluded from aggregation). "
                "Use 'fedavg' or 'fedprox' for masked runs."
            )
        if secure_aggregator is not None and compressor is not None:
            # Top-k compression changes the structure of what gets transmitted;
            # combining with mask cancellation is a separate research design.
            raise ValueError(
                "Combining SecureAggregator with TopKCompressor is not supported. "
                "Choose one (plain FedAvg + compression, OR secure-aggregated FedAvg)."
            )

        self.model_factory = model_factory
        self.n_clients = n_clients
        self.strategy = strategy
        self.mu = mu
        self.local_epochs = local_epochs
        self.lr = lr
        self.dp_noise_multiplier = dp_noise_multiplier
        self.dp_max_grad_norm = dp_max_grad_norm
        self.dp_mode = dp_mode
        self.client_fraction = client_fraction
        self.delta = delta
        self.compressor = compressor
        self.secure_aggregator = secure_aggregator
        self.rng = np.random.default_rng(seed)

        self.global_model = model_factory()
        # When using Opacus DP-SGD, local models are converted to GroupNorm.
        # The global model must match so that aggregated state dicts are
        # compatible and eval doesn't use stale BatchNorm running stats.
        if dp_noise_multiplier > 0 and dp_mode == "opacus" and _OPACUS_AVAILABLE:
            self.global_model = OpacusDPSGDEngine.fix_module(self.global_model)
        # Per-client running epsilon estimates (Opacus mode); indexed by client_id.
        self._client_epsilons: dict[int, float] = {}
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

        dp_enabled = self.dp_noise_multiplier > 0
        use_opacus = dp_enabled and self.dp_mode == "opacus"

        # Snapshot global state before any client trains — needed for delta
        # computation under compressed or secure-aggregated runs.
        global_state_before: dict[str, torch.Tensor] | None = None
        if self.compressor is not None or self.secure_aggregator is not None:
            global_state_before = {
                k: v.detach().clone() for k, v in self.global_model.state_dict().items()
            }

        for cid in selected:
            loader = client_loaders[cid]

            # Copy global model to local
            local_model = self.model_factory()
            # Opacus requires GroupNorm (BN is incompatible with per-sample
            # gradients). Convert BEFORE loading global state so keys match.
            if use_opacus:
                local_model = OpacusDPSGDEngine.fix_module(local_model)
            local_model.load_state_dict(self.global_model.state_dict())
            local_model.to(device)
            local_model.train()

            optimizer = torch.optim.Adam(local_model.parameters(), lr=self.lr)

            # FedProx proximal term
            prox_fn = None
            if self.strategy == "fedprox":
                prox_fn = FedProxLoss(mu=self.mu)
                prox_fn.set_global_params(self.global_model)

            # DP-SGD setup
            dp_approx = None
            dp_opacus_engine: OpacusDPSGDEngine | None = None
            train_loader = loader
            train_model = local_model
            if dp_enabled:
                if use_opacus:
                    dp_opacus_engine = OpacusDPSGDEngine(
                        noise_multiplier=self.dp_noise_multiplier,
                        max_grad_norm=self.dp_max_grad_norm,
                    )
                    train_model, optimizer, train_loader = dp_opacus_engine.make_private(
                        model=local_model, optimizer=optimizer, data_loader=loader
                    )
                else:
                    dp_approx = ApproximateDPSGDWrapper(
                        optimizer, self.dp_max_grad_norm, self.dp_noise_multiplier
                    )

            # Local training
            last_loss = 0.0
            for _epoch in range(self.local_epochs):
                batch_losses = []
                for images, labels in train_loader:
                    images, labels = images.to(device), labels.to(device)
                    logits = train_model(images)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)

                    if prox_fn is not None:
                        loss = loss + prox_fn(train_model)

                    if dp_approx is not None:
                        dp_approx.step(loss, train_model, batch_size=len(images))
                    else:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                    batch_losses.append(loss.item())

                last_loss = float(np.mean(batch_losses)) if batch_losses else 0.0

            # Accumulate realised privacy budget for this client (Opacus only).
            if dp_opacus_engine is not None:
                self._client_epsilons[cid] = dp_opacus_engine.get_epsilon(delta=self.delta)

            # Extract underlying (unwrapped) state dict for aggregation.
            state_source = train_model._module if hasattr(train_model, "_module") else train_model
            client_state_dicts.append(copy.deepcopy(state_source.state_dict()))
            client_weights.append(len(loader.dataset))
            client_losses[cid] = last_loss

        # Aggregate
        if self.secure_aggregator is not None:
            assert global_state_before is not None
            total = sum(client_weights)
            norm_weights = [w / total for w in client_weights]
            round_id = len(self.round_history) + 1
            masked_updates: list[OrderedDict] = []
            # Each client pre-scales its delta by its FedAvg weight so that the
            # uniform-weight secure sum reproduces the weighted average.
            for cid, local_state, w in zip(selected, client_state_dicts, norm_weights, strict=True):
                delta = TopKCompressor.compute_delta(local_state, global_state_before)
                scaled: OrderedDict = OrderedDict()
                for name, tensor in delta.items():
                    if torch.is_floating_point(tensor):
                        scaled[name] = tensor * w
                    else:
                        scaled[name] = tensor
                masked = self.secure_aggregator.mask_update(
                    client_id=cid,
                    participant_ids=selected,
                    update=scaled,
                    round_id=round_id,
                )
                masked_updates.append(masked)

            aggregated_delta = self.secure_aggregator.aggregate(masked_updates)
            aggregated = apply_compressed_delta(global_state_before, aggregated_delta)
            self.global_model.load_state_dict(aggregated)
        elif self.compressor is not None:
            assert global_state_before is not None
            total = sum(client_weights)
            norm_weights = [w / total for w in client_weights]
            aggregated_delta = OrderedDict()
            # Compress each client's delta and weighted-average on the server.
            for cid, local_state, w in zip(selected, client_state_dicts, norm_weights, strict=True):
                delta = TopKCompressor.compute_delta(local_state, global_state_before)
                sparse_delta = self.compressor.compress(client_id=cid, delta=delta)
                for name, tensor in sparse_delta.items():
                    if name not in aggregated_delta:
                        aggregated_delta[name] = torch.zeros_like(
                            tensor,
                            dtype=(
                                tensor.dtype if torch.is_floating_point(tensor) else torch.float32
                            ),
                        )
                    if torch.is_floating_point(tensor):
                        aggregated_delta[name] = aggregated_delta[name] + w * tensor
                    else:
                        # Integer buffers: take the last client's value unchanged
                        # (no meaningful average on integer counters).
                        aggregated_delta[name] = tensor

            aggregated = apply_compressed_delta(global_state_before, aggregated_delta)
            self.global_model.load_state_dict(aggregated)
        elif self.strategy == "fedbn":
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
        if self.compressor is not None:
            round_info["bytes_per_client"] = self.compressor.last_bytes_per_client
            round_info["density_per_client"] = self.compressor.last_density_per_client
            round_info["total_bytes"] = sum(self.compressor.last_bytes_per_client.values())
        if self.secure_aggregator is not None:
            round_info["mask_bytes_per_client"] = self.secure_aggregator.last_mask_bytes
            round_info["total_mask_bytes"] = sum(self.secure_aggregator.last_mask_bytes.values())
        if use_opacus:
            round_info["client_epsilons"] = {
                cid: self._client_epsilons[cid] for cid in selected if cid in self._client_epsilons
            }
            if round_info["client_epsilons"]:
                round_info["max_epsilon"] = max(round_info["client_epsilons"].values())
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
