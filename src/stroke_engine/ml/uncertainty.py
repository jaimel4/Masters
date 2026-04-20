"""
Uncertainty quantification for ICH detection models.

Implements four complementary UQ strategies for multi-label ICH classification
(6 output classes: epidural, intraparenchymal, intraventricular, subarachnoid,
subdural, any):

  1. MC Dropout          — epistemic uncertainty via stochastic forward passes
  2. Test-Time Augmentation — cheap aleatoric uncertainty baseline
  3. Temperature Scaling  — post-hoc calibration of overconfident logits
  4. Mondrian Conformal   — distribution-free prediction sets with coverage
                           guarantee per ICH subtype

References:
  - Gal & Ghahramani (2016): Dropout as Bayesian approximation (ICML)
  - Guo et al. (2017): On calibration of modern neural networks (ICML)
  - Angelopoulos & Bates (2023): A gentle introduction to conformal prediction
  - Shanmugam et al. (2021): Better Aggregation in Test-Time Augmentation (ICCV)

Research / education only — NOT for clinical use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# MC Dropout helpers
# ---------------------------------------------------------------------------

ICH_LABEL_NAMES = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]


def enable_mc_dropout(model: nn.Module) -> nn.Module:
    """Set Dropout layers to train mode while keeping BatchNorm in eval mode.

    This enables stochastic inference for MC Dropout uncertainty estimation
    (Gal & Ghahramani, 2016). All other layers remain in their current mode.

    Args:
        model: A PyTorch model already moved to the target device.

    Returns:
        The same model object with Dropout layers set to training mode.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout | nn.Dropout2d | nn.Dropout3d):
            module.train()
    return model


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    input_tensor: torch.Tensor,
    n_samples: int = 20,
) -> dict[str, np.ndarray]:
    """Run N stochastic forward passes with dropout enabled.

    The model is temporarily set to MC-Dropout mode (Dropout layers in train
    mode, BatchNorm in eval mode) for the duration of the call, then restored.

    Args:
        model: Model that contains at least one Dropout layer.
        input_tensor: Input tensor of shape (batch, C, H, W).
        n_samples: Number of stochastic forward passes.

    Returns:
        Dictionary with:
          "mean"    — mean sigmoid probabilities, shape (batch, num_classes)
          "std"     — std of sigmoid probabilities (epistemic uncertainty),
                      shape (batch, num_classes)
          "samples" — all N probability arrays, shape (n_samples, batch, num_classes)
    """
    was_training = model.training
    enable_mc_dropout(model)

    all_probs: list[np.ndarray] = []
    for _ in range(n_samples):
        logits = model(input_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)

    # Restore original training state
    if was_training:
        model.train()
    else:
        model.eval()

    samples = np.stack(all_probs, axis=0)  # (n_samples, batch, num_classes)
    return {
        "mean": samples.mean(axis=0),
        "std": samples.std(axis=0),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# Test-Time Augmentation
# ---------------------------------------------------------------------------


def _build_default_tta_transforms() -> list[Any]:
    """Return five lightweight deterministic augmentations as callable lambdas."""
    import math

    def _hflip(t: torch.Tensor) -> torch.Tensor:
        return torch.flip(t, dims=[-1])

    def _rot_pos(t: torch.Tensor) -> torch.Tensor:
        # +10 degree rotation via affine grid
        angle = math.radians(10)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        theta = (
            torch.tensor(
                [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]],
                dtype=t.dtype,
            )
            .unsqueeze(0)
            .expand(t.shape[0], -1, -1)
        )
        grid = F.affine_grid(theta, t.shape, align_corners=False)
        return F.grid_sample(t, grid, align_corners=False, padding_mode="reflection")

    def _rot_neg(t: torch.Tensor) -> torch.Tensor:
        angle = math.radians(-10)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        theta = (
            torch.tensor(
                [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]],
                dtype=t.dtype,
            )
            .unsqueeze(0)
            .expand(t.shape[0], -1, -1)
        )
        grid = F.affine_grid(theta, t.shape, align_corners=False)
        return F.grid_sample(t, grid, align_corners=False, padding_mode="reflection")

    def _zoom_in(t: torch.Tensor) -> torch.Tensor:
        scale = 0.9
        theta = (
            torch.tensor(
                [[scale, 0.0, 0.0], [0.0, scale, 0.0]],
                dtype=t.dtype,
            )
            .unsqueeze(0)
            .expand(t.shape[0], -1, -1)
        )
        grid = F.affine_grid(theta, t.shape, align_corners=False)
        return F.grid_sample(t, grid, align_corners=False, padding_mode="reflection")

    def _zoom_out(t: torch.Tensor) -> torch.Tensor:
        scale = 1.1
        theta = (
            torch.tensor(
                [[scale, 0.0, 0.0], [0.0, scale, 0.0]],
                dtype=t.dtype,
            )
            .unsqueeze(0)
            .expand(t.shape[0], -1, -1)
        )
        grid = F.affine_grid(theta, t.shape, align_corners=False)
        return F.grid_sample(t, grid, align_corners=False, padding_mode="reflection")

    return [_hflip, _rot_pos, _rot_neg, _zoom_in, _zoom_out]


@torch.no_grad()
def tta_predict(
    model: nn.Module,
    input_tensor: torch.Tensor,
    transforms: list[Any] | None = None,
) -> dict[str, np.ndarray]:
    """Test-time augmentation prediction.

    Applies 5 augmented versions of the input (horizontal flip, ±10 degree
    rotation, slight zoom in/out), runs inference on each, and returns the
    mean and std of the sigmoid probabilities. The original input is always
    included as the first prediction.

    Args:
        model: Model in eval mode.
        input_tensor: Input tensor of shape (batch, C, H, W).
        transforms: List of callables (tensor -> tensor). If None, default
                    TTA transforms are used (5 augmentations).

    Returns:
        Dictionary with:
          "mean"    — mean sigmoid probabilities, shape (batch, num_classes)
          "std"     — std of sigmoid probabilities (aleatoric proxy),
                      shape (batch, num_classes)
          "samples" — all (1 + n_transforms) arrays,
                      shape (1+n_transforms, batch, num_classes)
    """
    model.eval()
    if transforms is None:
        transforms = _build_default_tta_transforms()

    all_probs: list[np.ndarray] = []

    # Original input first
    logits = model(input_tensor)
    all_probs.append(torch.sigmoid(logits).cpu().numpy())

    for transform in transforms:
        aug = transform(input_tensor)
        logits = model(aug)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())

    samples = np.stack(all_probs, axis=0)  # (n_aug+1, batch, num_classes)
    return {
        "mean": samples.mean(axis=0),
        "std": samples.std(axis=0),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# Temperature Scaling
# ---------------------------------------------------------------------------


class TemperatureScaling(nn.Module):
    """Post-hoc calibration via a single learnable temperature parameter.

    Divides all logits by a scalar T >= 1 to soften over-confident predictions
    without changing the ranking of classes (Guo et al., 2017).

    Usage::

        ts = TemperatureScaling()
        ts.calibrate(val_logits, val_labels)
        calibrated_logits = ts.scale(test_logits)
    """

    def __init__(self) -> None:
        super().__init__()
        # Initialise slightly above 1 so early gradient steps are well-conditioned
        self.temperature = nn.Parameter(torch.tensor(1.5))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return self.scale(logits)

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by learned temperature.

        Args:
            logits: Raw model logits of any shape.

        Returns:
            Temperature-scaled logits with the same shape.
        """
        # Clamp temperature to (0.05, 10) to keep gradients stable
        T = self.temperature.clamp(min=0.05, max=10.0)
        return logits / T

    def calibrate(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50,
    ) -> float:
        """Optimise temperature on a held-out validation set using NLL.

        Args:
            logits: Validation logits, shape (N, num_classes).
            labels: Binary labels, shape (N, num_classes).
            lr: Learning rate for LBFGS optimiser.
            max_iter: Maximum LBFGS iterations.

        Returns:
            Final NLL loss value (float).
        """
        self.train()
        optimiser = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        logits = logits.detach()
        labels = labels.detach().float()

        final_loss: list[float] = [float("inf")]

        def _closure() -> torch.Tensor:
            optimiser.zero_grad()
            scaled = self.scale(logits)
            loss = F.binary_cross_entropy_with_logits(scaled, labels)
            loss.backward()
            final_loss[0] = loss.item()
            return loss

        optimiser.step(_closure)
        self.eval()
        return final_loss[0]

    def save(self, path: str | Path) -> None:
        """Persist the learned temperature scalar to a file.

        Args:
            path: Target file path (.pt or .pth).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"temperature": self.temperature.item()}, path)

    def load(self, path: str | Path) -> None:
        """Load a previously saved temperature value.

        Args:
            path: File path written by :meth:`save`.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Temperature file not found: {path}")
        data = torch.load(path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            self.temperature.fill_(data["temperature"])


# ---------------------------------------------------------------------------
# Mondrian Conformal Predictor
# ---------------------------------------------------------------------------


class MondrianConformalPredictor:
    """Distribution-free prediction sets with per-class coverage guarantees.

    Mondrian conformal prediction treats each ICH subtype as an independent
    class-conditional conformal predictor. For a target miscoverage rate alpha,
    the predictor guarantees that each class is included in the prediction set
    at least (1 - alpha) of the time on exchangeable calibration data
    (Angelopoulos & Bates, 2023).

    Nonconformity score: s = 1 - sigmoid_probability (lower is more conforming).

    Usage::

        cp = MondrianConformalPredictor(alpha=0.05)
        cp.calibrate(cal_scores, cal_labels)
        prediction_sets = cp.predict_set(test_scores)
    """

    def __init__(self, alpha: float = 0.05) -> None:
        """
        Args:
            alpha: Target miscoverage rate (e.g. 0.05 for 95% coverage).
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.thresholds: np.ndarray | None = None  # shape (num_classes,)
        self.num_classes: int = 0

    def calibrate(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
    ) -> None:
        """Compute per-class nonconformity thresholds on a calibration set.

        For each class c, the threshold q_c is the ceil((n+1)*(1-alpha))/n
        quantile of nonconformity scores for positive examples of class c.
        If a class has no positive calibration examples, the threshold is set
        to 1.0 (include always).

        Args:
            cal_scores: Sigmoid probabilities, shape (N, num_classes).
            cal_labels: Binary ground-truth labels, shape (N, num_classes).
        """
        cal_scores = np.asarray(cal_scores, dtype=np.float32)
        cal_labels = np.asarray(cal_labels, dtype=np.float32)

        if cal_scores.ndim == 1:
            cal_scores = cal_scores[:, None]
            cal_labels = cal_labels[:, None]

        n, num_classes = cal_scores.shape
        self.num_classes = num_classes

        # Nonconformity score: 1 - p  (high score = model unsure / disagrees)
        nonconf = 1.0 - cal_scores  # (N, num_classes)

        thresholds = np.ones(num_classes, dtype=np.float32)
        for c in range(num_classes):
            pos_idx = cal_labels[:, c] == 1
            if pos_idx.sum() == 0:
                thresholds[c] = 1.0
                continue
            scores_c = nonconf[pos_idx, c]
            n_c = len(scores_c)
            # Finite-sample correction per Angelopoulos & Bates (2023)
            level = min(np.ceil((n_c + 1) * (1.0 - self.alpha)) / n_c, 1.0)
            thresholds[c] = float(np.quantile(scores_c, level))

        self.thresholds = thresholds

    def predict_set(self, scores: np.ndarray) -> np.ndarray:
        """Return binary prediction sets at (1 - alpha) coverage.

        A class c is included when its nonconformity score (1 - p_c) is
        at or below the calibrated threshold q_c, i.e. when p_c >= 1 - q_c.

        Args:
            scores: Sigmoid probabilities, shape (N, num_classes) or
                    (num_classes,) for a single example.

        Returns:
            Binary inclusion array of the same shape as `scores`.

        Raises:
            RuntimeError: If :meth:`calibrate` has not been called yet.
        """
        if self.thresholds is None:
            raise RuntimeError("Call calibrate() before predict_set().")

        scores = np.asarray(scores, dtype=np.float32)
        squeeze = scores.ndim == 1
        if squeeze:
            scores = scores[None, :]

        nonconf = 1.0 - scores
        prediction_sets = (nonconf <= self.thresholds[None, :]).astype(np.int32)

        return prediction_sets[0] if squeeze else prediction_sets

    def coverage_accuracy_curve(
        self,
        test_scores: np.ndarray,
        test_labels: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Coverage vs accuracy curve across threshold sweeps.

        For each candidate threshold t in [0, 1], compute:
          - coverage: fraction of test examples where at least one class is
            in the prediction set
          - accuracy: macro-averaged precision on included predictions

        Args:
            test_scores: Sigmoid probabilities, shape (N, num_classes).
            test_labels: Binary ground-truth labels, shape (N, num_classes).

        Returns:
            Dictionary with keys:
              "thresholds"  — 1-D array of threshold values swept
              "coverage"    — fraction of examples with non-empty prediction set
              "accuracy"    — macro-averaged label precision at each threshold
        """
        test_scores = np.asarray(test_scores, dtype=np.float32)
        test_labels = np.asarray(test_labels, dtype=np.float32)

        thresholds = np.linspace(0.0, 1.0, 101)
        coverage_vals = np.empty(len(thresholds), dtype=np.float32)
        accuracy_vals = np.empty(len(thresholds), dtype=np.float32)

        for i, t in enumerate(thresholds):
            included = (test_scores >= t).astype(np.float32)
            # Coverage: at least one class included per example
            coverage_vals[i] = float((included.sum(axis=1) > 0).mean())
            # Per-class precision among included predictions
            per_class_tp = (included * test_labels).sum(axis=0)
            per_class_pred = included.sum(axis=0)
            with np.errstate(invalid="ignore"):
                precision = np.where(per_class_pred > 0, per_class_tp / per_class_pred, np.nan)
            accuracy_vals[i] = float(np.nanmean(precision))

        return {
            "thresholds": thresholds,
            "coverage": coverage_vals,
            "accuracy": accuracy_vals,
        }


# ---------------------------------------------------------------------------
# Calibration / evaluation metrics
# ---------------------------------------------------------------------------


def negative_log_likelihood(
    probs: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Binary cross-entropy (NLL) averaged over all examples and classes.

    Lower is better. Used to compare calibration quality across models
    before and after temperature scaling.

    Args:
        probs: Predicted probabilities in [0, 1], shape (N,) or (N, C).
        labels: Binary ground-truth labels, same shape as probs.

    Returns:
        Mean NLL as a float.
    """
    probs = np.asarray(probs, dtype=np.float64).clip(1e-7, 1 - 1e-7)
    labels = np.asarray(labels, dtype=np.float64)
    nll = -(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs))
    return float(nll.mean())


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) for binary/multi-label predictions.

    Bins predictions by confidence and measures the gap between mean confidence
    and mean accuracy in each bin, weighted by bin size (Naeini et al., 2015).
    For multi-label inputs, flattened element-wise.

    Args:
        probs: Predicted probabilities in [0, 1], any shape.
        labels: Binary ground-truth labels, same shape as probs.
        n_bins: Number of equal-width confidence bins.

    Returns:
        ECE as a float (lower is better).
    """
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:], strict=False):
        # Include the upper edge in the last bin
        mask = (probs >= lo) & (probs <= hi) if hi == 1.0 else (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        bin_conf = probs[mask].mean()
        bin_acc = labels[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)

    return float(ece)


def brier_score_multi(
    probs: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Multi-label Brier score (mean squared error of probabilities).

    Measures both calibration and sharpness. Range [0, 1], lower is better.
    For multi-label inputs, averaged over all classes then all examples.

    Args:
        probs: Predicted probabilities in [0, 1], shape (N,) or (N, C).
        labels: Binary ground-truth labels, same shape as probs.

    Returns:
        Mean Brier score as a float.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    return float(((probs - labels) ** 2).mean())


def selective_prediction_curve(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainties: np.ndarray,
) -> dict[str, np.ndarray]:
    """Coverage-accuracy curve for selective prediction (abstention).

    Models that abstain on the most uncertain examples should achieve higher
    accuracy on the remainder. Sweeps from 0% abstention (full coverage) to
    100% abstention, reporting accuracy on retained examples at each point.

    For multi-label inputs, any-ICH is the reference task: a prediction is
    correct when the argmax class matches the binary any-ICH label. If probs
    and labels have more than one column, the last column ("any") is used.

    Args:
        probs: Predicted probabilities, shape (N,) or (N, C).
        labels: Binary ground-truth, same shape as probs.
        uncertainties: Scalar uncertainty per example, shape (N,).

    Returns:
        Dictionary with:
          "coverage"   — fraction of examples retained at each abstention step
          "accuracy"   — accuracy on retained examples (any-ICH task)
          "abstention" — fraction of examples abstained
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    uncertainties = np.asarray(uncertainties, dtype=np.float64)

    # Reduce to any-ICH column if multi-label
    if probs.ndim == 2:
        p1d = probs[:, -1]
        l1d = labels[:, -1]
    else:
        p1d = probs
        l1d = labels

    n = len(p1d)
    # Sort ascending by uncertainty: least uncertain first
    order = np.argsort(uncertainties)
    p_sorted = p1d[order]
    l_sorted = l1d[order]

    coverage_vals: list[float] = []
    accuracy_vals: list[float] = []
    abstention_fracs = np.linspace(0.0, 1.0, 101)

    for frac in abstention_fracs:
        n_keep = max(1, int(round(n * (1.0 - frac))))
        kept_p = p_sorted[:n_keep]
        kept_l = l_sorted[:n_keep]
        correct = ((kept_p >= 0.5) == (kept_l >= 0.5)).mean()
        coverage_vals.append(n_keep / n)
        accuracy_vals.append(float(correct))

    return {
        "coverage": np.array(coverage_vals, dtype=np.float32),
        "accuracy": np.array(accuracy_vals, dtype=np.float32),
        "abstention": abstention_fracs.astype(np.float32),
    }
