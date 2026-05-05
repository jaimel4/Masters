"""Test-Time Entropy Minimisation (TENT) for cross-site ICH detection.

Implements the test-time adaptation method from Wang et al. (ICLR 2021),
"Fully Test-Time Adaptation by Entropy Minimization".

TENT is **fully test-time**: adaptation occurs in a single online forward-
backward pass per batch during inference.  There is no separate offline
training phase and no access to source (RSNA) data at adaptation time.  For
a telestroke deployment this means a model already installed at a hospital
can adapt its internal batch-normalisation statistics to the local scanner
on-the-fly as clinical scans are processed, without scheduling a re-training
job or transmitting patient data.

Algorithm (Wang 2021):
    1. Start from a frozen pre-trained source model M (e.g. DenseNet-121 on
       RSNA).
    2. Set M to train() mode so BatchNorm modules use current-batch statistics
       rather than the stored running mean/var.  Disable running-stat tracking
       on BN layers (track_running_stats = False) so in-flight adaption does
       not contaminate the running buffers.
    3. Freeze ALL parameters except the BatchNorm affine scale (gamma) and
       shift (beta).  GroupNorm affine parameters are also adapted when present
       (their behaviour is batch-size dependent via the per-sample norm, so
       adapting gamma/beta still improves calibration under distribution shift).
    4. For each target batch x_t:
           logits = M(x_t)
           L_tent = entropy(sigmoid(logits))     [see multi-label note below]
           L_tent.backward()
           optimizer.step()      (updates only BN/GN gamma, beta)
    5. Optionally reset BN/GN parameters to the source snapshot between
       streams (reset-TENT) or keep the cumulative state (continuous-TENT).

Multi-label adaptation (6-class ICH):
    Wang (2021) uses categorical softmax entropy for a single-label problem.
    Our ICH detection task is multi-label: each of the six class heads
    (epidural, subdural, subarachnoid, intraparenchymal, intraventricular,
    any-ICH) is an independent Bernoulli.  The natural adaptation is the
    per-class Bernoulli entropy, which is identical to SHOT's
    conditional_entropy function:

        H_{i,k} = -p_{i,k} log(p_{i,k}) - (1-p_{i,k}) log(1-p_{i,k})
        L_tent   = mean over batch i and classes k of H_{i,k}

    This maximises prediction confidence per-class without enforcing a
    mutual-exclusivity constraint that does not apply to ICH subtypes.
    The function is imported from stroke_engine.ml.da.shot and re-exported
    here for clarity; it is not reimplemented.

Differences from Wang (2021):
    - Multi-label Bernoulli entropy instead of categorical softmax entropy
      (documented above).
    - GroupNorm layers are also adapted (GN has no running stats but its
      affine parameters gamma/beta still benefit from entropy minimisation).
    - track_running_stats is set to False on BN modules at configuration
      time so BN uses current-batch statistics exclusively throughout
      adaptation (Wang's original code does the same implicitly by calling
      model.train(), but making it explicit avoids subtle contamination bugs
      on platforms where model.eval() is called between batches).

References:
    Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021).
    Tent: Fully test-time adaptation by entropy minimization. ICLR.
    arXiv:2006.10726.

§6.6 Phase D (TENT) of the research roadmap.
Research / education only — NOT for clinical use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

# Import the multi-label conditional entropy from SHOT; TENT minimises the
# same quantity.  Also import marginal_entropy as a diversity term: the
# multi-label Bernoulli formulation of TENT needs a class-balance regulariser,
# otherwise the trivial minimiser is to push every class to the same saturated
# value for every sample (class collapse).  This is documented as a deviation
# from Wang 2021's single-label categorical formulation.
from stroke_engine.ml.da.shot import (  # noqa: F401
    conditional_entropy as entropy_loss,
)
from stroke_engine.ml.da.shot import (
    marginal_entropy as diversity_term,
)

logger = logging.getLogger(__name__)

_BN_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
)


# ---------------------------------------------------------------------------
# Model configuration helpers
# ---------------------------------------------------------------------------


def configure_model_for_tent(model: nn.Module) -> list[nn.Parameter]:
    """Prepare a model for TENT adaptation; return the list of BN/GN params.

    Steps:
    1. Freeze ALL parameters (requires_grad = False).
    2. Re-enable requires_grad on BatchNorm{1d,2d,3d} and GroupNorm affine
       parameters (weight = gamma, bias = beta).
    3. Set all BN modules to training mode so they use current-batch
       statistics (not stored running stats).
    4. Set track_running_stats = False on all BN modules to prevent in-flight
       adaptation from polluting the running buffers.
    5. Set the overall model to model.train().

    GroupNorm has no running stats (step 4 is a no-op for GN), but its
    affine parameters are still adapted (step 2 applies).  This matches
    Wang (2021) extended to the GN case.

    Args:
        model: Pre-trained model to configure.  Modified in-place.

    Returns:
        List of nn.Parameter objects that have requires_grad = True after
        configuration (i.e. the BN/GN gamma and beta tensors).

    Raises:
        ValueError: If the model has no BatchNorm or GroupNorm layers with
            affine parameters (TENT is undefined for such models).
    """
    # Step 1: freeze everything.
    for param in model.parameters():
        param.requires_grad = False

    # Steps 2-4: re-enable BN/GN affine params and configure BN train mode.
    enabled: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d):
            module.train()
            module.track_running_stats = False
            if module.weight is not None:
                module.weight.requires_grad = True
                enabled.append(module.weight)
            if module.bias is not None:
                module.bias.requires_grad = True
                enabled.append(module.bias)
        elif isinstance(module, nn.GroupNorm):
            module.train()
            if module.weight is not None:
                module.weight.requires_grad = True
                enabled.append(module.weight)
            if module.bias is not None:
                module.bias.requires_grad = True
                enabled.append(module.bias)

    if not enabled:
        raise ValueError(
            "configure_model_for_tent: no BatchNorm or GroupNorm affine "
            "parameters found.  TENT requires at least one BN or GN layer "
            "with affine=True to be meaningful."
        )

    # Step 5: overall model in train mode.
    model.train()

    logger.debug(
        "TENT: configured %d BN/GN affine parameters for adaptation, "
        "%d total parameters frozen.",
        len(enabled),
        sum(1 for p in model.parameters() if not p.requires_grad),
    )
    return enabled


def collect_norm_layers(model: nn.Module) -> list[nn.Module]:
    """Return all BatchNorm and GroupNorm modules in the model.

    Convenience iterator used by reset operations to snapshot and restore
    the BN/GN affine state.

    Args:
        model: Any nn.Module.

    Returns:
        List of BatchNorm1d / BatchNorm2d / BatchNorm3d / GroupNorm modules
        (in module-traversal order).
    """
    return [m for m in model.modules() if isinstance(m, _BN_TYPES)]


# ---------------------------------------------------------------------------
# Log dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TENTStepLog:
    """Per-batch telemetry from :meth:`TENTAdapter.adapt`.

    Attributes:
        batch_entropy: Mean Bernoulli entropy of the final-step predictions
            (after all ``num_steps`` gradient updates for this batch).  Lower
            values indicate more confident predictions.
        initial_entropy: Mean Bernoulli entropy before any gradient updates
            on this batch.  Useful to measure per-batch improvement.
        batch_size: Number of samples in this batch.
        num_steps: Number of gradient updates applied to this batch.
        loss: Raw loss value from the final update step.
    """

    batch_entropy: float
    initial_entropy: float
    batch_size: int
    num_steps: int
    loss: float


@dataclass
class TENTStreamLog:
    """Aggregated telemetry over a stream of batches.

    Attributes:
        step_logs: Per-batch :class:`TENTStepLog` records.
        mean_entropy_before: Average ``initial_entropy`` over all batches.
        mean_entropy_after: Average ``batch_entropy`` over all batches.
        total_batches: Total number of batches processed.
        total_samples: Total number of samples processed.
    """

    step_logs: list[TENTStepLog] = field(default_factory=list)
    mean_entropy_before: float = 0.0
    mean_entropy_after: float = 0.0
    total_batches: int = 0
    total_samples: int = 0

    def append(self, log: TENTStepLog) -> None:
        """Add a step log and update running averages."""
        self.step_logs.append(log)
        n = len(self.step_logs)
        # Incremental mean.
        self.mean_entropy_before += (log.initial_entropy - self.mean_entropy_before) / n
        self.mean_entropy_after += (log.batch_entropy - self.mean_entropy_after) / n
        self.total_batches += 1
        self.total_samples += log.batch_size


# ---------------------------------------------------------------------------
# TENT Adapter
# ---------------------------------------------------------------------------


class TENTAdapter:
    """TENT online adapter: test-time BN/GN entropy minimisation.

    TENT has no separate training phase.  Each call to :meth:`adapt` runs one
    or more gradient updates on the incoming batch and returns the adapted
    logits.  The model's BN/GN affine parameters accumulate updates across
    batches ("continuous TENT") unless :meth:`reset` is called to restore
    the snapshot taken at construction time ("reset TENT").

    **Frozen invariant**: only BN/GN gamma and beta are updated.  Every conv
    weight, FC weight, and non-affine parameter remains byte-identical to its
    value at construction.  Tests verify this with direct byte comparison.

    Args:
        model: Pre-trained model.  Modified in-place by
            :func:`configure_model_for_tent`: BN/GN are put in train mode with
            track_running_stats disabled; all non-BN/GN parameters are frozen.
        optimizer: Optimizer that covers only the BN/GN affine parameters.
            :func:`collect_bn_params` returns exactly these parameters.
            Wang (2021) default: ``Adam(bn_params, lr=1e-3)``.
        steps_per_batch: Number of gradient updates per test batch.  Wang
            (2021) uses 1; >1 is "extended TENT".  Default 1.
        device: Torch device for inference.

    Example::

        model = build_model("densenet121", pretrained=True)
        load_rsna_checkpoint(model, ckpt_path, device)
        bn_params = configure_model_for_tent(model)
        optimizer = torch.optim.Adam(bn_params, lr=1e-3)
        adapter = TENTAdapter(model, optimizer, device=device)

        for batch in cq500_loader:
            logits, log = adapter.adapt(batch)
            probs = torch.sigmoid(logits)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps_per_batch: int = 1,
        diversity_weight: float = 0.1,
        device: torch.device | str = "cpu",
    ):
        if steps_per_batch < 1:
            raise ValueError(f"steps_per_batch must be >= 1, got {steps_per_batch}")
        if diversity_weight < 0:
            raise ValueError(f"diversity_weight must be >= 0, got {diversity_weight}")

        self.device = torch.device(device)
        self.steps_per_batch = int(steps_per_batch)
        self.diversity_weight = float(diversity_weight)

        # Configure the model for TENT (freezes non-BN, enables BN affine,
        # sets train mode, disables running stats).
        configure_model_for_tent(model)
        self.model = model.to(self.device)
        self.optimizer = optimizer

        # Deep-copy the initial BN/GN affine state for reset().
        # We store only the affine tensors, not the full model, to keep memory
        # overhead proportional to the number of BN/GN parameters.
        self._initial_bn_state: dict[str, torch.Tensor] = self._snapshot_bn_state()

        self.stream_log = TENTStreamLog()

    # ------------------------------------------------------------------
    # Snapshot / reset helpers
    # ------------------------------------------------------------------

    def _snapshot_bn_state(self) -> dict[str, torch.Tensor]:
        """Capture a deep copy of all BN/GN affine parameters (weight + bias)."""
        snapshot: dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            # Only affine BN/GN parameters have requires_grad=True after
            # configure_model_for_tent.
            if param.requires_grad:
                snapshot[name] = param.data.clone()
        return snapshot

    def reset(self) -> None:
        """Restore BN/GN affine parameters to their initial (source) state.

        Call this between test streams to implement reset-TENT rather than
        continuous-TENT.  The optimizer state is also reset so momentum
        accumulators do not carry over.
        """
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self._initial_bn_state:
                    param.data.copy_(self._initial_bn_state[name])
        # Reset optimizer state so momentum accumulators are cleared.
        self.optimizer.state.clear()
        logger.debug("TENT: reset BN/GN params to initial source state.")

    # ------------------------------------------------------------------
    # Core adaptation step
    # ------------------------------------------------------------------

    def adapt(self, batch: torch.Tensor | tuple | list) -> tuple[torch.Tensor, TENTStepLog]:
        """Run TENT adaptation on one test batch; return logits and telemetry.

        The method:
        1. Extracts images from the batch (handles raw tensor, 1-tuple, or
           labelled 2-tuple -- labels are always ignored; TENT is unsupervised).
        2. Measures initial per-batch entropy (before any update).
        3. Runs ``steps_per_batch`` gradient updates on the entropy loss,
           updating only BN/GN affine parameters.
        4. Returns the logits from the final forward pass and a
           :class:`TENTStepLog` with entropy metrics.

        Args:
            batch: One of:
                - ``torch.Tensor`` of shape ``(N, C, H, W)``
                - ``(images,)`` 1-tuple
                - ``(images, labels)`` 2-tuple (labels are ignored)

        Returns:
            Tuple ``(logits, log)`` where ``logits`` has shape ``(N, K)``
            and ``log`` is a :class:`TENTStepLog`.
        """
        images = batch[0] if isinstance(batch, tuple | list) else batch
        images = images.to(self.device)
        batch_size = images.size(0)

        # --- Initial entropy (before any update) ---
        self.model.eval()
        with torch.no_grad():
            logits_initial = self.model(images)
        h_initial = float(entropy_loss(logits_initial).item())
        self.model.train()

        # --- Gradient updates ---
        # Loss = L_ent - diversity_weight * L_div.  For single-label softmax
        # (Wang 2021 original) this collapses to L_ent alone.  For multi-label
        # Bernoulli, L_div prevents per-class collapse; the default weight of
        # 1.0 matches SHOT's IM formulation.
        loss_val = 0.0
        for _ in range(self.steps_per_batch):
            self.optimizer.zero_grad()
            logits = self.model(images)
            l_ent = entropy_loss(logits)
            if self.diversity_weight > 0:
                l_div = diversity_term(logits)
                loss = l_ent - self.diversity_weight * l_div
            else:
                loss = l_ent
            loss.backward()
            self.optimizer.step()
            loss_val = float(loss.detach().item())

        # --- Post-update entropy (from final forward pass) ---
        self.model.eval()
        with torch.no_grad():
            logits_final = self.model(images)
        h_after = float(entropy_loss(logits_final).item())
        # Return to train mode for next batch.
        self.model.train()

        log = TENTStepLog(
            batch_entropy=h_after,
            initial_entropy=h_initial,
            batch_size=batch_size,
            num_steps=self.steps_per_batch,
            loss=loss_val,
        )
        self.stream_log.append(log)

        return logits_final.detach(), log

    # ------------------------------------------------------------------
    # Evaluation (post-adaptation)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        loader: Any,
        compute_auroc: bool = True,
    ) -> dict[str, float]:
        """Evaluate the current (possibly adapted) model on a labelled loader.

        Does NOT run further adaptation -- purely evaluates the model in its
        current state.  BN layers are temporarily put in eval mode (using
        running stats if available, otherwise batch stats) for stable metrics.

        Args:
            loader: Labelled DataLoader yielding ``(images, labels)`` tuples.
            compute_auroc: Compute AUROC metrics (requires scikit-learn).

        Raises:
            ValueError: If the loader yields unlabelled batches.

        Returns:
            Dict with ``"loss"`` and, when scikit-learn is available,
            ``"auroc_macro"`` and (if 6 classes) ``"auroc_any"``.
        """
        import numpy as np

        self.model.eval()
        cls_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
        total_loss = 0.0
        n_batches = 0
        all_logits: list = []
        all_labels: list = []

        for batch in loader:
            if not isinstance(batch, tuple | list) or len(batch) < 2:
                raise ValueError("evaluate() requires a labelled loader yielding (images, labels)")
            images, labels = batch[0], batch[1]
            images = images.to(self.device)
            labels = labels.to(self.device).float()
            logits = self.model(images)
            loss = cls_loss_fn(logits, labels)
            total_loss += float(loss.detach())
            n_batches += 1
            all_logits.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        metrics: dict[str, float] = {"loss": total_loss / max(n_batches, 1)}

        if compute_auroc and all_logits:
            try:
                from sklearn.metrics import roc_auc_score  # noqa: PLC0415

                probs = np.concatenate(all_logits, axis=0)
                lab = np.concatenate(all_labels, axis=0)
                aurocs = []
                for c in range(lab.shape[1]):
                    if len(np.unique(lab[:, c])) > 1:
                        aurocs.append(roc_auc_score(lab[:, c], probs[:, c]))
                if aurocs:
                    metrics["auroc_macro"] = float(np.mean(aurocs))
                if lab.shape[1] >= 6 and len(np.unique(lab[:, -1])) > 1:
                    metrics["auroc_any"] = float(roc_auc_score(lab[:, -1], probs[:, -1]))
            except ImportError:  # pragma: no cover
                pass

        # Restore train mode for continued adaptation.
        self.model.train()
        return metrics

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Return a checkpoint payload for the adapted BN/GN state.

        The payload is intentionally minimal: only the model state dict
        (which carries the updated BN/GN affine params) and the optimizer
        state are included.  The full model architecture is not serialised
        here -- the caller is responsible for pairing this payload with the
        correct model class.

        Returns:
            Dict with keys: ``"model"``, ``"optimizer"``,
            ``"initial_bn_state"``, ``"steps_per_batch"``,
            ``"stream_log_total_batches"``, ``"stream_log_mean_entropy"``.
        """
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "initial_bn_state": {k: v.clone() for k, v in self._initial_bn_state.items()},
            "steps_per_batch": self.steps_per_batch,
            "stream_log_total_batches": self.stream_log.total_batches,
            "stream_log_mean_entropy_after": self.stream_log.mean_entropy_after,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        """Restore adapter state from a :meth:`state_dict` payload.

        Args:
            payload: Dict previously returned by :meth:`state_dict`.
        """
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self._initial_bn_state = {
            k: v.to(self.device) for k, v in payload["initial_bn_state"].items()
        }
        self.steps_per_batch = int(payload.get("steps_per_batch", self.steps_per_batch))
        logger.debug(
            "TENT: loaded state_dict (%d total batches previously adapted)",
            payload.get("stream_log_total_batches", 0),
        )


__all__ = [
    "TENTAdapter",
    "TENTStepLog",
    "TENTStreamLog",
    "collect_norm_layers",
    "configure_model_for_tent",
    "entropy_loss",
]
