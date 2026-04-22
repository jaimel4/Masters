#!/usr/bin/env python3
"""
Train deep learning models for multi-label ICH detection on RSNA 2019.

Supports multiple architectures (ResNet-50, EfficientNet-B3/B4, DenseNet-121),
focal loss for hard-example mining, and MixUp data augmentation for improved
generalisation to out-of-domain data (e.g. CQ500).

Training protocol:
    - Architecture: ResNet-50 / EfficientNet-B3 / B4 / DenseNet-121 pretrained on ImageNet
    - Input: 3-channel multi-window CT (brain/subdural/bone as RGB)
    - Loss: BCEWithLogitsLoss (default) or FocalLoss (--loss focal)
    - Augmentation: MixUp (--mixup-alpha, default 0 = disabled)
    - Optimiser: AdamW, lr=1e-4, weight_decay=1e-4
    - Scheduler: CosineAnnealingLR over 20 epochs
    - Early stopping: patience 5 on validation AUROC (macro)
    - Device: MPS (Apple Silicon) → CUDA → CPU

Usage:
    python experiments/ml_training/train_deep.py
    python experiments/ml_training/train_deep.py --synthetic --epochs 5
    python experiments/ml_training/train_deep.py --synthetic --loss focal --mixup-alpha 0.4
    python experiments/ml_training/train_deep.py --arch efficientnet_b4 --synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.ml_training.datasets import (
    LABEL_COLUMNS,
    create_synthetic_dataset,
    get_training_augmentation,
)
from experiments.ml_training.models import (
    MultiWindowDenseNet121,
    MultiWindowEfficientNetB3,
    MultiWindowEfficientNetB4,
    MultiWindowResNet50,
    get_device,
)

# Map CLI arch names to model classes
ARCH_REGISTRY: dict[str, type] = {
    "resnet50": MultiWindowResNet50,
    "efficientnet_b3": MultiWindowEfficientNetB3,
    "efficientnet_b4": MultiWindowEfficientNetB4,
    "densenet121": MultiWindowDenseNet121,
}


class FocalLoss(nn.Module):
    """Binary focal loss for multi-label classification.

    Focal loss down-weights well-classified examples and focuses training on
    hard negatives, which is especially useful for class-imbalanced datasets
    like RSNA 2019 (Lin et al. 2017, RetinaNet).

    Loss = -alpha * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: Focusing parameter (default 2.0). Higher = more focus on hard examples.
        alpha: Weighting factor for the rare class (default 0.25).
        pos_weight: Per-class positive weights (same as BCEWithLogitsLoss). Optional.
        label_smoothing: Label smoothing factor (default 0.0). Reduces overconfidence.
        reduction: 'mean' or 'sum'.

    References:
        Lin et al. (2017): Focal Loss for Dense Object Detection, ICCV.
        Szegedy et al. (2016): Rethinking the Inception Architecture, CVPR (label smoothing).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        pos_weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        # Apply label smoothing if enabled
        if self.label_smoothing > 0.0:
            targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        # Weighted BCE as base — handles positive class imbalance
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight.to(logits.device) if self.pos_weight is not None else None,
            reduction="none",
        )

        # Compute modulating factor (1 - p_t)^gamma
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma

        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply MixUp augmentation to a batch.

    MixUp interpolates between random pairs of training examples to create
    virtual training samples. This improves generalisation and calibration,
    particularly for out-of-distribution data (Zhang et al. 2018).

    Args:
        x: Input images (batch, C, H, W).
        y: Labels (batch, num_classes).
        alpha: Beta distribution parameter. Higher alpha → stronger mixing.
               Set to 0 to disable MixUp.

    Returns:
        Tuple of (mixed_x, y_a, y_b, lambda) where the mixed loss is:
            lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

    References:
        Zhang et al. (2018): MixUp: Beyond Empirical Risk Minimization, ICLR.
    """
    if alpha <= 0.0:
        return x, y, y, 1.0

    lam = float(np.random.beta(alpha, alpha))
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(
    criterion: nn.Module,
    logits: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Compute the MixUp loss."""
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)


RESULTS_DIR = Path(__file__).parent.parent / "results" / "deep"
CHECKPOINT_DIR = Path(__file__).parent.parent / "results" / "checkpoints"


def compute_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute per-class and macro-averaged AUROC.

    Args:
        y_true: Ground truth labels (N, num_classes).
        y_prob: Predicted probabilities (N, num_classes).

    Returns:
        Dict with per-class AUROC and macro average.
    """
    from sklearn.metrics import roc_auc_score

    results = {}
    aurocs = []

    for i, label in enumerate(LABEL_COLUMNS):
        if len(np.unique(y_true[:, i])) > 1:
            auc = roc_auc_score(y_true[:, i], y_prob[:, i])
            results[label] = round(auc, 4)
            aurocs.append(auc)
        else:
            results[label] = None

    results["macro_avg"] = round(np.mean(aurocs), 4) if aurocs else 0.0
    return results


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    mixup_alpha: float = 0.0,
    grad_clip_max_norm: float = 1.0,
) -> dict:
    """Train for one epoch with optional MixUp augmentation.

    Args:
        mixup_alpha: MixUp Beta distribution parameter. 0 = disabled.
        grad_clip_max_norm: Gradient clipping max norm. 0 = disabled.

    Returns:
        Dict with average loss.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if mixup_alpha > 0.0:
            mixed_images, y_a, y_b, lam = mixup_data(images, labels, alpha=mixup_alpha)
            logits = model(mixed_images)
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        loss.backward()

        # Gradient clipping to prevent exploding gradients
        if grad_clip_max_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return {"loss": total_loss / max(n_batches, 1)}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate model on a dataset.

    Returns:
        Dict with loss and AUROC metrics.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_labels = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.sigmoid(logits)

        total_loss += loss.item()
        n_batches += 1
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    auroc = compute_auroc(y_true, y_prob)

    return {
        "loss": total_loss / max(n_batches, 1),
        "auroc": auroc,
        "auroc_macro": auroc.get("macro_avg", 0.0),
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int = 20,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
    pos_weight: torch.Tensor | None = None,
    checkpoint_dir: Path | None = None,
    arch_name: str = "resnet50",
    loss_type: str = "bce",
    mixup_alpha: float = 0.0,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.1,
    grad_clip_max_norm: float = 1.0,
    warmup_fraction: float = 0.05,
    save_all_checkpoints: bool = False,
) -> dict:
    """Full training loop with early stopping, warmup, gradient clipping.

    Args:
        model: The model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        device: Compute device.
        max_epochs: Maximum number of epochs.
        lr: Learning rate.
        weight_decay: Weight decay for AdamW.
        patience: Early stopping patience.
        pos_weight: Class weights for BCEWithLogitsLoss / FocalLoss.
        checkpoint_dir: Directory to save checkpoints.
        arch_name: Architecture name used for checkpoint filenames.
        loss_type: 'bce' or 'focal'.
        mixup_alpha: MixUp alpha (0 = disabled).
        focal_gamma: Focal loss gamma (used when loss_type='focal').
        label_smoothing: Label smoothing factor (default 0.1). Only has effect
            when ``loss_type="focal"``; ignored for ``loss_type="bce"`` because
            BCEWithLogitsLoss does not implement label smoothing.
        grad_clip_max_norm: Gradient clipping max norm (0 = disabled).
        warmup_fraction: Fraction of total steps for LR warmup (e.g., 0.05 = first 5%).
        save_all_checkpoints: Save checkpoint every epoch (not just best/final).

    Returns:
        Dict with training history and best metrics.
    """
    model = model.to(device)

    # Loss function with class weights
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)

    if loss_type == "focal":
        criterion = FocalLoss(
            gamma=focal_gamma, pos_weight=pos_weight, label_smoothing=label_smoothing
        )
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimiser and schedulers
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Warmup + Cosine Annealing schedule
    total_steps = max_epochs * len(train_loader)
    warmup_steps = int(total_steps * warmup_fraction)

    # Linear warmup from 0 to lr
    def warmup_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lambda)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    current_step = 0

    # Training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_auroc_macro": [],
        "learning_rate": [],
    }

    best_auroc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining on {device} for up to {max_epochs} epochs")
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Val AUROC':>12} {'LR':>12}")
    print("-" * 60)

    for epoch in range(max_epochs):
        start = time.time()

        # Train with warmup
        model.train()
        total_loss = 0.0
        n_batches = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            if mixup_alpha > 0.0:
                mixed_images, y_a, y_b, lam = mixup_data(images, labels, alpha=mixup_alpha)
                logits = model(mixed_images)
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

            loss.backward()

            # Gradient clipping
            if grad_clip_max_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)

            optimizer.step()

            # Warmup step-by-step scheduler
            if current_step < warmup_steps:
                warmup_scheduler.step()
            current_step += 1

            total_loss += loss.item()
            n_batches += 1

        train_metrics = {"loss": total_loss / max(n_batches, 1)}

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)

        # Cosine scheduler per epoch (after warmup completes)
        if current_step >= warmup_steps:
            cosine_scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        # Record history
        history["train_loss"].append(round(train_metrics["loss"], 4))
        history["val_loss"].append(round(val_metrics["loss"], 4))
        history["val_auroc_macro"].append(round(val_metrics["auroc_macro"], 4))
        history["learning_rate"].append(round(current_lr, 6))

        elapsed = time.time() - start
        print(
            f"{epoch+1:>6} {train_metrics['loss']:>12.4f} "
            f"{val_metrics['loss']:>12.4f} {val_metrics['auroc_macro']:>12.4f} "
            f"{current_lr:>12.6f}  ({elapsed:.1f}s)"
        )

        # Save checkpoint every epoch if requested
        if save_all_checkpoints and checkpoint_dir:
            epoch_path = checkpoint_dir / f"epoch_{epoch+1:02d}_{arch_name}_ich.pth"
            model.save(epoch_path)

        # Early stopping check
        if val_metrics["auroc_macro"] > best_auroc:
            best_auroc = val_metrics["auroc_macro"]
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            # Save best checkpoint
            if checkpoint_dir:
                best_path = checkpoint_dir / f"best_{arch_name}_ich.pth"
                model.save(best_path)
                print(f"  → Saved best model (AUROC={best_auroc:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    # Save final checkpoint
    if checkpoint_dir:
        final_path = checkpoint_dir / f"final_{arch_name}_ich.pth"
        model.save(final_path)

    results = {
        "best_epoch": best_epoch,
        "best_val_auroc_macro": round(best_auroc, 4),
        "total_epochs": epoch + 1,
        "history": history,
    }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train deep learning model for ICH detection")
    parser.add_argument("--rsna-root", type=str, default="data/rsna-ich-2019")
    parser.add_argument(
        "--patient-splits-csv",
        type=str,
        default=None,
        dest="patient_splits_csv",
        help=(
            "Path to canonical patient splits CSV (columns: ImageId, PatientID, split). "
            "Required for real RSNA data to enable patient-level splitting without data "
            "leakage. If absent, building the dataset will raise ValueError unless "
            "--synthetic is used."
        ),
    )
    parser.add_argument("--subset", type=int, default=0, help="Subset size (0=all)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", type=str, default="mps", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet50",
        choices=list(ARCH_REGISTRY.keys()),
        help="Model architecture to train",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="bce",
        choices=["bce", "focal"],
        help="Loss function (bce=BCEWithLogitsLoss, focal=FocalLoss)",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.0,
        help="MixUp Beta distribution alpha (0=disabled, 0.4 recommended)",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal loss gamma parameter (default 2.0)",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help=(
            "Label smoothing factor (default 0.1, 0=disabled). "
            "Only has effect when --loss focal; ignored for --loss bce."
        ),
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping max norm (0=disabled)",
    )
    parser.add_argument(
        "--warmup-fraction",
        type=float,
        default=0.05,
        help="Fraction of total steps for LR warmup (e.g., 0.05 = first 5%)",
    )
    parser.add_argument(
        "--save-all-checkpoints",
        action="store_true",
        help="Save checkpoint every epoch (not just best/final)",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")

    if args.synthetic:
        print("Using synthetic data for pipeline testing...")
        n_train = max(args.subset, 200)
        n_val = n_train // 4

        images_train, labels_train = create_synthetic_dataset(
            num_samples=n_train, positive_fraction=0.15, random_seed=args.seed
        )
        images_val, labels_val = create_synthetic_dataset(
            num_samples=n_val, positive_fraction=0.15, random_seed=args.seed + 1
        )

        # Create DataLoaders
        train_dataset = TensorDataset(
            torch.stack(images_train),
            torch.tensor(labels_train, dtype=torch.float32),
        )
        val_dataset = TensorDataset(
            torch.stack(images_val),
            torch.tensor(labels_val, dtype=torch.float32),
        )

        # Compute class weights
        pos_counts = labels_train.sum(axis=0).astype(float)
        neg_counts = len(labels_train) - pos_counts
        pos_counts = np.maximum(pos_counts, 1)
        pos_weight = torch.tensor(neg_counts / pos_counts, dtype=torch.float32)

    else:
        from experiments.ml_training.datasets import RSNAICHDataset, create_splits

        print(f"Loading RSNA dataset from {args.rsna_root}...")
        full_dataset = RSNAICHDataset(
            root=args.rsna_root,
            patient_splits_csv=args.patient_splits_csv,
        )

        if len(full_dataset) == 0:
            print("Error: No samples found. Use --synthetic for testing.")
            sys.exit(1)

        splits = create_splits(full_dataset.labels_df)
        train_ds = RSNAICHDataset(
            root=args.rsna_root,
            patient_ids=splits["train"],
            patient_splits_csv=args.patient_splits_csv,
            transform=get_training_augmentation(),
        )
        val_ds = RSNAICHDataset(
            root=args.rsna_root,
            patient_ids=splits["val"],
            patient_splits_csv=args.patient_splits_csv,
        )

        train_dataset = train_ds
        val_dataset = val_ds
        pos_weight = train_ds.get_class_weights()

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # MPS doesn't support multiprocessing well
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Create model
    model_cls = ARCH_REGISTRY[args.arch]
    model = model_cls(num_classes=6, pretrained=True)
    print(f"Architecture: {args.arch}")
    print(f"Loss: {args.loss}" + (f" (gamma={args.focal_gamma})" if args.loss == "focal" else ""))
    print(f"MixUp alpha: {args.mixup_alpha}" if args.mixup_alpha > 0 else "MixUp: disabled")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    results = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        pos_weight=pos_weight,
        checkpoint_dir=CHECKPOINT_DIR,
        arch_name=args.arch,
        loss_type=args.loss,
        mixup_alpha=args.mixup_alpha,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        grad_clip_max_norm=args.grad_clip,
        warmup_fraction=args.warmup_fraction,
        save_all_checkpoints=args.save_all_checkpoints,
    )

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / f"{args.arch}_training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Final evaluation on validation set
    print(
        f"\nBest model: epoch {results['best_epoch']}, AUROC = {results['best_val_auroc_macro']:.4f}"
    )


if __name__ == "__main__":
    main()
