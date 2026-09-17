#!/usr/bin/env python3
"""
Train ResNet-50 for binary ischemic stroke detection on ISLES 2022.

Dataset: ISLES 2022 (Hernandez Petzsche et al. 2022, Scientific Data)
    - 400 multi-center MRI cases, DWI + ADC sequences
    - Expert lesion segmentation masks → binary labels
    - Publicly available: https://doi.org/10.5281/zenodo.7153326

Model: IschemicStrokeResNet50
    - ResNet-50 backbone pretrained on ImageNet
    - Input: 3-channel (DWI + ADC + derived) pseudo-RGB MRI
    - Output: single logit for binary (ischemic / normal) classification

Training protocol:
    - Loss: BCEWithLogitsLoss with class-frequency pos_weight
    - Optimiser: AdamW, lr=1e-4, weight_decay=1e-4
    - Scheduler: CosineAnnealingLR over max_epochs
    - Early stopping: patience 5 on validation AUROC
    - Device: MPS → CUDA → CPU

Usage:
    python experiments/ml_training/train_ischemic.py --synthetic --epochs 5
    python experiments/ml_training/train_ischemic.py --isles-root data/isles2022
    python experiments/ml_training/train_ischemic.py \\
        --isles-root data/isles2022 --epochs 30 --loss focal

References:
    Hernandez Petzsche et al. (2022): ISLES 2022, Scientific Data.
    He et al. (2016): Deep Residual Learning, CVPR.
    Chilamkurthy et al. (2018): multi-window CT channel stacking, Lancet.
    Lin et al. (2017): Focal Loss, ICCV.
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
    ISLESDataset,
    create_splits,
    create_synthetic_ischemic_dataset,
    get_training_augmentation,
)
from experiments.ml_training.models import IschemicStrokeResNet50, get_device

RESULTS_DIR = Path(__file__).parent.parent / "results" / "ischemic"
CHECKPOINT_DIR = Path(__file__).parent.parent / "results" / "checkpoints"


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


class FocalLossBinary(nn.Module):
    """Binary focal loss for single-output ischemic stroke detection.

    Focal loss reduces contribution of easy negatives and focuses on hard
    examples near the decision boundary (Lin et al. 2017).

    Args:
        gamma: Focusing parameter (default 2.0).
        pos_weight: Positive class weight scalar tensor. Optional.
        reduction: 'mean' or 'sum'.

    References:
        Lin et al. (2017): Focal Loss for Dense Object Detection, ICCV.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        pos_weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight.to(logits.device) if self.pos_weight is not None else None,
            reduction="none",
        )
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma
        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------


def compute_binary_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary AUROC for ischemic stroke classification.

    Args:
        y_true: Ground truth labels (N,) of 0/1.
        y_prob: Predicted probabilities (N,) in [0, 1].

    Returns:
        AUROC score, or 0.5 if only one class present or sklearn unavailable.
    """
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return 0.5

    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict:
    """Train for one epoch.

    Returns:
        Dict with average training loss.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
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
    """Evaluate model: loss + binary AUROC.

    Returns:
        Dict with loss and auroc keys.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.sigmoid(logits)

        total_loss += loss.item()
        n_batches += 1
        all_labels.append(labels.cpu().numpy().ravel())
        all_probs.append(probs.cpu().numpy().ravel())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    auroc = compute_binary_auroc(y_true, y_prob)

    return {
        "loss": total_loss / max(n_batches, 1),
        "auroc": round(auroc, 4),
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int = 30,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
    pos_weight: torch.Tensor | None = None,
    checkpoint_dir: Path | None = None,
    loss_type: str = "bce",
    focal_gamma: float = 2.0,
) -> dict:
    """Full training loop with early stopping on validation AUROC.

    Args:
        model: IschemicStrokeResNet50 instance.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        device: Compute device.
        max_epochs: Maximum training epochs.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        patience: Early stopping patience (epochs without AUROC improvement).
        pos_weight: Positive class weight for BCEWithLogitsLoss/FocalLoss.
        checkpoint_dir: Directory to save best checkpoint.
        loss_type: 'bce' or 'focal'.
        focal_gamma: Focal loss gamma (ignored when loss_type='bce').

    Returns:
        Dict with best_epoch, best_val_auroc, total_epochs, history.
    """
    model = model.to(device)
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)

    if loss_type == "focal":
        criterion = FocalLossBinary(gamma=focal_gamma, pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    history: dict[str, list] = {
        "train_loss": [],
        "val_loss": [],
        "val_auroc": [],
        "learning_rate": [],
    }

    best_auroc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining ischemic stroke model on {device} for up to {max_epochs} epochs")
    print(f"Loss: {loss_type}" + (f" (gamma={focal_gamma})" if loss_type == "focal" else ""))
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Val AUROC':>12} {'LR':>12}")
    print("-" * 60)

    for epoch in range(max_epochs):
        t0 = time.time()

        train_m = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_m = evaluate(model, val_loader, criterion, device)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(round(train_m["loss"], 4))
        history["val_loss"].append(round(val_m["loss"], 4))
        history["val_auroc"].append(round(val_m["auroc"], 4))
        history["learning_rate"].append(round(current_lr, 6))

        elapsed = time.time() - t0
        print(
            f"{epoch + 1:>6} {train_m['loss']:>12.4f} "
            f"{val_m['loss']:>12.4f} {val_m['auroc']:>12.4f} "
            f"{current_lr:>12.6f}  ({elapsed:.1f}s)"
        )

        if val_m["auroc"] > best_auroc:
            best_auroc = val_m["auroc"]
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            if checkpoint_dir:
                ckpt_path = checkpoint_dir / "best_ischemic_resnet50.pth"
                model.save(ckpt_path)
                print(f"  → Saved best model (AUROC={best_auroc:.4f}) to {ckpt_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"\nEarly stopping at epoch {epoch + 1} (no improvement for {patience} epochs)"
                )
                break

    # Save final checkpoint
    if checkpoint_dir:
        final_path = checkpoint_dir / "final_ischemic_resnet50.pth"
        model.save(final_path)

    return {
        "best_epoch": best_epoch,
        "best_val_auroc": round(best_auroc, 4),
        "total_epochs": epoch + 1,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train ResNet-50 for ischemic stroke detection (ISLES 2022)"
    )
    parser.add_argument(
        "--isles-root",
        type=str,
        default="data/isles2022",
        help="Path to ISLES 2022 root directory (BIDS format)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data (no real MRI data required)",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--loss",
        type=str,
        default="bce",
        choices=["bce", "focal"],
        help="Loss function",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--device",
        type=str,
        default="mps",
        choices=["mps", "cuda", "cpu"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset", type=int, default=0, help="Subset size for quick runs (0=all)")
    parser.add_argument(
        "--slices-per-volume",
        type=int,
        default=32,
        help="Number of central axial slices to use per ISLES volume",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")

    if args.synthetic:
        print("\nUsing synthetic ischemic stroke data for pipeline testing...")
        n_train = max(args.subset, 200)
        n_val = n_train // 4

        images_train, labels_train = create_synthetic_ischemic_dataset(
            num_samples=n_train, positive_fraction=0.35, random_seed=args.seed
        )
        images_val, labels_val = create_synthetic_ischemic_dataset(
            num_samples=n_val, positive_fraction=0.35, random_seed=args.seed + 1
        )

        train_dataset = TensorDataset(
            torch.stack(images_train),
            torch.tensor(labels_train, dtype=torch.float32),
        )
        val_dataset = TensorDataset(
            torch.stack(images_val),
            torch.tensor(labels_val, dtype=torch.float32),
        )

        pos_counts = labels_train.sum(axis=0).astype(float)
        neg_counts = len(labels_train) - pos_counts
        pos_counts = np.maximum(pos_counts, 1)
        pos_weight = torch.tensor(neg_counts / pos_counts, dtype=torch.float32)

    else:
        print(f"\nLoading ISLES 2022 dataset from {args.isles_root} ...")
        full_ds = ISLESDataset(
            root=args.isles_root,
            slices_per_volume=args.slices_per_volume,
        )

        if len(full_ds) == 0:
            print("Error: No samples loaded from ISLES 2022. Use --synthetic for testing.")
            sys.exit(1)

        # Patient-level stratified splits
        patient_df = full_ds.get_patient_dataframe()
        splits = create_splits(
            patient_df,
            patient_col="PatientID",
            stratify_col="ischemic",
        )

        print(
            f"Patients: train={len(splits['train'])}, "
            f"val={len(splits['val'])}, test={len(splits['test'])}"
        )

        train_ds = ISLESDataset(
            root=args.isles_root,
            patient_ids=splits["train"],
            slices_per_volume=args.slices_per_volume,
            transform=get_training_augmentation(),
        )
        val_ds = ISLESDataset(
            root=args.isles_root,
            patient_ids=splits["val"],
            slices_per_volume=args.slices_per_volume,
        )

        if args.subset > 0:
            from torch.utils.data import Subset

            train_ds = Subset(train_ds, list(range(min(args.subset, len(train_ds)))))
            val_ds = Subset(val_ds, list(range(min(args.subset // 4, len(val_ds)))))

        train_dataset = train_ds
        val_dataset = val_ds
        pos_weight = full_ds.get_class_weights()

        dist = full_ds.get_label_distribution()
        print(f"Full dataset: {dist['positive']} positive, {dist['negative']} negative slices")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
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

    model = IschemicStrokeResNet50(pretrained=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: IschemicStrokeResNet50, parameters: {n_params:,}")

    results = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        pos_weight=pos_weight,
        checkpoint_dir=CHECKPOINT_DIR,
        loss_type=args.loss,
        focal_gamma=args.focal_gamma,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / "ischemic_resnet50_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    print(f"Best model: epoch {results['best_epoch']}, AUROC = {results['best_val_auroc']:.4f}")


if __name__ == "__main__":
    main()
