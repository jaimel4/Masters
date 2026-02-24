#!/usr/bin/env python3
"""
Train ResNet-50 for multi-label ICH detection on RSNA 2019.

Training protocol:
    - Architecture: ResNet-50 pretrained on ImageNet
    - Input: 3-channel multi-window CT (brain/subdural/bone as RGB)
    - Loss: BCEWithLogitsLoss with pos_weight (class imbalance handling)
    - Optimiser: AdamW, lr=1e-4, weight_decay=1e-4
    - Scheduler: CosineAnnealingLR over 20 epochs
    - Early stopping: patience 5 on validation AUROC (macro)
    - Device: MPS (Apple Silicon) → CUDA → CPU

Usage:
    python experiments/ml_training/train_deep.py
    python experiments/ml_training/train_deep.py --subset 1000 --epochs 2
    python experiments/ml_training/train_deep.py --synthetic --epochs 5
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
from experiments.ml_training.models import MultiWindowResNet50, get_device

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
) -> dict:
    """Train for one epoch.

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
) -> dict:
    """Full training loop with early stopping.

    Args:
        model: The model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        device: Compute device.
        max_epochs: Maximum number of epochs.
        lr: Learning rate.
        weight_decay: Weight decay for AdamW.
        patience: Early stopping patience.
        pos_weight: Class weights for BCEWithLogitsLoss.
        checkpoint_dir: Directory to save checkpoints.

    Returns:
        Dict with training history and best metrics.
    """
    model = model.to(device)

    # Loss function with class weights
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimiser and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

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

        # Train
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)

        # Step scheduler
        scheduler.step()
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

        # Early stopping check
        if val_metrics["auroc_macro"] > best_auroc:
            best_auroc = val_metrics["auroc_macro"]
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            # Save best checkpoint
            if checkpoint_dir:
                best_path = checkpoint_dir / "best_resnet50_ich.pth"
                model.save(best_path)
                print(f"  → Saved best model (AUROC={best_auroc:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    # Save final checkpoint
    if checkpoint_dir:
        final_path = checkpoint_dir / "final_resnet50_ich.pth"
        model.save(final_path)

    results = {
        "best_epoch": best_epoch,
        "best_val_auroc_macro": round(best_auroc, 4),
        "total_epochs": epoch + 1,
        "history": history,
    }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-50 for ICH detection")
    parser.add_argument("--rsna-root", type=str, default="data/rsna-ich-2019")
    parser.add_argument("--subset", type=int, default=0, help="Subset size (0=all)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", type=str, default="mps", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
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
        full_dataset = RSNAICHDataset(root=args.rsna_root)

        if len(full_dataset) == 0:
            print("Error: No samples found. Use --synthetic for testing.")
            sys.exit(1)

        splits = create_splits(full_dataset.labels_df)
        train_ds = RSNAICHDataset(
            root=args.rsna_root,
            patient_ids=splits["train"],
            transform=get_training_augmentation(),
        )
        val_ds = RSNAICHDataset(root=args.rsna_root, patient_ids=splits["val"])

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
    model = MultiWindowResNet50(num_classes=6, pretrained=True, dropout=0.5)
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
    )

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / "resnet50_training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Final evaluation on validation set
    print(
        f"\nBest model: epoch {results['best_epoch']}, AUROC = {results['best_val_auroc_macro']:.4f}"
    )


if __name__ == "__main__":
    main()
