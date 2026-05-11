"""Supervised fine-tuning baseline entrypoint (platform-agnostic).

Runs identically on Kaggle, CHPC Lengau, or local CPU/GPU.  Platform is
auto-detected via :func:`stroke_engine.ml.platform.detect_platform`; paths
and GPU discovery are handled by the platform module.

This is the "fair supervised baseline" in the §6.6 DA comparison table:
given N labelled CQ500 studies, how well does conventional full-parameter
fine-tuning from the RSNA checkpoint perform?  DA methods are expected to
match or exceed this baseline at low N where labels are scarce.

Usage::

    # Local smoke test (CPU, 2 epochs, 10 labelled):
    python -m experiments.da.finetune.run_finetune \\
        --smoke-test --n-labelled 10 --output-name finetune_smoke

    # CHPC full run with 50 labelled studies:
    python -m experiments.da.finetune.run_finetune \\
        --architecture densenet121 --n-labelled 50 --epochs 20 \\
        --output-name finetune_dense_n50

    # All labelled (N=-1) — upper-bound ceiling baseline:
    python -m experiments.da.finetune.run_finetune \\
        --n-labelled -1 --epochs 10 --output-name finetune_dense_all

Output directory contains::

    meta.json                — run metadata (git SHA, platform, config, paths)
    finetune_config.json     — effective hyperparameters
    finetune_history.json    — per-epoch cls loss + val metrics
    finetune_metrics.json    — final AUROC on CQ500 held-out test + RSNA val
    finetune_final.pth       — trained model state_dict (FineTuneTrainer.state_dict())

§6.6 Phase C of the research roadmap — supervised fine-tuning baseline.
Research / education only — NOT for clinical use.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from stroke_engine.ml.da.finetune import FineTuneTrainer, stratified_cq500_split
from stroke_engine.ml.platform import (
    detect_platform,
    find_file,
    resolve_paths,
    run_metadata,
    seed_everything,
)

# Add project root so ``experiments.ml_training`` is importable from Kaggle
# and CHPC where the cwd may not be the project root.
_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Architecture catalogue (mirrors run_coral.py for consistency)
# ---------------------------------------------------------------------------

ARCHITECTURES = ("resnet50", "densenet121", "efficientnet_b3")

CHECKPOINT_PATTERNS = {
    "resnet50": "best_resnet50_ich.pth",
    "densenet121": "best_densenet121_ich.pth",
    "efficientnet_b3": "best_efficientnet_b3_ich.pth",
}


def build_model(architecture: str, pretrained: bool = True) -> nn.Module:
    """Instantiate the multi-label ICH classifier for the given architecture."""
    from experiments.ml_training.models import (  # noqa: PLC0415
        MultiWindowDenseNet121,
        MultiWindowEfficientNetB3,
        MultiWindowResNet50,
    )

    if architecture == "resnet50":
        return MultiWindowResNet50(num_classes=6, pretrained=pretrained)
    if architecture == "densenet121":
        return MultiWindowDenseNet121(num_classes=6, pretrained=pretrained)
    if architecture == "efficientnet_b3":
        return MultiWindowEfficientNetB3(num_classes=6, pretrained=pretrained)
    raise ValueError(f"Unknown architecture: {architecture}")


def load_rsna_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    """Load a pretrained RSNA checkpoint into the model.

    Handles bare state_dicts and dicts wrapped in ``state_dict`` / ``model``
    keys, matching the format produced by the RSNA training scripts.
    """
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in payload:
                payload = payload[key]
                break
    missing, unexpected = model.load_state_dict(payload, strict=False)
    if missing:
        logger.warning("Missing keys when loading checkpoint: %s", missing[:5])
    if unexpected:
        logger.warning("Unexpected keys when loading checkpoint: %s", unexpected[:5])


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------


def build_source_val_loader(
    rsna_root: Path,
    batch_size: int,
    image_size: int,
    smoke_test: bool,
    num_workers: int = 0,
) -> DataLoader | None:
    """Return a RSNA validation DataLoader for the catastrophic-forgetting metric.

    Returns ``None`` if the RSNA root does not exist (e.g. local runs without
    the dataset).
    """
    if not rsna_root.exists():
        logger.warning(
            "RSNA root %s not found — skipping RSNA validation (forgetting metric unavailable).",
            rsna_root,
        )
        return None

    try:
        from experiments.ml_training.datasets import RSNAICHDataset  # noqa: PLC0415

        split_csv = find_file(rsna_root, "rsna_patient_splits.csv", required=False)
        val_ds: Any = RSNAICHDataset(
            split="val",
            root=rsna_root,
            image_size=image_size,
            patient_splits_csv=str(split_csv) if split_csv else None,
        )
        if smoke_test:
            val_ds = Subset(val_ds, list(range(min(32, len(val_ds)))))
        return DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=num_workers > 0,
            persistent_workers=num_workers > 0,
        )
    except Exception as exc:
        logger.warning("Could not build RSNA val loader: %s", exc)
        return None


def build_cq500_loaders(
    cq500_root: Path,
    batch_size: int,
    image_size: int,
    n_labelled: int,
    n_eval: int,
    seed: int,
    smoke_test: bool,
    limit_slices_per_study: int | None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Return (train, eval) DataLoaders for CQ500 labelled fine-tuning.

    The dataset is loaded once with ``return_label=True``; a stratified split
    partitions slices into the labelled training set and the held-out eval set.
    """
    from stroke_engine.ml.da.datasets import CQ500SliceDataset  # noqa: PLC0415

    full_ds: Any = CQ500SliceDataset(
        cq500_root,
        image_size=image_size,
        return_label=True,
        limit_slices_per_study=limit_slices_per_study,
    )

    if smoke_test:
        # Smoke test: very small subsets.
        total = len(full_ds)
        train_idx = list(range(min(20, total // 2)))
        eval_idx = list(range(min(20, total // 2), min(40, total)))
    else:
        # Cap n_eval to keep the eval set small even for large datasets.
        effective_n_eval = min(n_eval, max(1, len(full_ds) // 4))
        # Clip n_labelled against dataset size.
        effective_n_labelled: int
        if n_labelled == -1:
            effective_n_labelled = -1
        else:
            effective_n_labelled = min(n_labelled, len(full_ds) - effective_n_eval)
        train_idx, eval_idx = stratified_cq500_split(
            full_ds,
            n_labelled=effective_n_labelled,
            n_eval=effective_n_eval,
            seed=seed,
        )

    train_ds = Subset(full_ds, train_idx)
    eval_ds = Subset(full_ds, eval_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
    )
    return train_loader, eval_loader


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--platform",
        choices=["auto", "local", "kaggle", "chpc"],
        default="auto",
        help="Force a platform or auto-detect (default).",
    )
    p.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        default="densenet121",
        help="ICH backbone architecture (default: densenet121).",
    )
    p.add_argument(
        "--output-name",
        default="finetune_default",
        help="Subdirectory under platform output_dir for artefacts.",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Fine-tuning learning rate (default 1e-5; lower than source "
        "training to avoid catastrophic forgetting).",
    )
    p.add_argument(
        "--n-labelled",
        type=int,
        required=True,
        help="Number of labelled CQ500 slices for fine-tuning. "
        "Use 10 / 50 / 100 for the comparison table, or -1 for all.",
    )
    p.add_argument(
        "--n-eval",
        type=int,
        default=100,
        help="Number of held-out CQ500 slices for evaluation (default 100).",
    )
    p.add_argument(
        "--limit-slices-per-study",
        type=int,
        default=None,
        help="Cap CQ500 slices per study (useful when RAM- or time-constrained).",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a pretrained RSNA .pth; if omitted, discovered via "
        "find_file() in the platform checkpoint_dir.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default 0). Use 4-8 on CHPC.",
    )
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Tiny subsets, 2 epochs — for validating the pipeline.",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="'cuda', 'cpu', or 'auto' (cuda if available).",
    )
    return p


def resolve_device(user_choice: str) -> torch.device:
    if user_choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(user_choice)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)

    # Baseline definition: always start from RSNA checkpoint.
    # --skip-pretrained is intentionally absent from this CLI.

    platform = None if args.platform == "auto" else args.platform
    resolved_platform = platform or detect_platform()
    logger.info("Platform: %s", resolved_platform)

    paths = resolve_paths(platform=platform, experiment_name=args.output_name)
    paths.ensure_output_dirs()

    seed_everything(args.seed, deterministic=True)
    device = resolve_device(args.device)
    logger.info("Device: %s", device)

    # Choose epoch count: Wang et al. baseline convention — more epochs when N is small.
    effective_epochs = args.epochs
    if args.smoke_test:
        effective_epochs = min(args.epochs, 2)

    config = {
        "architecture": args.architecture,
        "epochs": effective_epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "lr": args.lr,
        "n_labelled": args.n_labelled,
        "n_eval": args.n_eval,
        "limit_slices_per_study": args.limit_slices_per_study,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "optimiser": "Adam+CosineAnnealingLR",
        "note": (
            "Full-parameter fine-tuning baseline. "
            "Adam chosen over SGD+Nesterov for consistency with CORAL/DANN. "
            "LR 1e-5 mitigates catastrophic forgetting."
        ),
    }

    meta = run_metadata(
        experiment=f"finetune_{args.architecture}_n{args.n_labelled}",
        platform=resolved_platform,
        config=config,
        paths=paths,
        seed=args.seed,
    )
    meta.to_json(paths.output_dir / "meta.json")
    (paths.output_dir / "finetune_config.json").write_text(json.dumps(config, indent=2))
    logger.info("Wrote metadata to %s", paths.output_dir / "meta.json")

    # --- Build model + load checkpoint --------------------------------------
    model = build_model(args.architecture, pretrained=True)
    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else find_file(
            paths.checkpoint_dir,
            CHECKPOINT_PATTERNS[args.architecture],
            required=False,
        )
    )
    if ckpt_path is None:
        logger.warning(
            "No RSNA checkpoint found for %s under %s — training from "
            "ImageNet-initialised weights (NOT the intended baseline).",
            args.architecture,
            paths.checkpoint_dir,
        )
    else:
        logger.info("Loading checkpoint: %s", ckpt_path)
        load_rsna_checkpoint(model, ckpt_path, device)
    model.to(device)

    # --- Build optimiser + scheduler ----------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=effective_epochs,
        eta_min=args.lr / 10.0,
    )

    # --- Build data loaders -------------------------------------------------
    logger.info("Building CQ500 loaders from %s (n_labelled=%d)", paths.cq500_root, args.n_labelled)
    cq500_train, cq500_eval = build_cq500_loaders(
        cq500_root=paths.cq500_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        n_labelled=args.n_labelled,
        n_eval=args.n_eval,
        seed=args.seed,
        smoke_test=args.smoke_test,
        limit_slices_per_study=args.limit_slices_per_study,
        num_workers=args.num_workers,
    )
    rsna_val = build_source_val_loader(
        rsna_root=paths.rsna_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        smoke_test=args.smoke_test,
        num_workers=args.num_workers,
    )

    # --- Configure trainer --------------------------------------------------
    trainer = FineTuneTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )

    # --- Train --------------------------------------------------------------
    logger.info(
        "Starting fine-tuning for %d epochs (n_labelled=%d)", effective_epochs, args.n_labelled
    )

    def _log_epoch(log):
        val_str = ""
        if log.val_metrics:
            auroc = log.val_metrics.get("auroc_any", log.val_metrics.get("auroc_macro", "?"))
            val_str = f"  val_auroc={auroc:.4f}" if isinstance(auroc, float) else f"  val={auroc}"
        logger.info("Epoch %d — cls=%.4f%s", log.epoch, log.cls_loss, val_str)
        ckpt_path = paths.output_dir / f"finetune_epoch{log.epoch:02d}.pth"
        torch.save(trainer.state_dict(), ckpt_path)
        logger.info("Saved epoch checkpoint: %s", ckpt_path)

    history = trainer.train(
        train_loader=cq500_train,
        epochs=effective_epochs,
        val_loader=cq500_eval,
        progress_cb=_log_epoch,
    )

    # --- Evaluate -----------------------------------------------------------
    logger.info("Evaluating on CQ500 held-out test set and RSNA val")
    cq500_metrics = trainer.evaluate(cq500_eval, compute_auroc=True)
    logger.info("CQ500 eval: %s", cq500_metrics)

    rsna_metrics: dict[str, float] = {}
    if rsna_val is not None:
        rsna_metrics = trainer.evaluate(rsna_val, compute_auroc=True)
        logger.info("RSNA val (forgetting check): %s", rsna_metrics)

    # --- Write artefacts ----------------------------------------------------
    (paths.output_dir / "finetune_history.json").write_text(
        json.dumps(
            [
                {
                    "epoch": log.epoch,
                    "cls_loss": log.cls_loss,
                    "n_batches": log.n_batches,
                    "val_metrics": log.val_metrics,
                }
                for log in history
            ],
            indent=2,
        )
    )
    (paths.output_dir / "finetune_metrics.json").write_text(
        json.dumps(
            {
                "cq500_eval": cq500_metrics,
                "rsna_val": rsna_metrics,
                "n_labelled": args.n_labelled,
            },
            indent=2,
        )
    )
    torch.save(trainer.state_dict(), paths.output_dir / "finetune_final.pth")
    logger.info("Artefacts written to %s", paths.output_dir)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
