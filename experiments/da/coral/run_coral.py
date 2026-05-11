"""Deep CORAL training entrypoint (platform-agnostic).

Runs identically on Kaggle, CHPC Lengau, or local CPU/GPU.  Platform is
auto-detected via :func:`stroke_engine.ml.platform.detect_platform`; paths
and GPU discovery are handled by the platform module.

Usage::

    # Local smoke test (CPU, 2 epochs, tiny subset):
    python -m experiments.da.coral.run_coral \\
        --smoke-test --architecture resnet50 --output-name coral_smoke

    # Kaggle GPU full run:
    python -m experiments.da.coral.run_coral \\
        --architecture densenet121 --epochs 10 \\
        --batch-size 32 --coral-weight 1.0 --warmup-epochs 2

    # CHPC PBS GPU job (invoked from pbs/coral.pbs):
    python -m experiments.da.coral.run_coral \\
        --architecture efficientnet_b3 --epochs 15 \\
        --output-name coral_effb3_v1

Output directory contains::

    meta.json              — run metadata (git SHA, platform, config, paths)
    coral_config.json      — effective hyperparameters
    coral_history.json     — per-epoch cls/coral/total losses
    coral_final.pth        — trained model state_dict
    coral_metrics.json     — final AUROC on RSNA val + CQ500 eval

§6.6 Phase C of the research roadmap.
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

from stroke_engine.ml.da.coral import CORALTrainer
from stroke_engine.ml.da.datasets import CQ500SliceDataset
from stroke_engine.ml.da.eval_utils import evaluate_study_level
from stroke_engine.ml.platform import (
    detect_platform,
    find_file,
    resolve_paths,
    run_metadata,
    seed_everything,
)

# Add project root to sys.path so ``experiments.ml_training`` is importable
# from arbitrary working directories (Kaggle, CHPC).
_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backbone catalogue
# ---------------------------------------------------------------------------


ARCHITECTURES = ("resnet50", "densenet121", "efficientnet_b3")
FEATURE_LAYERS = {
    "resnet50": "backbone.avgpool",
    "densenet121": "backbone.features",
    "efficientnet_b3": "backbone.avgpool",
}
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
    """Load a pretrained RSNA checkpoint into the model (strict if possible).

    The checkpoint files shipped in
    ``jaimekruger/rsna-ich-resnet50-checkpoint`` wrap the state dict in a
    ``{"state_dict": ...}`` or ``{"model": ...}`` outer dict; we unwrap both.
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


def build_source_loader(
    rsna_root: Path,
    batch_size: int,
    image_size: int,
    smoke_test: bool,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader | None]:
    """Return (train, val) DataLoaders for RSNA source domain.

    When a canonical patient splits CSV is present under ``rsna_root`` (or
    its parent), it is used directly; otherwise a fresh split is drawn.
    """
    from experiments.ml_training.datasets import RSNAICHDataset  # noqa: PLC0415

    split_csv = find_file(rsna_root, "rsna_patient_splits.csv", required=False)

    def _build_for_split(target_split: str) -> RSNAICHDataset:
        ds = RSNAICHDataset(
            root=rsna_root,
            image_size=image_size,
            patient_splits_csv=str(split_csv) if split_csv else None,
        )
        if split_csv is not None and "split" in ds.labels_df.columns:
            ds.labels_df = ds.labels_df[ds.labels_df["split"] == target_split].reset_index(
                drop=True
            )
            ds.samples = ds._build_sample_index()  # noqa: SLF001
        return ds

    train_ds: Any = _build_for_split("train")
    val_ds: Any = _build_for_split("val")

    if smoke_test:
        train_ds = Subset(train_ds, list(range(min(64, len(train_ds)))))
        val_ds = Subset(val_ds, list(range(min(32, len(val_ds)))))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader


def build_cq500_study_level_eval_loader(
    cq500_root: Path,
    batch_size: int,
    image_size: int,
    num_workers: int = 0,
) -> tuple[DataLoader, list[str]]:
    """Return (eval_loader, study_names) for study-level CQ500 evaluation.

    Uses ALL slices per study (``limit_slices_per_study=None``) and
    ``shuffle=False`` so the returned ``study_names`` list aligns one-to-one
    with the slice iteration order required by
    :func:`stroke_engine.ml.da.eval_utils.evaluate_study_level`.

    Separate from :func:`build_target_loader` so unsupervised DA training
    can keep using a slice-limited target while evaluation is protocol-
    matched to Ch6 (~10k-30k slices across 322 studies, max-aggregated
    to study-level AUROC).
    """
    eval_ds = CQ500SliceDataset(
        cq500_root,
        image_size=image_size,
        return_label=True,
        limit_slices_per_study=None,
    )
    loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
    )
    return loader, list(eval_ds.study_names)


def build_target_loader(
    cq500_root: Path,
    batch_size: int,
    image_size: int,
    smoke_test: bool,
    limit_slices_per_study: int | None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Return (unlabeled_train, labeled_eval) loaders for CQ500 target domain.

    The same underlying dataset is wrapped twice: once with
    ``return_label=False`` for CORAL training (unsupervised), once with
    ``return_label=True`` for evaluation AUROC.
    """
    train_ds: Any = CQ500SliceDataset(
        cq500_root,
        image_size=image_size,
        return_label=False,
        limit_slices_per_study=limit_slices_per_study,
    )
    eval_ds: Any = CQ500SliceDataset(
        cq500_root,
        image_size=image_size,
        return_label=True,
        limit_slices_per_study=limit_slices_per_study,
    )
    if smoke_test:
        train_ds = Subset(train_ds, list(range(min(32, len(train_ds)))))
        eval_ds = Subset(eval_ds, list(range(min(32, len(eval_ds)))))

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
        default="coral_default",
        help="Subdirectory under platform output_dir for artefacts.",
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--coral-weight", type=float, default=1.0)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument(
        "--limit-slices-per-study",
        type=int,
        default=None,
        help="Cap CQ500 slices per study (useful when RAM- or time-constrained).",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default 0 = main process). "
        "Use 4-8 on CHPC to avoid DICOM I/O being the throughput bottleneck.",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a pretrained RSNA .pth; if omitted, discovered via "
        "find_file() in the platform's checkpoint_dir.",
    )
    p.add_argument(
        "--skip-pretrained",
        action="store_true",
        help="Do not load any RSNA checkpoint (start from ImageNet init).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Tiny subsets, 1-2 epochs — for validating the pipeline.",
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

    platform = None if args.platform == "auto" else args.platform
    resolved_platform = platform or detect_platform()
    logger.info("Platform: %s", resolved_platform)

    paths = resolve_paths(platform=platform, experiment_name=args.output_name)
    paths.ensure_output_dirs()

    seed_everything(args.seed, deterministic=True)
    device = resolve_device(args.device)
    logger.info("Device: %s", device)

    # --- Write run metadata --------------------------------------------------
    config = {
        "architecture": args.architecture,
        "epochs": args.epochs if not args.smoke_test else min(args.epochs, 2),
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "lr": args.lr,
        "coral_weight": args.coral_weight,
        "warmup_epochs": args.warmup_epochs,
        "limit_slices_per_study": args.limit_slices_per_study,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "skip_pretrained": args.skip_pretrained,
    }
    meta = run_metadata(
        experiment=f"coral_{args.architecture}",
        platform=resolved_platform,
        config=config,
        paths=paths,
        seed=args.seed,
    )
    meta.to_json(paths.output_dir / "meta.json")
    (paths.output_dir / "coral_config.json").write_text(json.dumps(config, indent=2))
    logger.info("Wrote metadata to %s", paths.output_dir / "meta.json")

    # --- Build model + load checkpoint --------------------------------------
    model = build_model(args.architecture, pretrained=True)
    if not args.skip_pretrained:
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
                "ImageNet-initialised weights",
                args.architecture,
                paths.checkpoint_dir,
            )
        else:
            logger.info("Loading checkpoint: %s", ckpt_path)
            load_rsna_checkpoint(model, ckpt_path, device)
    model.to(device)

    # --- Build dataloaders --------------------------------------------------
    logger.info("Building source (RSNA) loaders from %s", paths.rsna_root)
    src_train, src_val = build_source_loader(
        paths.rsna_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        smoke_test=args.smoke_test,
        num_workers=args.num_workers,
    )
    logger.info("Building target (CQ500) loaders from %s", paths.cq500_root)
    tgt_train, tgt_eval = build_target_loader(
        paths.cq500_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        smoke_test=args.smoke_test,
        limit_slices_per_study=args.limit_slices_per_study,
        num_workers=args.num_workers,
    )

    # --- Configure trainer --------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    trainer = CORALTrainer(
        model=model,
        feature_layer_name=FEATURE_LAYERS[args.architecture],
        optimizer=optimizer,
        coral_weight=args.coral_weight,
        warmup_epochs=args.warmup_epochs,
        device=device,
    )

    # --- Train --------------------------------------------------------------
    effective_epochs = config["epochs"]
    logger.info("Starting CORAL training for %d epochs", effective_epochs)

    def _log_epoch(log):
        logger.info(
            "Epoch %d — cls=%.4f coral=%.4f total=%.4f",
            log.epoch,
            log.cls_loss,
            log.coral_loss,
            log.total_loss,
        )
        # Walltime-safe: write a checkpoint every epoch so a PBS kill
        # still leaves us with the latest completed epoch on disk.
        ckpt_path = paths.output_dir / f"coral_epoch{log.epoch:02d}.pth"
        torch.save(trainer.state_dict(), ckpt_path)
        logger.info("Saved epoch checkpoint: %s", ckpt_path)

    history = trainer.train(
        source_loader=src_train,
        target_loader=tgt_train,
        epochs=effective_epochs,
        progress_cb=_log_epoch,
    )

    # --- Evaluate -----------------------------------------------------------
    # RSNA source eval stays per-slice (labels are per-slice in RSNA).
    # CQ500 target eval uses study-level max-aggregation (matches Ch6 protocol).
    logger.info("Evaluating on RSNA val (slice-level)")
    rsna_metrics = trainer.evaluate(src_val, compute_auroc=True)
    logger.info("RSNA val: %s", rsna_metrics)

    logger.info("Building CQ500 study-level eval loader (all slices)")
    cq500_eval_loader, cq500_study_names = build_cq500_study_level_eval_loader(
        paths.cq500_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )
    logger.info(
        "CQ500: %d slices across %d studies",
        len(cq500_study_names),
        len(set(cq500_study_names)),
    )
    cq500_metrics = evaluate_study_level(
        model=model,
        loader=cq500_eval_loader,
        study_names=cq500_study_names,
        device=device,
    )
    logger.info("CQ500 study-level eval: %s", cq500_metrics)

    # --- Write artefacts ----------------------------------------------------
    (paths.output_dir / "coral_history.json").write_text(
        json.dumps([log.__dict__ for log in history], indent=2)
    )
    (paths.output_dir / "coral_metrics.json").write_text(
        json.dumps({"rsna_val": rsna_metrics, "cq500_eval": cq500_metrics}, indent=2)
    )
    torch.save(trainer.state_dict(), paths.output_dir / "coral_final.pth")
    logger.info("Artefacts written to %s", paths.output_dir)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
