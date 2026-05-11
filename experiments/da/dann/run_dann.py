"""DANN training entrypoint (platform-agnostic).

Runs identically on Kaggle, CHPC Lengau, or local CPU/GPU.  Platform is
auto-detected via :func:`stroke_engine.ml.platform.detect_platform`; paths
and GPU discovery are handled by the platform module.

Usage::

    # Local smoke test (CPU, 2 epochs, tiny subset):
    python -m experiments.da.dann.run_dann \\
        --smoke-test --architecture resnet50 --output-name dann_smoke

    # Kaggle GPU full run:
    python -m experiments.da.dann.run_dann \\
        --architecture densenet121 --epochs 10 \\
        --batch-size 32 --lambda-max 1.0 --warmup-epochs 2

    # CHPC PBS GPU job (invoked from pbs/dann.pbs):
    python -m experiments.da.dann.run_dann \\
        --architecture efficientnet_b3 --epochs 15 \\
        --output-name dann_effb3_v1

Output directory contains::

    meta.json              — run metadata (git SHA, platform, config, paths)
    dann_config.json       — effective hyperparameters
    dann_history.json      — per-epoch cls/domain/total losses + domain_acc
    dann_final.pth         — trained model + domain_classifier state_dict
    dann_metrics.json      — final AUROC on RSNA val + CQ500 eval

§6.6 Phase C (DANN) of the research roadmap.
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

# Add project root to sys.path so ``experiments.ml_training`` is importable
# from arbitrary working directories (Kaggle, CHPC).
_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Reuse loaders, model builders, and utilities from the CORAL entrypoint —
# DANN and CORAL share the same backbone catalogue and data pipeline.
from experiments.da.coral.run_coral import (  # noqa: E402
    ARCHITECTURES,
    CHECKPOINT_PATTERNS,
    FEATURE_LAYERS,
    build_cq500_study_level_eval_loader,
    build_model,
    build_source_loader,
    build_target_loader,
    load_rsna_checkpoint,
    resolve_device,
)
from stroke_engine.ml.da.dann import DANNTrainer, DomainClassifier  # noqa: E402
from stroke_engine.ml.da.eval_utils import evaluate_study_level  # noqa: E402
from stroke_engine.ml.platform import (  # noqa: E402
    detect_platform,
    find_file,
    resolve_paths,
    run_metadata,
    seed_everything,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DomainClassifier factory
# ---------------------------------------------------------------------------

# Width of the penultimate feature layer for each architecture.
# DenseNet-121: features block -> 1024 channels (global-avg-pooled -> 1024-d).
# ResNet-50:    avgpool output -> 2048-d (after GAP).
# EfficientNet-B3: avgpool output -> 1536-d.
FEATURE_DIMS: dict[str, int] = {
    "densenet121": 1024,
    "resnet50": 2048,
    "efficientnet_b3": 1536,
}


def build_domain_classifier(
    architecture: str,
    hidden_dim: int = 256,
    dropout: float = 0.5,
) -> DomainClassifier:
    """Build a :class:`DomainClassifier` sized for the given architecture."""
    in_features = FEATURE_DIMS[architecture]
    return DomainClassifier(
        in_features=in_features,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )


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
        default="dann_default",
        help="Subdirectory under platform output_dir for artefacts.",
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--lambda-max",
        type=float,
        default=1.0,
        help="Maximum lambda after the Ganin schedule ramp (default 1.0).",
    )
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument(
        "--domain-hidden-dim",
        type=int,
        default=256,
        help="Hidden dimension of the domain classifier MLP (default 256).",
    )
    p.add_argument(
        "--domain-dropout",
        type=float,
        default=0.5,
        help="Dropout probability in the domain classifier (default 0.5).",
    )
    p.add_argument(
        "--gamma",
        type=float,
        default=10.0,
        help="Steepness of the Ganin lambda schedule (default 10.0).",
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
        "find_file() in the platform's checkpoint_dir.",
    )
    p.add_argument(
        "--skip-pretrained",
        action="store_true",
        help="Do not load any RSNA checkpoint (start from ImageNet init).",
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
        help="Tiny subsets, 1-2 epochs — for validating the pipeline.",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="'cuda', 'cpu', or 'auto' (cuda if available).",
    )
    return p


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
    effective_epochs = args.epochs if not args.smoke_test else min(args.epochs, 2)
    config: dict[str, Any] = {
        "architecture": args.architecture,
        "epochs": effective_epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "lr": args.lr,
        "lambda_max": args.lambda_max,
        "gamma": args.gamma,
        "warmup_epochs": args.warmup_epochs,
        "domain_hidden_dim": args.domain_hidden_dim,
        "domain_dropout": args.domain_dropout,
        "limit_slices_per_study": args.limit_slices_per_study,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "skip_pretrained": args.skip_pretrained,
    }
    meta = run_metadata(
        experiment=f"dann_{args.architecture}",
        platform=resolved_platform,
        config=config,
        paths=paths,
        seed=args.seed,
    )
    meta.to_json(paths.output_dir / "meta.json")
    (paths.output_dir / "dann_config.json").write_text(json.dumps(config, indent=2))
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

    # --- Build domain classifier --------------------------------------------
    domain_classifier = build_domain_classifier(
        args.architecture,
        hidden_dim=args.domain_hidden_dim,
        dropout=args.domain_dropout,
    )
    domain_classifier.to(device)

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
    # Optimise backbone + domain classifier together.
    all_params: list[nn.Parameter] = list(model.parameters()) + list(domain_classifier.parameters())
    optimizer = torch.optim.Adam(all_params, lr=args.lr)

    trainer = DANNTrainer(
        model=model,
        feature_layer_name=FEATURE_LAYERS[args.architecture],
        domain_classifier=domain_classifier,
        optimizer=optimizer,
        lambda_max=args.lambda_max,
        gamma=args.gamma,
        warmup_epochs=args.warmup_epochs,
        device=device,
    )

    # --- Train --------------------------------------------------------------
    logger.info("Starting DANN training for %d epochs", effective_epochs)

    def _log_epoch(log):
        logger.info(
            "Epoch %d — cls=%.4f domain=%.4f total=%.4f domain_acc=%.3f lambda=%.4f",
            log.epoch,
            log.cls_loss,
            log.domain_loss,
            log.total_loss,
            log.domain_acc,
            log.lambda_value,
        )
        ckpt_path = paths.output_dir / f"dann_epoch{log.epoch:02d}.pth"
        torch.save(trainer.state_dict(), ckpt_path)
        logger.info("Saved epoch checkpoint: %s", ckpt_path)

    history = trainer.train(
        source_loader=src_train,
        target_loader=tgt_train,
        epochs=effective_epochs,
        progress_cb=_log_epoch,
    )

    # --- Evaluate -----------------------------------------------------------
    # RSNA eval slice-level (per-slice labels); CQ500 eval study-level (matches Ch6).
    logger.info("Evaluating RSNA val (slice-level)")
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
    (paths.output_dir / "dann_history.json").write_text(
        json.dumps([log.__dict__ for log in history], indent=2)
    )
    (paths.output_dir / "dann_metrics.json").write_text(
        json.dumps({"rsna_val": rsna_metrics, "cq500_eval": cq500_metrics}, indent=2)
    )
    torch.save(trainer.state_dict(), paths.output_dir / "dann_final.pth")
    logger.info("Artefacts written to %s", paths.output_dir)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
