"""SHOT training entrypoint (platform-agnostic).

Runs identically on Kaggle, CHPC Lengau, or local CPU/GPU.  Platform is
auto-detected via :func:`stroke_engine.ml.platform.detect_platform`; paths
and GPU discovery are handled by the platform module.

SHOT (Source Hypothesis Transfer, Liang et al. ICML 2020) is **source-free**:
it adapts a pre-trained model to the target domain using only the target
data and the frozen source checkpoint.  No source (RSNA) data is accessed
during adaptation.  This is the key property that matters for POPIA-compliant
deployment: a hospital in Gauteng can run SHOT using only its own unlabelled
CT scans and a checkpoint downloaded from a public repository.

``--skip-pretrained`` is explicitly rejected: SHOT without a source model is
undefined (it relies on the pre-trained classifier head as a fixed hypothesis).

Usage::

    # Local smoke test (CPU, 2 epochs):
    python -m experiments.da.shot.run_shot \\
        --smoke-test --architecture resnet50 --output-name shot_smoke

    # Kaggle GPU full run:
    python -m experiments.da.shot.run_shot \\
        --architecture densenet121 --epochs 10 \\
        --batch-size 32 --pseudo-weight 0.3 --im-weight 1.0

    # CHPC PBS GPU job (invoked from pbs/shot.pbs):
    python -m experiments.da.shot.run_shot \\
        --architecture efficientnet_b3 --epochs 15 \\
        --output-name shot_effb3_v1

Output directory contains::

    meta.json              -- run metadata (git SHA, platform, config, paths)
    shot_config.json       -- effective hyperparameters
    shot_history.json      -- per-epoch IM/pseudo/total losses
    shot_final.pth         -- adapted model + trainer state_dict
    shot_metrics.json      -- final AUROC on RSNA val (forgetting check) + CQ500

§6.6 Phase C (SHOT) of the research roadmap.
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

# Add project root to sys.path so ``experiments.ml_training`` is importable
# from arbitrary working directories (Kaggle, CHPC).
_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Reuse loaders, model builders, and utilities from the CORAL entrypoint.
# SHOT shares the same backbone catalogue and data pipeline; the difference
# is that only the target loader is used for training.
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
from stroke_engine.ml.da.eval_utils import evaluate_study_level  # noqa: E402
from stroke_engine.ml.da.shot import SHOTTrainer  # noqa: E402
from stroke_engine.ml.platform import (  # noqa: E402
    detect_platform,
    find_file,
    resolve_paths,
    run_metadata,
    seed_everything,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classifier head names per architecture
# ---------------------------------------------------------------------------

# The name of the final linear classifier layer that SHOT must freeze.
# The MultiWindow* wrappers in experiments/ml_training/models.py all wrap the
# torchvision model as `self.backbone`, so the classifier lives under
# backbone.<name>.
CLASSIFIER_HEAD_NAMES: dict[str, str] = {
    "resnet50": "backbone.fc",
    "densenet121": "backbone.classifier",
    "efficientnet_b3": "backbone.classifier",
}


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
        default="shot_default",
        help="Subdirectory under platform output_dir for artefacts.",
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--im-weight",
        type=float,
        default=1.0,
        help="Weight for the information maximisation loss (default 1.0).",
    )
    p.add_argument(
        "--pseudo-weight",
        type=float,
        default=0.3,
        help="Weight for the pseudo-label cross-entropy loss (default 0.3, " "Liang 2020 default).",
    )
    p.add_argument(
        "--refresh-pseudo-every",
        type=int,
        default=1,
        help="Recompute pseudo-labels every N epochs (default 1 = every epoch).",
    )
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Train with IM-only (no pseudo-label CE) for this many epochs "
        "before enabling the pseudo-label branch.",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default 0). Use 4-8 on CHPC to "
        "avoid DICOM I/O being the throughput bottleneck.",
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
        help="[DISABLED] SHOT requires a source checkpoint and will error if "
        "this flag is set.  It is provided only so the arg parser does not "
        "reject the flag; the main() function raises immediately.",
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


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)

    # SHOT requires a source checkpoint — reject explicitly.
    if args.skip_pretrained:
        logger.error(
            "--skip-pretrained is not allowed for SHOT.  SHOT adapts the "
            "feature extractor of a pre-trained source model while keeping the "
            "classifier head frozen.  Without a source checkpoint the method "
            "is undefined.  Provide a checkpoint via --checkpoint or ensure "
            "one is discoverable in the platform checkpoint directory."
        )
        return 1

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
        "im_weight": args.im_weight,
        "pseudo_weight": args.pseudo_weight,
        "refresh_pseudo_every": args.refresh_pseudo_every,
        "warmup_epochs": args.warmup_epochs,
        "limit_slices_per_study": args.limit_slices_per_study,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "skip_pretrained": False,
    }
    meta = run_metadata(
        experiment=f"shot_{args.architecture}",
        platform=resolved_platform,
        config=config,
        paths=paths,
        seed=args.seed,
    )
    meta.to_json(paths.output_dir / "meta.json")
    (paths.output_dir / "shot_config.json").write_text(json.dumps(config, indent=2))
    logger.info("Wrote metadata to %s", paths.output_dir / "meta.json")

    # --- Build model + load checkpoint --------------------------------------
    # SHOT requires a pre-trained source model.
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
            "No RSNA checkpoint found for %s under %s.  Proceeding from "
            "ImageNet-initialised weights.  SHOT results without a source "
            "checkpoint will not be meaningful for the thesis.",
            args.architecture,
            paths.checkpoint_dir,
        )
    else:
        logger.info("Loading source checkpoint: %s", ckpt_path)
        load_rsna_checkpoint(model, ckpt_path, device)
    model.to(device)

    # --- Build target loader only (SHOT is source-free) ---------------------
    # RSNA val loader is built for source-forgetting evaluation only, NOT
    # used during training.
    logger.info("Building target (CQ500) loader from %s", paths.cq500_root)
    tgt_train, tgt_eval = build_target_loader(
        paths.cq500_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        smoke_test=args.smoke_test,
        limit_slices_per_study=args.limit_slices_per_study,
        num_workers=args.num_workers,
    )
    logger.info("Building RSNA val loader for forgetting check from %s", paths.rsna_root)
    _, src_val = build_source_loader(
        paths.rsna_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        smoke_test=args.smoke_test,
        num_workers=args.num_workers,
    )

    # --- Configure trainer --------------------------------------------------
    # Only the feature extractor parameters (requires_grad=True after the head
    # is frozen inside SHOTTrainer.__init__) should receive gradient updates.
    # We pass all parameters to the optimizer; SHOTTrainer freezes the head
    # at construction, so PyTorch will simply skip frozen params.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    trainer = SHOTTrainer(
        model=model,
        feature_layer_name=FEATURE_LAYERS[args.architecture],
        classifier_head_name=CLASSIFIER_HEAD_NAMES[args.architecture],
        optimizer=optimizer,
        im_weight=args.im_weight,
        pseudo_weight=args.pseudo_weight,
        refresh_pseudo_every=args.refresh_pseudo_every,
        warmup_epochs=args.warmup_epochs,
        device=device,
    )

    # --- Train (target only) ------------------------------------------------
    logger.info("Starting SHOT adaptation for %d epochs (source-free)", effective_epochs)

    def _log_epoch(log):
        logger.info(
            "Epoch %d — IM=%.4f (ent=%.4f div=%.4f) pseudo=%.4f total=%.4f",
            log.epoch,
            log.im_loss,
            log.ent_loss,
            log.div_loss,
            log.pseudo_loss,
            log.total_loss,
        )
        ckpt_path = paths.output_dir / f"shot_epoch{log.epoch:02d}.pth"
        torch.save(trainer.state_dict(), ckpt_path)
        logger.info("Saved epoch checkpoint: %s", ckpt_path)

    history = trainer.train(
        target_loader=tgt_train,
        epochs=effective_epochs,
        progress_cb=_log_epoch,
    )

    # --- Evaluate -----------------------------------------------------------
    # RSNA source eval stays slice-level (labels are per-slice). CQ500 eval
    # uses study-level max-aggregation (matches Ch6 external-validation).
    logger.info("Evaluating RSNA val (forgetting check, slice-level)")
    rsna_metrics = trainer.evaluate(src_val, compute_auroc=True)
    logger.info("RSNA val (forgetting check): %s", rsna_metrics)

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
    (paths.output_dir / "shot_history.json").write_text(
        json.dumps([log.__dict__ for log in history], indent=2)
    )
    (paths.output_dir / "shot_metrics.json").write_text(
        json.dumps(
            {"rsna_val_forgetting_check": rsna_metrics, "cq500_eval": cq500_metrics}, indent=2
        )
    )
    torch.save(trainer.state_dict(), paths.output_dir / "shot_final.pth")
    logger.info("Artefacts written to %s", paths.output_dir)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
