"""CoTTA evaluation entrypoint (platform-agnostic).

Runs identically on Kaggle, CHPC Lengau, or local CPU/GPU.  Platform is
auto-detected via :func:`stroke_engine.ml.platform.detect_platform`; paths
and GPU discovery are handled by the platform module.

CoTTA (Wang et al., CVPR 2022) is a **continual test-time** adaptation method.
It simultaneously adapts to the current target distribution and prevents
catastrophic forgetting via stochastic restoration of a fraction of model
parameters to the pre-trained source snapshot each step.  This makes CoTTA
suitable for the South African telestroke deployment scenario where CT images
from multiple hospital scanners arrive sequentially (non-stationary shift).

Unlike TENT (which only adapts BN affine parameters), CoTTA updates ALL
student parameters.  Unlike SHOT/DANN/CORAL (which require source domain data
at adaptation time), CoTTA is fully test-time: only the pre-trained checkpoint
and the target-domain unlabelled stream are required.

``--skip-pretrained`` is explicitly rejected: CoTTA requires the source
snapshot (frozen reference for stochastic restoration) to be meaningful.

Evaluation protocol:
    1. Load source checkpoint.  Record baseline RSNA-val AUROC (forgetting
       check reference) and baseline CQ500 AUROC.
    2. Adapt the student online through the CQ500 stream.  Per-batch telemetry
       is recorded to ``cotta_stream.json``.
    3. Evaluate on CQ500 eval set after adaptation.
    4. Re-evaluate on RSNA val to check for catastrophic forgetting (the
       stochastic restoration mechanism should keep this close to baseline).
    5. Save full adapter state (student + teacher + source snapshot) to
       ``cotta_final.pth``.

Usage::

    # Local smoke test (CPU, tiny subsets):
    python -m experiments.da.cotta.run_cotta \\
        --smoke-test --architecture resnet50 --output-name cotta_smoke

    # Kaggle GPU full run:
    python -m experiments.da.cotta.run_cotta \\
        --architecture densenet121 --lr 1e-3 --restore-prob 0.01

    # CHPC PBS GPU job (invoked from pbs/cotta.pbs):
    python -m experiments.da.cotta.run_cotta \\
        --architecture densenet121 --output-name cotta_densenet_v1

Output directory contains::

    meta.json             -- run metadata (git SHA, platform, config, paths)
    cotta_config.json     -- effective hyperparameters
    cotta_stream.json     -- per-batch entropy / loss / restoration log
    cotta_metrics.json    -- AUROCs: rsna_val_before, cq500_before,
                             cq500_after, rsna_val_after (forgetting check)
    cotta_final.pth       -- full adapter state_dict (student, teacher, source)

§6.6 Phase E (CoTTA) of the research roadmap.
Research / education only — NOT for clinical use.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

# Add project root to sys.path so ``experiments.ml_training`` is importable
# from arbitrary working directories (Kaggle, CHPC).
_THIS = Path(__file__).resolve()
_PROJECT_ROOT = _THIS.parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Reuse model builders, data loaders, and utilities from the CORAL entrypoint.
from experiments.da.coral.run_coral import (  # noqa: E402
    ARCHITECTURES,
    CHECKPOINT_PATTERNS,
    build_cq500_study_level_eval_loader,
    build_model,
    build_source_loader,
    build_target_loader,
    load_rsna_checkpoint,
    resolve_device,
)
from stroke_engine.ml.da.cotta import CoTTAAdapter  # noqa: E402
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
        default="cotta_default",
        help="Subdirectory under platform output_dir for artefacts.",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of passes over the target stream (default: 1). "
        "CoTTA is online; each pass is one full iteration over the CQ500 loader.",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate for all student parameters (default: 1e-3).",
    )
    p.add_argument(
        "--restore-prob",
        type=float,
        default=0.01,
        help="Bernoulli probability for stochastic restoration each step "
        "(Wang 2022 default: 0.01).",
    )
    p.add_argument(
        "--ema-alpha",
        type=float,
        default=0.999,
        help="EMA decay coefficient for teacher update (Wang 2022 default: 0.999).",
    )
    p.add_argument(
        "--n-augmentations",
        type=int,
        default=32,
        help="Number of augmented teacher forward passes per batch "
        "(Wang 2022 default: 32; reduce for speed).",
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
        help="[DISABLED] CoTTA requires a source checkpoint for stochastic "
        "restoration and will error if this flag is set.  Provided only so "
        "the arg parser does not reject the flag; main() raises immediately.",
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
        help="Tiny subsets -- for validating the pipeline locally.",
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

    # CoTTA requires a source checkpoint for stochastic restoration.
    if args.skip_pretrained:
        logger.error(
            "--skip-pretrained is not allowed for CoTTA.  CoTTA's stochastic "
            "restoration mechanism requires a frozen source snapshot, which is "
            "derived from the pre-trained checkpoint.  Without it the student "
            "has no reference to restore toward, and catastrophic forgetting is "
            "uncontrolled.  Provide a checkpoint via --checkpoint or ensure one "
            "is discoverable in the platform checkpoint directory."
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

    epochs = min(args.epochs, 2) if args.smoke_test else args.epochs

    config: dict[str, Any] = {
        "architecture": args.architecture,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "lr": args.lr,
        "restore_prob": args.restore_prob,
        "ema_alpha": args.ema_alpha,
        "n_augmentations": args.n_augmentations,
        "limit_slices_per_study": args.limit_slices_per_study,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "skip_pretrained": False,
    }
    meta = run_metadata(
        experiment=f"cotta_{args.architecture}",
        platform=resolved_platform,
        config=config,
        paths=paths,
        seed=args.seed,
    )
    meta.to_json(paths.output_dir / "meta.json")
    (paths.output_dir / "cotta_config.json").write_text(json.dumps(config, indent=2))
    logger.info("Wrote metadata to %s", paths.output_dir / "meta.json")

    # --- Build model + load checkpoint ------------------------------------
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
            "ImageNet-initialised weights.  CoTTA results without a source "
            "checkpoint will not be meaningful for the thesis (stochastic "
            "restoration reverts to ImageNet weights rather than RSNA-trained "
            "weights, which is not the intended experimental setup).",
            args.architecture,
            paths.checkpoint_dir,
        )
    else:
        logger.info("Loading source checkpoint: %s", ckpt_path)
        load_rsna_checkpoint(model, ckpt_path, device)
    model.to(device)

    # --- Build loaders ---------------------------------------------------
    logger.info("Building target (CQ500) loader from %s", paths.cq500_root)
    tgt_adapt, tgt_eval = build_target_loader(
        paths.cq500_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        smoke_test=args.smoke_test,
        limit_slices_per_study=args.limit_slices_per_study,
        num_workers=args.num_workers,
    )
    logger.info("Building RSNA val loader from %s", paths.rsna_root)
    _, src_val = build_source_loader(
        paths.rsna_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        smoke_test=args.smoke_test,
        num_workers=args.num_workers,
    )

    # --- Baseline evaluation (before any CoTTA adaptation) ---------------
    logger.info("Computing baseline metrics (before CoTTA)...")
    model.eval()

    def _quick_eval(m: torch.nn.Module, loader: Any) -> dict[str, float]:
        import numpy as np

        m.eval()
        all_logits_list: list[Any] = []
        all_labels_list: list[Any] = []
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")
        total_loss = 0.0
        n_b = 0
        with torch.no_grad():
            for batch in loader:
                if not isinstance(batch, tuple | list) or len(batch) < 2:
                    continue
                imgs, lbls = batch[0], batch[1]
                imgs = imgs.to(device)
                lbls = lbls.to(device).float()
                logits = m(imgs)
                total_loss += float(loss_fn(logits, lbls).detach())
                n_b += 1
                all_logits_list.append(torch.sigmoid(logits).cpu().numpy())
                all_labels_list.append(lbls.cpu().numpy())
        result: dict[str, float] = {"loss": total_loss / max(n_b, 1)}
        if all_logits_list:
            try:
                from sklearn.metrics import roc_auc_score  # noqa: PLC0415

                probs = np.concatenate(all_logits_list, axis=0)
                labs = np.concatenate(all_labels_list, axis=0)
                aurocs = []
                for c in range(labs.shape[1]):
                    if len(np.unique(labs[:, c])) > 1:
                        aurocs.append(roc_auc_score(labs[:, c], probs[:, c]))
                if aurocs:
                    result["auroc_macro"] = float(np.mean(aurocs))
                if labs.shape[1] >= 6 and len(np.unique(labs[:, -1])) > 1:
                    result["auroc_any"] = float(roc_auc_score(labs[:, -1], probs[:, -1]))
            except ImportError:  # pragma: no cover
                pass
        return result

    rsna_before = _quick_eval(model, src_val)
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
    cq500_before = evaluate_study_level(
        model=model,
        loader=cq500_eval_loader,
        study_names=cq500_study_names,
        device=device,
    )
    logger.info("Baseline RSNA val: %s", rsna_before)
    logger.info("Baseline CQ500 (study-level): %s", cq500_before)

    # --- Build CoTTAAdapter ---------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    adapter = CoTTAAdapter(
        model=model,
        optimizer=optimizer,
        restore_prob=args.restore_prob,
        ema_alpha=args.ema_alpha,
        n_augmentations=args.n_augmentations,
        device=device,
    )

    # --- Online CoTTA adaptation over CQ500 stream ----------------------
    logger.info(
        "Starting CoTTA online adaptation "
        "(epochs=%d, restore_prob=%.3f, ema_alpha=%.4f, n_aug=%d, lr=%.1e)",
        epochs,
        args.restore_prob,
        args.ema_alpha,
        args.n_augmentations,
        args.lr,
    )

    total_batches = 0
    for epoch in range(epochs):
        for i, batch in enumerate(tgt_adapt):
            _, log = adapter.adapt(batch)
            total_batches += 1
            if total_batches % 10 == 0 or total_batches == 1:
                logger.info(
                    "Epoch %d | Batch %4d | H_teacher=%.4f H_student=%.4f "
                    "loss=%.4f restored=%.3f ema_drift=%.4f",
                    epoch + 1,
                    i + 1,
                    log.teacher_entropy,
                    log.student_entropy,
                    log.pseudo_label_loss,
                    log.fraction_restored,
                    log.ema_drift,
                )
        ckpt_path = paths.output_dir / f"cotta_epoch{epoch:02d}.pth"
        torch.save(adapter.state_dict(), ckpt_path)
        logger.info("Saved epoch checkpoint: %s", ckpt_path)

    logger.info(
        "Adaptation complete.  Stream stats: "
        "mean_teacher_H=%.4f  mean_student_H=%.4f  total_batches=%d",
        adapter.stream_log.mean_teacher_entropy,
        adapter.stream_log.mean_student_entropy,
        adapter.stream_log.total_batches,
    )

    # --- Post-adaptation evaluation -------------------------------------
    logger.info("Evaluating after CoTTA adaptation...")
    cq500_after = evaluate_study_level(
        model=model,
        loader=cq500_eval_loader,
        study_names=cq500_study_names,
        device=device,
    )
    rsna_after = adapter.evaluate(src_val, compute_auroc=True)
    logger.info("Post-CoTTA CQ500 (study-level):          %s", cq500_after)
    logger.info("Post-CoTTA RSNA val (forgetting check): %s", rsna_after)

    # --- Write artefacts ------------------------------------------------
    stream_json = [asdict(s) for s in adapter.stream_log.step_logs]
    (paths.output_dir / "cotta_stream.json").write_text(json.dumps(stream_json, indent=2))
    (paths.output_dir / "cotta_metrics.json").write_text(
        json.dumps(
            {
                "rsna_val_before": rsna_before,
                "cq500_before": cq500_before,
                "cq500_after": cq500_after,
                "rsna_val_after_forgetting_check": rsna_after,
                "stream_mean_teacher_entropy": adapter.stream_log.mean_teacher_entropy,
                "stream_mean_student_entropy": adapter.stream_log.mean_student_entropy,
                "total_batches_adapted": adapter.stream_log.total_batches,
            },
            indent=2,
        )
    )
    torch.save(adapter.state_dict(), paths.output_dir / "cotta_final.pth")
    logger.info("Artefacts written to %s", paths.output_dir)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
