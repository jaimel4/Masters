"""TENT evaluation entrypoint (platform-agnostic).

Runs identically on Kaggle, CHPC Lengau, or local CPU/GPU.  Platform is
auto-detected via :func:`stroke_engine.ml.platform.detect_platform`; paths
and GPU discovery are handled by the platform module.

TENT (Wang et al., ICLR 2021) is **fully test-time**: adaptation happens
in a single forward-backward pass per batch during inference.  No source
(RSNA) data is accessed.  Because TENT adapts online, this script records
AUROC as it evolves batch-by-batch through the CQ500 target stream, giving a
learning curve rather than a single before/after comparison.

``--skip-pretrained`` is explicitly rejected: TENT adapts a pre-trained
model's BN/GN affine parameters.  Without a source checkpoint the adapted
state is meaningless.

Evaluation protocol:
    1. Load source checkpoint and baseline RSNA-val AUROC (forgetting check).
    2. Adapt the model online through the CQ500 stream, recording per-batch
       entropy in ``tent_stream.json``.
    3. Evaluate on CQ500 eval set before and after adaptation.
    4. Re-evaluate on RSNA val to check for catastrophic forgetting.
    5. Save adapted BN/GN state to ``tent_final.pth``.

Usage::

    # Local smoke test (CPU, tiny subsets):
    python -m experiments.da.tent.run_tent \\
        --smoke-test --architecture resnet50 --output-name tent_smoke

    # Kaggle GPU full run:
    python -m experiments.da.tent.run_tent \\
        --architecture densenet121 --steps-per-batch 1 --lr 1e-3

    # CHPC PBS GPU job (invoked from pbs/tent.pbs):
    python -m experiments.da.tent.run_tent \\
        --architecture densenet121 --output-name tent_densenet_v1

Output directory contains::

    meta.json             -- run metadata (git SHA, platform, config, paths)
    tent_config.json      -- effective hyperparameters
    tent_stream.json      -- per-batch entropy / loss log
    tent_metrics.json     -- AUROCs: rsna_val_before, cq500_before,
                             cq500_after, rsna_val_after (forgetting check)
    tent_final.pth        -- adapted BN/GN adapter state_dict

§6.6 Phase D (TENT) of the research roadmap.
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

# Reuse loaders, model builders, and utilities from the CORAL entrypoint.
# TENT shares the same backbone catalogue and data pipeline.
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
from stroke_engine.ml.da.eval_utils import evaluate_study_level  # noqa: E402
from stroke_engine.ml.da.tent import (  # noqa: E402
    TENTAdapter,
    configure_model_for_tent,
)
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
        default="tent_default",
        help="Subdirectory under platform output_dir for artefacts.",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate for BN/GN affine params (Wang 2021 default 1e-3).",
    )
    p.add_argument(
        "--steps-per-batch",
        type=int,
        default=1,
        help="Gradient updates per test batch.  Wang (2021) uses 1; " ">1 is extended TENT.",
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
        help="[DISABLED] TENT requires a source checkpoint and will error if "
        "this flag is set.  Provided only so the arg parser does not reject "
        "the flag; main() raises immediately.",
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

    # TENT requires a source checkpoint -- reject explicitly.
    if args.skip_pretrained:
        logger.error(
            "--skip-pretrained is not allowed for TENT.  TENT adapts the "
            "BatchNorm/GroupNorm affine parameters of a pre-trained source "
            "model.  Without a source checkpoint the adapted state has no "
            "meaning.  Provide a checkpoint via --checkpoint or ensure one "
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

    config: dict[str, Any] = {
        "architecture": args.architecture,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "lr": args.lr,
        "steps_per_batch": args.steps_per_batch,
        "limit_slices_per_study": args.limit_slices_per_study,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "skip_pretrained": False,
    }
    meta = run_metadata(
        experiment=f"tent_{args.architecture}",
        platform=resolved_platform,
        config=config,
        paths=paths,
        seed=args.seed,
    )
    meta.to_json(paths.output_dir / "meta.json")
    (paths.output_dir / "tent_config.json").write_text(json.dumps(config, indent=2))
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
            "ImageNet-initialised weights.  TENT results without a source "
            "checkpoint will not be meaningful for the thesis.",
            args.architecture,
            paths.checkpoint_dir,
        )
    else:
        logger.info("Loading source checkpoint: %s", ckpt_path)
        load_rsna_checkpoint(model, ckpt_path, device)
    model.to(device)

    # --- Build target loader (CQ500) + RSNA val loader -------------------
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

    # --- Baseline evaluation (before any TENT adaptation) ----------------
    # We need the model in a clean eval state for this.  Configure for TENT
    # after the baseline.
    logger.info("Computing baseline metrics (before TENT)...")

    # Temporarily eval the model for the baseline pass.
    model.eval()

    def _quick_eval(m: torch.nn.Module, loader: Any) -> dict[str, float]:
        """Simple evaluation without TENT adaptation."""
        import numpy as np

        m.eval()
        all_logits = []
        all_labels = []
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
                all_logits.append(torch.sigmoid(logits).cpu().numpy())
                all_labels.append(lbls.cpu().numpy())
        result: dict[str, float] = {"loss": total_loss / max(n_b, 1)}
        if all_logits:
            try:
                from sklearn.metrics import roc_auc_score

                probs = np.concatenate(all_logits, axis=0)
                labs = np.concatenate(all_labels, axis=0)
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
    # CQ500 pre-adapt eval: study-level max-agg (matches Ch6)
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

    # --- Configure TENT adapter ------------------------------------------
    bn_params = configure_model_for_tent(model)
    optimizer = torch.optim.Adam(bn_params, lr=args.lr, betas=(0.9, 0.999))
    adapter = TENTAdapter(
        model=model,
        optimizer=optimizer,
        steps_per_batch=args.steps_per_batch,
        device=device,
    )

    # --- Online TENT adaptation over CQ500 stream ------------------------
    logger.info(
        "Starting TENT online adaptation (steps_per_batch=%d, lr=%.1e)",
        args.steps_per_batch,
        args.lr,
    )
    for i, batch in enumerate(tgt_adapt):
        _, log = adapter.adapt(batch)
        if (i + 1) % 10 == 0 or i == 0:
            logger.info(
                "Batch %4d | H_before=%.4f H_after=%.4f",
                i + 1,
                log.initial_entropy,
                log.batch_entropy,
            )

    logger.info(
        "Adaptation complete.  Stream mean entropy: before=%.4f, after=%.4f  " "(over %d batches)",
        adapter.stream_log.mean_entropy_before,
        adapter.stream_log.mean_entropy_after,
        adapter.stream_log.total_batches,
    )

    # --- Post-adaptation evaluation --------------------------------------
    logger.info("Evaluating after TENT adaptation...")
    cq500_after = evaluate_study_level(
        model=model,
        loader=cq500_eval_loader,
        study_names=cq500_study_names,
        device=device,
    )
    rsna_after = adapter.evaluate(src_val, compute_auroc=True)
    logger.info("Post-TENT CQ500 (study-level): %s", cq500_after)
    logger.info("Post-TENT RSNA val (forgetting check, slice-level): %s", rsna_after)

    # --- Write artefacts --------------------------------------------------
    stream_json = [asdict(s) for s in adapter.stream_log.step_logs]
    (paths.output_dir / "tent_stream.json").write_text(json.dumps(stream_json, indent=2))
    (paths.output_dir / "tent_metrics.json").write_text(
        json.dumps(
            {
                "rsna_val_before": rsna_before,
                "cq500_before": cq500_before,
                "cq500_after": cq500_after,
                "rsna_val_after_forgetting_check": rsna_after,
                "stream_mean_entropy_before": adapter.stream_log.mean_entropy_before,
                "stream_mean_entropy_after": adapter.stream_log.mean_entropy_after,
                "total_batches_adapted": adapter.stream_log.total_batches,
            },
            indent=2,
        )
    )
    torch.save(adapter.state_dict(), paths.output_dir / "tent_final.pth")
    logger.info("Artefacts written to %s", paths.output_dir)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
