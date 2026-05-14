"""Re-evaluate saved DA checkpoints on CQ500 using the study-level protocol.

The DA trainers' built-in :meth:`evaluate` computes slice-level AUROC with the
study's "any ICH" label broadcast to every slice. That protocol disagrees with
the Ch6 external-validation notebook (which aggregates per study via ``max``
before AUROC) by ~10 percentage points on CQ500 because the study-level label
is noisy at slice granularity.

This script re-scores a saved checkpoint against the Ch6 protocol without any
re-training, using :func:`stroke_engine.ml.da.eval_utils.evaluate_study_level`.

Usage (examples)::

    python -m experiments.da.reevaluate_cq500 \\
        --platform chpc --architecture densenet121 \\
        --checkpoint /mnt/lustre/users/jkruger2/code/stroke-decision-engine/cotta_densenet121_lengau_v1/cotta_final.pth \\
        --output /mnt/lustre/users/jkruger2/code/stroke-decision-engine/cotta_densenet121_lengau_v1/cq500_study_level.json

    python -m experiments.da.reevaluate_cq500 \\
        --platform local --architecture densenet121 \\
        --checkpoint experiments/da/_lengau_outputs/cotta_densenet121_lengau_v1/cotta_final.pth \\
        --output experiments/da/_lengau_outputs/cotta_densenet121_lengau_v1/cq500_study_level.json

If ``--checkpoint`` is omitted, the script re-scores the RSNA baseline
(best_densenet121_ich.pth found via find_file) to establish the new baseline.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from stroke_engine.ml.da.datasets import CQ500SliceDataset  # noqa: E402
from stroke_engine.ml.da.eval_utils import evaluate_study_level  # noqa: E402
from stroke_engine.ml.platform import (  # noqa: E402
    detect_platform,
    find_file,
    resolve_paths,
)

logger = logging.getLogger(__name__)


ARCHITECTURES = ("densenet121", "resnet50", "efficientnet_b3")


def build_model(arch: str) -> torch.nn.Module:
    from experiments.ml_training.models import (  # noqa: PLC0415
        MultiWindowDenseNet121,
        MultiWindowEfficientNetB3,
        MultiWindowResNet50,
    )

    if arch == "densenet121":
        return MultiWindowDenseNet121(num_classes=6, pretrained=False)
    if arch == "resnet50":
        return MultiWindowResNet50(num_classes=6, pretrained=False)
    if arch == "efficientnet_b3":
        return MultiWindowEfficientNetB3(num_classes=6, pretrained=False)
    raise ValueError(f"Unknown architecture: {arch!r}")


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> None:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.info(
            "load_state_dict: %d missing, %d unexpected keys", len(missing), len(unexpected)
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--platform", choices=["auto", "local", "kaggle", "chpc"], default="auto")
    p.add_argument("--architecture", choices=ARCHITECTURES, default="densenet121")
    p.add_argument(
        "--checkpoint",
        default=None,
        type=Path,
        help="Path to a trained .pth; if omitted, auto-discover the RSNA baseline.",
    )
    p.add_argument(
        "--output",
        default=None,
        type=Path,
        help="Path to write the JSON metrics. Defaults to <checkpoint-dir>/cq500_study_level.json.",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument(
        "--limit-slices-per-study",
        type=int,
        default=None,
        help="If set, cap slices per study (for parity with the DA training run). "
        "None = use all slices, matching the Ch6 notebook.",
    )
    p.add_argument("--device", default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_arg_parser().parse_args(argv)

    platform = None if args.platform == "auto" else args.platform
    resolved = platform or detect_platform()
    logger.info("Platform: %s", resolved)
    paths = resolve_paths(platform=platform, experiment_name="reevaluate_cq500")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info("Device: %s", device)

    # --- Resolve checkpoint
    ckpt_path: Path | None = args.checkpoint
    if ckpt_path is None:
        found = find_file(paths.checkpoint_dir, f"best_{args.architecture}_ich.pth", required=False)
        if found is None:
            raise SystemExit(
                f"No --checkpoint given and no best_{args.architecture}_ich.pth found "
                f"under {paths.checkpoint_dir}"
            )
        ckpt_path = Path(found)
    logger.info("Using checkpoint: %s", ckpt_path)

    # --- Build model + load
    model = build_model(args.architecture).to(device)
    load_checkpoint(model, ckpt_path, device)

    # --- Build CQ500 loader (shuffle=False is required for study_names alignment)
    ds: Any = CQ500SliceDataset(
        root=paths.cq500_root,
        image_size=args.image_size,
        return_label=True,
        limit_slices_per_study=args.limit_slices_per_study,
    )
    logger.info(
        "CQ500 dataset: %d slices across %d studies",
        len(ds),
        len(set(ds.study_names)),
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.num_workers > 0,
    )

    # --- Run study-level evaluator
    metrics = evaluate_study_level(
        model=model,
        loader=loader,
        study_names=ds.study_names,
        device=device,
    )
    metrics["checkpoint"] = str(ckpt_path)
    metrics["architecture"] = args.architecture
    metrics["protocol"] = "study_level_max_aggregation"
    metrics["limit_slices_per_study"] = args.limit_slices_per_study

    logger.info("CQ500 study-level metrics: %s", json.dumps(metrics, indent=2))

    # --- Write output
    if args.output is None:
        output_path = ckpt_path.parent / "cq500_study_level.json"
    else:
        output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2))
    logger.info("Metrics written to %s", output_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
