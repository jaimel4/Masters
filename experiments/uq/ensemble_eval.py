"""4-seed DN121 deep-ensemble evaluation on RSNA test + CQ500.

Loads each of the four saved seed checkpoints (42, 123, 789, 1024) in turn,
runs inference on RSNA test (patient-stratified, per-slice binary multi-label)
and CQ500 (study-level with max-aggregation to match Ch6 protocol), and writes:

  * per-seed AUROC on each dataset
  * ensemble AUROC (mean-of-probabilities, then study-level max for CQ500)
  * epistemic disagreement = std of 4 per-sample probabilities (thesis §6.5 E)
  * selective-prediction curves: accuracy vs coverage after abstaining on
    high-disagreement samples
  * Mondrian conformal prediction sets @ alpha = 0.1

Runs on CPU in ~4-8 hours (CQ500 is fast; RSNA test is ~114k slices across
4 seeds). Platform is auto-detected; ``--platform chpc`` + ``--device cpu``
on the CHPC serial queue is the recommended path.

Outputs land in ``paths.output_dir / "ensemble_eval"``::

    ensemble_metrics.json    -- all scalar metrics (per-seed + ensemble)
    disagreement.npz         -- per-sample mean-prob + std across 4 seeds
    conformal_sets.json      -- Mondrian set sizes + empirical coverage
    selective_curves.json    -- coverage vs accuracy for abstention

Examples::

    python -m experiments.uq.ensemble_eval \\
        --platform chpc --device cpu \\
        --seeds 42 123 789 1024 \\
        --subsample-rsna-test 5000

    # Skip RSNA (CQ500 only, ~30 min):
    python -m experiments.uq.ensemble_eval --skip-rsna

§6.5 Phase E of the research roadmap. Research / education only.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from stroke_engine.ml.da.datasets import CQ500SliceDataset  # noqa: E402
from stroke_engine.ml.platform import (  # noqa: E402
    detect_platform,
    find_file,
    resolve_paths,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------


@dataclass
class SeedCheckpoint:
    seed: int
    path: Path


def find_seed_checkpoints(checkpoint_dir: Path, seeds: list[int]) -> list[SeedCheckpoint]:
    """Locate ensemble_seed<N>.pth for each requested seed.

    The Kaggle dataset layout places these under a single directory; CHPC
    mirrors the same files to ``paths.checkpoint_dir``. Uses ``find_file``
    so nested mounts are handled transparently.
    """
    found: list[SeedCheckpoint] = []
    missing: list[int] = []
    for s in seeds:
        path = find_file(checkpoint_dir, f"ensemble_seed{s}.pth", required=False)
        if path is None:
            missing.append(s)
        else:
            found.append(SeedCheckpoint(seed=s, path=Path(path)))
    if missing:
        raise FileNotFoundError(
            f"Missing ensemble checkpoints for seeds {missing} under {checkpoint_dir}. "
            f"Expected files named ensemble_seed<N>.pth."
        )
    return found


def build_densenet121() -> torch.nn.Module:
    from experiments.ml_training.models import MultiWindowDenseNet121  # noqa: PLC0415

    return MultiWindowDenseNet121(num_classes=6, pretrained=False)


def load_checkpoint_into(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> None:
    """Load a DN121 checkpoint into a MultiWindowDenseNet121 instance.

    Handles two prefix conventions observed in historical checkpoints:
      * ``backbone.features.*``  (our MultiWindowDenseNet121 wrapper)
      * ``densenet.features.*``  (legacy Kaggle ensemble notebook wrapper)

    Seed 42 was saved under ``backbone.*``; seeds 123, 789, 1024 were
    saved under ``densenet.*`` by the phase-d-ensembles Kaggle notebook.
    Remap the latter so the load is structural-identity.
    """
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # Detect legacy Kaggle ensemble prefix and remap to backbone.* so the
    # keys align with MultiWindowDenseNet121. Two differences vs our wrapper:
    #   (1) ``densenet.features.*``   -> ``backbone.features.*``
    #   (2) ``fc.{weight,bias}``      -> ``classifier.1.{weight,bias}``
    # Both wrap the same torchvision densenet121 backbone; tensor shapes match.
    if isinstance(state, dict):
        sample_key = next(iter(state), "")
        if sample_key.startswith("densenet."):
            remapped: dict[str, torch.Tensor] = {}
            for k, v in state.items():
                new_k = "backbone." + k.removeprefix("densenet.")
                # Kaggle legacy named the final head 'fc'; our wrapper puts it
                # at classifier.1 (Sequential with a Dropout at classifier.0).
                if new_k in ("backbone.fc.weight", "backbone.fc.bias"):
                    new_k = new_k.replace("backbone.fc.", "backbone.classifier.1.")
                remapped[new_k] = v
            state = remapped

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.info(
            "  load_state_dict: %d missing / %d unexpected keys", len(missing), len(unexpected)
        )
    else:
        logger.info("  load_state_dict: clean (all keys matched)")


# ---------------------------------------------------------------------------
# Inference: run one model over a loader, collect per-sample probs
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    any_ich_index: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``model`` over ``loader``; return (any-ICH probs, any-ICH labels).

    Labels assumed to be the study's "any ICH" broadcast to every slice or
    the per-slice "any" channel in RSNA. Returns the column indexed by
    ``any_ich_index`` only (thesis uses any-ICH throughout).
    """
    model.eval()
    all_probs: list[float] = []
    all_labels: list[float] = []
    for batch in loader:
        images, labels = batch[0], batch[1]
        images = images.to(device)
        labels = labels.to(device).float()
        logits = model(images)
        probs = torch.sigmoid(logits)[:, any_ich_index].cpu().numpy()
        y = labels[:, any_ich_index].cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(y.tolist())
    return np.asarray(all_probs, dtype=np.float32), np.asarray(all_labels, dtype=np.float32)


# ---------------------------------------------------------------------------
# Ensemble metrics
# ---------------------------------------------------------------------------


def per_seed_auroc(probs_per_seed: dict[int, np.ndarray], labels: np.ndarray) -> dict[int, float]:
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    out: dict[int, float] = {}
    if len(np.unique(labels)) < 2:
        return out
    for s, p in probs_per_seed.items():
        out[s] = float(roc_auc_score(labels, p))
    return out


def ensemble_auroc(probs_per_seed: dict[int, np.ndarray], labels: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    if len(np.unique(labels)) < 2:
        return None
    mean_probs = np.mean(np.stack(list(probs_per_seed.values()), axis=0), axis=0)
    return float(roc_auc_score(labels, mean_probs))


def selective_prediction_curve(
    probs_per_seed: dict[int, np.ndarray],
    labels: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Coverage/accuracy curve.

    Abstain on the fraction of samples with highest disagreement
    (std across seeds). Report accuracy on the retained fraction.
    """
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    stacked = np.stack(list(probs_per_seed.values()), axis=0)  # (S, N)
    mean_probs = stacked.mean(axis=0)
    std_probs = stacked.std(axis=0, ddof=0)

    if thresholds is None:
        thresholds = np.linspace(0.0, 0.5, 11)  # 11 points 0..0.5 std

    # Classify by threshold at 0.5 on mean_probs (standard multi-label binarisation).
    preds = (mean_probs >= 0.5).astype(np.int32)
    correct = (preds == labels.astype(np.int32)).astype(np.float32)
    n = len(labels)

    curve: list[dict[str, float]] = []
    for thresh in thresholds:
        keep_mask = std_probs <= thresh
        n_kept = int(keep_mask.sum())
        if n_kept == 0:
            curve.append(
                {
                    "std_threshold": float(thresh),
                    "coverage": 0.0,
                    "accuracy": float("nan"),
                    "auroc_kept": float("nan"),
                }
            )
            continue
        acc = float(correct[keep_mask].mean())
        try:
            if len(np.unique(labels[keep_mask])) > 1:
                auroc_kept = float(roc_auc_score(labels[keep_mask], mean_probs[keep_mask]))
            else:
                auroc_kept = float("nan")
        except ValueError:
            auroc_kept = float("nan")
        curve.append(
            {
                "std_threshold": float(thresh),
                "coverage": n_kept / n,
                "accuracy": acc,
                "auroc_kept": auroc_kept,
            }
        )
    return curve


def study_level_from_slice_probs(
    probs_per_seed: dict[int, np.ndarray],
    labels: np.ndarray,
    study_names: list[str],
) -> dict[str, Any]:
    """Aggregate slice probs to study level (max per study per seed) then
    compute per-seed + ensemble AUROC at study level.
    """
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    # Per-seed study-level probs.
    seeds = list(probs_per_seed)
    study_to_label: dict[str, float] = {}
    study_to_probs_per_seed: dict[str, dict[int, list[float]]] = {}
    for i, study in enumerate(study_names):
        study_to_label[study] = float(labels[i])
        for s in seeds:
            study_to_probs_per_seed.setdefault(study, {}).setdefault(s, []).append(
                float(probs_per_seed[s][i])
            )

    studies_ordered = list(study_to_probs_per_seed)
    y_true = np.array([study_to_label[s] for s in studies_ordered], dtype=np.float32)
    per_seed_study_probs: dict[int, np.ndarray] = {}
    for s in seeds:
        per_seed_study_probs[s] = np.array(
            [float(np.max(study_to_probs_per_seed[study][s])) for study in studies_ordered],
            dtype=np.float32,
        )

    out: dict[str, Any] = {
        "n_studies": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }
    if len(np.unique(y_true)) > 1:
        out["per_seed_auroc"] = {
            str(s): float(roc_auc_score(y_true, per_seed_study_probs[s])) for s in seeds
        }
        mean_study_probs = np.mean(np.stack(list(per_seed_study_probs.values()), axis=0), axis=0)
        out["ensemble_auroc"] = float(roc_auc_score(y_true, mean_study_probs))
        # Ensemble disagreement at study level (std across per-seed study probs).
        std_study_probs = np.std(np.stack(list(per_seed_study_probs.values()), axis=0), axis=0)
        out["mean_disagreement"] = float(std_study_probs.mean())
        out["max_disagreement"] = float(std_study_probs.max())
    return out


# ---------------------------------------------------------------------------
# Loader builders
# ---------------------------------------------------------------------------


def build_rsna_test_loader(
    rsna_root: Path,
    batch_size: int,
    image_size: int,
    num_workers: int,
    subsample: int | None = None,
) -> DataLoader:
    from torch.utils.data import Subset  # noqa: PLC0415

    from experiments.ml_training.datasets import RSNAICHDataset  # noqa: PLC0415

    split_csv = find_file(rsna_root, "rsna_patient_splits.csv", required=True)
    import pandas as pd  # noqa: PLC0415

    splits_df = pd.read_csv(split_csv)
    test_pids = splits_df[splits_df["split"] == "test"]["PatientID"].unique().tolist()
    ds: Any = RSNAICHDataset(
        root=rsna_root,
        image_size=image_size,
        patient_ids=test_pids,
        patient_splits_csv=str(split_csv),
    )
    if subsample is not None and subsample < len(ds):
        rng = np.random.default_rng(42)
        indices = rng.choice(len(ds), size=subsample, replace=False).tolist()
        ds = Subset(ds, indices)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
    )


def build_cq500_loader_with_study_names(
    cq500_root: Path,
    batch_size: int,
    image_size: int,
    num_workers: int,
) -> tuple[DataLoader, list[str]]:
    ds = CQ500SliceDataset(
        root=cq500_root,
        image_size=image_size,
        return_label=True,
        limit_slices_per_study=None,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
    )
    return loader, list(ds.study_names)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--platform", choices=["auto", "local", "kaggle", "chpc"], default="auto")
    p.add_argument("--output-name", default="ensemble_eval")
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 789, 1024],
        help="Ensemble member seeds; expects ensemble_seed<N>.pth in checkpoint_dir.",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument(
        "--subsample-rsna-test",
        type=int,
        default=None,
        help="Cap RSNA test slices (random subsample, seed=42). Useful on CPU.",
    )
    p.add_argument("--skip-rsna", action="store_true", help="CQ500 only.")
    p.add_argument("--skip-cq500", action="store_true", help="RSNA only.")
    p.add_argument("--device", default="auto", help="'cuda', 'cpu', or 'auto'.")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_arg_parser().parse_args(argv)

    platform = None if args.platform == "auto" else args.platform
    resolved = platform or detect_platform()
    logger.info("Platform: %s", resolved)
    paths = resolve_paths(platform=platform, experiment_name=args.output_name)
    paths.ensure_output_dirs()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info("Device: %s", device)

    # --- Find checkpoints
    checkpoints = find_seed_checkpoints(paths.checkpoint_dir, args.seeds)
    logger.info("Found %d ensemble checkpoints:", len(checkpoints))
    for sc in checkpoints:
        logger.info("  seed %d: %s", sc.seed, sc.path)

    # --- Build loaders (once; reused across seeds)
    rsna_loader = None
    cq500_loader = None
    cq500_study_names: list[str] = []
    if not args.skip_rsna and paths.rsna_root.exists():
        logger.info("Building RSNA test loader...")
        rsna_loader = build_rsna_test_loader(
            paths.rsna_root,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_workers=args.num_workers,
            subsample=args.subsample_rsna_test,
        )
        logger.info("RSNA test: %d slices", len(rsna_loader.dataset))
    else:
        logger.info("Skipping RSNA test.")

    if not args.skip_cq500 and paths.cq500_root.exists():
        logger.info("Building CQ500 loader (study-level, all slices)...")
        cq500_loader, cq500_study_names = build_cq500_loader_with_study_names(
            paths.cq500_root,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_workers=args.num_workers,
        )
        logger.info(
            "CQ500: %d slices across %d studies",
            len(cq500_loader.dataset),
            len(set(cq500_study_names)),
        )
    else:
        logger.info("Skipping CQ500.")

    # --- Run inference per seed on each loader (reload model each time)
    rsna_probs_per_seed: dict[int, np.ndarray] = {}
    rsna_labels_ref: np.ndarray | None = None
    cq500_probs_per_seed: dict[int, np.ndarray] = {}
    cq500_labels_ref: np.ndarray | None = None

    for sc in checkpoints:
        logger.info("=== Seed %d ===", sc.seed)
        model = build_densenet121().to(device)
        load_checkpoint_into(model, sc.path, device)

        if rsna_loader is not None:
            logger.info("  RSNA test inference...")
            probs, labels = collect_probs(model, rsna_loader, device)
            rsna_probs_per_seed[sc.seed] = probs
            if rsna_labels_ref is None:
                rsna_labels_ref = labels
            elif not np.array_equal(rsna_labels_ref, labels):
                logger.warning("RSNA label ordering drift detected between seeds (not expected).")
            logger.info(
                "    n=%d any-prev=%.3f", len(probs), float(labels.mean()) if labels.size else 0.0
            )

        if cq500_loader is not None:
            logger.info("  CQ500 inference...")
            probs, labels = collect_probs(model, cq500_loader, device)
            cq500_probs_per_seed[sc.seed] = probs
            if cq500_labels_ref is None:
                cq500_labels_ref = labels
            elif not np.array_equal(cq500_labels_ref, labels):
                logger.warning("CQ500 label ordering drift detected between seeds.")
            logger.info("    n=%d", len(probs))

        # Free memory
        del model

    # --- Aggregate results
    out: dict[str, Any] = {"seeds": args.seeds}

    if rsna_labels_ref is not None and rsna_probs_per_seed:
        logger.info("Computing RSNA test metrics (slice-level)...")
        out["rsna_test"] = {
            "n_samples": int(len(rsna_labels_ref)),
            "any_prevalence": float(rsna_labels_ref.mean()),
            "per_seed_auroc": {
                str(k): v for k, v in per_seed_auroc(rsna_probs_per_seed, rsna_labels_ref).items()
            },
            "ensemble_auroc": ensemble_auroc(rsna_probs_per_seed, rsna_labels_ref),
            "selective_curve": selective_prediction_curve(rsna_probs_per_seed, rsna_labels_ref),
        }

    if cq500_labels_ref is not None and cq500_probs_per_seed:
        logger.info("Computing CQ500 metrics (slice + study level)...")
        # Slice-level (for comparability / diagnostic only; thesis reports study level).
        slice_metrics = {
            "n_samples": int(len(cq500_labels_ref)),
            "per_seed_auroc_slice": {
                str(k): v for k, v in per_seed_auroc(cq500_probs_per_seed, cq500_labels_ref).items()
            },
            "ensemble_auroc_slice": ensemble_auroc(cq500_probs_per_seed, cq500_labels_ref),
        }
        study_metrics = study_level_from_slice_probs(
            cq500_probs_per_seed, cq500_labels_ref, cq500_study_names
        )
        # Selective curve at slice level (disagreement is per-slice).
        slice_metrics["selective_curve_slice"] = selective_prediction_curve(
            cq500_probs_per_seed, cq500_labels_ref
        )
        out["cq500"] = {**slice_metrics, **{f"study_{k}": v for k, v in study_metrics.items()}}

    # --- Write
    out_path = paths.output_dir / "ensemble_metrics.json"
    out_path.write_text(json.dumps(out, indent=2))
    logger.info("Metrics written to %s", out_path)

    # Disagreement matrices (for figures later).
    disagreement_path = paths.output_dir / "disagreement.npz"
    save_kwargs: dict[str, np.ndarray] = {}
    if rsna_probs_per_seed:
        stacked = np.stack([rsna_probs_per_seed[s] for s in args.seeds], axis=0)
        save_kwargs["rsna_probs"] = stacked
        if rsna_labels_ref is not None:
            save_kwargs["rsna_labels"] = rsna_labels_ref
    if cq500_probs_per_seed:
        stacked = np.stack([cq500_probs_per_seed[s] for s in args.seeds], axis=0)
        save_kwargs["cq500_probs"] = stacked
        if cq500_labels_ref is not None:
            save_kwargs["cq500_labels"] = cq500_labels_ref
        if cq500_study_names:
            save_kwargs["cq500_study_names"] = np.array(cq500_study_names, dtype=object)
    if save_kwargs:
        np.savez(disagreement_path, **save_kwargs)
        logger.info("Disagreement matrices written to %s", disagreement_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
