"""Federated learning entrypoint for ICH detection (§6.7 Phase C-F).

Partitions RSNA train by PatientID into N simulated hospitals via Dirichlet
non-IID allocation, then trains DenseNet-121 using :class:`FederatedSimulator`
for ``--rounds`` communication rounds with the chosen ``--strategy``
(FedAvg / FedProx / FedBN).

Outputs written to the platform output_dir / <output-name>/:

    meta.json          -- run metadata (git SHA, config, platform, GPU)
    partition.json     -- per-hospital patient counts + label prevalence
    history.json       -- per-round loss, AUROC, DP epsilon
    metrics.json       -- final RSNA val + CQ500 AUROC
    final.pth          -- global model state_dict after final round

Examples:

    python -m experiments.fl.run_fl \\
        --platform chpc --strategy fedavg \\
        --n-clients 5 --alpha 0.5 --rounds 10 --local-epochs 1 \\
        --output-name fl_fedavg_a05

    python -m experiments.fl.run_fl \\
        --platform chpc --strategy fedbn \\
        --dp-noise-multiplier 1.0 --dp-max-grad-norm 1.0 \\
        --rounds 10 --output-name fl_fedbn_dp_eps5
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.ml_training.datasets import RSNAICHDataset  # noqa: E402
from stroke_engine.ml.da.datasets import CQ500SliceDataset  # noqa: E402
from stroke_engine.ml.da.eval_utils import evaluate_study_level  # noqa: E402
from stroke_engine.ml.federated import (  # noqa: E402
    DirichletPartitioner,
    FederatedSimulator,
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
# Model factory
# ---------------------------------------------------------------------------


def build_densenet121_factory(pretrained_ckpt: Path | None = None):
    """Return a callable that produces a fresh DenseNet-121 ICH head.

    The factory is re-invoked per client per round inside FederatedSimulator
    so weight updates don't leak across clients.
    """
    from experiments.ml_training.models import MultiWindowDenseNet121  # noqa: PLC0415

    def _factory() -> nn.Module:
        model = MultiWindowDenseNet121(num_classes=6, pretrained=False)
        if pretrained_ckpt is not None and pretrained_ckpt.exists():
            state = torch.load(pretrained_ckpt, map_location="cpu", weights_only=True)
            # Tolerate nested state_dicts and key prefixes
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
        return model

    return _factory


# ---------------------------------------------------------------------------
# Per-client data loaders
# ---------------------------------------------------------------------------


def partition_rsna_by_patient(
    rsna_root: Path,
    n_clients: int,
    alpha: float,
    seed: int,
) -> tuple[dict[int, list[str]], dict[str, Any]]:
    """Partition RSNA train patients into N clients via Dirichlet allocation.

    Returns:
        (assignments, partition_summary)
            assignments: client_id -> list of patient_ids
            partition_summary: per-client stats (patient counts, prevalence)
    """
    split_csv = find_file(rsna_root, "rsna_patient_splits.csv", required=True)
    logger.info("Using RSNA split cache: %s", split_csv)

    import pandas as pd  # noqa: PLC0415

    splits_df = pd.read_csv(split_csv)
    train_df = splits_df[splits_df["split"] == "train"].copy()

    # The splits CSV may only have (ImageId, PatientID, split) without labels.
    # If labels are absent, load them from stage_2_train.csv and join.
    if "any" not in train_df.columns:
        subtypes = [
            c
            for c in [
                "epidural",
                "intraparenchymal",
                "intraventricular",
                "subarachnoid",
                "subdural",
            ]
            if c in train_df.columns
        ]
        if not subtypes:
            labels_csv = Path(rsna_root) / "stage_2_train.csv"
            if not labels_csv.exists():
                labels_csv_found = find_file(rsna_root, "stage_2_train.csv", required=False)
                labels_csv = Path(labels_csv_found) if labels_csv_found else None
            if labels_csv is None or not labels_csv.exists():
                raise ValueError(
                    f"Split CSV {split_csv} has no ICH label columns and "
                    f"stage_2_train.csv not found under {rsna_root}. "
                    f"Cannot determine per-patient labels for Dirichlet partitioning."
                )
            logger.info("Loading RSNA labels from %s for partitioning...", labels_csv)
            raw_labels = pd.read_csv(labels_csv)
            split_ids = raw_labels["ID"].str.rsplit("_", n=1, expand=True)
            raw_labels["ImageId"] = split_ids[0].str.replace("ID_", "", regex=False)
            raw_labels["subtype"] = split_ids[1]
            pivoted = raw_labels.pivot_table(
                index="ImageId", columns="subtype", values="Label", aggfunc="max"
            ).reset_index()
            pivoted["any"] = pivoted.get("any", 0)
            for col in [
                "epidural",
                "intraparenchymal",
                "intraventricular",
                "subarachnoid",
                "subdural",
                "any",
            ]:
                if col not in pivoted.columns:
                    pivoted[col] = 0
                pivoted[col] = pivoted[col].fillna(0).astype(int)
            id_col = "ImageId" if "ImageId" in train_df.columns else "SOPInstanceUID"
            train_df = train_df.merge(
                pivoted[["ImageId", "any"]],
                left_on=id_col,
                right_on="ImageId",
                how="left",
            )
            train_df["any"] = train_df["any"].fillna(0).astype(int)

    # Patient-level binary label: any positive image -> positive patient.
    if "any" in train_df.columns:
        patient_labels_series = train_df.groupby("PatientID")["any"].max()
    else:
        subtypes = [
            c
            for c in [
                "epidural",
                "intraparenchymal",
                "intraventricular",
                "subarachnoid",
                "subdural",
            ]
            if c in train_df.columns
        ]
        patient_labels_series = train_df.groupby("PatientID")[subtypes].max().max(axis=1)

    patient_ids = patient_labels_series.index.to_numpy()
    labels = patient_labels_series.to_numpy().astype(np.int64)

    partitioner = DirichletPartitioner(n_clients=n_clients, alpha=alpha, seed=seed)
    assignments_arr = partitioner.partition(patient_ids, labels)
    summary = partitioner.partition_summary(assignments_arr, labels, patient_ids)

    assignments = {cid: pids.tolist() for cid, pids in assignments_arr.items()}
    logger.info(
        "Partitioned %d patients into %d hospitals (alpha=%.2f)",
        len(patient_ids),
        n_clients,
        alpha,
    )
    for cid, pids in sorted(assignments.items()):
        mask = np.isin(patient_ids, pids)
        prev = float(labels[mask].mean()) if mask.any() else 0.0
        logger.info("  Hospital %d: %d patients, prevalence=%.3f", cid, len(pids), prev)

    return assignments, summary


def build_client_loaders(
    rsna_root: Path,
    assignments: dict[int, list[str]],
    batch_size: int,
    image_size: int,
    num_workers: int,
    limit_per_client: int | None = None,
) -> dict[int, DataLoader]:
    """Build one DataLoader per client from its patient-id assignment."""
    split_csv = find_file(rsna_root, "rsna_patient_splits.csv", required=True)
    loaders: dict[int, DataLoader] = {}
    for cid, pids in assignments.items():
        ds: Any = RSNAICHDataset(
            root=rsna_root,
            image_size=image_size,
            patient_ids=pids,
            patient_splits_csv=str(split_csv),
        )
        if limit_per_client is not None and len(ds) > limit_per_client:
            from torch.utils.data import Subset  # noqa: PLC0415

            rng = np.random.default_rng(42 + cid)
            indices = rng.choice(len(ds), size=limit_per_client, replace=False).tolist()
            ds = Subset(ds, indices)
        loaders[cid] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=num_workers > 0,
            persistent_workers=num_workers > 0,
        )
        logger.info("Client %d loader: %d slices", cid, len(loaders[cid].dataset))
    return loaders


def build_rsna_val_loader(
    rsna_root: Path,
    batch_size: int,
    image_size: int,
    num_workers: int,
) -> DataLoader:
    split_csv = find_file(rsna_root, "rsna_patient_splits.csv", required=True)
    import pandas as pd  # noqa: PLC0415

    splits_df = pd.read_csv(split_csv)
    val_pids = splits_df[splits_df["split"] == "val"]["PatientID"].unique().tolist()
    ds: Any = RSNAICHDataset(
        root=rsna_root,
        image_size=image_size,
        patient_ids=val_pids,
        patient_splits_csv=str(split_csv),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
    )


def build_cq500_eval_loader(
    cq500_root: Path,
    batch_size: int,
    image_size: int,
    num_workers: int,
    limit_slices_per_study: int | None = None,
) -> DataLoader:
    ds: Any = CQ500SliceDataset(
        root=cq500_root,
        image_size=image_size,
        return_label=True,
        limit_slices_per_study=limit_slices_per_study,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0,
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    n_batches = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).float()
        logits = model(images)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss_val = float(loss)
        if not np.isnan(loss_val):
            total_loss += loss_val
        n_batches += 1
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    metrics: dict[str, float] = {"loss": total_loss / max(n_batches, 1)}
    # DP-SGD noise can produce NaN logits; treat as uninformative (0.5 prob)
    nan_mask = np.isnan(probs)
    if nan_mask.any():
        nan_frac = float(nan_mask.mean())
        metrics["nan_fraction"] = nan_frac
        probs = np.where(nan_mask, 0.5, probs)
    aurocs = []
    for c in range(labels_arr.shape[1]):
        if len(np.unique(labels_arr[:, c])) > 1:
            aurocs.append(roc_auc_score(labels_arr[:, c], probs[:, c]))
    if aurocs:
        metrics["auroc_macro"] = float(np.mean(aurocs))
    if labels_arr.shape[1] >= 6 and len(np.unique(labels_arr[:, -1])) > 1:
        metrics["auroc_any"] = float(roc_auc_score(labels_arr[:, -1], probs[:, -1]))
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--platform", choices=["auto", "local", "kaggle", "chpc"], default="auto")
    p.add_argument("--output-name", default="fl_default")
    # Strategy
    p.add_argument("--strategy", choices=["fedavg", "fedprox", "fedbn"], default="fedavg")
    p.add_argument(
        "--mu",
        type=float,
        default=0.01,
        help="FedProx proximal coefficient (ignored for other strategies).",
    )
    # Partitioning
    p.add_argument("--n-clients", type=int, default=5)
    p.add_argument(
        "--alpha", type=float, default=0.5, help="Dirichlet concentration (lower = more non-IID)."
    )
    p.add_argument(
        "--client-fraction",
        type=float,
        default=1.0,
        help="Fraction of clients sampled per round (1.0 = all).",
    )
    p.add_argument(
        "--limit-per-client",
        type=int,
        default=None,
        help="Cap slices per client (e.g. 2000 for fast debug).",
    )
    # Training
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)
    # Privacy (DP-SGD)
    p.add_argument(
        "--dp-noise-multiplier", type=float, default=0.0, help="0.0 disables DP-SGD; >0 enables."
    )
    p.add_argument("--dp-max-grad-norm", type=float, default=1.0)
    p.add_argument("--dp-mode", choices=["opacus", "approximate"], default="opacus")
    p.add_argument("--delta", type=float, default=1e-5)
    # Eval toggles
    p.add_argument(
        "--skip-cq500",
        action="store_true",
        help="Skip CQ500 external eval (useful when CQ500 not mounted).",
    )
    p.add_argument("--limit-cq500-per-study", type=int, default=None)
    # Checkpoint
    p.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        default=None,
        help="Path to DenseNet-121 RSNA ckpt. If omitted, search checkpoint_dir "
        "for best_densenet121_ich.pth; if not found, train from ImageNet init.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--start-round",
        type=int,
        default=0,
        help="Resume from this round (0-indexed). Loads round<N>.pth from output_dir.",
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # --- Write run metadata
    config = vars(args).copy()
    config["platform"] = resolved_platform
    config["rsna_root"] = str(paths.rsna_root)
    config["cq500_root"] = str(paths.cq500_root)
    meta = run_metadata(
        experiment=args.output_name,
        platform=resolved_platform,
        config=config,
        paths=paths,
        seed=args.seed,
    )
    meta.to_json(paths.output_dir / "meta.json")

    # --- Pretrained checkpoint
    ckpt_path: Path | None = args.pretrained_checkpoint
    if ckpt_path is None:
        found = find_file(paths.checkpoint_dir, "best_densenet121_ich.pth", required=False)
        ckpt_path = Path(found) if found else None
    if ckpt_path is not None:
        logger.info("Starting from pretrained checkpoint: %s", ckpt_path)
    else:
        logger.info("No pretrained checkpoint found; starting from ImageNet init.")

    # --- Partition RSNA train
    assignments, partition_summary = partition_rsna_by_patient(
        rsna_root=paths.rsna_root,
        n_clients=args.n_clients,
        alpha=args.alpha,
        seed=args.seed,
    )
    (paths.output_dir / "partition.json").write_text(
        json.dumps(
            {
                "n_clients": args.n_clients,
                "alpha": args.alpha,
                "n_patients_per_client": {str(k): len(v) for k, v in assignments.items()},
                "summary": partition_summary,
            },
            indent=2,
            default=str,
        )
    )

    # --- Build loaders
    logger.info("Building %d client loaders...", args.n_clients)
    client_loaders = build_client_loaders(
        rsna_root=paths.rsna_root,
        assignments=assignments,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        limit_per_client=args.limit_per_client,
    )
    logger.info("Building RSNA val loader...")
    rsna_val = build_rsna_val_loader(
        rsna_root=paths.rsna_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )

    # --- Simulator
    factory = build_densenet121_factory(pretrained_ckpt=ckpt_path)
    simulator = FederatedSimulator(
        model_factory=factory,
        n_clients=args.n_clients,
        strategy=args.strategy,
        mu=args.mu,
        local_epochs=args.local_epochs,
        lr=args.lr,
        dp_noise_multiplier=args.dp_noise_multiplier,
        dp_max_grad_norm=args.dp_max_grad_norm,
        dp_mode=args.dp_mode,
        client_fraction=args.client_fraction,
        delta=args.delta,
        seed=args.seed,
    )

    # --- Resume from checkpoint if --start-round > 0
    start_round = args.start_round
    if start_round > 0:
        ckpt = paths.output_dir / f"round{start_round:02d}.pth"
        if not ckpt.exists():
            logger.error("Cannot resume: %s not found", ckpt)
            return 1
        simulator.global_model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=True)
        )
        logger.info("Resumed from checkpoint: %s", ckpt)
        # Load existing history if available
        hist_path = paths.output_dir / "history.json"
        history = json.loads(hist_path.read_text())[:start_round] if hist_path.exists() else []
    else:
        history = []

    # --- Rounds
    for round_idx in range(start_round, args.rounds):
        t0 = time.time()
        round_info = simulator.train_round(client_loaders, device=device)
        train_wall = time.time() - t0

        # Walltime-safe: save global model BEFORE eval (eval can crash on NaN).
        simulator.global_model.to(device)
        ckpt_path = paths.output_dir / f"round{round_idx + 1:02d}.pth"
        torch.save(simulator.global_model.state_dict(), ckpt_path)
        logger.info("Saved round checkpoint: %s", ckpt_path)
        # Eval on RSNA val
        val_metrics = evaluate(simulator.global_model, rsna_val, device)
        entry = {
            "round": round_idx + 1,
            "strategy": args.strategy,
            "train_wall_s": train_wall,
            "rsna_val": val_metrics,
            "client_losses": round_info.get("client_losses", {}),
            "selected_clients": round_info.get("selected_clients", []),
            "client_epsilons": dict(simulator._client_epsilons),  # noqa: SLF001
        }
        history.append(entry)
        logger.info(
            "Round %d/%d | train=%.1fs | RSNA val loss=%.4f auroc_any=%.4f",
            round_idx + 1,
            args.rounds,
            train_wall,
            val_metrics.get("loss", float("nan")),
            val_metrics.get("auroc_any", float("nan")),
        )
        (paths.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=str))

    # --- Final CQ500 eval
    metrics: dict[str, Any] = {
        "rsna_val_final": history[-1]["rsna_val"] if history else {},
        "strategy": args.strategy,
    }
    if not args.skip_cq500 and paths.cq500_root.exists():
        logger.info("Running CQ500 study-level external eval (matches Ch6)...")
        cq500_ds: Any = CQ500SliceDataset(
            root=paths.cq500_root,
            image_size=args.image_size,
            return_label=True,
            limit_slices_per_study=None,  # all slices for protocol-match
        )
        study_names = list(cq500_ds.study_names)
        logger.info(
            "CQ500: %d slices across %d studies",
            len(study_names),
            len(set(study_names)),
        )
        cq500_loader = DataLoader(
            cq500_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.num_workers > 0,
        )
        metrics["cq500_final"] = evaluate_study_level(
            model=simulator.global_model,
            loader=cq500_loader,
            study_names=study_names,
            device=device,
        )
    else:
        logger.info("Skipping CQ500 eval.")
        metrics["cq500_final"] = {"skipped": True}

    (paths.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    torch.save(
        simulator.global_model.state_dict(),
        paths.output_dir / "final.pth",
    )
    logger.info("Artefacts written to %s", paths.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
