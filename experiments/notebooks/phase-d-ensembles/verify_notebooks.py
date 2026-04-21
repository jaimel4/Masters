#!/usr/bin/env python3
"""
Verify all generated notebooks have correct structure before pushing to Kaggle.
"""

import json
from pathlib import Path


def verify_notebook(seed):
    """Verify notebook structure and content."""
    nb_path = Path(__file__).parent / f"ensemble-seed-{seed}.ipynb"
    meta_path = Path(__file__).parent / f"kernel-metadata-seed-{seed}.json"

    issues = []

    # Check files exist
    if not nb_path.exists():
        issues.append(f"Notebook missing: {nb_path.name}")
        return issues
    if not meta_path.exists():
        issues.append(f"Metadata missing: {meta_path.name}")
        return issues

    # Load notebook
    with open(nb_path) as f:
        nb = json.load(f)

    # Check basic structure
    if "cells" not in nb:
        issues.append("Missing 'cells' key")
        return issues

    cells = nb["cells"]
    if len(cells) != 10:
        issues.append(f"Expected 10 cells, got {len(cells)}")

    # Check first cell is markdown
    if cells[0]["cell_type"] != "markdown":
        issues.append("First cell should be markdown")

    # Check seed is correctly set in cell 2
    cell2_src = "".join(cells[2]["source"])
    if f"SEED = {seed}" not in cell2_src:
        issues.append(f"Seed not correctly set: expected 'SEED = {seed}'")

    # Check AMP imports in cell 2
    if "from torch.cuda.amp import autocast, GradScaler" not in cell2_src:
        issues.append("Missing AMP imports")

    # Check training cell has AMP code
    cell6_src = "".join(cells[6]["source"])
    if "scaler = GradScaler()" not in cell6_src:
        issues.append("Missing GradScaler initialization")
    if "with autocast():" not in cell6_src:
        issues.append("Missing autocast context")
    if "BATCH_SIZE = 128" not in "".join(cells[5]["source"]):
        issues.append("Batch size not set to 128")

    # Check metadata
    with open(meta_path) as f:
        meta = json.load(f)

    if meta["id"] != f"jaimekruger/rsna-ich-ensemble-seed-{seed}":
        issues.append(f"Metadata ID mismatch: {meta['id']}")
    if meta["code_file"] != f"ensemble-seed-{seed}.ipynb":
        issues.append(f"Metadata code_file mismatch: {meta['code_file']}")
    if not meta.get("enable_gpu"):
        issues.append("GPU not enabled in metadata")
    if "rsna-intracranial-hemorrhage-detection" not in meta.get("competition_sources", []):
        issues.append("Missing competition source")
    if "jaimekruger/rsna-ich-resnet50-checkpoint" not in meta.get("dataset_sources", []):
        issues.append("Missing dataset source")

    return issues


def main():
    seeds = [123, 456, 789, 1024]

    print("Verifying Phase D ensemble notebooks...")
    print("=" * 60)

    all_ok = True
    for seed in seeds:
        print(f"\nSeed {seed}:")
        issues = verify_notebook(seed)
        if issues:
            all_ok = False
            for issue in issues:
                print(f"  ✗ {issue}")
        else:
            print("  ✓ All checks passed")

    print("\n" + "=" * 60)
    if all_ok:
        print("✓ All notebooks verified successfully")
        print("\nReady to push to Kaggle:")
        print(
            "  cd /Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/phase-d-ensembles"
        )
        for seed in seeds:
            print(f"  kaggle kernels push -p . -m kernel-metadata-seed-{seed}.json")
    else:
        print("✗ Some notebooks have issues. Fix before pushing.")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
