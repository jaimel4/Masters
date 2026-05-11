#!/usr/bin/env python3
"""Build dann-v3.ipynb for the RSNA -> CQ500 DANN run on Kaggle.

v3 is a thin wrapper that invokes ``experiments.da.dann.run_dann.main()``
directly from the bundled ``src.zip`` on the Kaggle checkpoint dataset.
This guarantees exact parity with the CHPC PBS code path, including the
study-level CQ500 evaluation (matches Ch6 protocol).

Shape of the notebook:
  Cell 0 (md): title + budget
  Cell 1 (py): nvidia-smi GPU-capability probe + conditional cu124 pip
               install (NO torch import in this cell -- MEMORY.md #10)
  Cell 2 (py): fresh torch import + CUDA probe
  Cell 3 (py): unpack bundled src.zip into /kaggle/working/src/ and put
               on sys.path; monkey-patch stroke_engine.ml.platform so
               detect_platform() -> 'kaggle' returns the discovered mounts
  Cell 4 (py): stage CQ500 into /kaggle/working/cq500_stage/ with the
               ICH/Normal symlinks + reads.csv layout that
               CQ500SliceDataset expects
  Cell 5 (py): invoke run_dann.main(['--platform','kaggle', ...]) with
               the retuned-low-lr hyperparameters; emit summary

This replaces the legacy dann.ipynb (v2) that inlined 100 lines of
training code and used the old slice-level eval.
"""

from __future__ import annotations

import json
from pathlib import Path


def to_lines(src: str) -> list[str]:
    lines = src.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_lines(src),
    }


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": to_lines(src)}


def build_notebook() -> dict:
    cells: list[dict] = []

    cells.append(
        md(
            "# RSNA -> CQ500 DANN v3 (§6.6)\n"
            "\n"
            "Domain-adversarial DA (Ganin & Lempitsky 2015). Source = RSNA 2019 ICH slices "
            "with subtype labels; target = CQ500 ICH scans, study-level labels, unlabelled "
            "during adaptation. Pre-trained DenseNet-121 on RSNA; add `DomainClassifier` on "
            "`backbone.avgpool` features via gradient-reversal; Ganin lambda ramp.\n"
            "\n"
            "v3 invokes `experiments.da.dann.run_dann.main()` directly so the protocol "
            "matches CHPC runs exactly, including **study-level CQ500 AUROC** (max "
            "aggregation over all slices of each of 322 studies -- this is the protocol "
            "Ch6 external validation uses, and gives baseline DN121 ~0.832).\n"
            "\n"
            "**Retuned hyperparameters**: lr=1e-5 (100x lower than default) "
            "after the session-33 lr=1e-3 run showed catastrophic forgetting at slice-level "
            "and confirmed uselessly low study-level AUROC after session-34 re-eval.\n"
            "\n"
            "**Time budget**: ~3-4 h on P100 (10 epochs, RSNA source + CQ500 target, "
            "full CQ500 eval at study level)."
        )
    )

    # --- Cell 1: GPU detection + cu124 install (no torch import) ---
    # Follows phase-b-shift v2 pattern (MEMORY.md gotcha #10).
    cells.append(
        code(
            "import subprocess\n"
            "import sys\n"
            "import re\n"
            "\n"
            "# CQ500 DICOMs use JPEG Lossless.\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
            "                       'pylibjpeg', 'pylibjpeg-libjpeg'])\n"
            "\n"
            "def _nvidia_smi_cap():\n"
            "    try:\n"
            "        out = subprocess.check_output(\n"
            "            ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],\n"
            "            text=True).strip()\n"
            "        m = re.match(r'(\\d+)\\.(\\d+)', out)\n"
            "        if m:\n"
            "            return int(m.group(1)), int(m.group(2))\n"
            "    except Exception as e:\n"
            "        print(f'nvidia-smi probe failed: {e}')\n"
            "    return None\n"
            "\n"
            "cap = _nvidia_smi_cap()\n"
            "print(f'GPU compute capability: {cap}')\n"
            "\n"
            "if cap is not None and cap[0] < 7:\n"
            "    print(f'sm_{cap[0]}{cap[1]} needs cu124 downgrade; installing torch 2.5.1+cu124...')\n"
            "    subprocess.call([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchaudio'])\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
            "        'torch==2.5.1', 'torchvision==0.20.1',\n"
            "        '--index-url', 'https://download.pytorch.org/whl/cu124'])\n"
            "    print('cu124 install done.')\n"
            "else:\n"
            "    print('GPU compatible with default torch; no downgrade.')\n"
        )
    )

    # --- Cell 2: fresh torch import + CUDA probe ---
    cells.append(
        code(
            "import torch\n"
            "import torch.nn.functional as _F\n"
            "\n"
            "print(f'torch={torch.__version__}  cuda={torch.cuda.is_available()}')\n"
            "if torch.cuda.is_available():\n"
            "    conv = torch.nn.Conv2d(3, 3, 3).cuda()\n"
            "    x = torch.randn(1, 3, 8, 8, device='cuda')\n"
            "    _F.relu(conv(x)).sum().item()\n"
            "    print(f'CUDA probe OK  gpu={torch.cuda.get_device_name(0)}')\n"
        )
    )

    # --- Cell 3: unpack src.zip + patch platform ---
    cells.append(
        code(
            "import sys, zipfile\n"
            "from pathlib import Path\n"
            "\n"
            "# The checkpoint dataset ships a src.zip (ours, refreshed today). Kaggle\n"
            "# auto-extracts dataset archives at mount time, so we may see either\n"
            "# src.zip present, or src/src/... already extracted (double-src nesting\n"
            "# is a known Kaggle behaviour, MEMORY.md gotcha #14).\n"
            "INPUT_ROOT = Path('/kaggle/input')\n"
            "# Kaggle may mount dataset at /kaggle/input/<slug>/ OR at\n"
            "# /kaggle/input/datasets/<owner>/<slug>/ (MEMORY.md #8). Search\n"
            "# recursively for the known marker file.\n"
            "CKPT_ROOT = None\n"
            "for marker in ('best_densenet121_ich.pth', 'src.zip'):\n"
            "    for p in INPUT_ROOT.rglob(marker):\n"
            "        CKPT_ROOT = p.parent\n"
            "        break\n"
            "    if CKPT_ROOT is not None:\n"
            "        break\n"
            "assert CKPT_ROOT is not None, (\n"
            "    'rsna-ich-resnet50-checkpoint not mounted; add via Kaggle UI.'\n"
            ")\n"
            "print('Checkpoint dataset root:', CKPT_ROOT)\n"
            "\n"
            "# Kaggle auto-extract depth varies across dataset versions: observed\n"
            "# <root>/src/src/stroke_engine/... (double-nest, MEMORY #14 case A)\n"
            "# and <root>/src/stroke_engine/... (single-level, DANN v4 case B).\n"
            "# Probe for the stroke_engine package rather than assuming depth;\n"
            "# fall back to re-unzipping src.zip only if it still exists.\n"
            "candidates = [\n"
            "    CKPT_ROOT / 'src' / 'src',\n"
            "    CKPT_ROOT / 'src',\n"
            "    CKPT_ROOT,\n"
            "]\n"
            "SRC_ROOT = next(\n"
            "    (c for c in candidates if (c / 'stroke_engine').is_dir()), None\n"
            ")\n"
            "if SRC_ROOT is None:\n"
            "    zip_path = CKPT_ROOT / 'src.zip'\n"
            "    if zip_path.exists():\n"
            "        WORK_SRC = Path('/kaggle/working/src')\n"
            "        WORK_SRC.mkdir(exist_ok=True)\n"
            "        with zipfile.ZipFile(zip_path) as zf:\n"
            "            zf.extractall(WORK_SRC)\n"
            "        SRC_ROOT = WORK_SRC\n"
            "assert SRC_ROOT is not None, (\n"
            "    f'no usable src tree under {CKPT_ROOT}; expected stroke_engine/ package'\n"
            ")\n"
            "print(f'Using src tree at {SRC_ROOT}')\n"
            "\n"
            "sys.path.insert(0, str(SRC_ROOT))\n"
            "\n"
            "# Sanity check: core DA + eval modules must import from the zip.\n"
            "from experiments.da.dann.run_dann import main as dann_main  # noqa: E402\n"
            "from experiments.da.coral.run_coral import (  # noqa: E402\n"
            "    build_cq500_study_level_eval_loader,\n"
            ")\n"
            "from stroke_engine.ml.da.eval_utils import evaluate_study_level  # noqa: E402\n"
            "print('All core imports OK from bundled src.zip.')\n"
        )
    )

    # --- Cell 4: stage CQ500 in ICH/Normal layout + reads.csv + patch platform ---
    cells.append(
        code(
            "import os\n"
            "import pandas as pd\n"
            "\n"
            "# CQ500 on Kaggle ships as 'cq500-ich-classification-patient-level' with\n"
            "# ICH/<study>/*.dcm and Normal/<study>/*.dcm. CQ500SliceDataset expects\n"
            "# <root>/<study>/*.dcm + <root>/reads.csv (study_id, ICH). We stage it\n"
            "# into /kaggle/working/cq500_stage/ via symlinks so the dataset discovers\n"
            "# the expected layout without any code changes.\n"
            "# Find CQ500 by the marker ICH/ subdir -- covers both\n"
            "# /kaggle/input/<slug>/ and /kaggle/input/datasets/<owner>/<slug>/ layouts.\n"
            "CQ500_INPUT = None\n"
            "for p in INPUT_ROOT.rglob('ICH'):\n"
            "    if p.is_dir() and (p.parent / 'Normal').is_dir():\n"
            "        CQ500_INPUT = p.parent\n"
            "        break\n"
            "assert CQ500_INPUT is not None, 'CQ500 dataset not mounted; add via Kaggle UI.'\n"
            "print('CQ500 input root:', CQ500_INPUT)\n"
            "\n"
            "STAGE = Path('/kaggle/working/cq500_stage')\n"
            "STAGE.mkdir(exist_ok=True)\n"
            "rows = []\n"
            "for label_dir, label_val in [('ICH', 1), ('Normal', 0)]:\n"
            "    sub = CQ500_INPUT / label_dir\n"
            "    if not sub.exists():\n"
            "        continue\n"
            "    for study in sorted(sub.iterdir()):\n"
            "        if not study.is_dir():\n"
            "            continue\n"
            "        tgt = STAGE / study.name\n"
            "        if not tgt.exists():\n"
            "            os.symlink(study, tgt)\n"
            "        rows.append({'name': study.name, 'ICH': label_val})\n"
            "reads_df = pd.DataFrame(rows)\n"
            "reads_df.to_csv(STAGE / 'reads.csv', index=False)\n"
            "print(f'Staged {len(rows)} CQ500 studies at {STAGE}  '\n"
            "      f'(ICH={int(reads_df.ICH.sum())} Normal={int((reads_df.ICH==0).sum())}).')\n"
            "\n"
            "# Discover RSNA mount (competition mount usually double-nested).\n"
            "RSNA_MOUNT = None\n"
            "for p in INPUT_ROOT.rglob('stage_2_train.csv'):\n"
            "    RSNA_MOUNT = p.parent\n"
            "    break\n"
            "assert RSNA_MOUNT is not None, 'RSNA stage_2_train.csv not found.'\n"
            "print('RSNA mount:', RSNA_MOUNT)\n"
            "\n"
            "CHECKPOINT_DIR = CKPT_ROOT\n"
            "OUTPUT_DIR = Path('/kaggle/working')\n"
            "\n"
            "# Monkey-patch platform._kaggle_paths so resolve_paths('kaggle') points at\n"
            "# the mounts we just discovered. run_dann.main() then Just Works.\n"
            "import stroke_engine.ml.platform as _platform  # noqa: E402\n"
            "\n"
            "def _patched_kaggle_paths(experiment_name: str):\n"
            "    return _platform.ExperimentPaths(\n"
            "        platform='kaggle',\n"
            "        rsna_root=RSNA_MOUNT,\n"
            "        cq500_root=STAGE,\n"
            "        checkpoint_dir=CHECKPOINT_DIR,\n"
            "        output_dir=OUTPUT_DIR / experiment_name,\n"
            "        cache_dir=OUTPUT_DIR / 'cache' / experiment_name,\n"
            "    )\n"
            "\n"
            "_platform._kaggle_paths = _patched_kaggle_paths\n"
            "print('stroke_engine.ml.platform._kaggle_paths patched for Kaggle mounts.')\n"
        )
    )

    # --- Cell 5: invoke run_dann.main() and summarise ---
    cells.append(
        code(
            "import time\n"
            "\n"
            "OUTPUT_NAME = 'dann_densenet121_kaggle_v5'\n"
            "\n"
            "# Retuned hyperparameters: lr=1e-5 (100x lower than default) after the\n"
            "# session-33 lr=1e-3 run catastrophically forgot and the session-34\n"
            "# study-level re-eval confirmed AUROC 0.47 < random.\n"
            "argv = [\n"
            "    '--platform', 'kaggle',\n"
            "    '--architecture', 'densenet121',\n"
            "    '--output-name', OUTPUT_NAME,\n"
            "    '--epochs', '7',          # matches CHPC 7-epoch walltime-safe config\n"
            "    '--batch-size', '32',\n"
            "    '--lr', '1e-5',            # retuned\n"
            "    '--lambda-max', '1.0',\n"
            "    '--gamma', '10.0',\n"
            "    '--warmup-epochs', '2',\n"
            "    '--limit-slices-per-study', '8',  # training cap; eval uses all\n"
            "    '--num-workers', '2',\n"
            "    '--seed', '42',\n"
            "]\n"
            "print('Invoking run_dann.main with:')\n"
            "print(' ', argv)\n"
            "\n"
            "t0 = time.time()\n"
            "rc = dann_main(argv)\n"
            "elapsed = time.time() - t0\n"
            "print(f'\\nrun_dann.main returned rc={rc}  elapsed={elapsed/60:.1f} min')\n"
            "\n"
            "# Surface artefacts for Kaggle output browser.\n"
            "import json as _json\n"
            "RESULTS = OUTPUT_DIR / OUTPUT_NAME\n"
            "print(f'\\nArtefacts in {RESULTS}:')\n"
            "for f in sorted(RESULTS.rglob('*')):\n"
            "    if f.is_file():\n"
            "        print(f'  {f.relative_to(RESULTS)}  ({f.stat().st_size/1024:.1f} KB)')\n"
            "metrics_path = RESULTS / 'dann_metrics.json'\n"
            "if metrics_path.exists():\n"
            "    print('\\ndann_metrics.json:')\n"
            "    print(metrics_path.read_text())\n"
            "\n"
            "assert rc == 0, f'run_dann.main returned rc={rc}'\n"
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    nb = build_notebook()
    out = Path(__file__).parent / "dann-v3.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {out}  ({len(nb['cells'])} cells)")
