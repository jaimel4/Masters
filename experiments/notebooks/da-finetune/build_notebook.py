#!/usr/bin/env python3
"""Build finetune.ipynb for the RSNA -> CQ500 fine-tune baseline.

Runs three fine-tuning budgets sequentially (N=10, 50, 100 labelled CQ500
slices) in a single Kaggle GPU kernel. Each writes a separate results
artefact to ``/kaggle/working/`` so one failure does not lose the others.
"""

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
            "# RSNA -> CQ500 Fine-tune Baseline (§6.6 DA Comparison)\n"
            "\n"
            "Supervised fine-tune from RSNA DenseNet-121 checkpoint on labelled "
            "CQ500 slices. Runs three budgets (N=10/50/100) and dumps per-run "
            "metrics JSON to `/kaggle/working/`.\n"
            "\n"
            "**Time budget**: ~3-6 h on P100 (3 runs x 20 epochs). No large training loop: "
            "slice count is small, only the fine-tune loop is expensive."
        )
    )

    # Cell 1: CUDA compat guard (P100 downgrade only; NO torch import here).
    cells.append(
        code(
            "# --- Kaggle P100/T4 CUDA compat guard (no torch import in this cell) ---\n"
            "import subprocess, sys\n"
            "\n"
            "def _gpu_name():\n"
            "    try:\n"
            "        out = subprocess.check_output(\n"
            "            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],\n"
            "            stderr=subprocess.DEVNULL, timeout=10\n"
            "        ).decode().strip()\n"
            "        return out.splitlines()[0] if out else ''\n"
            "    except Exception:\n"
            "        return ''\n"
            "\n"
            "_gpu = _gpu_name()\n"
            "print(f'Detected GPU: {_gpu!r}')\n"
            "\n"
            "_needs = ('P100' in _gpu) or ('K80' in _gpu) or ('Tesla M' in _gpu)\n"
            "if _needs:\n"
            "    print('Downgrading torch to 2.5.1+cu124 for sm_60 compat...')\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchaudio'], check=False)\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--force-reinstall', '--no-deps',\n"
            "        'torch==2.5.1', 'torchvision==0.20.1',\n"
            "        '--index-url', 'https://download.pytorch.org/whl/cu124'])\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
            "        'filelock', 'typing-extensions', 'sympy', 'networkx', 'jinja2', 'fsspec'])\n"
            "    print('cu124 install done. Do NOT import torch in this cell.')\n"
            "else:\n"
            "    print('GPU is cu128-compatible; keeping stock torch.')\n"
        )
    )

    # Cell 2: Fresh torch import + pydicom + JPEG decoder for CQ500.
    cells.append(
        code(
            "# --- Fresh interpreter state for torch import ---\n"
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
            "    'pydicom>=2.4', 'pylibjpeg', 'pylibjpeg-libjpeg'])\n"
            "\n"
            "import torch, torchvision, pydicom\n"
            "print(f'torch={torch.__version__}  cuda={torch.cuda.is_available()}  '\n"
            "      f'dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')\n"
            "print(f'torchvision={torchvision.__version__}  pydicom={pydicom.__version__}')\n"
            "\n"
            "# Sanity conv to catch silent cu128-on-P100 false positive.\n"
            "if torch.cuda.is_available():\n"
            "    _x = torch.randn(2, 3, 32, 32, device='cuda')\n"
            "    _w = torch.nn.Conv2d(3, 8, 3).cuda()\n"
            "    _ = _w(_x); torch.cuda.synchronize()\n"
            "    print('conv smoke test OK')\n"
        )
    )

    # Cell 3: Source-code imports from checkpoint dataset (has src/ subtree bundled).
    cells.append(
        code(
            "# --- Add bundled source from the checkpoint dataset to sys.path ---\n"
            "import sys, os\n"
            "from pathlib import Path\n"
            "\n"
            "KAGGLE_INPUT = Path('/kaggle/input')\n"
            "\n"
            "def _find_first(root: Path, name_substr: str, must_contain_child: str | None = None):\n"
            "    stack = [(root, 0)]\n"
            "    while stack:\n"
            "        d, depth = stack.pop()\n"
            "        if not d.is_dir() or depth > 4:\n"
            "            continue\n"
            "        if name_substr.lower() in d.name.lower() and d != root:\n"
            "            if must_contain_child is None or (d / must_contain_child).exists():\n"
            "                return d\n"
            "        try:\n"
            "            for child in d.iterdir():\n"
            "                if child.is_dir():\n"
            "                    stack.append((child, depth + 1))\n"
            "        except PermissionError:\n"
            "            pass\n"
            "    raise FileNotFoundError(f'no dir matching {name_substr!r} under {root}')\n"
            "\n"
            "CKPT_ROOT = _find_first(KAGGLE_INPUT, 'rsna-ich-resnet50-checkpoint')\n"
            "# Kaggle auto-extracted src.zip to src/src/... — use the inner path.\n"
            "SRC_ROOT = CKPT_ROOT / 'src' / 'src'\n"
            "if not (SRC_ROOT / 'stroke_engine').exists():\n"
            "    SRC_ROOT = CKPT_ROOT / 'src'  # fallback in case layout changes\n"
            "assert (SRC_ROOT / 'stroke_engine').exists(), f'bundled src missing at {SRC_ROOT}'\n"
            "sys.path.insert(0, str(SRC_ROOT))\n"
            "\n"
            "from stroke_engine.ml.da.finetune import FineTuneTrainer, stratified_cq500_split\n"
            "from stroke_engine.ml.da.datasets import CQ500SliceDataset\n"
            "from experiments.da.finetune.run_finetune import build_model, load_rsna_checkpoint, CHECKPOINT_PATTERNS\n"
            "print('imports OK — source loaded from', SRC_ROOT)\n"
        )
    )

    # Cell 4: Additional mount discovery (CQ500) — CKPT_ROOT already resolved.
    cells.append(
        code(
            "# --- Discover remaining Kaggle mount paths ---\n"
            "# RSNA (unused for fine-tune) still discovered so forgetting-check is possible later.\n"
            "CQ500_MOUNT = _find_first(KAGGLE_INPUT, 'cq500-ich-classification-patient-level')\n"
            "CQ500_DATASET = CQ500_MOUNT / 'Dataset' if (CQ500_MOUNT / 'Dataset').exists() else CQ500_MOUNT\n"
            "\n"
            "print(f'CKPT_ROOT   = {CKPT_ROOT}')\n"
            "print(f'CQ500_ROOT  = {CQ500_DATASET}')\n"
            "\n"
            "ckpt_path = CKPT_ROOT / CHECKPOINT_PATTERNS['densenet121']\n"
            "assert ckpt_path.exists(), f'missing checkpoint: {ckpt_path}'\n"
            "print(f'checkpoint  = {ckpt_path}  ({ckpt_path.stat().st_size / 1e6:.1f} MB)')\n"
        )
    )

    # Cell 5: Build CQ500 reads.csv from directory structure.
    cells.append(
        code(
            "# --- Build CQ500 study-level labels from dir structure ---\n"
            "# Dataset layout: Dataset/ICH/<study>/*.dcm  and  Dataset/Normal/<study>/*.dcm\n"
            "import pandas as pd\n"
            "\n"
            "rows = []\n"
            "for label_dir, label_val in [('ICH', 1), ('Normal', 0)]:\n"
            "    sub = CQ500_DATASET / label_dir\n"
            "    if not sub.exists():\n"
            "        continue\n"
            "    for study in sorted(sub.iterdir()):\n"
            "        if study.is_dir():\n"
            "            rows.append({'name': f'{label_dir}/{study.name}', 'ICH': label_val})\n"
            "\n"
            "labels_df = pd.DataFrame(rows)\n"
            "LABELS_CSV = Path('/kaggle/working/cq500_reads.csv')\n"
            "labels_df.to_csv(LABELS_CSV, index=False)\n"
            "print(f'wrote {LABELS_CSV}: {len(labels_df)} studies  '\n"
            "      f'({int(labels_df.ICH.sum())} ICH / {int((1 - labels_df.ICH).sum())} normal)')\n"
        )
    )

    # Cell 6: Build dataset + fine-tune at N=10, 50, 100.
    cells.append(
        code(
            "# --- Fine-tune runner: N=10, 50, 100 sequentially ---\n"
            "import json, time\n"
            "from torch.utils.data import DataLoader, Subset\n"
            "\n"
            "IMAGE_SIZE = 224\n"
            "BATCH_SIZE = 16\n"
            "EPOCHS = 20\n"
            "LR = 1e-5\n"
            "SEED = 42\n"
            "N_EVAL = 200  # held-out CQ500 slices\n"
            "LIMIT_SLICES_PER_STUDY = 8  # cap to keep I/O bounded\n"
            "\n"
            "# Load dataset once (expensive: scans DICOMs).\n"
            "print('Loading CQ500 dataset (this takes a minute)...', flush=True)\n"
            "t0 = time.time()\n"
            "base_ds = CQ500SliceDataset(\n"
            "    root=CQ500_DATASET,\n"
            "    labels_csv=LABELS_CSV,\n"
            "    image_size=IMAGE_SIZE,\n"
            "    return_label=True,\n"
            "    limit_slices_per_study=LIMIT_SLICES_PER_STUDY,\n"
            ")\n"
            "\n"
            "# CQ500 only has a binary study-level ICH label (0/1), but the RSNA head\n"
            "# emits 6 logits (any + 5 subtypes). BCEWithLogitsLoss needs matching\n"
            "# shapes, so we broadcast the scalar label across all 6 channels as the\n"
            "# fine-tune target (any study-positive -> all heads fire). This matches\n"
            "# the test-design fix from session 30.\n"
            "NUM_CLASSES = 6\n"
            "\n"
            "class _BroadcastLabel(torch.utils.data.Dataset):\n"
            "    def __init__(self, ds, k: int):\n"
            "        self.ds, self.k = ds, k\n"
            "    def __len__(self):\n"
            "        return len(self.ds)\n"
            "    def __getitem__(self, idx):\n"
            "        img, lbl = self.ds[idx]\n"
            "        # lbl may be a 0-d tensor (scalar) or already a vector; normalise to (k,) float\n"
            "        lbl = torch.as_tensor(lbl).float().flatten()\n"
            "        if lbl.numel() == 1:\n"
            "            lbl = lbl.expand(self.k).clone()\n"
            "        return img, lbl\n"
            "\n"
            "full_ds = _BroadcastLabel(base_ds, NUM_CLASSES)\n"
            "print(f'CQ500 slices: {len(full_ds)}  ({time.time()-t0:.1f}s)')\n"
            "\n"
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "\n"
            "RESULTS = {}\n"
            "for n_labelled in (10, 50, 100):\n"
            "    t_start = time.time()\n"
            "    print(f'\\n=== Fine-tune N={n_labelled} ===', flush=True)\n"
            "    train_idx, eval_idx = stratified_cq500_split(\n"
            "        full_ds, n_labelled=n_labelled, n_eval=N_EVAL, seed=SEED,\n"
            "    )\n"
            "    print(f'  train_idx={len(train_idx)}  eval_idx={len(eval_idx)}')\n"
            "\n"
            "    train_loader = DataLoader(Subset(full_ds, train_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)\n"
            "    eval_loader = DataLoader(Subset(full_ds, eval_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)\n"
            "\n"
            "    model = build_model('densenet121', pretrained=True)\n"
            "    load_rsna_checkpoint(model, ckpt_path, device)\n"
            "    model.to(device)\n"
            "\n"
            "    optimizer = torch.optim.Adam(model.parameters(), lr=LR)\n"
            "    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR/10)\n"
            "    trainer = FineTuneTrainer(model=model, optimizer=optimizer, scheduler=scheduler, device=device)\n"
            "\n"
            "    # Baseline (pre-finetune) AUROC for the headline delta\n"
            "    pre_metrics = trainer.evaluate(eval_loader, compute_auroc=True)\n"
            "    print(f'  pre-finetune: {pre_metrics}')\n"
            "\n"
            "    history = trainer.train(\n"
            "        train_loader=train_loader,\n"
            "        epochs=EPOCHS,\n"
            "        val_loader=eval_loader,\n"
            "        progress_cb=lambda log: print(\n"
            "            f'    ep{log.epoch:2d}  cls={log.cls_loss:.4f}  '\n"
            '            f\'val_any={(log.val_metrics or {}).get("auroc_any", float("nan")):.4f}\',\n'
            "            flush=True\n"
            "        ),\n"
            "    )\n"
            "\n"
            "    post_metrics = trainer.evaluate(eval_loader, compute_auroc=True)\n"
            "    elapsed = time.time() - t_start\n"
            "    RESULTS[n_labelled] = {\n"
            "        'n_labelled': n_labelled,\n"
            "        'pre_metrics': pre_metrics,\n"
            "        'post_metrics': post_metrics,\n"
            "        'history': [\n"
            "            {'epoch': log.epoch, 'cls_loss': log.cls_loss, 'val_metrics': log.val_metrics}\n"
            "            for log in history\n"
            "        ],\n"
            "        'elapsed_s': elapsed,\n"
            "    }\n"
            "    out_json = Path(f'/kaggle/working/finetune_n{n_labelled}.json')\n"
            "    out_json.write_text(json.dumps(RESULTS[n_labelled], indent=2, default=float))\n"
            "    print(f'  POST: {post_metrics}  (elapsed {elapsed/60:.1f} min)  -> {out_json}')\n"
            "\n"
            "print('\\n=== Summary ===')\n"
            "for n, r in RESULTS.items():\n"
            "    pre_any = r['pre_metrics'].get('auroc_any', float('nan'))\n"
            "    post_any = r['post_metrics'].get('auroc_any', float('nan'))\n"
            "    print(f'  N={n:3d}  pre={pre_any:.4f}  post={post_any:.4f}  delta={(post_any-pre_any):+.4f}')\n"
            "\n"
            "# Aggregate summary\n"
            "Path('/kaggle/working/finetune_all.json').write_text(json.dumps(RESULTS, indent=2, default=float))\n"
            "print('All results written to /kaggle/working/')\n"
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    out = Path(__file__).parent / "finetune.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out} with {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
