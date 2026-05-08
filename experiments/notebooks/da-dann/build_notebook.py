#!/usr/bin/env python3
"""Build dann.ipynb for the RSNA -> CQ500 DANN adversarial DA run.

Unsupervised adaptation: source = RSNA (labelled), target = CQ500
(unlabelled). Loads the pre-trained DenseNet-121 RSNA checkpoint, then
runs DANN for a fixed number of epochs. Reports pre/post-adaptation
AUROC on a held-out CQ500 subset.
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
            "# RSNA -> CQ500 DANN (§6.6 DA Comparison)\n"
            "\n"
            "Domain-adversarial training (Ganin & Lempitsky 2015): source = RSNA 2019 "
            "ICH labelled slices, target = CQ500 ICH slices (unlabelled on target side). "
            "Loads pre-trained DenseNet-121 RSNA checkpoint, adds a `DomainClassifier` on "
            "top of `backbone.avgpool` features via a gradient-reversal layer, and trains "
            "for 10 epochs with the standard Ganin lambda ramp.\n"
            "\n"
            "Pre and post-adaptation AUROC are reported on the CQ500 held-out eval split "
            "used by `build_target_loader`.\n"
            "\n"
            "**Time budget**: ~2-3 h on P100 (10 epochs with RSNA source + CQ500 target)."
        )
    )

    # Cell 1: CUDA compat guard.
    cells.append(
        code(
            "# --- Kaggle P100/T4 CUDA compat guard ---\n"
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

    # Cell 2: Fresh torch + deps.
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
            "if torch.cuda.is_available():\n"
            "    _x = torch.randn(2, 3, 32, 32, device='cuda')\n"
            "    _w = torch.nn.Conv2d(3, 8, 3).cuda()\n"
            "    _ = _w(_x); torch.cuda.synchronize()\n"
            "    print('conv smoke test OK')\n"
        )
    )

    # Cell 3: Source imports.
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
            "SRC_ROOT = CKPT_ROOT / 'src' / 'src'\n"
            "if not (SRC_ROOT / 'stroke_engine').exists():\n"
            "    SRC_ROOT = CKPT_ROOT / 'src'\n"
            "assert (SRC_ROOT / 'stroke_engine').exists(), f'bundled src missing at {SRC_ROOT}'\n"
            "sys.path.insert(0, str(SRC_ROOT))\n"
            "\n"
            "from stroke_engine.ml.da.dann import DANNTrainer, DomainClassifier\n"
            "from experiments.da.coral.run_coral import (\n"
            "    build_model, load_rsna_checkpoint, CHECKPOINT_PATTERNS, FEATURE_LAYERS,\n"
            "    build_source_loader, build_target_loader,\n"
            ")\n"
            "from experiments.da.dann.run_dann import build_domain_classifier\n"
            "print('imports OK — source loaded from', SRC_ROOT)\n"
        )
    )

    # Cell 4: Mount discovery + checkpoint.
    cells.append(
        code(
            "# --- Discover Kaggle mount paths ---\n"
            "# Competition mount often has double-nesting (rsna-.../rsna-.../stage_2_train.csv).\n"
            "# Descend to wherever stage_2_train.csv actually lives.\n"
            "_rsna_csv = next(KAGGLE_INPUT.rglob('stage_2_train.csv'), None)\n"
            "assert _rsna_csv is not None, f'stage_2_train.csv not found under {KAGGLE_INPUT}'\n"
            "RSNA_MOUNT = _rsna_csv.parent\n"
            "CQ500_MOUNT = _find_first(KAGGLE_INPUT, 'cq500-ich-classification-patient-level')\n"
            "CQ500_DATASET = CQ500_MOUNT / 'Dataset' if (CQ500_MOUNT / 'Dataset').exists() else CQ500_MOUNT\n"
            "\n"
            "print(f'CKPT_ROOT   = {CKPT_ROOT}')\n"
            "print(f'RSNA_ROOT   = {RSNA_MOUNT}')\n"
            "print(f'CQ500_ROOT  = {CQ500_DATASET}')\n"
            "\n"
            "ckpt_path = CKPT_ROOT / CHECKPOINT_PATTERNS['densenet121']\n"
            "assert ckpt_path.exists(), f'missing checkpoint: {ckpt_path}'\n"
            "print(f'checkpoint  = {ckpt_path}  ({ckpt_path.stat().st_size / 1e6:.1f} MB)')\n"
        )
    )

    # Cell 5: Build CQ500 reads.csv for build_target_loader, then stage a data/cq500 tree.
    cells.append(
        code(
            "# --- Stage CQ500 in the layout build_target_loader expects ---\n"
            "# build_target_loader assumes root/<study>/*.dcm + root/reads.csv.\n"
            "# CQ500 ships as Dataset/ICH/<study>/ and Dataset/Normal/<study>/.\n"
            "# Symlink the two subdirs' studies into a flat stage dir and emit reads.csv.\n"
            "import pandas as pd\n"
            "\n"
            "STAGE = Path('/kaggle/working/cq500_stage')\n"
            "STAGE.mkdir(exist_ok=True, parents=True)\n"
            "rows = []\n"
            "for label_dir, label_val in [('ICH', 1), ('Normal', 0)]:\n"
            "    sub = CQ500_DATASET / label_dir\n"
            "    if not sub.exists():\n"
            "        continue\n"
            "    for study in sorted(sub.iterdir()):\n"
            "        if not study.is_dir():\n"
            "            continue\n"
            "        target = STAGE / study.name\n"
            "        if not target.exists():\n"
            "            target.symlink_to(study)\n"
            "        rows.append({'name': study.name, 'ICH': label_val})\n"
            "\n"
            "labels_df = pd.DataFrame(rows)\n"
            "labels_df.to_csv(STAGE / 'reads.csv', index=False)\n"
            "print(f'staged {len(labels_df)} studies  '\n"
            "      f'({int(labels_df.ICH.sum())} ICH / {int((1 - labels_df.ICH).sum())} normal) at {STAGE}')\n"
            "CQ500_ROOT = STAGE\n"
        )
    )

    # Cell 6: Build model + DANN trainer + run training + eval.
    cells.append(
        code(
            "# --- Build model, loaders, DANNTrainer; train; eval ---\n"
            "import json, time\n"
            "from torch import nn\n"
            "\n"
            "ARCH = 'densenet121'\n"
            "IMAGE_SIZE = 224\n"
            "BATCH_SIZE = 16\n"
            "EPOCHS = 10\n"
            "LR = 1e-5\n"
            "LAMBDA_MAX = 1.0\n"
            "GAMMA = 10.0\n"
            "WARMUP_EPOCHS = 0\n"
            "LIMIT_SLICES_PER_STUDY = 8\n"
            "SEED = 42\n"
            "\n"
            "torch.manual_seed(SEED)\n"
            "if torch.cuda.is_available():\n"
            "    torch.cuda.manual_seed_all(SEED)\n"
            "\n"
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "\n"
            "# Model + RSNA checkpoint\n"
            "model = build_model(ARCH, pretrained=True)\n"
            "load_rsna_checkpoint(model, ckpt_path, device)\n"
            "model.to(device)\n"
            "\n"
            "# Domain classifier on top of backbone.avgpool features (1024-d for DenseNet-121)\n"
            "domain_classifier = build_domain_classifier(ARCH, hidden_dim=1024, dropout=0.5)\n"
            "domain_classifier.to(device)\n"
            "\n"
            "# RSNA source loaders\n"
            "print('Building RSNA source loaders...', flush=True)\n"
            "t0 = time.time()\n"
            "src_train, src_val = build_source_loader(\n"
            "    rsna_root=RSNA_MOUNT,\n"
            "    batch_size=BATCH_SIZE,\n"
            "    image_size=IMAGE_SIZE,\n"
            "    smoke_test=False,\n"
            ")\n"
            "print(f'RSNA loaders built in {time.time()-t0:.1f}s  '\n"
            "      f'(train={len(src_train.dataset)}, val={len(src_val.dataset)})')\n"
            "\n"
            "# CQ500 target loaders\n"
            "print('Building CQ500 target loaders...', flush=True)\n"
            "t0 = time.time()\n"
            "tgt_train, tgt_eval = build_target_loader(\n"
            "    cq500_root=CQ500_ROOT,\n"
            "    batch_size=BATCH_SIZE,\n"
            "    image_size=IMAGE_SIZE,\n"
            "    smoke_test=False,\n"
            "    limit_slices_per_study=LIMIT_SLICES_PER_STUDY,\n"
            ")\n"
            "print(f'CQ500 loaders built in {time.time()-t0:.1f}s  '\n"
            "      f'(train={len(tgt_train.dataset)}, eval={len(tgt_eval.dataset)})')\n"
            "\n"
            "# Optimiser covers both backbone and domain classifier\n"
            "all_params = list(model.parameters()) + list(domain_classifier.parameters())\n"
            "optimizer = torch.optim.Adam(all_params, lr=LR)\n"
            "\n"
            "trainer = DANNTrainer(\n"
            "    model=model,\n"
            "    feature_layer_name=FEATURE_LAYERS[ARCH],\n"
            "    domain_classifier=domain_classifier,\n"
            "    optimizer=optimizer,\n"
            "    lambda_max=LAMBDA_MAX,\n"
            "    gamma=GAMMA,\n"
            "    warmup_epochs=WARMUP_EPOCHS,\n"
            "    device=device,\n"
            ")\n"
            "\n"
            "# Pre-adaptation metrics (baseline RSNA-trained model evaluated on CQ500)\n"
            "print('\\n=== Pre-adaptation ===', flush=True)\n"
            "pre_metrics = trainer.evaluate(tgt_eval, compute_auroc=True)\n"
            "print(f'CQ500 pre-DANN: {pre_metrics}')\n"
            "\n"
            "# Train\n"
            "print(f'\\n=== DANN training: {EPOCHS} epochs ===', flush=True)\n"
            "t_start = time.time()\n"
            "history = trainer.train(\n"
            "    source_loader=src_train,\n"
            "    target_loader=tgt_train,\n"
            "    epochs=EPOCHS,\n"
            "    progress_cb=lambda log: print(\n"
            "        f'  ep{log.epoch:2d}  cls={log.cls_loss:.4f}  dom={log.domain_loss:.4f}  '\n"
            "        f'total={log.total_loss:.4f}  dom_acc={log.domain_acc:.3f}  lambda={log.lambda_value:.3f}',\n"
            "        flush=True\n"
            "    ),\n"
            ")\n"
            "elapsed = time.time() - t_start\n"
            "print(f'Training done in {elapsed/60:.1f} min')\n"
            "\n"
            "# Post-adaptation metrics\n"
            "print('\\n=== Post-adaptation ===', flush=True)\n"
            "post_metrics_cq500 = trainer.evaluate(tgt_eval, compute_auroc=True)\n"
            "post_metrics_rsna = trainer.evaluate(src_val, compute_auroc=True)\n"
            "print(f'CQ500 post-DANN: {post_metrics_cq500}')\n"
            "print(f'RSNA val post-DANN: {post_metrics_rsna}')\n"
            "\n"
            "# Save artefacts\n"
            "OUT = Path('/kaggle/working')\n"
            "results = {\n"
            "    'config': {\n"
            "        'architecture': ARCH, 'image_size': IMAGE_SIZE, 'batch_size': BATCH_SIZE,\n"
            "        'epochs': EPOCHS, 'lr': LR, 'lambda_max': LAMBDA_MAX, 'gamma': GAMMA,\n"
            "        'warmup_epochs': WARMUP_EPOCHS, 'limit_slices_per_study': LIMIT_SLICES_PER_STUDY,\n"
            "        'seed': SEED,\n"
            "    },\n"
            "    'pre_metrics_cq500': pre_metrics,\n"
            "    'post_metrics_cq500': post_metrics_cq500,\n"
            "    'post_metrics_rsna': post_metrics_rsna,\n"
            "    'history': [log.__dict__ for log in history],\n"
            "    'elapsed_s': elapsed,\n"
            "}\n"
            "(OUT / 'dann_metrics.json').write_text(json.dumps(results, indent=2, default=float))\n"
            "torch.save(trainer.state_dict(), OUT / 'dann_final.pth')\n"
            "print(f'\\nArtefacts written to {OUT}')\n"
            "\n"
            "pre_any = pre_metrics.get('auroc_any', float('nan'))\n"
            "post_any = post_metrics_cq500.get('auroc_any', float('nan'))\n"
            "print(f'\\nSummary: CQ500 AUROC any  pre={pre_any:.4f}  post={post_any:.4f}  delta={post_any-pre_any:+.4f}')\n"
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
    out = Path(__file__).parent / "dann.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out} with {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
