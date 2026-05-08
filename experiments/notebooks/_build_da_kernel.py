#!/usr/bin/env python3
"""Build a Kaggle-ready staging dir for any DA method's CLI entrypoint.

All five DA methods (CORAL / DANN / SHOT / TENT / CoTTA) have a
``main(argv)`` in ``experiments.da.<method>.run_<method>`` that handles
path resolution, checkpoint loading, training, and metric/artefact
output.  This builder produces a minimal 5-cell notebook that:

    1. CUDA compat guard (nvidia-smi probe, cu124 install if P100).
    2. Fresh torch import + pydicom + pylibjpeg for CQ500 JPEG Lossless.
    3. Source bundle on sys.path + CQ500 reads.csv staging + path discovery.
    4. Invoke the CLI ``main()`` with the method's hyperparameters.
    5. Surface results + copy artefacts into /kaggle/working.

Usage::

    python experiments/notebooks/_build_da_kernel.py coral
    python experiments/notebooks/_build_da_kernel.py shot
    python experiments/notebooks/_build_da_kernel.py tent
    python experiments/notebooks/_build_da_kernel.py cotta
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


# method -> (slug, title, cli_args for main())
METHOD_CONFIG: dict[str, dict] = {
    "coral": {
        "slug": "rsna-cq500-coral-v1",
        "title": "RSNA-CQ500 CORAL v1",
        "args": [
            "--platform",
            "kaggle",
            "--architecture",
            "densenet121",
            "--output-name",
            "coral_densenet121_v1",
            "--epochs",
            "10",
            "--batch-size",
            "32",
            "--coral-weight",
            "1.0",
            "--warmup-epochs",
            "2",
            "--limit-slices-per-study",
            "8",
        ],
        "desc": "Deep CORAL (Sun & Saenko 2016) — feature-distribution matching via "
        "covariance alignment between RSNA source and CQ500 target.",
    },
    "shot": {
        "slug": "rsna-cq500-shot-v1",
        "title": "RSNA-CQ500 SHOT v1",
        "args": [
            "--platform",
            "kaggle",
            "--architecture",
            "densenet121",
            "--output-name",
            "shot_densenet121_v1",
            "--epochs",
            "10",
            "--batch-size",
            "32",
            "--im-weight",
            "1.0",
            "--pseudo-weight",
            "0.3",
            "--refresh-pseudo-every",
            "1",
            "--limit-slices-per-study",
            "8",
        ],
        "desc": "SHOT (Liang 2020) — source-free adaptation via information "
        "maximisation + pseudo-labels. Frozen classifier head.",
    },
    "tent": {
        "slug": "rsna-cq500-tent-v1",
        "title": "RSNA-CQ500 TENT v1",
        "args": [
            "--platform",
            "kaggle",
            "--architecture",
            "densenet121",
            "--output-name",
            "tent_densenet121_v1",
            "--batch-size",
            "32",
            "--steps-per-batch",
            "1",
            "--limit-slices-per-study",
            "8",
        ],
        "desc": "TENT (Wang 2021) — test-time BN-affine adaptation via entropy "
        "minimisation. Online per-batch AUROC curve.",
    },
    "cotta": {
        "slug": "rsna-cq500-cotta-v1",
        "title": "RSNA-CQ500 CoTTA v1",
        "args": [
            "--platform",
            "kaggle",
            "--architecture",
            "densenet121",
            "--output-name",
            "cotta_densenet121_v1",
            "--epochs",
            "3",
            "--batch-size",
            "32",
            "--restore-prob",
            "0.01",
            "--ema-alpha",
            "0.999",
            "--n-augmentations",
            "4",
            "--limit-slices-per-study",
            "8",
        ],
        "desc": "CoTTA (Wang 2022) — continual test-time adaptation with "
        "augmentation-averaged teacher EMA + stochastic restoration.",
    },
}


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


def build_notebook(method: str) -> dict:
    cfg = METHOD_CONFIG[method]
    cells: list[dict] = []

    cells.append(
        md(
            f"# {cfg['title']} (§6.6 DA Comparison)\n"
            f"\n"
            f"{cfg['desc']}\n"
            f"\n"
            f"Invokes ``experiments.da.{method}.run_{method}:main()`` with the "
            f"hyperparameters below.  Path resolution, checkpoint loading, "
            f"training, and metric output all happen inside the CLI entrypoint.\n"
        )
    )

    # Cell 1: CUDA compat guard.
    cells.append(
        code(
            "# --- Kaggle P100/T4 CUDA compat guard (must be first; no torch import here) ---\n"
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

    # Cell 2: pydicom deps + fresh torch + real kernel probe.
    cells.append(
        code(
            "# --- Install pydicom JPEG-Lossless codec (CQ500), import torch fresh, real kernel probe ---\n"
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
            "    'pydicom>=2.4', 'pylibjpeg', 'pylibjpeg-libjpeg'])\n"
            "\n"
            "import torch, torchvision, pydicom\n"
            "import torch.nn.functional as F\n"
            "print(f'torch={torch.__version__}  cuda={torch.cuda.is_available()}  '\n"
            "      f'dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')\n"
            "print(f'torchvision={torchvision.__version__}  pydicom={pydicom.__version__}')\n"
            "if torch.cuda.is_available():\n"
            "    _conv = torch.nn.Conv2d(3, 3, 3).cuda()\n"
            "    _x = torch.randn(1, 3, 8, 8, device='cuda')\n"
            "    _y = F.relu(_conv(_x)); _y.sum().item()\n"
            "    print('CUDA kernel probe: OK')\n"
        )
    )

    # Cell 3: Bundled source import + path resolution (mirrors DANN v2 pattern).
    cells.append(
        code(
            "# --- Load bundled source from checkpoint dataset + stage CQ500 + discover paths ---\n"
            "import sys, os, shutil\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "\n"
            "KAGGLE_INPUT = Path('/kaggle/input')\n"
            "\n"
            "def _find_first(root, name_substr, must_contain_child=None):\n"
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
            "print(f'src mounted from: {SRC_ROOT}')\n"
            "\n"
            "# --- Discover RSNA mount path (competition mount often doubles nesting) ---\n"
            "# stage_2_train.csv is what the dataset actually reads; descend to wherever it lives.\n"
            "_rsna_csv = next(KAGGLE_INPUT.rglob('stage_2_train.csv'), None)\n"
            "assert _rsna_csv is not None, f'stage_2_train.csv not found under {KAGGLE_INPUT}'\n"
            "RSNA_MOUNT = _rsna_csv.parent\n"
            "print(f'RSNA_MOUNT resolved via stage_2_train.csv parent: {RSNA_MOUNT}')\n"
            "CQ500_MOUNT = _find_first(KAGGLE_INPUT, 'cq500-ich-classification-patient-level')\n"
            "CQ500_DATASET = CQ500_MOUNT / 'Dataset' if (CQ500_MOUNT / 'Dataset').exists() else CQ500_MOUNT\n"
            "\n"
            "# --- Stage CQ500 in the layout CQ500SliceDataset expects: root/<study>/*.dcm + reads.csv ---\n"
            "CQ500_STAGE = Path('/kaggle/working/cq500_stage')\n"
            "CQ500_STAGE.mkdir(exist_ok=True, parents=True)\n"
            "rows = []\n"
            "for label_dir, label_val in [('ICH', 1), ('Normal', 0)]:\n"
            "    sub = CQ500_DATASET / label_dir\n"
            "    if not sub.exists():\n"
            "        continue\n"
            "    for study in sorted(sub.iterdir()):\n"
            "        if not study.is_dir():\n"
            "            continue\n"
            "        target = CQ500_STAGE / study.name\n"
            "        if not target.exists():\n"
            "            target.symlink_to(study)\n"
            "        rows.append({'name': study.name, 'ICH': label_val})\n"
            "pd.DataFrame(rows).to_csv(CQ500_STAGE / 'reads.csv', index=False)\n"
            "print(f'CQ500 staged: {len(rows)} studies at {CQ500_STAGE}')\n"
            "\n"
            "# Override _kaggle_paths() so resolve_paths('kaggle') returns the real mounts.\n"
            "# Default rsna_root = /kaggle/input/rsna-intracranial-hemorrhage-detection is wrong —\n"
            "# competitions mount under /kaggle/input/competitions/<slug>/. And CQ500 is staged in\n"
            "# /kaggle/working/cq500_stage, not input/cq500-preprocessed.\n"
            "# Patching the internal factory (not resolve_paths) survives `from ... import resolve_paths`.\n"
            "import stroke_engine.ml.platform as _platform\n"
            "def _kaggle_paths_patched(experiment_name):\n"
            "    working = Path('/kaggle/working')\n"
            "    return _platform.ExperimentPaths(\n"
            "        platform='kaggle',\n"
            "        rsna_root=RSNA_MOUNT,\n"
            "        cq500_root=CQ500_STAGE,\n"
            "        checkpoint_dir=CKPT_ROOT,\n"
            "        output_dir=working / experiment_name,\n"
            "        cache_dir=working / 'cache' / experiment_name,\n"
            "    )\n"
            "_platform._kaggle_paths = _kaggle_paths_patched\n"
            "print('_kaggle_paths overridden: rsna=', RSNA_MOUNT, ' cq500=', CQ500_STAGE)\n"
        )
    )

    # Cell 4: Invoke the CLI main().
    args_repr = json.dumps(cfg["args"])
    cells.append(
        code(
            f"# --- Run {method.upper()} via CLI main() ---\n"
            f"import time, json\n"
            f"from experiments.da.{method}.run_{method} import main as _main\n"
            f"\n"
            f"CLI_ARGS = {args_repr}\n"
            f"print('CLI args:', CLI_ARGS)\n"
            f"\n"
            f"t0 = time.time()\n"
            f"rc = _main(CLI_ARGS)\n"
            f"elapsed = time.time() - t0\n"
            f"print(f'\\n{method.upper()} finished: rc={{rc}}  elapsed={{elapsed/60:.1f}} min')\n"
            f"assert rc == 0, f'main() returned non-zero rc={{rc}}'\n"
        )
    )

    # Cell 5: Surface artefacts from /kaggle/working/<output_name>/ + concise summary.
    output_name_val = cfg["args"][cfg["args"].index("--output-name") + 1]
    cells.append(
        code(
            f"# --- Surface artefacts + metric summary ---\n"
            f"import json, shutil\n"
            f"from pathlib import Path\n"
            f"\n"
            f"OUT_ROOT = Path('/kaggle/working')\n"
            f"RUN_DIR = OUT_ROOT / '{output_name_val}'\n"
            f"\n"
            f"print(f'Run dir: {{RUN_DIR}}')\n"
            f"if RUN_DIR.exists():\n"
            f"    for p in sorted(RUN_DIR.rglob('*')):\n"
            f"        if p.is_file():\n"
            f"            print(f'  {{p.relative_to(RUN_DIR)}}  ({{p.stat().st_size/1e3:.1f}} KB)')\n"
            f"\n"
            f"# Copy key artefacts to /kaggle/working root so Kaggle surfaces them as outputs.\n"
            f"for fname in ['meta.json', '{method}_config.json', '{method}_history.json',\n"
            f"              '{method}_metrics.json', '{method}_stream.json']:\n"
            f"    src = RUN_DIR / fname\n"
            f"    if src.exists():\n"
            f"        shutil.copy2(src, OUT_ROOT / fname)\n"
            f"        print(f'surfaced {{fname}}')\n"
            f"\n"
            f"# Print final metric summary\n"
            f"metrics_path = RUN_DIR / '{method}_metrics.json'\n"
            f"if metrics_path.exists():\n"
            f"    metrics = json.loads(metrics_path.read_text())\n"
            f"    print('\\n=== Metrics ===')\n"
            f"    print(json.dumps(metrics, indent=2, default=str))\n"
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


def build_staging(method: str, out_dir: Path) -> None:
    cfg = METHOD_CONFIG[method]
    out_dir.mkdir(exist_ok=True, parents=True)

    # Notebook
    nb = build_notebook(method)
    (out_dir / f"{method}.ipynb").write_text(json.dumps(nb, indent=1))

    # kernel-metadata.json
    metadata = {
        "id": f"jaimekruger/{cfg['slug']}",
        "title": cfg["title"],
        "code_file": f"{method}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "competition_sources": ["rsna-intracranial-hemorrhage-detection"],
        "dataset_sources": [
            "jaimekruger/rsna-ich-resnet50-checkpoint",
            "snikhilrao/cq500-ich-classification-patient-level",
        ],
        "kernel_sources": [],
        "category_ids": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"built {method}: {out_dir}/{method}.ipynb + kernel-metadata.json")


def main() -> int:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <method>  (one of {list(METHOD_CONFIG)})")
        return 1
    method = sys.argv[1].lower()
    if method not in METHOD_CONFIG:
        print(f"unknown method {method!r}; choose from {list(METHOD_CONFIG)}")
        return 1
    out_dir = HERE / f"da-{method}"
    build_staging(method, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
