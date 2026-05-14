# CONTEXT.md — Project Knowledge Base for AI Assistants

This file contains accumulated project knowledge, technical gotchas, and results that any AI coding assistant needs to be effective on this codebase. Read this alongside `CLAUDE.md` (instructions) and `docs/MASTER_STATUS.md` (roadmap/status).

## Project Identity

- **MSc thesis**: "A Telestroke Decision Support System for South Africa"
- **University**: Stellenbosch University (NOT Wits)
- **Student**: Jaime Kruger (jaimelkruger@outlook.com)
- **Supervisor**: Dr Mkhuseli Ngxande
- **Repo**: `git@github.com:jaimel4/Masters.git` (branch: `main`)
- **Python**: 3.11+ (tested on 3.12, 3.14), build system: hatchling
- **Tests**: 2019 passing, ~90% coverage
- **Reference thesis**: Faure (2023) dental X-ray DL system, Stellenbosch MEng

## ML Results (final, verified)

### ICH Detection (Chapter 6)
| Model | RSNA AUROC | CQ500 AUROC |
|-------|-----------|-------------|
| DenseNet-121 | 0.975 [0.974, 0.976] | 0.832 [0.782, 0.881] |
| EfficientNet-B3 | 0.974 [0.973, 0.975] | 0.833 [0.781, 0.881] |
| ResNet-50 | 0.900 [0.897, 0.902] | 0.856 [0.800, 0.907] |

Window ablation (DenseNet-121): all-windows 0.973 → brain+subdural 0.859 → brain-only 0.808

### Domain Adaptation (DenseNet-121 → CQ500, study-level) — ALL COMPLETE
| Method | CQ500 AUROC | vs Baseline |
|--------|-------------|-------------|
| Baseline (no adaptation) | 0.832 | — |
| **CORAL** (epoch 6/7) | **0.842** | +1.0 pp |
| DANN (epoch 6/7) | 0.822 | -1.0 pp |
| SHOT retuned (lr=1e-5) | 0.795 | -3.7 pp |
| TENT retuned (lr=1e-5) | 0.832 | 0.0 pp |
| CoTTA retuned (lr=1e-5) | 0.832 | 0.0 pp |
| Finetune N=10 | 0.742 | -9.0 pp |
| Finetune N=50 | 0.767 | -6.5 pp |
| Finetune N=100 | 0.795 | -3.7 pp |
| Finetune N=all | 1.000 | catastrophic overfit (train=eval) |

### Other Pipelines
- **ISLES** (ischaemic): 0.776 slice / 0.811 patient
- **IST outcome**: Logistic Regression 0.786 [0.769, 0.803]
- **Aleatoric UQ**: any 0.9753, macro 0.9694; aleatoric fraction 99.4%
- **Ensemble** (4-seed DenseNet-121): seeds 42/123/789/1024 all >0.974

## User Preferences

- **NO Zotero / no original PDFs**: Never suggest "check your Zotero"
- **No false references ever**: Every bib entry must be verifiable with DOI/PMID
- **No AI language in thesis**: No em-dashes, no hedging filler, no "it is important to note"
- **No code in thesis chapters**
- **Overleaf for LaTeX editing**: User prefers Overleaf
- **Work in parts**: Incremental progress over huge single operations
- **No duplication**: Keep information in one place

## Technical Gotchas (things that have broken before)

### CHPC Lengau
- **PBS Pro scheduler** (qsub/qstat/qdel), NOT Slurm. Programme code `CSCI1856` on every job.
- **Login-node OOM for DenseNet-121 inference**: even `num-workers=0 batch-size=8` gets SIGKILL'd. Use PBS serial queue (`#PBS -l select=1:ncpus=4:mem=16gb`).
- **Compute nodes have no internet**: uploads/downloads MUST run from login node.
- **`gpu_1` queue has mixed V100/A100 hardware**: you get what's available.
- **Walltime-kill is the default outcome**: every training script MUST save per-epoch checkpoints inside the training loop, not after it.
- **Fork exhaustion**: when `ssh lengau` returns "Resource temporarily unavailable", wait 5-10 min or kill stuck processes.

### DA Checkpoints
- DA trainers (`CORALTrainer`, `DANNTrainer`, etc.) save state under key `'model'`, not `'model_state_dict'` or `'state_dict'`. The eval script `experiments/da/reevaluate_cq500.py` handles all three formats.
- Source-free/TTA methods with lr=1e-3 catastrophically fail (SHOT 0.478, TENT 0.591). Must use lr=1e-5.

### Kaggle
- **Not used for training anymore** — only eval-only patterns. Every training attempt since session 32 ERRORed on integration bugs.
- CUDA compat: check `torch.cuda.get_device_capability(0)[0] < 7` for P100/T4
- SOPInstanceUID: extract from filename (`path.stem.replace("ID_", "")`), NOT DICOM header
- `transforms.Resize((224, 224))` must be a tuple (not scalar 224)
- Kernel 409 after ERROR: bump slug in kernel-metadata.json

### Codebase
- `tests/conftest.py` defines shared fixtures — NEVER overwrite; only append
- Test-module naming: `tests/unit/experiments/...` shadows `experiments` package — use `tests/unit/entrypoints/` instead
- `TreatmentRecommendation` enum: tpa_only, evt_only, bridging, conservative, defer (NOT "thrombolysis_only")
- WebSocket route order: hub-feed must be before {session_id} in telestroke.py
- Transfer engine has ICH safety check — never recommends EVT for hemorrhagic stroke

## Key File Locations

```
docs/MASTER_STATUS.md              ★ Single source of truth — read first
CLAUDE.md                          Instructions for Claude Code
.cursorrules                       Instructions for Cursor
AGENTS.md                          Instructions for Codex/Copilot

src/stroke_engine/decision/        5 clinical decision engines
src/stroke_engine/ml/da/           Domain adaptation (CORAL/DANN/SHOT/TENT/CoTTA)
src/stroke_engine/ml/federated.py  Federated learning stack
src/stroke_engine/ml/uncertainty.py UQ methods
src/stroke_engine/ml/platform.py   Cross-platform path resolution

experiments/da/                    DA entrypoints + PBS scripts
experiments/fl/                    FL entrypoint + PBS scripts
experiments/results/da/lengau/     All CHPC results (JSON)
experiments/notebooks/kaggle-dataset-checkpoint/  Kaggle dataset staging

thesis/chapters/                   11 LaTeX chapters
thesis/references.bib              230 verified entries
```

## External Resources

| Resource | Location | Credentials |
|----------|----------|-------------|
| GitHub repo | github.com/jaimel4/Masters.git | SSH key |
| Kaggle dataset (checkpoints) | kaggle.com/datasets/jaimekruger/rsna-ich-resnet50-checkpoint | kaggle.json |
| CHPC Lengau | lengau.chpc.ac.za (user: jkruger2) | SSH key |
| GCS bucket | gs://stroke-thesis-data-1777893839 | jaimekrugermasters@gmail.com |
| Supabase (DB) | Dashboard → stroke-decision-engine project | .env file |

## What's Still Pending (as of 2026-05-14)

1. **DA complete** — all 10 methods evaluated, CHPC queue empty
2. **FL FedAvg failed** — code bug: `rsna_patient_splits.csv` lacks ICH label columns. Fix needed before FL sweep.
3. **FL sweep** (10 more configs after FedAvg fix)
4. **§6.6 DA results chapter** — all numbers in hand, ready to write
5. **Thesis chapters needing work**: Ch9 (screenshots), Ch10 (4 placeholders)
6. **11 screenshot placeholders** in `thesis/figures/screenshots/`
7. **Production telemetry test** (phone-as-spoke latency measurement)

See `docs/MASTER_STATUS.md` §6 for the full prioritised roadmap.
