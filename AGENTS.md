# AGENTS.md — Instructions for AI Coding Assistants (Codex, Copilot, etc.)

## Project Overview
Stroke Decision Support System — MSc thesis at Stellenbosch University.
**Title:** A Telestroke Decision Support System for South Africa
**Supervisor:** Dr Mkhuseli Ngxande
Research/education only. NOT for clinical use.

## Single Source of Truth
Read `docs/MASTER_STATUS.md` first — it contains:
- Full roadmap with remaining work (§6)
- ML results summary (§4)
- Session history (§12)
- Current CHPC queue status (§6.0)

## Before Making Changes
1. Run tests: `pytest tests/ -v` (2019+ tests must pass)
2. Read files before editing them
3. Clinical changes must align with AHA/ASA guidelines
4. Run tests after changes

## Do NOT
- Remove clinical disclaimers or "research only" labels
- Change clinical thresholds without evidence citations
- Fabricate references — every bib entry must be verifiable
- Force push or destructive git operations
- Add dependencies without discussing first
- Use AI-sounding language in thesis text

## Key Architecture
```
src/stroke_engine/
├── decision/          # 5 engines: engine.py, triage.py, transfer.py, screening.py, followup.py
├── ml/
│   ├── da/            # Domain adaptation: CORAL, DANN, SHOT, TENT, CoTTA
│   ├── federated.py   # FL: FedAvg, FedProx, FedBN, DP-SGD
│   ├── uncertainty.py  # UQ: MC Dropout, TTA, temperature scaling, conformal
│   └── platform.py    # Cross-platform paths (Kaggle/CHPC/local)
├── api/               # FastAPI REST + WebSocket
├── ui/                # Jinja2 templates, PWA
├── analytics/         # KPIs, benchmarking, SPC
└── configs/           # clinical_parameters.yaml

experiments/
├── da/                # DA entrypoints + PBS scripts
├── fl/                # FL entrypoint + PBS scripts
├── ml_training/       # Training/eval scripts
├── results/           # All saved results (JSON, CSV, PDF)
└── notebooks/         # Kaggle notebook builders

thesis/
├── chapters/          # 11 LaTeX chapters
├── figures/           # PDFs + screenshots
├── main.tex           # Master document
└── references.bib     # 230 entries, all verified
```

## ML Results (current best)
- ICH detection: DenseNet-121 AUROC 0.975 (RSNA), 0.832 (CQ500 baseline)
- Domain adaptation: CORAL 0.842 (+1pp), DANN 0.822, SHOT 0.795
- Ischaemic: ISLES 0.811 patient-level
- Outcome: IST Logistic Regression 0.786

## Commands
```bash
source .venv/bin/activate
pytest tests/ -v
ruff check src/ tests/
black src/ tests/
uvicorn src.stroke_engine.api.main:app --reload
```

## CHPC Lengau
- SSH: `ssh lengau` (user jkruger2)
- Scheduler: PBS Pro (qsub/qstat/qdel), NOT Slurm
- GPU queue: `gpu_1`, programme code `CSCI1856`
- Data: `~/lustre/data/rsna/`, `~/lustre/data/cq500/`
- Outputs: `~/lustre/jobs/`
