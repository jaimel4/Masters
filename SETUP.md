# New Machine Setup Guide

## 1. Clone the repo

```bash
git clone git@github.com:jaimel4/Masters.git stroke-decision-engine
cd stroke-decision-engine
```

## 2. Python environment

```bash
python3.11 -m venv .venv   # or python3.12+
source .venv/bin/activate
pip install -e ".[dev]"         # Core + test tools
pip install -e ".[ml,viz]"      # Optional: ML inference + plotting
```

## 3. Environment variables

```bash
cp .env.example .env
# For local dev with demo mode (SQLite), defaults are fine.
# For Supabase, fill in DATABASE_URL and SUPABASE_* keys.
```

## 4. Verify tests pass

```bash
pytest tests/ -v  # Should be 2019+ tests, ~89% coverage
```

## 5. Download model checkpoints from Kaggle

```bash
pip install kaggle
# Put your kaggle.json in ~/.kaggle/kaggle.json
kaggle datasets download jaimekruger/rsna-ich-resnet50-checkpoint -p experiments/notebooks/kaggle-dataset-checkpoint/ --unzip
```

This contains all trained models:
- `best_resnet50_ich.pth` (RSNA AUROC 0.973)
- `best_densenet121_ich.pth` (RSNA AUROC 0.975)
- `best_efficientnet_b3_ich.pth` (RSNA AUROC 0.974)
- `aleatoric_densenet121.pth` (dual-head, any 0.9753)
- `ensemble_seed42.pth`, `ensemble_seed123.pth`, `ensemble_seed789.pth`, `ensemble_seed1024.pth`
- `coral_epoch06.pth` (DA CORAL, CQ500 0.842)
- `dann_epoch06.pth` (DA DANN, CQ500 0.822)
- `shot_final.pth` (DA SHOT retuned, CQ500 0.795)
- `tent_final.pth` (DA TENT retuned, CQ500 0.832)
- `finetune_n10_final.pth`, `finetune_n50_final.pth`, `finetune_n100_final.pth`, `finetune_all_final.pth`
- `rsna_patient_splits.csv` (752K patient-stratified splits)

## 6. Data (gitignored, re-downloadable)

| Data | Source | Size | Where to put it |
|------|--------|------|-----------------|
| IST trial data | [IST website](https://www.trialscoordinatingcentre.lshtm.ac.uk/ist/) | 4.6 MB | `data/ist/IST_corrected.csv` |
| Screening dataset | [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) | 312 KB | `data/screening/healthcare-dataset-stroke-data.csv` |
| RSNA ICH 2019 | [Kaggle competition](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection) | 195 GB | Only needed on CHPC |
| CQ500 | [qure.ai](http://headctstudy.qure.ai/) | 3.8 GB | Only needed on CHPC |

## 7. CHPC Lengau access

SSH config (in `~/.ssh/config`):
```
Host lengau
    HostName lengau.chpc.ac.za
    User jkruger2
    IdentityFile ~/.ssh/id_ed25519
```

Data locations on lengau:
- RSNA: `~/lustre/data/rsna/`
- CQ500: `~/lustre/data/cq500/`
- Checkpoints: `~/lustre/checkpoints/`
- Job outputs: `~/lustre/jobs/`
- Venv: `~/lustre/venvs/stroke/`
- Code: `~/lustre/code/stroke-decision-engine/`

## 8. GCS bucket (RSNA backup)

Bucket: `stroke-thesis-data-1777893839` (us-central1)
Account: `jaimekrugermasters@gmail.com`
Contains: RSNA (547 GB) + CQ500 (3.8 GB) + checkpoints (272 MB)

```bash
gcloud auth login
gcloud config set project project-6eccfbbc-d761-4e4c-867
gcloud storage ls gs://stroke-thesis-data-1777893839/
```

## 9. Thesis

LaTeX compilation (needs MacTeX or TeX Live):
```bash
cd thesis
latexmk -pdf main.tex
```

Or use Overleaf (linked to this repo's `thesis/` directory).

## 10. Run the webapp

```bash
source .venv/bin/activate
uvicorn src.stroke_engine.api.main:app --reload
# Open http://localhost:8000
# Spoke login: any username, role=paramedic
# Hub login: any username, role=specialist
```

## 11. Key commands

```bash
source .venv/bin/activate
pytest tests/ -v                                        # All tests
pytest tests/ -v --cov=src/stroke_engine                # With coverage
ruff check src/ tests/                                  # Lint
black src/ tests/                                       # Format
pre-commit run --all-files                              # All hooks
uvicorn src.stroke_engine.api.main:app --reload          # Start server
cd thesis && latexmk -pdf main.tex                      # Compile thesis
```

## 12. AI assistant setup

This repo has:
- `CLAUDE.md` — instructions for Claude Code (project-level)
- `CONTEXT.md` — accumulated knowledge base (gotchas, results, preferences)
- `.claude/agents/` — 13 specialist agents
- `.cursorrules` — instructions for Cursor
- `AGENTS.md` — instructions for Codex/other agents

All point to `docs/MASTER_STATUS.md` as the single source of truth.

### Claude Code global setup

Install Claude Code:
```bash
npm install -g @anthropic-ai/claude-code
```

Install Superpowers plugin (provides TDD, planning, debugging skills):
```bash
claude plugins install superpowers
```

Create your global CLAUDE.md at `~/.claude/CLAUDE.md`:
```markdown
# Global Instructions

## Role
MSc Computer Science student at Stellenbosch University.
Working on a telestroke decision support system thesis.
Supervisor: Dr Mkhuseli Ngxande.

## Superpowers plugin
The Superpowers plugin is installed at user scope. Its skills self-trigger
via the `using-superpowers` meta-skill on session start.

- For non-trivial implementation work: let brainstorming/planning skills run
- For TDD-eligible work: let the test-first workflow drive
- For trivial work (one-line fixes, doc edits): just do it

## Working defaults
- Cite file paths with line numbers: `path/to/file.py:42`
- Prefer `rg` over `grep`, `fd` over `find` when available
- Use `Glob` and `Grep` aggressively before reading whole files
- Direct, concise communication. Skip preamble.
- Ask before destructive actions (git push, db changes)
```

### Cursor setup

The `.cursorrules` file is already in the repo root — Cursor reads it automatically.

### Codex / Copilot / other

The `AGENTS.md` file in the repo root is the standard for non-Claude tools.
`CONTEXT.md` provides the accumulated project knowledge any AI needs.
