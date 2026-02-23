# CLAUDE.md — Project Instructions for AI Assistants

## Project Overview
Stroke Decision Support System — Masters thesis project for South African healthcare context.
Research/education only. NOT for clinical use.

**Thesis title:** Bridging the Gap: A Telestroke Decision Support System with Offline-Capable Mobile Triage for Resource-Constrained Settings in South Africa

## Supervisor Feedback (Feb 2026) — CRITICAL CONTEXT

Supervisor directed a pivot from software-engineering-focused to **research-heavy MSc**:

> "one would first look into the availability of datasets for stroke detection, what are the available tools and how its done. Once you get that you look into a simplest algorithm say SVM then you scale up to LLMs or CNNs. In addition, you then find metrics to evaluate the models you have on the benchmark dataset. Also do visualization. This will not need ethical clearance as you will be using available datasets. For computation, we have to look for AWS or GoogleColab."

**What this means for the thesis:**
1. Dataset survey (what's available for stroke/ICH detection)
2. Classical ML baselines (SVM, Logistic Regression, Random Forest) on handcrafted features
3. Deep learning (ResNet-50 with multi-window CT, Kuo et al. 2019)
4. Benchmark evaluation with proper metrics (AUROC, sensitivity, specificity, bootstrap CIs)
5. Visualization (ROC curves, confusion matrices, Grad-CAM, training curves)
6. External validation on CQ500 dataset
7. Computation on Google Colab (supervisor's research funds available)

## Current Priority (as of Feb 2026)

**Phase 5 — ML Research Pipeline** (NEW, active)
- Dataset: RSNA 2019 ICH Detection (~675K DICOM slices, 6 subtypes)
- Training pipeline built in `experiments/ml_training/` — needs real data to run
- Data download strategy: Google Colab (dataset too large for local, ~70GB+)
- External validation: CQ500 (Chilamkurthy et al., 2018)
- See `docs/ML_RESEARCH_PLAN.md` for full plan

**Phase 4 — Thesis Writing** (paused, near-complete)
- All 7 chapters drafted, examiner critique applied (62/65 items resolved)
- LaTeX conversion: Ch2 fully updated (Section 2.7 expanded to 11 subsections, de-AI'd, 84 bib entries), 6 chapters remaining
- 3 user verification tasks pending (Dyers 2014, 14 Ch2 refs, Wasserman 2009)
- Git remote: SSH (`git@github.com:jaimel4/Masters.git`)

## Before Making Changes
1. **Run tests first**: `pytest tests/ -v` — all 354+ tests must pass
2. **Read before editing**: Always read a file before modifying it
3. **Check clinical accuracy**: Any changes to decision logic must align with AHA/ASA guidelines
4. **Run tests after**: Verify nothing broke

## Do NOT
- Remove clinical disclaimers or "research only" labels
- Change clinical thresholds without evidence citations
- Modify `configs/clinical_parameters.yaml` without updating evidence references
- Delete or overwrite uncommitted work without asking
- Force push or destructive git operations
- Add dependencies without discussing with user first

## Key Commands
```bash
# Activate environment
source .venv/bin/activate

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src/stroke_engine --cov-report=term-missing

# Run ML training tests only
pytest tests/experiments/test_ml_training.py -v

# Run ML pipeline with synthetic data (no real dataset needed)
python experiments/ml_training/train_baselines.py --synthetic
python experiments/ml_training/train_deep.py --synthetic --epochs 5
python experiments/ml_training/compare_models.py

# Lint
ruff check src/ tests/

# Format
black src/ tests/

# Start server
uvicorn src.stroke_engine.api.main:app --reload
```

## Architecture

### Decision Support System (built, 95% complete)
- **3 decision engines**: `decision/engine.py` (standard), `decision/triage.py` (prehospital), `decision/transfer.py` (inter-hospital)
- **Domain models**: `core/models.py` (Pydantic v2) — StrokeCase, DecisionResult, TriageCase, TransferDecision, TelestrokeSession
- **Clinical config**: `configs/clinical_parameters.yaml` — evidence-based with AHA/ASA citations
- **ML inference**: LVO (ResNet) + ICH (3D U-Net + trained 2D ResNet-50). Both optional.
- **Database**: SQLite via SQLAlchemy. Repository pattern in `db/repository.py`
- **API**: FastAPI with optional API key auth. Routes in `api/routes/`
- **UI**: Jinja2 templates + PWA (offline triage via service worker + IndexedDB)

### ML Training Pipeline (built, needs real data)
- **Location**: `experiments/ml_training/`
- **Dataset**: `datasets.py` — RSNA 2019 DICOM loader, CQ500 loader, patient-level splitting, synthetic fallback
- **Features**: `features.py` — Handcrafted features (~60-dim: histogram, GLCM texture, spatial)
- **Models**: `models.py` — MultiWindowResNet50 (6-class multi-label)
- **Training**: `train_baselines.py` (SVM/LR/RF + GridSearchCV), `train_deep.py` (ResNet-50 + AdamW + cosine)
- **Evaluation**: `evaluate.py` — AUROC, bootstrap CIs, optimal thresholds
- **Visualization**: `visualization.py` — ROC curves, confusion matrices, Grad-CAM
- **Comparison**: `compare_models.py` — Unified model comparison tables + thesis figures
- **Config**: `experiments/ml_training/configs/default.yaml` — all hyperparameters
- **Notebook**: `experiments/notebooks/RSNA_ICH_Training.ipynb` — end-to-end reproducible pipeline
- **Tests**: `tests/experiments/test_ml_training.py` — 100+ tests, all pass with synthetic data
- **Production integration**: `src/stroke_engine/ml/models.py` has `MultiWindowICHDetector`, `ich_inference.py` has `load_trained_model()`

### Data Situation
- **RSNA 2019**: NOT local (too large, ~70GB+). Training on **Kaggle Notebooks** (data already there)
- **CQ500**: NOT downloaded yet (external validation — do after RSNA training)
- **Kaggle notebook**: https://www.kaggle.com/code/jaimekruger/rsna-ich-classical-ml-vs-deep-learning (private, GPU, RSNA attached)
- **Kaggle API**: Configured at `~/.kaggle/kaggle.json` (username: jaimekruger)
- **After training**: Download checkpoints + figures + metrics from Kaggle Output tab → `experiments/results/`

## Key Files for ML Research
```
experiments/
├── ml_training/
│   ├── configs/default.yaml    # All hyperparameters
│   ├── datasets.py             # RSNA/CQ500 loaders + synthetic
│   ├── features.py             # Handcrafted feature extraction
│   ├── models.py               # MultiWindowResNet50
│   ├── train_baselines.py      # SVM, LR, RF training
│   ├── train_deep.py           # ResNet-50 training
│   ├── evaluate.py             # Metrics + bootstrap CIs
│   ├── visualization.py        # ROC, confusion, Grad-CAM
│   └── compare_models.py       # Model comparison tables/figures
├── notebooks/
│   └── RSNA_ICH_Training.ipynb # End-to-end Colab notebook
├── cases/                      # Synthetic decision engine cases (Phase 3)
├── results/                    # Output: metrics, checkpoints
└── figures/                    # Output: thesis-ready PDFs
```

## Session Continuity
- **PROGRESS.md**: Full session log with every change made (39+ sessions)
- **This file (CLAUDE.md)**: Architecture, priorities, key context
- **docs/ML_RESEARCH_PLAN.md**: Detailed plan for ML pipeline execution
- **Critique files**: `docs/CHAPTER_*_CRITIQUE.md` — examiner feedback per chapter
- Always read PROGRESS.md at start of session to understand where we left off
