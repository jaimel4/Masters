# Stroke Decision Engine — Masters Thesis Plan

## Project Context

**Student**: Working solo with AI assistance  
**Timeline**: 6 months (due ~August 2026)  
**Goal**: Build a clinical-grade *architecture* for stroke decision support, demonstrating FDA-readiness without actual approval  
**Constraints**: No real hospital data (use public datasets + synthetic data)

---

## 6-Month Timeline

### Month 1: Foundation & Architecture (Weeks 1-4) ✅ IN PROGRESS

**Week 1-2: Project Setup** ← CURRENT
- [x] Set up proper Python project structure (src layout, pyproject.toml)
- [ ] Configure development environment (venv, pre-commit hooks, pytest)
- [ ] Set up Git repository
- [x] Create CI/CD pipeline (GitHub Actions for tests, linting)
- [x] Document intended use statement and scope

**Week 3-4: Core Architecture**
- [x] Design and implement service architecture
- [x] Create Pydantic models with full validation
- [x] Implement configuration management (clinical parameters from YAML)
- [ ] Set up database schema (SQLite for dev)
- [x] Create comprehensive logging and audit trail

---

### Month 2: Clinical Logic & Decision Engine (Weeks 5-8)

**Week 5-6: Evidence-Based Parameters**
- [x] Literature review: document source for every clinical threshold
- [x] Create `clinical_parameters.yaml` with citations for all values
- [ ] Implement calibration functions with documented equations
- [ ] Write unit tests for all clinical logic

**Week 7-8: Decision Engine Rebuild**
- [x] Implement proper eligibility evaluation (tPA, EVT)
- [x] Create transparent utility calculation with audit trail
- [x] Implement safety controls and contraindication checks
- [ ] Add uncertainty propagation (confidence intervals)
- [ ] Generate comprehensive decision reports

---

### Month 3: ML Pipeline (Weeks 9-12)

**Week 9-10: Data Pipeline**
- [ ] Set up data pipeline for public datasets (RSNA, ISLES)
- [ ] Implement proper preprocessing (brain windowing, normalization)
- [ ] Create data validation and quality checks
- [ ] Document data provenance

**Week 11-12: Model Training & Validation**
- [ ] Train LVO detection model (or use transfer learning)
- [ ] Implement uncertainty quantification
- [ ] Create model validation framework
- [ ] Document model card

---

### Month 4: Integration & UI (Weeks 13-16)

**Week 13-14: API Layer**
- [x] Basic FastAPI structure
- [ ] Implement proper error handling
- [ ] Create OpenAPI documentation
- [ ] Add authentication

**Week 15-16: User Interface**
- [ ] Build web UI (modern, clinical-appropriate)
- [ ] Implement case workflow
- [ ] Add decision explanation visualizations
- [ ] Create PDF report generation

---

### Month 5: Testing & Documentation (Weeks 17-20)

- [ ] Unit tests (≥80% coverage)
- [ ] Integration tests
- [ ] Clinical validation tests (known cases)
- [ ] Software Requirements Specification
- [ ] Risk Analysis Document

---

### Month 6: Thesis Writing & Polish (Weeks 21-24)

- [ ] Write thesis chapters
- [ ] Create demo video
- [ ] Deploy demo instance
- [ ] Prepare defense presentation

---

## Technical Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11+ |
| Web Framework | FastAPI |
| Database | SQLite (dev) / PostgreSQL (prod) |
| ML Framework | PyTorch + MONAI |
| Testing | pytest |
| CI/CD | GitHub Actions |

---

## Data Strategy

### Public Datasets
- RSNA Intracranial Hemorrhage Dataset
- ISLES 2022 (stroke lesion segmentation)
- CQ500 (head CTs)

### Synthetic Data
Generate realistic patients based on published epidemiology.

---

## Success Criteria

### Minimum Viable
- [ ] Working system with recommendations
- [ ] Evidence-based clinical logic with citations
- [ ] Validation on public dataset
- [ ] Regulatory-style documentation
- [ ] Written thesis

### Stretch Goals
- [ ] Uncertainty quantification
- [ ] Explainability (Grad-CAM)
- [ ] Deployed demo
- [ ] Comparison with existing tools

---

## How to Work With AI Assistant

### Starting Each Session
1. Say "what's next?" — AI reads PROGRESS.md
2. Or specify what you want to work on
3. AI continues from where we left off

### After Each Session
AI updates PROGRESS.md with:
- What was completed
- Any decisions made
- What's next
