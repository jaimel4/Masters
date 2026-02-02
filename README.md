# Stroke Decision Engine

A clinical-grade decision support system for acute ischemic stroke management.

## Overview

This system integrates deep learning image analysis with evidence-based clinical decision logic to assist healthcare professionals in evaluating treatment options for stroke patients. It provides:

- **LVO Detection**: AI-powered large vessel occlusion detection from NCCT scans
- **Treatment Recommendations**: Evidence-based recommendations for tPA, EVT, or combined therapy
- **Risk-Benefit Analysis**: Transparent utility calculations with uncertainty quantification
- **Clinical Workflow**: Step-by-step guidance aligned with AHA/ASA guidelines
- **Audit Trail**: Full traceability for every decision

## Architecture

```
NCCT Image → Preprocessing → ML Inference → Decision Engine → Recommendation
                                                    ↓
                                            Safety Controls
                                                    ↓
                                         Clinical Steps (BT)
                                                    ↓
                                          Report Generation
```

## Quick Start

### Prerequisites

- Python 3.11+
- pip or uv package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/stroke-decision-engine.git
cd stroke-decision-engine

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# For ML capabilities
pip install -e ".[all]"
```

### Running the Application

```bash
# Start the web server
uvicorn stroke_engine.api.main:app --reload --port 8000

# Visit http://localhost:8000
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/stroke_engine --cov-report=html
```

## Project Structure

```
stroke-decision-engine/
├── src/stroke_engine/       # Main package
│   ├── api/                 # FastAPI routes
│   ├── core/                # Domain models, config
│   ├── decision/            # Decision engine logic
│   ├── ml/                  # ML inference
│   ├── db/                  # Database models
│   └── ui/                  # Web templates
├── tests/                   # Test suite
├── configs/                 # Configuration files
├── docs/                    # Documentation
├── data/                    # Data files
├── models/                  # Trained ML models
└── notebooks/               # Jupyter notebooks
```

## Documentation

- [Masters Thesis Plan](MASTERS_THESIS_PLAN.md) - Project timeline and scope
- [Progress Tracker](PROGRESS.md) - Current status and next steps
- [Clinical Evidence](docs/clinical_evidence.yaml) - Sources for clinical parameters
- [API Documentation](http://localhost:8000/docs) - Interactive API docs (when running)

## Clinical Basis

All clinical thresholds and decision logic are based on published guidelines and evidence:

- AHA/ASA Guidelines for Early Management of Acute Ischemic Stroke (2019)
- ESO Guidelines on Intravenous Thrombolysis (2021)
- DAWN and DEFUSE 3 Trials (extended window EVT)
- Emberson et al. meta-analysis (tPA time-benefit)
- Saver et al. (EVT time-benefit)

See `docs/clinical_evidence.yaml` for complete citations.

## Development

### Code Style

```bash
# Format code
black src/ tests/

# Lint
ruff check src/ tests/

# Type check
mypy src/
```

### Pre-commit Hooks

```bash
pre-commit install
```

## License

MIT License - See [LICENSE](LICENSE) for details.

## Disclaimer

This software is for research and educational purposes only. It is not FDA-cleared and should not be used for clinical decision-making without appropriate regulatory approval and clinical validation.
