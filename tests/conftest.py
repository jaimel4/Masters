"""Pytest configuration and fixtures."""

import os
import sys
from pathlib import Path

# Force SQLite for tests, regardless of .env file
os.environ["DATABASE_URL"] = "sqlite:///./test_stroke_engine.db"

# Ensure project root is on sys.path so ``experiments`` package imports work
# from entrypoint tests (e.g. tests/unit/entrypoints/da/coral/test_run_coral.py).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from datetime import datetime, timedelta  # noqa: E402

import pytest  # noqa: E402

from stroke_engine.core.models import CenterType, StrokeCase  # noqa: E402


@pytest.fixture
def base_case() -> StrokeCase:
    """Create a base stroke case for testing."""
    now = datetime.now()
    return StrokeCase(
        symptom_onset=now - timedelta(hours=2),
        arrival_time=now - timedelta(minutes=30),
        nihss=12,
        aspects=8,
        sbp_mmhg=160,
        dbp_mmhg=90,
        glucose_mmol=7.0,
        inr=1.0,
        platelet_count=250,
        age=68,
        weight_kg=75,
        center_type=CenterType.PRIMARY,
        lvo_probability=0.75,
        lvo_detected=True,
        ich_detected=False,
        on_anticoagulation=False,
    )


@pytest.fixture
def tpa_eligible_case(base_case: StrokeCase) -> StrokeCase:
    """Case eligible for tPA."""
    return base_case


@pytest.fixture
def tpa_ineligible_high_bp(base_case: StrokeCase) -> StrokeCase:
    """Case ineligible due to high blood pressure."""
    base_case.sbp_mmhg = 195
    return base_case


@pytest.fixture
def tpa_ineligible_late(base_case: StrokeCase) -> StrokeCase:
    """Case ineligible due to late presentation."""
    base_case.symptom_onset = datetime.now() - timedelta(hours=6)
    return base_case


@pytest.fixture
def evt_eligible_case(base_case: StrokeCase) -> StrokeCase:
    """Case eligible for EVT."""
    base_case.lvo_probability = 0.85
    base_case.lvo_detected = True
    base_case.aspects = 9
    return base_case


@pytest.fixture
def hemorrhage_case(base_case: StrokeCase) -> StrokeCase:
    """Case with hemorrhage detected."""
    base_case.ich_detected = True
    return base_case


@pytest.fixture
def minimal_case() -> StrokeCase:
    """Case with minimal data."""
    return StrokeCase(
        center_type=CenterType.PRIMARY,
    )
