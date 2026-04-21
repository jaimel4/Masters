"""
Tests for 2D sensitivity analysis (experiments/sensitivity_2d.py).

Validates that 2D grids generate expected dimensions and return valid recommendations.
"""

import numpy as np
import pytest

from experiments.sensitivity_2d import (
    REC_TO_NUM,
    grid_nihss_age,
    grid_nihss_time,
    grid_time_aspects,
)
from stroke_engine.decision.engine import DecisionEngine


@pytest.fixture
def engine():
    """Create a decision engine instance."""
    return DecisionEngine()


def test_grid_nihss_time_dimensions(engine):
    """Test that NIHSS × time grid has correct dimensions."""
    rows, matrix = grid_nihss_time(engine)

    # NIHSS: 0-42 (43 values), time: 0.5-24h in 0.5h steps (48 values)
    assert len(rows) == 43 * 48, "Expected 43 NIHSS × 48 time points = 2064 rows"
    assert matrix.shape == (48, 43), "Matrix should be (time, nihss)"


def test_grid_nihss_time_recommendations(engine):
    """Test that NIHSS × time grid returns valid recommendations."""
    rows, matrix = grid_nihss_time(engine)

    # Check first row has all expected fields
    assert "nihss" in rows[0]
    assert "time_hours" in rows[0]
    assert "recommendation" in rows[0]
    assert "confidence" in rows[0]
    assert "tpa_eligible" in rows[0]
    assert "evt_eligible" in rows[0]

    # All recommendations should be valid enum values
    valid_recs = {"conservative", "defer", "tpa_only", "evt_only", "bridging"}
    for row in rows:
        assert row["recommendation"] in valid_recs, f"Invalid rec: {row['recommendation']}"

    # Matrix values should be in [0, 4]
    assert matrix.min() >= 0
    assert matrix.max() <= 4


def test_grid_nihss_time_boundaries(engine):
    """Test specific boundary conditions in NIHSS × time grid."""
    rows, matrix = grid_nihss_time(engine)

    # Find early presentation (0.5h), moderate NIHSS (12)
    early_moderate = [r for r in rows if r["nihss"] == 12 and r["time_hours"] == 0.5]
    assert len(early_moderate) == 1
    # Should be bridging or tpa_only (eligible for both windows)
    assert early_moderate[0]["recommendation"] in {"bridging", "tpa_only"}

    # Find late presentation (24h), high NIHSS (20)
    late_severe = [r for r in rows if r["nihss"] == 20 and r["time_hours"] == 24.0]
    assert len(late_severe) == 1
    # At 24h, EVT window is closing, may be evt_only or conservative
    assert late_severe[0]["recommendation"] in {"evt_only", "conservative", "defer"}


def test_grid_nihss_age_dimensions(engine):
    """Test that NIHSS × age grid has correct dimensions."""
    rows, matrix = grid_nihss_age(engine)

    # NIHSS: 0-42 (43 values), age: 18-100 (83 values)
    assert len(rows) == 43 * 83, "Expected 43 NIHSS × 83 ages = 3569 rows"
    assert matrix.shape == (83, 43), "Matrix should be (age, nihss)"


def test_grid_nihss_age_recommendations(engine):
    """Test that NIHSS × age grid returns valid recommendations."""
    rows, matrix = grid_nihss_age(engine)

    valid_recs = {"conservative", "defer", "tpa_only", "evt_only", "bridging"}
    for row in rows:
        assert row["recommendation"] in valid_recs

    # Matrix values should be in [0, 4]
    assert matrix.min() >= 0
    assert matrix.max() <= 4


def test_grid_time_aspects_dimensions(engine):
    """Test that time × ASPECTS grid has correct dimensions."""
    rows, matrix = grid_time_aspects(engine)

    # Time: 0.5-24h in 0.5h steps (48 values), ASPECTS: 0-10 (11 values)
    assert len(rows) == 48 * 11, "Expected 48 time × 11 ASPECTS = 528 rows"
    assert matrix.shape == (11, 48), "Matrix should be (aspects, time)"


def test_grid_time_aspects_recommendations(engine):
    """Test that time × ASPECTS grid returns valid recommendations."""
    rows, matrix = grid_time_aspects(engine)

    valid_recs = {"conservative", "defer", "tpa_only", "evt_only", "bridging"}
    for row in rows:
        assert row["recommendation"] in valid_recs

    # Matrix values should be in [0, 4]
    assert matrix.min() >= 0
    assert matrix.max() <= 4


def test_grid_time_aspects_low_aspects_no_evt(engine):
    """Test that low ASPECTS (0-3) excludes EVT but not necessarily tPA.

    ASPECTS measures early ischemic change and contraindicates EVT
    (poor tissue viability), but does not contraindicate tPA. With the
    EU framework, tPA-eligible patients with low ASPECTS may still
    receive tPA_only recommendations within the treatment window.
    """
    rows, matrix = grid_time_aspects(engine)

    # Find cases with very low ASPECTS (1)
    low_aspects_cases = [r for r in rows if r["aspects"] == 1 and r["time_hours"] <= 4.5]
    # EVT should not be recommended for ASPECTS=1
    evt_count = sum(1 for r in low_aspects_cases if r["recommendation"] in ("evt_only", "bridging"))
    assert evt_count == 0, "Expected no EVT/bridging for ASPECTS=1 (poor tissue viability)"


def test_rec_to_num_mapping():
    """Test that recommendation-to-number mapping is complete."""
    expected_recs = {"conservative", "defer", "tpa_only", "evt_only", "bridging"}
    assert set(REC_TO_NUM.keys()) == expected_recs, "REC_TO_NUM should cover all recommendations"
    assert set(REC_TO_NUM.values()) == {0, 1, 2, 3, 4}, "REC_TO_NUM should map to 0-4"


def test_grid_consistency_across_runs(engine):
    """Test that grids are deterministic (same input → same output)."""
    rows1, matrix1 = grid_nihss_time(engine)
    rows2, matrix2 = grid_nihss_time(engine)

    # Should be identical
    assert len(rows1) == len(rows2)
    assert np.array_equal(matrix1, matrix2), "Grid should be deterministic"


def test_grid_coverage(engine):
    """Test that grids cover full parameter ranges."""
    # NIHSS × time
    rows, _ = grid_nihss_time(engine)
    nihss_vals = {r["nihss"] for r in rows}
    time_vals = {r["time_hours"] for r in rows}
    assert nihss_vals == set(range(0, 43)), "NIHSS should cover 0-42"
    assert len(time_vals) == 48, "Time should have 48 points (0.5h to 24h)"

    # NIHSS × age
    rows, _ = grid_nihss_age(engine)
    age_vals = {r["age"] for r in rows}
    assert age_vals == set(range(18, 101)), "Age should cover 18-100"

    # Time × ASPECTS
    rows, _ = grid_time_aspects(engine)
    aspects_vals = {r["aspects"] for r in rows}
    assert aspects_vals == set(range(0, 11)), "ASPECTS should cover 0-10"
