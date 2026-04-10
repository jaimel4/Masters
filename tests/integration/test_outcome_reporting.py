"""
Integration tests for outcome reporting endpoint.

Tests cover:
- Reporting 90-day mRS outcomes
- Reporting mortality
- Reporting symptomatic ICH
- Multiple outcome updates
- Validation of outcome data
"""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app
from stroke_engine.db import TelestrokeSessionORM, engine


@pytest.fixture(scope="module")
def client():
    """Create a test client."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def clear_sessions():
    """Clear telestroke sessions from database between tests."""
    with engine.connect() as conn:
        conn.execute(TelestrokeSessionORM.__table__.delete())
        conn.commit()
    yield
    with engine.connect() as conn:
        conn.execute(TelestrokeSessionORM.__table__.delete())
        conn.commit()


def _create_session(client: TestClient) -> str:
    """Helper to create a session and return its ID."""
    resp = client.post(
        "/api/v1/telestroke/sessions",
        json={
            "case_id": str(uuid4()),
            "spoke_facility_name": "District Hospital",
            "spoke_facility_tier": "district",
        },
    )
    assert resp.status_code == 201
    return resp.json()["session"]["session_id"]


class TestOutcomeReporting:
    """Tests for /api/v1/telestroke/sessions/{id}/outcomes endpoint."""

    def test_report_90day_mrs_outcome(self, client: TestClient):
        """Should successfully report 90-day mRS outcome."""
        session_id = _create_session(client)

        # Report 90-day mRS
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_90day_mrs": 2,
                "outcome_90day_assessed_at": datetime.now().isoformat(),
            },
        )

        assert resp.status_code == 200
        data = resp.json()["session"]
        assert data["outcome_90day_mrs"] == 2
        assert data["outcome_90day_assessed_at"] is not None

    def test_report_mortality_outcome(self, client: TestClient):
        """Should successfully report mortality."""
        session_id = _create_session(client)

        # Report mortality
        death_date = datetime.now() - timedelta(days=10)
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_mortality": True,
                "outcome_mortality_date": death_date.isoformat(),
                "outcome_90day_mrs": 6,  # mRS 6 = death
            },
        )

        assert resp.status_code == 200
        data = resp.json()["session"]
        assert data["outcome_mortality"] is True
        assert data["outcome_mortality_date"] is not None
        assert data["outcome_90day_mrs"] == 6

    def test_report_sich_outcome(self, client: TestClient):
        """Should successfully report symptomatic ICH."""
        session_id = _create_session(client)

        # Report sICH within 24h
        sich_time = datetime.now() - timedelta(hours=18)
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_sich": True,
                "outcome_sich_detected_at": sich_time.isoformat(),
                "outcome_notes": "Symptomatic ICH detected on 18h follow-up CT",
            },
        )

        assert resp.status_code == 200
        data = resp.json()["session"]
        assert data["outcome_sich"] is True
        assert data["outcome_sich_detected_at"] is not None
        assert "Symptomatic ICH" in data["outcome_notes"]

    def test_report_complete_outcomes(self, client: TestClient):
        """Should successfully report all outcome fields at once."""
        session_id = _create_session(client)

        # Report complete outcome data
        assessment_date = datetime.now()
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_90day_mrs": 1,
                "outcome_90day_assessed_at": assessment_date.isoformat(),
                "outcome_mortality": False,
                "outcome_sich": False,
                "outcome_notes": "Good recovery, mRS 1 at 90 days. No complications.",
            },
        )

        assert resp.status_code == 200
        data = resp.json()["session"]
        assert data["outcome_90day_mrs"] == 1
        assert data["outcome_mortality"] is False
        assert data["outcome_sich"] is False
        assert "Good recovery" in data["outcome_notes"]

    def test_update_outcomes_multiple_times(self, client: TestClient):
        """Should allow updating outcomes as data becomes available."""
        session_id = _create_session(client)

        # First update: report early sICH status
        resp1 = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_sich": False,
                "outcome_notes": "No sICH at 24h",
            },
        )
        assert resp1.status_code == 200

        # Second update: add 90-day mRS later
        resp2 = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_90day_mrs": 3,
                "outcome_90day_assessed_at": datetime.now().isoformat(),
                "outcome_notes": "mRS 3 at 90 days",
            },
        )
        assert resp2.status_code == 200
        data = resp2.json()["session"]
        assert data["outcome_90day_mrs"] == 3
        assert data["outcome_sich"] is False  # Previous value preserved

    def test_reject_invalid_mrs_score(self, client: TestClient):
        """Should reject mRS score outside valid range (0-6)."""
        session_id = _create_session(client)

        # Try invalid mRS score
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_90day_mrs": 7,  # Invalid: must be 0-6
            },
        )

        assert resp.status_code == 422  # Validation error

    def test_reject_empty_outcome_request(self, client: TestClient):
        """Should reject request with no outcome data."""
        session_id = _create_session(client)

        # Empty outcome request
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={},
        )

        assert resp.status_code == 422
        assert "No outcome data provided" in resp.text

    def test_report_outcomes_for_nonexistent_session(self, client: TestClient):
        """Should return 404 for non-existent session."""
        fake_id = str(uuid4())

        resp = client.patch(
            f"/api/v1/telestroke/sessions/{fake_id}/outcomes",
            json={
                "outcome_90day_mrs": 2,
            },
        )

        assert resp.status_code == 404

    def test_outcome_notes_field_text_storage(self, client: TestClient):
        """Should handle long free-text outcome notes."""
        session_id = _create_session(client)

        long_notes = (
            "Patient presented with right hemiparesis, NIHSS 12. "
            "Received alteplase at 90 minutes. Clinical improvement noted at 24h. "
            "Discharged to rehabilitation facility on day 5. "
            "90-day assessment: mRS 2, slight disability, able to walk without assistance. "
            "No recurrent events. Compliance with antiplatelet therapy confirmed."
        )

        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/outcomes",
            json={
                "outcome_90day_mrs": 2,
                "outcome_notes": long_notes,
            },
        )

        assert resp.status_code == 200
        data = resp.json()["session"]
        assert data["outcome_notes"] == long_notes
