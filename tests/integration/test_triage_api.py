"""
Integration tests for the Triage API.

Tests the full HTTP flow: POST /api/v1/triage/evaluate with various
clinical scenarios. Uses FastAPI TestClient for synchronous testing.
"""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app


@pytest.fixture(scope="module")
def client():
    """Create a test client."""
    with TestClient(app) as c:
        yield c


class TestTriageEvaluateEndpoint:
    """Tests for POST /api/v1/triage/evaluate."""

    def test_race_positive_returns_200(self, client: TestClient):
        """RACE-positive case should return 200 with triage result."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "age": 72,
                "sex": "male",
                "symptom_onset": (datetime.now() - timedelta(hours=1)).isoformat(),
                "race": {
                    "facial_palsy": 2,
                    "arm_motor": 2,
                    "leg_motor": 1,
                    "gaze_deviation": 1,
                    "aphasia_agnosia": 0,
                },
                "sbp_mmhg": 170,
                "estimated_transfer_minutes": 45,
            },
        )
        assert response.status_code == 200
        data = response.json()
        result = data["result"]
        assert result["stroke_suspected"] is True
        assert result["lvo_suspected"] is True
        assert result["urgency"] == "emergent"
        assert result["scale_used"] == "race"

    def test_lams_positive_returns_200(self, client: TestClient):
        """LAMS-positive case should return 200."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "age": 65,
                "sex": "female",
                "symptom_onset": (datetime.now() - timedelta(hours=2)).isoformat(),
                "lams": {
                    "facial_droop": 1,
                    "arm_drift": 2,
                    "grip_strength": 2,
                },
                "on_blood_thinners": True,
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["lvo_suspected"] is True
        assert result["scale_used"] == "lams"

    def test_fast_only_returns_200(self, client: TestClient):
        """FAST-only case should return 200 with lower specificity."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "fast": {
                    "face_droop": True,
                    "arm_weakness": True,
                    "speech_difficulty": False,
                },
                "symptom_onset": (datetime.now() - timedelta(minutes=90)).isoformat(),
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["stroke_suspected"] is True
        assert result["lvo_suspected"] is False
        assert result["scale_used"] == "fast"

    def test_minimal_input_returns_200(self, client: TestClient):
        """Empty body should still return 200 (degraded mode)."""
        response = client.post("/api/v1/triage/evaluate", json={})
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["scale_used"] == "none"
        assert result["confidence_level"] == "low"
        assert len(result["missing_data"]) > 0

    def test_result_shape(self, client: TestClient):
        """Response should contain all expected fields."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "race": {"facial_palsy": 1, "arm_motor": 1},
                "sbp_mmhg": 150,
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]

        expected_fields = [
            "case_id",
            "stroke_suspected",
            "lvo_suspected",
            "lvo_probability",
            "urgency",
            "recommended_destination",
            "transfer_recommended",
            "scale_used",
            "scale_score",
            "confidence",
            "confidence_level",
            "warnings",
            "missing_data",
            "immediate_actions",
            "engine_version",
        ]
        for field in expected_fields:
            assert field in result, f"Missing field: {field}"

    def test_invalid_race_value_returns_422(self, client: TestClient):
        """Out-of-range RACE value should return 422."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "race": {
                    "facial_palsy": 5,  # max is 2
                },
            },
        )
        assert response.status_code == 422

    def test_offline_flag_passed_through(self, client: TestClient):
        """created_offline flag should be accepted."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "created_offline": True,
                "fast": {"face_droop": True, "arm_weakness": False},
            },
        )
        assert response.status_code == 200

    def test_location_data_accepted(self, client: TestClient):
        """GPS and province data should be accepted without error."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "province": "Limpopo",
                "gps_latitude": -23.9,
                "gps_longitude": 29.4,
                "facility_tier": "phc",
                "fast": {"face_droop": True, "arm_weakness": True, "speech_difficulty": True},
                "symptom_onset": (datetime.now() - timedelta(hours=1)).isoformat(),
            },
        )
        assert response.status_code == 200


class TestTriageEdgeCases:
    """Edge case tests for the triage endpoint."""

    def test_wake_up_stroke_accepted(self, client: TestClient):
        """Wake-up stroke flag should be accepted and reflected in warnings."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "wake_up_stroke": True,
                "race": {
                    "facial_palsy": 2,
                    "arm_motor": 2,
                    "leg_motor": 1,
                    "gaze_deviation": 1,
                },
            },
        )
        assert response.status_code == 200
        result = response.json()["result"]
        # Should warn about unknown onset
        assert any("unknown" in w.lower() or "imaging" in w.lower() for w in result["warnings"])

    def test_very_high_bp_flagged(self, client: TestClient):
        """SBP > 220 should appear in immediate actions."""
        response = client.post(
            "/api/v1/triage/evaluate",
            json={
                "sbp_mmhg": 235,
                "race": {
                    "facial_palsy": 1,
                    "arm_motor": 1,
                    "leg_motor": 0,
                    "gaze_deviation": 0,
                },
                "symptom_onset": (datetime.now() - timedelta(minutes=45)).isoformat(),
            },
        )
        assert response.status_code == 200
        actions = response.json()["result"]["immediate_actions"]
        actions_text = " ".join(actions).lower()
        assert "sbp" in actions_text or "bp" in actions_text
