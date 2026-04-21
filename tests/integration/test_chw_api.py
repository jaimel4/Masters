"""
Integration tests for the CHW Screening API.

Tests the full HTTP flow: POST /api/v1/chw/screen and POST /api/v1/chw/sync.
Uses FastAPI TestClient for synchronous testing.
"""

import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app


@pytest.fixture(scope="module")
def client():
    """Create a test client."""
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _base_request(**overrides):
    """Build a minimal valid CHW screen request."""
    data = {
        "patient_age": 65,
        "patient_sex": "male",
        "fast": {"face_droop": True, "arm_weakness": False, "speech_difficulty": False},
        "symptom_onset_known": True,
        "hours_since_onset": 3.0,
        "patient_consent_given": True,
    }
    data.update(overrides)
    return data


# ===========================================================================
# POST /api/v1/chw/screen
# ===========================================================================


class TestCHWScreenEndpoint:
    """Tests for POST /api/v1/chw/screen."""

    def test_fast_positive_within_window_returns_immediate(self, client: TestClient):
        response = client.post("/api/v1/chw/screen", json=_base_request())
        assert response.status_code == 200
        data = response.json()
        assert data["referral_tier"] == "immediate"
        assert data["fast_positive"] is True
        assert data["consent_recorded"] is True

    def test_fast_negative_returns_safety_net(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(
                fast={"face_droop": False, "arm_weakness": False, "speech_difficulty": False},
            ),
        )
        assert response.status_code == 200
        assert response.json()["referral_tier"] == "safety_net"

    def test_hypertensive_crisis_returns_urgent(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(
                fast={"face_droop": False, "arm_weakness": False, "speech_difficulty": False},
                sbp_mmhg=200,
                dbp_mmhg=120,
            ),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["referral_tier"] == "urgent"
        assert data["bp_category"] == "crisis"

    def test_recurrent_tia_returns_routine(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(
                fast={"face_droop": False, "arm_weakness": False, "speech_difficulty": False},
                similar_episodes_past=True,
                episodes_in_last_month=3,
            ),
        )
        assert response.status_code == 200
        assert response.json()["referral_tier"] == "routine"

    def test_hypoglycaemia_mimic_flagged(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(blood_glucose_mmol=2.0),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["mimic_suspected"] is True
        hypo = [f for f in data["mimic_flags"] if f["condition"] == "Hypoglycaemia"]
        assert len(hypo) == 1
        assert hypo[0]["detected"] is True

    def test_result_has_handover_summary(self, client: TestClient):
        response = client.post("/api/v1/chw/screen", json=_base_request())
        assert response.status_code == 200
        data = response.json()
        assert "handover_summary" in data
        assert len(data["handover_summary"]) > 0

    def test_result_has_action_and_timeframe(self, client: TestClient):
        response = client.post("/api/v1/chw/screen", json=_base_request())
        assert response.status_code == 200
        data = response.json()
        assert "action_required" in data
        assert "time_frame" in data
        assert "facility_instruction" in data

    def test_no_consent_still_works(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(patient_consent_given=False),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["consent_recorded"] is False
        assert any("consent" in w.lower() for w in data["warnings"])

    def test_invalid_age_returns_422(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(patient_age=-5),
        )
        assert response.status_code == 422

    def test_missing_sex_returns_422(self, client: TestClient):
        req = _base_request()
        del req["patient_sex"]
        response = client.post("/api/v1/chw/screen", json=req)
        assert response.status_code == 422

    def test_offline_flag_accepted(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(created_offline=True, chw_id="CHW-042"),
        )
        assert response.status_code == 200

    def test_all_vitals_included(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/screen",
            json=_base_request(sbp_mmhg=130, dbp_mmhg=85, blood_glucose_mmol=6.5),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["bp_category"] == "normal"
        assert data["glucose_category"] == "normal"


# ===========================================================================
# POST /api/v1/chw/sync
# ===========================================================================


class TestCHWSyncEndpoint:
    """Tests for POST /api/v1/chw/sync."""

    def test_sync_single_case(self, client: TestClient):
        response = client.post(
            "/api/v1/chw/sync",
            json={"cases": [{"case": _base_request()}]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["synced_count"] == 1
        assert data["error_count"] == 0
        assert len(data["results"]) == 1
        assert data["results"][0]["synced"] is True

    def test_sync_multiple_cases(self, client: TestClient):
        cases = [
            {"case": _base_request(patient_age=50)},
            {"case": _base_request(patient_age=70, patient_sex="female")},
            {
                "case": _base_request(
                    fast={"face_droop": False, "arm_weakness": False, "speech_difficulty": False},
                    similar_episodes_past=True,
                )
            },
        ]
        response = client.post("/api/v1/chw/sync", json={"cases": cases})
        assert response.status_code == 200
        data = response.json()
        assert data["synced_count"] == 3
        assert data["error_count"] == 0

    def test_sync_empty_batch_rejected(self, client: TestClient):
        response = client.post("/api/v1/chw/sync", json={"cases": []})
        assert response.status_code == 422

    def test_sync_returns_referral_tiers(self, client: TestClient):
        cases = [
            {"case": _base_request()},  # FAST+ <6h → immediate
            {
                "case": _base_request(
                    fast={"face_droop": False, "arm_weakness": False, "speech_difficulty": False},
                    sbp_mmhg=190,
                )
            },  # BP crisis → urgent
        ]
        response = client.post("/api/v1/chw/sync", json={"cases": cases})
        assert response.status_code == 200
        data = response.json()
        tiers = [r["referral_tier"] for r in data["results"]]
        assert "immediate" in tiers
        assert "urgent" in tiers
