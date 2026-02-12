"""
Integration tests for triage sync and persistence API endpoints.

Tests cover:
- POST /api/v1/triage/sync — batch sync with single/multiple cases
- POST /api/v1/triage/sync — validation (empty, over limit)
- GET /api/v1/triage/cases — list persisted cases
- GET /api/v1/triage/cases/{id} — retrieve single case + result
- POST /api/v1/triage/evaluate?persist=true — persist on evaluate
- POST /api/v1/triage/evaluate (default) — does NOT persist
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


def _race_case(age=72):
    """Helper: a RACE-positive triage request body."""
    return {
        "age": age,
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
        "created_offline": True,
    }


# ---------------------------------------------------------------------------
# POST /sync
# ---------------------------------------------------------------------------


class TestTriageSyncEndpoint:
    """Tests for POST /api/v1/triage/sync."""

    def test_sync_single_case(self, client: TestClient):
        """Syncing one case should return synced_count=1 and a result."""
        response = client.post(
            "/api/v1/triage/sync",
            json={"cases": [{"case": _race_case()}]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["synced_count"] == 1
        assert data["error_count"] == 0
        assert len(data["results"]) == 1
        assert data["results"][0]["synced"] is True
        assert data["results"][0]["result"]["stroke_suspected"] is True

    def test_sync_multiple_cases(self, client: TestClient):
        """Syncing multiple cases should return results for each."""
        response = client.post(
            "/api/v1/triage/sync",
            json={
                "cases": [
                    {"case": _race_case(age=55)},
                    {"case": _race_case(age=80)},
                    {"case": _race_case(age=45)},
                ]
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["synced_count"] == 3
        assert len(data["results"]) == 3

    def test_sync_empty_returns_422(self, client: TestClient):
        """Empty cases list should return 422."""
        response = client.post(
            "/api/v1/triage/sync",
            json={"cases": []},
        )
        assert response.status_code == 422

    def test_sync_over_limit_returns_422(self, client: TestClient):
        """More than 50 cases should return 422."""
        cases = [{"case": _race_case()} for _ in range(51)]
        response = client.post(
            "/api/v1/triage/sync",
            json={"cases": cases},
        )
        assert response.status_code == 422

    def test_sync_case_ids_are_unique(self, client: TestClient):
        """Each synced case should have a unique case_id."""
        response = client.post(
            "/api/v1/triage/sync",
            json={
                "cases": [
                    {"case": _race_case()},
                    {"case": _race_case()},
                ]
            },
        )
        data = response.json()
        ids = [r["case_id"] for r in data["results"]]
        assert len(set(ids)) == 2

    def test_sync_offline_flag_preserved(self, client: TestClient):
        """Offline flag should be reflected in the persisted case."""
        payload = _race_case()
        payload["created_offline"] = True
        response = client.post(
            "/api/v1/triage/sync",
            json={"cases": [{"case": payload}]},
        )
        assert response.status_code == 200
        case_id = response.json()["results"][0]["case_id"]

        # Retrieve the case and verify
        get_resp = client.get(f"/api/v1/triage/cases/{case_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["created_offline"] is True

    def test_sync_result_contains_expected_fields(self, client: TestClient):
        """Each sync result item should contain the standard triage result fields."""
        response = client.post(
            "/api/v1/triage/sync",
            json={"cases": [{"case": _race_case()}]},
        )
        result = response.json()["results"][0]["result"]
        for field in ["stroke_suspected", "lvo_suspected", "urgency", "scale_used", "confidence"]:
            assert field in result


# ---------------------------------------------------------------------------
# GET /cases
# ---------------------------------------------------------------------------


class TestTriageCasesEndpoint:
    """Tests for GET /api/v1/triage/cases."""

    def test_list_cases_returns_200(self, client: TestClient):
        """List endpoint should return 200 with total and cases."""
        response = client.get("/api/v1/triage/cases")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "cases" in data
        assert isinstance(data["cases"], list)

    def test_list_cases_after_sync(self, client: TestClient):
        """After syncing, list should include synced cases."""
        # Count before
        before = client.get("/api/v1/triage/cases").json()["total"]

        # Sync one
        client.post(
            "/api/v1/triage/sync",
            json={"cases": [{"case": _race_case()}]},
        )

        after = client.get("/api/v1/triage/cases").json()["total"]
        assert after == before + 1

    def test_list_cases_pagination(self, client: TestClient):
        """Pagination should limit and offset results."""
        response = client.get("/api/v1/triage/cases?limit=2&offset=0")
        assert response.status_code == 200
        data = response.json()
        assert len(data["cases"]) <= 2

    def test_list_case_includes_result(self, client: TestClient):
        """Each listed case should include its triage result."""
        # Sync a case first
        sync_resp = client.post(
            "/api/v1/triage/sync",
            json={"cases": [{"case": _race_case()}]},
        )
        case_id = sync_resp.json()["results"][0]["case_id"]

        # List and find it
        list_resp = client.get("/api/v1/triage/cases?limit=200")
        cases = list_resp.json()["cases"]
        matched = [c for c in cases if c["case_id"] == case_id]
        assert len(matched) == 1
        assert matched[0]["result"] is not None
        assert matched[0]["result"]["stroke_suspected"] is True


# ---------------------------------------------------------------------------
# GET /cases/{case_id}
# ---------------------------------------------------------------------------


class TestTriageCaseDetailEndpoint:
    """Tests for GET /api/v1/triage/cases/{case_id}."""

    def test_get_case_returns_200(self, client: TestClient):
        """Getting a synced case by ID should return 200."""
        sync_resp = client.post(
            "/api/v1/triage/sync",
            json={"cases": [{"case": _race_case()}]},
        )
        case_id = sync_resp.json()["results"][0]["case_id"]

        response = client.get(f"/api/v1/triage/cases/{case_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["case_id"] == case_id
        assert data["result"] is not None

    def test_get_case_not_found(self, client: TestClient):
        """Getting a non-existent case should return 404."""
        response = client.get("/api/v1/triage/cases/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 404

    def test_get_case_synced_at_set(self, client: TestClient):
        """Synced cases should have synced_at timestamp."""
        sync_resp = client.post(
            "/api/v1/triage/sync",
            json={"cases": [{"case": _race_case()}]},
        )
        case_id = sync_resp.json()["results"][0]["case_id"]

        response = client.get(f"/api/v1/triage/cases/{case_id}")
        assert response.json()["synced_at"] is not None


# ---------------------------------------------------------------------------
# POST /evaluate with persist
# ---------------------------------------------------------------------------


class TestEvaluatePersistence:
    """Tests for the persist query parameter on POST /evaluate."""

    def test_evaluate_persist_true_saves_case(self, client: TestClient):
        """persist=true should save the case to the database."""
        before = client.get("/api/v1/triage/cases").json()["total"]

        response = client.post(
            "/api/v1/triage/evaluate?persist=true",
            json=_race_case(),
        )
        assert response.status_code == 200

        after = client.get("/api/v1/triage/cases").json()["total"]
        assert after == before + 1

    def test_evaluate_default_does_not_persist(self, client: TestClient):
        """Default evaluate (no persist param) should NOT save to database."""
        before = client.get("/api/v1/triage/cases").json()["total"]

        response = client.post(
            "/api/v1/triage/evaluate",
            json=_race_case(),
        )
        assert response.status_code == 200

        after = client.get("/api/v1/triage/cases").json()["total"]
        assert after == before

    def test_evaluate_persist_false_does_not_persist(self, client: TestClient):
        """persist=false should NOT save to database."""
        before = client.get("/api/v1/triage/cases").json()["total"]

        response = client.post(
            "/api/v1/triage/evaluate?persist=false",
            json=_race_case(),
        )
        assert response.status_code == 200

        after = client.get("/api/v1/triage/cases").json()["total"]
        assert after == before
