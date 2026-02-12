"""
API Integration Tests.

Tests the full API flow: create case → evaluate → get decision.
Uses FastAPI TestClient for synchronous testing.
"""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app
from stroke_engine.db import create_tables, drop_tables


@pytest.fixture(scope="module")
def client():
    """Create test client with fresh database."""
    # Set up fresh database for tests
    drop_tables()
    create_tables()

    with TestClient(app) as c:
        yield c

    # Clean up
    drop_tables()


class TestHealthEndpoints:
    """Test health check endpoints."""

    def test_health_check(self, client: TestClient):
        """Health endpoint returns healthy status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data

    def test_readiness_includes_database_and_ml_checks(self, client: TestClient):
        """Readiness endpoint returns real dependency checks."""
        response = client.get("/health/ready")
        assert response.status_code == 200
        data = response.json()
        assert "ready" in data
        assert "checks" in data
        assert "database" in data["checks"]
        assert "ml_model" in data["checks"]
        # Database should be up (we created tables in fixture)
        assert data["checks"]["database"] is True

    def test_root_redirects_to_ui(self, client: TestClient):
        """Root path serves the UI."""
        response = client.get("/", follow_redirects=False)
        # Should either return HTML or redirect
        assert response.status_code in [200, 307]


class TestCasesAPI:
    """Test cases CRUD endpoints."""

    def test_create_case_minimal(self, client: TestClient):
        """Can create a case with minimal data."""
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
        )
        assert response.status_code == 201
        data = response.json()
        assert "case_id" in data
        assert data["case"]["center_type"] == "primary"

    def test_create_case_full(self, client: TestClient):
        """Can create a case with full clinical data."""
        now = datetime.now().isoformat()
        onset = (datetime.now() - timedelta(hours=2)).isoformat()

        response = client.post(
            "/api/v1/cases/",
            json={
                "symptom_onset": onset,
                "arrival_time": now,
                "nihss": 14,
                "aspects": 8,
                "sbp_mmhg": 165,
                "dbp_mmhg": 92,
                "glucose_mmol": 6.8,
                "inr": 1.1,
                "platelet_count": 220,
                "age": 72,
                "center_type": "comprehensive",
                "lvo_detected": True,
                "lvo_probability": 0.88,
                "ich_detected": False,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["case"]["nihss"] == 14
        assert data["case"]["aspects"] == 8
        assert data["case"]["lvo_probability"] == 0.88

    def test_get_case(self, client: TestClient):
        """Can retrieve a created case."""
        # Create case first
        create_response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary", "nihss": 10},
        )
        case_id = create_response.json()["case_id"]

        # Retrieve it
        response = client.get(f"/api/v1/cases/{case_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["case_id"] == case_id
        assert data["case"]["nihss"] == 10

    def test_get_case_not_found(self, client: TestClient):
        """Returns 404 for non-existent case."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/cases/{fake_id}")
        assert response.status_code == 404

    def test_list_cases(self, client: TestClient):
        """Can list all cases."""
        # Create a couple cases
        client.post("/api/v1/cases/", json={"center_type": "primary"})
        client.post("/api/v1/cases/", json={"center_type": "comprehensive"})

        response = client.get("/api/v1/cases/")
        assert response.status_code == 200
        data = response.json()
        # Response is {total: N, cases: [...]}
        assert "total" in data
        assert "cases" in data
        assert len(data["cases"]) >= 2

    def test_update_case(self, client: TestClient):
        """Can update an existing case."""
        # Create case
        create_response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary", "nihss": 8},
        )
        case_id = create_response.json()["case_id"]

        # Update it
        response = client.put(
            f"/api/v1/cases/{case_id}",
            json={"nihss": 12, "aspects": 7},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["case"]["nihss"] == 12
        assert data["case"]["aspects"] == 7

    def test_delete_case(self, client: TestClient):
        """Can delete a case."""
        # Create case
        create_response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
        )
        case_id = create_response.json()["case_id"]

        # Delete it
        response = client.delete(f"/api/v1/cases/{case_id}")
        assert response.status_code == 204

        # Verify it's gone
        get_response = client.get(f"/api/v1/cases/{case_id}")
        assert get_response.status_code == 404


class TestDecisionAPI:
    """Test decision evaluation endpoints."""

    def test_evaluate_case(self, client: TestClient):
        """Can evaluate a case and get decision."""
        # Create a tPA-eligible case
        onset = (datetime.now() - timedelta(hours=2)).isoformat()
        create_response = client.post(
            "/api/v1/cases/",
            json={
                "symptom_onset": onset,
                "nihss": 12,
                "aspects": 8,
                "sbp_mmhg": 160,
                "dbp_mmhg": 88,
                "inr": 1.0,
                "platelet_count": 250,
                "glucose_mmol": 6.5,
                "center_type": "primary",
                "ich_detected": False,
            },
        )
        case_id = create_response.json()["case_id"]

        # Evaluate it (POST with JSON body)
        response = client.post(
            "/api/v1/decisions/evaluate",
            json={"case_id": case_id},
        )
        assert response.status_code == 200
        data = response.json()

        # Response is wrapped in "decision"
        decision = data["decision"]
        assert "recommendation" in decision
        assert "confidence" in decision
        assert "tpa_eligibility" in decision
        assert "clinical_steps" in decision

    def test_evaluate_hemorrhage_case(self, client: TestClient):
        """Hemorrhage case gets conservative recommendation."""
        create_response = client.post(
            "/api/v1/cases/",
            json={
                "nihss": 15,
                "center_type": "comprehensive",
                "ich_detected": True,  # Hemorrhage!
            },
        )
        case_id = create_response.json()["case_id"]

        response = client.post(
            "/api/v1/decisions/evaluate",
            json={"case_id": case_id},
        )
        assert response.status_code == 200
        decision = response.json()["decision"]

        # Should be conservative due to hemorrhage
        assert decision["recommendation"] == "conservative"
        # tPA eligibility may be None or have eligible=False
        if decision["tpa_eligibility"] is not None:
            assert decision["tpa_eligibility"]["eligible"] is False

    def test_evaluate_evt_eligible_case(self, client: TestClient):
        """EVT-eligible case at comprehensive center."""
        onset = (datetime.now() - timedelta(hours=3)).isoformat()
        create_response = client.post(
            "/api/v1/cases/",
            json={
                "symptom_onset": onset,
                "nihss": 16,
                "aspects": 9,
                "sbp_mmhg": 155,
                "dbp_mmhg": 85,
                "inr": 1.0,
                "platelet_count": 200,
                "center_type": "comprehensive",
                "lvo_detected": True,
                "lvo_probability": 0.92,
                "ich_detected": False,
            },
        )
        case_id = create_response.json()["case_id"]

        response = client.post(
            "/api/v1/decisions/evaluate",
            json={"case_id": case_id},
        )
        assert response.status_code == 200
        decision = response.json()["decision"]

        # Should have EVT eligibility info
        assert decision["evt_eligibility"] is not None
        assert "clinical_steps" in decision
        assert len(decision["clinical_steps"]) > 0

    def test_evaluate_nonexistent_case(self, client: TestClient):
        """Returns 404 for non-existent case."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        response = client.post(
            "/api/v1/decisions/evaluate",
            json={"case_id": fake_id},
        )
        assert response.status_code == 404

    def test_get_latest_decision(self, client: TestClient):
        """Can retrieve the latest decision for a case."""
        # Create and evaluate a case
        create_response = client.post(
            "/api/v1/cases/",
            json={"nihss": 10, "center_type": "primary"},
        )
        case_id = create_response.json()["case_id"]
        client.post("/api/v1/decisions/evaluate", json={"case_id": case_id})

        # Get latest decision
        response = client.get(f"/api/v1/decisions/case/{case_id}/latest")
        assert response.status_code == 200
        decision = response.json()["decision"]
        assert str(decision["case_id"]) == case_id

    def test_get_decision_by_id(self, client: TestClient):
        """Can retrieve a stored decision by decision_id."""
        create_response = client.post(
            "/api/v1/cases/",
            json={"nihss": 10, "center_type": "primary"},
        )
        case_id = create_response.json()["case_id"]
        eval_response = client.post("/api/v1/decisions/evaluate", json={"case_id": case_id})
        assert eval_response.status_code == 200
        decision_id = eval_response.json()["decision"]["decision_id"]

        response = client.get(f"/api/v1/decisions/{decision_id}")
        assert response.status_code == 200
        data = response.json()["decision"]
        assert data["decision_id"] == decision_id
        assert data["case_id"] == case_id
        assert "recommendation" in data
        assert "confidence" in data


class TestMLAPI:
    """Test ML inference endpoints."""

    def test_ml_status(self, client: TestClient):
        """ML status endpoint returns model info for LVO and ICH."""
        response = client.get("/api/v1/ml/status")
        assert response.status_code == 200
        data = response.json()
        # Status is now nested under 'lvo' and 'ich'
        assert data["lvo"]["ready"] is True
        assert "model_version" in data["lvo"]
        assert "device" in data["lvo"]
        assert data["ich"]["ready"] is True
        assert "model_version" in data["ich"]

    def test_ml_demo_prediction(self, client: TestClient):
        """Demo endpoint returns valid prediction."""
        response = client.post(
            "/api/v1/ml/demo",
            json={"simulate_lvo": False},
        )
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["probability"] <= 1
        assert isinstance(data["detected"], bool)
        assert data["risk_level"] in ["low", "medium", "high"]
        assert "model_version" in data

    def test_ml_demo_with_lvo(self, client: TestClient):
        """Demo with simulated LVO."""
        response = client.post(
            "/api/v1/ml/demo",
            json={"simulate_lvo": True},
        )
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["probability"] <= 1


class TestFullWorkflow:
    """Test complete clinical workflow."""

    def test_end_to_end_workflow(self, client: TestClient):
        """
        Full workflow: create case → run ML → update case → evaluate → get decision.
        """
        # 1. Create initial case
        onset = (datetime.now() - timedelta(hours=1, minutes=30)).isoformat()
        create_response = client.post(
            "/api/v1/cases/",
            json={
                "symptom_onset": onset,
                "nihss": 14,
                "aspects": 8,
                "sbp_mmhg": 162,
                "dbp_mmhg": 90,
                "inr": 1.0,
                "platelet_count": 230,
                "glucose_mmol": 7.2,
                "age": 65,
                "center_type": "thrombectomy",
                "ich_detected": False,
            },
        )
        assert create_response.status_code == 201
        case_id = create_response.json()["case_id"]

        # 2. Run ML demo to get LVO probability
        ml_response = client.post(
            "/api/v1/ml/demo",
            json={"simulate_lvo": True},
        )
        assert ml_response.status_code == 200
        lvo_prob = ml_response.json()["probability"]

        # 3. Update case with ML results
        update_response = client.put(
            f"/api/v1/cases/{case_id}",
            json={
                "lvo_probability": lvo_prob,
                "lvo_detected": lvo_prob > 0.5,
            },
        )
        assert update_response.status_code == 200

        # 4. Evaluate the case
        eval_response = client.post(
            "/api/v1/decisions/evaluate",
            json={"case_id": case_id},
        )
        assert eval_response.status_code == 200
        decision = eval_response.json()["decision"]

        # 5. Verify decision structure
        assert str(decision["case_id"]) == case_id
        assert decision["recommendation"] in [
            "tpa_only",
            "evt_only",
            "bridging",
            "conservative",
            "defer",
        ]
        assert 0 <= decision["confidence"] <= 1
        assert len(decision["clinical_steps"]) > 0

        # 6. Retrieve the decision later
        latest_response = client.get(f"/api/v1/decisions/case/{case_id}/latest")
        assert latest_response.status_code == 200
        latest_decision = latest_response.json()["decision"]
        assert str(latest_decision["case_id"]) == case_id


class TestReportAPI:
    """Test report generation endpoint."""

    def test_get_case_report(self, client: TestClient):
        """Can generate and download PDF report for a case."""
        # Create case
        create_response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary", "nihss": 10},
        )
        case_id = create_response.json()["case_id"]

        # Get report (will evaluate if no decision)
        response = client.get(f"/api/v1/report/case/{case_id}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"
        assert "attachment" in response.headers.get("content-disposition", "")
        # PDF magic bytes
        assert response.content[:4] == b"%PDF"
        assert len(response.content) > 500

    def test_report_case_not_found(self, client: TestClient):
        """Returns 404 for non-existent case."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/report/case/{fake_id}")
        assert response.status_code == 404


class TestValidation:
    """Test input validation."""

    def test_invalid_nihss(self, client: TestClient):
        """Rejects invalid NIHSS score."""
        response = client.post(
            "/api/v1/cases/",
            json={"nihss": 50, "center_type": "primary"},  # Max is 42
        )
        assert response.status_code == 422

    def test_invalid_aspects(self, client: TestClient):
        """Rejects invalid ASPECTS score."""
        response = client.post(
            "/api/v1/cases/",
            json={"aspects": 15, "center_type": "primary"},  # Max is 10
        )
        assert response.status_code == 422

    def test_invalid_blood_pressure(self, client: TestClient):
        """Rejects unreasonable blood pressure."""
        response = client.post(
            "/api/v1/cases/",
            json={"sbp_mmhg": 400, "center_type": "primary"},  # Too high
        )
        assert response.status_code == 422

    def test_invalid_center_type(self, client: TestClient):
        """Rejects invalid center type."""
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "invalid_center"},
        )
        assert response.status_code == 422

    def test_validation_error_has_structured_response(self, client: TestClient):
        """422 responses use structured error shape (error, detail, code, errors)."""
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "invalid_center"},
        )
        assert response.status_code == 422
        data = response.json()
        assert "error" in data
        assert "detail" in data
        assert data.get("code") == "VALIDATION_ERROR"
        assert "errors" in data and isinstance(data["errors"], list)

    def test_not_found_has_structured_response(self, client: TestClient):
        """404 responses use structured error shape (error, detail, code)."""
        response = client.get(
            "/api/v1/cases/00000000-0000-0000-0000-000000000000",
        )
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert "detail" in data
        assert data.get("code") == "NOT_FOUND"
