"""
Integration tests for the ICH detection API endpoints.

Tests the full HTTP flow for ICH prediction via the ML API routes.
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


class TestICHDemoEndpoint:
    """Tests for POST /api/v1/ml/ich/demo."""

    def test_demo_no_hemorrhage(self, client: TestClient) -> None:
        """Demo prediction without hemorrhage returns valid response."""
        response = client.post(
            "/api/v1/ml/ich/demo",
            json={"simulate_hemorrhage": False},
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 200

        data = response.json()
        assert "probability" in data
        assert "detected" in data
        assert "confidence" in data
        assert "volume_ml" in data
        assert "risk_level" in data
        assert "subtype" in data
        assert "clinical_severity" in data
        assert "model_version" in data

        assert 0 <= data["probability"] <= 1
        assert 0 <= data["confidence"] <= 1
        assert data["volume_ml"] >= 0
        assert data["risk_level"] in ["low", "medium", "high", "critical"]
        assert data["clinical_severity"] in ["none", "small", "moderate", "large", "massive"]

    def test_demo_with_hemorrhage(self, client: TestClient) -> None:
        """Demo prediction with hemorrhage returns valid response."""
        response = client.post(
            "/api/v1/ml/ich/demo",
            json={"simulate_hemorrhage": True},
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 200

        data = response.json()
        assert 0 <= data["probability"] <= 1
        assert "ich-3dunet" in data["model_version"]

    def test_demo_default_request(self, client: TestClient) -> None:
        """Demo with empty body defaults to no hemorrhage."""
        response = client.post(
            "/api/v1/ml/ich/demo",
            json={},
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 200


class TestICHPredictEndpoint:
    """Tests for POST /api/v1/ml/ich/predict (NIfTI upload)."""

    def test_reject_non_nifti(self, client: TestClient) -> None:
        """Rejects files that aren't NIfTI format."""
        response = client.post(
            "/api/v1/ml/ich/predict",
            files={"file": ("scan.png", b"fake image data", "image/png")},
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 400
        assert "NIfTI" in response.json()["detail"]

    def test_reject_missing_file(self, client: TestClient) -> None:
        """Rejects request without file upload."""
        response = client.post(
            "/api/v1/ml/ich/predict",
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 422  # Validation error


class TestMLStatusEndpoint:
    """Tests for GET /api/v1/ml/status."""

    def test_status_includes_ich(self, client: TestClient) -> None:
        """Status endpoint includes ICH service information."""
        response = client.get(
            "/api/v1/ml/status",
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 200

        data = response.json()
        assert "ich" in data
        assert "lvo" in data

        ich = data["ich"]
        assert "ready" in ich
        assert ich["ready"] is True
        assert "model_version" in ich
        assert "ich-3dunet" in ich["model_version"]
        assert "multi_window" in ich

    def test_status_lvo_still_works(self, client: TestClient) -> None:
        """LVO status is still present after ICH integration."""
        response = client.get(
            "/api/v1/ml/status",
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        data = response.json()

        lvo = data["lvo"]
        assert "ready" in lvo
        assert "model_type" in lvo
        assert "model_version" in lvo


class TestExistingLVOEndpoints:
    """Ensure existing LVO endpoints still work after ICH integration."""

    def test_lvo_demo_still_works(self, client: TestClient) -> None:
        """LVO demo endpoint is unaffected by ICH additions."""
        response = client.post(
            "/api/v1/ml/demo",
            json={"simulate_lvo": False},
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 200

        data = response.json()
        assert "probability" in data
        assert "detected" in data
        assert "risk_level" in data

    def test_lvo_predict_rejects_bad_file(self, client: TestClient) -> None:
        """LVO predict still validates file types correctly."""
        response = client.post(
            "/api/v1/ml/predict",
            files={"file": ("data.txt", b"not an image", "text/plain")},
            headers={"X-API-Key": "dev-key-not-for-production"},
        )
        assert response.status_code == 400
