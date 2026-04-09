"""Integration tests for JWT authentication in the API.

Tests that JWT auth is properly wired into FastAPI endpoints and
that the API key fallback still works for backward compatibility.
"""

from datetime import datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app
from stroke_engine.core import config


def create_valid_jwt(
    role: str = "clinician",
    user_id: str = "test-user-123",
    secret: str = "test-jwt-secret",
) -> str:
    """Helper to create a valid JWT token for testing."""
    payload = {
        "sub": user_id,
        "email": f"{role}@test.example.com",
        "aud": "authenticated",
        "exp": datetime.utcnow() + timedelta(hours=1),
        "iat": datetime.utcnow(),
        "app_metadata": {"role": role},
    }
    return jwt.encode(payload, secret, algorithm="HS256")


@pytest.fixture
def client():
    """Create test client."""
    with TestClient(app) as c:
        yield c


class TestJWTAuthAPI:
    """Test JWT authentication on API endpoints."""

    def test_create_case_with_jwt_auth(self, client: TestClient, monkeypatch):
        """Test creating a case with JWT Bearer token."""
        # Enable Supabase JWT mode
        monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
        monkeypatch.setenv("SUPABASE_JWT_SECRET", "test-jwt-secret")
        # Clear settings cache so new env vars are picked up
        config.get_settings.cache_clear()

        # Create valid JWT token
        token = create_valid_jwt(role="clinician")

        # Make request with Bearer token
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert "case_id" in data

    def test_expired_jwt_returns_401(self, client: TestClient, monkeypatch):
        """Test that expired JWT returns 401 Unauthorized."""
        # Enable Supabase JWT mode
        monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
        monkeypatch.setenv("SUPABASE_JWT_SECRET", "test-jwt-secret")
        config.get_settings.cache_clear()

        # Create expired JWT token
        payload = {
            "sub": "user-123",
            "email": "test@example.com",
            "aud": "authenticated",
            "exp": datetime.utcnow() - timedelta(hours=1),  # expired
            "iat": datetime.utcnow() - timedelta(hours=2),
            "app_metadata": {"role": "clinician"},
        }
        expired_token = jwt.encode(payload, "test-jwt-secret", algorithm="HS256")

        # Make request with expired token
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
            headers={"Authorization": f"Bearer {expired_token}"},
        )

        assert response.status_code == 401
        assert "expired" in response.json()["error"].lower()

    def test_invalid_jwt_returns_401(self, client: TestClient, monkeypatch):
        """Test that invalid JWT returns 401 Unauthorized."""
        # Enable Supabase JWT mode
        monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
        monkeypatch.setenv("SUPABASE_JWT_SECRET", "test-jwt-secret")
        config.get_settings.cache_clear()

        # Make request with invalid token
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
            headers={"Authorization": "Bearer invalid.jwt.token"},
        )

        assert response.status_code == 401


class TestAPIKeyFallback:
    """Test that API key auth still works as fallback."""

    def test_api_key_fallback_when_no_jwt(self, client: TestClient, monkeypatch):
        """Test that API key auth works when no JWT is provided."""
        # Enable API key mode
        monkeypatch.setenv("API_KEY_ENABLED", "true")
        monkeypatch.setenv("API_KEY", "test-api-key")
        config.get_settings.cache_clear()

        # Make request with API key (no JWT)
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
            headers={
                "X-API-Key": "test-api-key",
                "X-User-Role": "clinician",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert "case_id" in data

    def test_api_key_invalid_returns_401(self, client: TestClient, monkeypatch):
        """Test that invalid API key returns 401."""
        # Enable API key mode
        monkeypatch.setenv("API_KEY_ENABLED", "true")
        monkeypatch.setenv("API_KEY", "test-api-key")
        config.get_settings.cache_clear()

        # Make request with wrong API key
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
            headers={
                "X-API-Key": "wrong-key",
                "X-User-Role": "clinician",
            },
        )

        assert response.status_code == 401

    def test_no_auth_when_disabled_works(self, client: TestClient, monkeypatch):
        """Test that when auth is disabled, requests work without credentials."""
        # Disable both JWT and API key auth
        monkeypatch.delenv("SUPABASE_URL", raising=False)
        monkeypatch.setenv("API_KEY_ENABLED", "false")
        config.get_settings.cache_clear()

        # Make request without any auth headers
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "primary"},
            headers={"X-User-Role": "clinician"},
        )

        assert response.status_code == 201


class TestJWTWithDifferentRoles:
    """Test JWT auth with different user roles."""

    def test_paramedic_role_jwt(self, client: TestClient, monkeypatch):
        """Test JWT with paramedic role."""
        monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
        monkeypatch.setenv("SUPABASE_JWT_SECRET", "test-jwt-secret")
        config.get_settings.cache_clear()

        token = create_valid_jwt(role="paramedic")

        # Paramedics can access triage endpoints
        response = client.post(
            "/api/v1/triage/evaluate",
            json={},
            headers={"Authorization": f"Bearer {token}"},
        )

        # Should work (200 or validation error, but not auth error)
        assert response.status_code != 401

    def test_specialist_role_jwt(self, client: TestClient, monkeypatch):
        """Test JWT with specialist role."""
        monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
        monkeypatch.setenv("SUPABASE_JWT_SECRET", "test-jwt-secret")
        config.get_settings.cache_clear()

        token = create_valid_jwt(role="specialist")

        # Specialists can access all endpoints
        response = client.post(
            "/api/v1/cases/",
            json={"center_type": "comprehensive"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201
