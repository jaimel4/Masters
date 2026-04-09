"""Tests for get_current_user dependency with dual auth modes."""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.auth.supabase import CurrentUser


@pytest.fixture
def mock_settings_no_supabase():
    """Mock settings with Supabase disabled (API key mode)."""
    settings = Mock()
    settings.supabase_url = None
    settings.api_key_enabled = True
    settings.api_key = "test-api-key"
    settings.secret_key = "test-secret"
    return settings


@pytest.fixture
def mock_settings_with_supabase():
    """Mock settings with Supabase enabled (JWT mode)."""
    settings = Mock()
    settings.supabase_url = "https://test.supabase.co"
    settings.supabase_jwt_secret = "test-jwt-secret"
    settings.secret_key = "test-secret"
    settings.api_key_enabled = False
    return settings


def create_valid_jwt(secret: str = "test-jwt-secret", role: str = "clinician") -> str:
    """Helper to create a valid JWT token."""
    payload = {
        "sub": "user-123",
        "email": "test@example.com",
        "aud": "authenticated",
        "exp": datetime.utcnow() + timedelta(hours=1),
        "iat": datetime.utcnow(),
        "app_metadata": {"role": role},
    }
    return jwt.encode(payload, secret, algorithm="HS256")


class TestGetCurrentUserAPIKeyMode:
    """Tests for get_current_user with API key authentication (backwards compat)."""

    def test_api_key_mode_returns_role_string(self, mock_settings_no_supabase):
        """When Supabase is not configured, should return synthetic CurrentUser."""
        with patch(
            "stroke_engine.api.dependencies.get_settings", return_value=mock_settings_no_supabase
        ):
            result = get_current_user(
                credentials=None,
                x_api_key="test-api-key",
                x_user_role="clinician",
            )

        assert isinstance(result, CurrentUser)
        assert result.role == "clinician"
        assert result.id == "api-key-user"
        assert result.email == "clinician@api-key.local"

    def test_api_key_mode_defaults_to_clinician(self, mock_settings_no_supabase):
        """When no role header provided, defaults to clinician."""
        with patch(
            "stroke_engine.api.dependencies.get_settings", return_value=mock_settings_no_supabase
        ):
            result = get_current_user(
                credentials=None,
                x_api_key="test-api-key",
                x_user_role=None,
            )

        assert isinstance(result, CurrentUser)
        assert result.role == "clinician"

    def test_api_key_mode_case_insensitive_role(self, mock_settings_no_supabase):
        """Role header should be case insensitive."""
        with patch(
            "stroke_engine.api.dependencies.get_settings", return_value=mock_settings_no_supabase
        ):
            result = get_current_user(
                credentials=None,
                x_api_key="test-api-key",
                x_user_role="SPECIALIST",
            )

        assert isinstance(result, CurrentUser)
        assert result.role == "specialist"

    def test_api_key_mode_invalid_api_key_raises_401(self, mock_settings_no_supabase):
        """Wrong API key should raise 401."""
        with (
            patch(
                "stroke_engine.api.dependencies.get_settings",
                return_value=mock_settings_no_supabase,
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            get_current_user(
                credentials=None,
                x_api_key="wrong-key",
                x_user_role="clinician",
            )

        assert exc_info.value.status_code == 401

    def test_api_key_mode_missing_api_key_raises_401(self, mock_settings_no_supabase):
        """Missing API key should raise 401."""
        with (
            patch(
                "stroke_engine.api.dependencies.get_settings",
                return_value=mock_settings_no_supabase,
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            get_current_user(
                credentials=None,
                x_api_key=None,
                x_user_role="clinician",
            )

        assert exc_info.value.status_code == 401

    def test_api_key_mode_invalid_role_raises_400(self, mock_settings_no_supabase):
        """Invalid role should raise 400."""
        with (
            patch(
                "stroke_engine.api.dependencies.get_settings",
                return_value=mock_settings_no_supabase,
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            get_current_user(
                credentials=None,
                x_api_key="test-api-key",
                x_user_role="admin",
            )

        assert exc_info.value.status_code == 400

    def test_api_key_disabled_skips_verification(self):
        """When API key auth is disabled, should skip key verification."""
        settings = Mock()
        settings.supabase_url = None
        settings.api_key_enabled = False
        settings.secret_key = "test-secret"

        with patch("stroke_engine.api.dependencies.get_settings", return_value=settings):
            result = get_current_user(
                credentials=None,
                x_api_key=None,  # no key provided
                x_user_role="specialist",
            )

        assert isinstance(result, CurrentUser)
        assert result.role == "specialist"


class TestGetCurrentUserJWTMode:
    """Tests for get_current_user with Supabase JWT authentication."""

    def test_jwt_mode_returns_current_user(self, mock_settings_with_supabase):
        """When Supabase is configured and JWT provided, should return CurrentUser."""
        token = create_valid_jwt(secret="test-jwt-secret", role="clinician")
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

        with patch(
            "stroke_engine.api.dependencies.get_settings", return_value=mock_settings_with_supabase
        ):
            result = get_current_user(
                credentials=credentials,
                x_api_key=None,
                x_user_role=None,
            )

        assert isinstance(result, CurrentUser)
        assert result.id == "user-123"
        assert result.email == "test@example.com"
        assert result.role == "clinician"

    def test_jwt_mode_specialist_role(self, mock_settings_with_supabase):
        """JWT with specialist role should work."""
        token = create_valid_jwt(secret="test-jwt-secret", role="specialist")
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

        with patch(
            "stroke_engine.api.dependencies.get_settings", return_value=mock_settings_with_supabase
        ):
            result = get_current_user(
                credentials=credentials,
                x_api_key=None,
                x_user_role=None,
            )

        assert isinstance(result, CurrentUser)
        assert result.role == "specialist"

    def test_jwt_mode_invalid_token_raises_401(self, mock_settings_with_supabase):
        """Invalid JWT should raise 401."""
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="invalid.jwt.token")

        with (
            patch(
                "stroke_engine.api.dependencies.get_settings",
                return_value=mock_settings_with_supabase,
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            get_current_user(
                credentials=credentials,
                x_api_key=None,
                x_user_role=None,
            )

        assert exc_info.value.status_code == 401

    def test_jwt_mode_expired_token_raises_401(self, mock_settings_with_supabase):
        """Expired JWT should raise 401."""
        payload = {
            "sub": "user-123",
            "email": "test@example.com",
            "aud": "authenticated",
            "exp": datetime.utcnow() - timedelta(hours=1),  # expired
            "iat": datetime.utcnow() - timedelta(hours=2),
            "app_metadata": {"role": "clinician"},
        }
        token = jwt.encode(payload, "test-jwt-secret", algorithm="HS256")
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

        with (
            patch(
                "stroke_engine.api.dependencies.get_settings",
                return_value=mock_settings_with_supabase,
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            get_current_user(
                credentials=credentials,
                x_api_key=None,
                x_user_role=None,
            )

        assert exc_info.value.status_code == 401

    def test_jwt_mode_no_token_falls_back_to_api_key(self, mock_settings_with_supabase):
        """When Supabase is configured but no JWT provided, should fall back to API key."""
        # Enable API key as fallback
        mock_settings_with_supabase.api_key_enabled = True
        mock_settings_with_supabase.api_key = "fallback-key"

        with patch(
            "stroke_engine.api.dependencies.get_settings", return_value=mock_settings_with_supabase
        ):
            result = get_current_user(
                credentials=None,  # no JWT
                x_api_key="fallback-key",
                x_user_role="paramedic",
            )

        assert isinstance(result, CurrentUser)
        assert result.role == "paramedic"
