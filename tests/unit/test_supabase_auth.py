"""Tests for Supabase JWT authentication."""

from __future__ import annotations

from datetime import datetime, timedelta

import jwt
import pytest
from fastapi import HTTPException

from stroke_engine.auth.supabase import CurrentUser, SupabaseAuth


class TestSupabaseAuth:
    """Tests for Supabase JWT token verification."""

    @pytest.fixture
    def jwt_secret(self):
        """Test JWT secret."""
        return "test-jwt-secret-key"

    @pytest.fixture
    def supabase_url(self):
        """Test Supabase URL."""
        return "https://test.supabase.co"

    @pytest.fixture
    def auth(self, jwt_secret, supabase_url):
        """Create SupabaseAuth instance."""
        return SupabaseAuth(jwt_secret=jwt_secret, supabase_url=supabase_url)

    def _create_token(
        self,
        jwt_secret: str,
        user_id: str = "123",
        email: str = "test@example.com",
        role: str = "clinician",
        exp_seconds: int = 3600,
    ) -> str:
        """Helper to create a valid JWT token."""
        payload = {
            "sub": user_id,
            "email": email,
            "aud": "authenticated",
            "exp": datetime.utcnow() + timedelta(seconds=exp_seconds),
            "iat": datetime.utcnow(),
            "app_metadata": {"role": role},
        }
        return jwt.encode(payload, jwt_secret, algorithm="HS256")

    def test_verify_valid_token_clinician(self, auth, jwt_secret):
        """Valid token with clinician role should return CurrentUser."""
        token = self._create_token(jwt_secret, role="clinician")
        user = auth.verify_token(token)

        assert isinstance(user, CurrentUser)
        assert user.id == "123"
        assert user.email == "test@example.com"
        assert user.role == "clinician"

    def test_verify_valid_token_specialist(self, auth, jwt_secret):
        """Valid token with specialist role should work."""
        token = self._create_token(jwt_secret, role="specialist")
        user = auth.verify_token(token)

        assert user.role == "specialist"

    def test_verify_valid_token_paramedic(self, auth, jwt_secret):
        """Valid token with paramedic role should work."""
        token = self._create_token(jwt_secret, role="paramedic")
        user = auth.verify_token(token)

        assert user.role == "paramedic"

    def test_expired_token_raises_401(self, auth, jwt_secret):
        """Expired token should raise 401 Unauthorized."""
        token = self._create_token(jwt_secret, exp_seconds=-10)  # expired 10 seconds ago

        with pytest.raises(HTTPException) as exc_info:
            auth.verify_token(token)

        assert exc_info.value.status_code == 401
        assert "expired" in exc_info.value.detail.lower()

    def test_invalid_signature_raises_401(self, auth):
        """Token signed with wrong secret should raise 401."""
        wrong_secret = "wrong-secret"
        token = self._create_token(wrong_secret)

        with pytest.raises(HTTPException) as exc_info:
            auth.verify_token(token)

        assert exc_info.value.status_code == 401
        assert "invalid token" in exc_info.value.detail.lower()

    def test_malformed_token_raises_401(self, auth):
        """Malformed token should raise 401."""
        malformed_token = "not.a.valid.jwt.token"

        with pytest.raises(HTTPException) as exc_info:
            auth.verify_token(malformed_token)

        assert exc_info.value.status_code == 401

    def test_missing_role_defaults_to_clinician(self, auth, jwt_secret):
        """Token without role in app_metadata should default to clinician."""
        payload = {
            "sub": "123",
            "email": "test@example.com",
            "aud": "authenticated",
            "exp": datetime.utcnow() + timedelta(hours=1),
            "iat": datetime.utcnow(),
            "app_metadata": {},  # no role
        }
        token = jwt.encode(payload, jwt_secret, algorithm="HS256")

        user = auth.verify_token(token)
        assert user.role == "clinician"

    def test_invalid_role_falls_back_to_clinician(self, auth, jwt_secret):
        """Token with invalid role should fallback to clinician."""
        token = self._create_token(jwt_secret, role="admin")  # invalid role

        user = auth.verify_token(token)
        assert user.role == "clinician"

    def test_empty_app_metadata_defaults_to_clinician(self, auth, jwt_secret):
        """Token without app_metadata should default to clinician."""
        payload = {
            "sub": "123",
            "email": "test@example.com",
            "aud": "authenticated",
            "exp": datetime.utcnow() + timedelta(hours=1),
            "iat": datetime.utcnow(),
            # no app_metadata at all
        }
        token = jwt.encode(payload, jwt_secret, algorithm="HS256")

        user = auth.verify_token(token)
        assert user.role == "clinician"
