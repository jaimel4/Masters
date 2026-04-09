"""Tests for CSRF protection (double-submit cookie pattern)."""

import hmac

import pytest

from stroke_engine.api.dependencies import (
    CSRF_COOKIE_NAME,
    CSRF_FORM_FIELD,
    CSRF_HEADER_NAME,
    generate_csrf_token,
    validate_csrf,
)


class TestCSRFTokenGeneration:
    """Test CSRF token generation."""

    def test_generate_csrf_token_returns_hex_string(self):
        """Token should be a hex string of expected length."""
        token = generate_csrf_token()
        assert isinstance(token, str)
        assert len(token) == 64  # 32 bytes = 64 hex chars
        int(token, 16)  # Should be valid hex

    def test_generate_csrf_token_unique(self):
        """Each call should produce a different token."""
        tokens = {generate_csrf_token() for _ in range(100)}
        assert len(tokens) == 100

    def test_tokens_are_constant_time_comparable(self):
        """Tokens should work with hmac.compare_digest."""
        token = generate_csrf_token()
        assert hmac.compare_digest(token, token) is True
        assert hmac.compare_digest(token, generate_csrf_token()) is False


class TestCSRFValidation:
    """Test CSRF validation dependency."""

    @pytest.fixture
    def mock_request(self):
        """Create a mock request with configurable cookies and form."""

        class MockForm:
            def __init__(self, data):
                self._data = data

            def get(self, key, default=None):
                return self._data.get(key, default)

        class MockRequest:
            def __init__(self):
                self.cookies = {}
                self.headers = {}
                self._form_data = {}

            async def form(self):
                return MockForm(self._form_data)

        return MockRequest()

    @pytest.mark.asyncio
    async def test_missing_cookie_raises_403(self, mock_request):
        """Should reject when CSRF cookie is missing."""
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            await validate_csrf(mock_request)
        assert exc_info.value.status_code == 403
        assert "cookie missing" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_missing_form_token_raises_403(self, mock_request):
        """Should reject when form token is missing."""
        from fastapi import HTTPException

        token = generate_csrf_token()
        mock_request.cookies[CSRF_COOKIE_NAME] = token
        mock_request.headers["content-type"] = "application/x-www-form-urlencoded"

        with pytest.raises(HTTPException) as exc_info:
            await validate_csrf(mock_request)
        assert exc_info.value.status_code == 403
        assert "missing from request" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_mismatched_tokens_raises_403(self, mock_request):
        """Should reject when cookie and form tokens don't match."""
        from fastapi import HTTPException

        token1 = generate_csrf_token()
        token2 = generate_csrf_token()
        mock_request.cookies[CSRF_COOKIE_NAME] = token1
        mock_request.headers["content-type"] = "application/x-www-form-urlencoded"
        mock_request._form_data[CSRF_FORM_FIELD] = token2

        with pytest.raises(HTTPException) as exc_info:
            await validate_csrf(mock_request)
        assert exc_info.value.status_code == 403
        assert "mismatch" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_matching_form_token_passes(self, mock_request):
        """Should pass when cookie and form tokens match."""
        token = generate_csrf_token()
        mock_request.cookies[CSRF_COOKIE_NAME] = token
        mock_request.headers["content-type"] = "application/x-www-form-urlencoded"
        mock_request._form_data[CSRF_FORM_FIELD] = token

        # Should not raise
        await validate_csrf(mock_request)

    @pytest.mark.asyncio
    async def test_matching_header_token_passes(self, mock_request):
        """Should pass when cookie and header tokens match."""
        token = generate_csrf_token()
        mock_request.cookies[CSRF_COOKIE_NAME] = token
        mock_request.headers[CSRF_HEADER_NAME] = token

        # Should not raise
        await validate_csrf(mock_request)

    @pytest.mark.asyncio
    async def test_header_token_fallback_when_no_form(self, mock_request):
        """Should fall back to header when content-type is not form."""
        token = generate_csrf_token()
        mock_request.cookies[CSRF_COOKIE_NAME] = token
        mock_request.headers["content-type"] = "application/json"
        mock_request.headers[CSRF_HEADER_NAME] = token

        # Should not raise
        await validate_csrf(mock_request)
