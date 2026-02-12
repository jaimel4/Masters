"""Tests for API authentication (API key)."""

from unittest.mock import patch

import pytest
from fastapi import HTTPException

from stroke_engine.api.dependencies import verify_api_key
from stroke_engine.core.config import Settings


def test_verify_api_key_skipped_when_disabled():
    """When api_key_enabled is False, no check is performed."""
    with patch("stroke_engine.api.dependencies.get_settings") as m:
        m.return_value = Settings(api_key_enabled=False)
        verify_api_key(x_api_key=None)  # no raise


def test_verify_api_key_accepts_valid_key():
    """When api_key_enabled is True, valid key passes."""
    with patch("stroke_engine.api.dependencies.get_settings") as m:
        m.return_value = Settings(api_key_enabled=True, api_key="secret")
        verify_api_key(x_api_key="secret")  # no raise


def test_verify_api_key_uses_secret_key_when_api_key_unset():
    """When api_key is unset, secret_key is used as expected key."""
    with patch("stroke_engine.api.dependencies.get_settings") as m:
        m.return_value = Settings(api_key_enabled=True, api_key=None, secret_key="fallback")
        verify_api_key(x_api_key="fallback")  # no raise


def test_verify_api_key_rejects_missing_key():
    """When api_key_enabled is True and key missing, raises 401."""
    with patch("stroke_engine.api.dependencies.get_settings") as m:
        m.return_value = Settings(api_key_enabled=True, api_key="secret")
        with pytest.raises(HTTPException) as exc_info:
            verify_api_key(x_api_key=None)
        assert exc_info.value.status_code == 401
        assert "API key" in exc_info.value.detail


def test_verify_api_key_rejects_wrong_key():
    """When api_key_enabled is True and key wrong, raises 401."""
    with patch("stroke_engine.api.dependencies.get_settings") as m:
        m.return_value = Settings(api_key_enabled=True, api_key="secret")
        with pytest.raises(HTTPException) as exc_info:
            verify_api_key(x_api_key="wrong")
        assert exc_info.value.status_code == 401
