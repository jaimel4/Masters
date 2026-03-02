"""Unit tests for multi-role access control."""

import pytest

from stroke_engine.api.dependencies import (
    ROLE_PERMISSIONS,
    VALID_ROLES,
    get_user_role,
    require_role,
)


class TestValidRoles:
    """Tests for role constants."""

    def test_three_roles_defined(self):
        assert {"paramedic", "clinician", "specialist"} == VALID_ROLES

    def test_paramedic_limited_to_triage(self):
        perms = ROLE_PERMISSIONS["paramedic"]
        assert "/api/v1/triage" in perms
        assert "/api/v1/cases" not in perms
        assert "/api/v1/ml" not in perms

    def test_clinician_has_core_access(self):
        perms = ROLE_PERMISSIONS["clinician"]
        assert "/api/v1/cases" in perms
        assert "/api/v1/decisions" in perms
        assert "/api/v1/triage" in perms
        assert "/api/v1/telestroke" in perms
        assert "/api/v1/ml" not in perms

    def test_specialist_has_full_access(self):
        perms = ROLE_PERMISSIONS["specialist"]
        assert "/api/v1/ml" in perms
        assert "/api/v1/report" in perms
        assert "/api/v1/cases" in perms


class TestGetUserRole:
    """Tests for get_user_role dependency."""

    def test_default_role_is_clinician(self):
        role = get_user_role(None)
        assert role == "clinician"

    def test_valid_role_returned(self):
        assert get_user_role("paramedic") == "paramedic"
        assert get_user_role("specialist") == "specialist"

    def test_case_insensitive(self):
        assert get_user_role("SPECIALIST") == "specialist"
        assert get_user_role("Clinician") == "clinician"

    def test_invalid_role_raises(self):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            get_user_role("admin")
        assert exc_info.value.status_code == 400
        assert "Invalid role" in str(exc_info.value.detail)


class TestRequireRole:
    """Tests for require_role dependency factory."""

    def test_allowed_role_passes(self):
        checker = require_role("specialist", "clinician")
        result = checker(x_user_role="specialist")
        assert result == "specialist"

    def test_disallowed_role_raises_403(self):
        from fastapi import HTTPException

        checker = require_role("specialist")
        with pytest.raises(HTTPException) as exc_info:
            checker(x_user_role="paramedic")
        assert exc_info.value.status_code == 403

    def test_default_role_when_no_header(self):
        checker = require_role("clinician")
        result = checker(x_user_role=None)
        assert result == "clinician"

    def test_invalid_role_raises_400(self):
        from fastapi import HTTPException

        checker = require_role("specialist")
        with pytest.raises(HTTPException) as exc_info:
            checker(x_user_role="superadmin")
        assert exc_info.value.status_code == 400
