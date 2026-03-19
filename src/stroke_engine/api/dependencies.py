"""
FastAPI dependencies for auth and shared behaviour.

Roles:
    paramedic   — access to triage endpoints only
    clinician   — access to cases, decisions, triage, telestroke (spoke)
    specialist  — full access including ML endpoints and telestroke hub actions
"""

from __future__ import annotations

from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from stroke_engine.auth.supabase import CurrentUser, SupabaseAuth
from stroke_engine.core.config import get_settings

VALID_ROLES = {"paramedic", "clinician", "specialist"}

# Optional bearer scheme (auto_error=False so it doesn't fail when no token)
bearer_scheme = HTTPBearer(auto_error=False)

# Role → allowed route prefixes
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "paramedic": {"/api/v1/triage", "/health"},
    "clinician": {
        "/api/v1/cases",
        "/api/v1/decisions",
        "/api/v1/triage",
        "/api/v1/telestroke",
        "/health",
    },
    "specialist": {
        "/api/v1/cases",
        "/api/v1/decisions",
        "/api/v1/triage",
        "/api/v1/telestroke",
        "/api/v1/ml",
        "/api/v1/report",
        "/health",
    },
}


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """
    Require valid X-API-Key when api_key_enabled is True.

    Public routes (health, UI) do not use this dependency.
    """
    settings = get_settings()
    if not settings.api_key_enabled:
        return
    expected = settings.api_key or settings.secret_key
    if not expected or x_api_key != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def get_user_role(
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
) -> str:
    """Extract and validate user role from X-User-Role header.

    Defaults to 'clinician' when no header is provided.
    """
    role = (x_user_role or "clinician").lower()
    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid role '{role}'. Must be one of: {', '.join(sorted(VALID_ROLES))}",
        )
    return role


def require_role(*allowed_roles: str):
    """Dependency factory that restricts access to specific roles.

    Usage::

        @router.get("/ml/predict", dependencies=[Depends(require_role("specialist"))])
    """

    def _check(
        x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    ) -> str:
        role = (x_user_role or "clinician").lower()
        if role not in VALID_ROLES:
            raise HTTPException(status_code=400, detail=f"Invalid role '{role}'")
        if role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{role}' does not have access. Requires: {', '.join(allowed_roles)}",
            )
        return role

    return _check


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
) -> CurrentUser | str:
    """Get the current authenticated user.

    When Supabase is configured: verifies JWT Bearer token.
    When Supabase is NOT configured: falls back to API key + role header.

    Returns:
        CurrentUser: When JWT auth is used (Supabase configured)
        str: Role name when API key auth is used (backwards compat)

    Raises:
        HTTPException: If authentication fails
    """
    settings = get_settings()

    # If Supabase is configured and we have a Bearer token, use JWT auth
    if settings.supabase_url and credentials:
        auth = SupabaseAuth(
            jwt_secret=settings.supabase_jwt_secret or settings.secret_key,
            supabase_url=settings.supabase_url,
        )
        return auth.verify_token(credentials.credentials)

    # Fallback: API key auth (existing behaviour for backwards compat)
    if settings.api_key_enabled:
        expected = settings.api_key or settings.secret_key
        if not expected or x_api_key != expected:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )

    # Return role string for backwards compat
    role = (x_user_role or "clinician").lower()
    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid role '{role}'. Must be one of: {', '.join(sorted(VALID_ROLES))}",
        )
    return role
