"""
FastAPI dependencies for auth and shared behaviour.

Roles:
    paramedic   — access to triage endpoints only
    clinician   — access to cases, decisions, triage, telestroke (spoke)
    specialist  — full access including ML endpoints and telestroke hub actions
"""

from __future__ import annotations

import hmac
import secrets

from fastapi import Depends, Header, HTTPException, Request
from fastapi.responses import Response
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
) -> CurrentUser:
    """Get the current authenticated user.

    Authentication flow:
    1. If Supabase JWT token present → verify JWT, return CurrentUser
    2. Else if API key auth enabled → verify API key, return synthetic CurrentUser from X-User-Role
    3. Else → return synthetic CurrentUser from X-User-Role (development mode)

    Returns:
        CurrentUser: Always returns CurrentUser (for consistent interface)

    Raises:
        HTTPException: If authentication fails
    """
    settings = get_settings()

    # 1. JWT auth (if Supabase configured and Bearer token present)
    if settings.supabase_url and credentials:
        auth = SupabaseAuth(
            jwt_secret=settings.supabase_jwt_secret or settings.secret_key,
            supabase_url=settings.supabase_url,
        )
        return auth.verify_token(credentials.credentials)

    # 2. API key auth (if enabled)
    if settings.api_key_enabled:
        expected = settings.api_key or settings.secret_key
        if not expected or x_api_key != expected:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )

    # 3. Fallback: synthetic CurrentUser from role header (for backwards compat & dev)
    role = (x_user_role or "clinician").lower()
    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid role '{role}'. Must be one of: {', '.join(sorted(VALID_ROLES))}",
        )

    # Return synthetic CurrentUser for API key / dev mode
    return CurrentUser(
        id="api-key-user",
        email=f"{role}@api-key.local",
        role=role,
    )


# ---------------------------------------------------------------
# CSRF Protection (double-submit cookie pattern)
# ---------------------------------------------------------------

CSRF_COOKIE_NAME = "csrf_token"
CSRF_FORM_FIELD = "csrf_token"
CSRF_HEADER_NAME = "X-CSRF-Token"
CSRF_TOKEN_BYTES = 32


def generate_csrf_token() -> str:
    """Generate a cryptographically secure CSRF token."""
    return secrets.token_hex(CSRF_TOKEN_BYTES)


def set_csrf_cookie(response: Response, token: str) -> None:
    """Set the CSRF token as an HttpOnly=False cookie (client must read it)."""
    settings = get_settings()
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=token,
        httponly=False,  # JS/forms must read the cookie value
        samesite="strict",
        secure=not settings.debug,  # True in production; False only in debug mode
        max_age=3600,  # 1 hour
    )


def get_csrf_token(request: Request) -> str:
    """Get or create a CSRF token for the current request.

    Reads the existing cookie token or generates a new one.
    The caller is responsible for setting the cookie on the response.
    """
    existing = request.cookies.get(CSRF_COOKIE_NAME)
    if existing:
        return existing
    return generate_csrf_token()


async def validate_csrf(request: Request) -> None:
    """Validate CSRF token on state-changing requests.

    Compares the token from the form body (or X-CSRF-Token header)
    against the token in the csrf_token cookie using constant-time comparison.

    Raises:
        HTTPException: 403 if CSRF validation fails.
    """
    cookie_token = request.cookies.get(CSRF_COOKIE_NAME)
    if not cookie_token:
        raise HTTPException(status_code=403, detail="CSRF cookie missing")

    # Check form body first, then header
    form_token = None
    content_type = request.headers.get("content-type", "")
    if "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
        form = await request.form()
        form_token = form.get(CSRF_FORM_FIELD)

    if not form_token:
        form_token = request.headers.get(CSRF_HEADER_NAME)

    if not form_token:
        raise HTTPException(status_code=403, detail="CSRF token missing from request")

    if not hmac.compare_digest(cookie_token, form_token):
        raise HTTPException(status_code=403, detail="CSRF token mismatch")
