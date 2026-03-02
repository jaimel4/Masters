"""
FastAPI dependencies for auth and shared behaviour.

Roles:
    paramedic   — access to triage endpoints only
    clinician   — access to cases, decisions, triage, telestroke (spoke)
    specialist  — full access including ML endpoints and telestroke hub actions
"""

from __future__ import annotations

from fastapi import Header, HTTPException

from stroke_engine.core.config import get_settings

VALID_ROLES = {"paramedic", "clinician", "specialist"}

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
