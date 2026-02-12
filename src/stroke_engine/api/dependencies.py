"""
FastAPI dependencies for auth and shared behaviour.
"""

from fastapi import Header, HTTPException

from stroke_engine.core.config import get_settings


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
