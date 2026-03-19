"""Supabase JWT authentication for the Stroke Decision Engine."""

from __future__ import annotations

from dataclasses import dataclass

import jwt
from fastapi import HTTPException, status


@dataclass
class CurrentUser:
    """Authenticated user extracted from Supabase JWT."""

    id: str
    email: str
    role: str  # paramedic, clinician, specialist


class SupabaseAuth:
    """Verifies Supabase JWT tokens and extracts user info."""

    VALID_ROLES = {"paramedic", "clinician", "specialist"}

    def __init__(self, jwt_secret: str, supabase_url: str):
        self.jwt_secret = jwt_secret
        self.supabase_url = supabase_url

    def verify_token(self, token: str) -> CurrentUser:
        """Decode and verify a Supabase JWT, returning the authenticated user.

        Args:
            token: JWT token from Authorization header

        Returns:
            CurrentUser with id, email, and role

        Raises:
            HTTPException: If token is expired or invalid
        """
        try:
            payload = jwt.decode(
                token,
                self.jwt_secret,
                algorithms=["HS256"],
                audience="authenticated",
            )
        except jwt.ExpiredSignatureError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired"
            ) from None
        except jwt.InvalidTokenError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid token: {e}"
            ) from None

        user_id = payload.get("sub", "")
        email = payload.get("email", "")

        # Role from app_metadata (set via Supabase custom claims)
        app_metadata = payload.get("app_metadata", {})
        role = app_metadata.get("role", "clinician")  # default to clinician

        if role not in self.VALID_ROLES:
            role = "clinician"  # fallback

        return CurrentUser(id=user_id, email=email, role=role)
