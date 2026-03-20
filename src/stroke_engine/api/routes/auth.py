"""Authentication routes for spoke and hub login flows."""

from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException, Request, status
from fastapi.responses import RedirectResponse

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/spoke/login")
async def spoke_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
):
    """Handle spoke clinician login (paramedic or clinician roles only).

    Authenticates with Supabase and redirects to spoke dashboard on success.
    Only allows paramedic and clinician roles to access the spoke interface.
    """
    # For demo purposes, we'll validate the email/password format
    # In production, this would call Supabase Auth API
    if not email or not password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Email and password required"
        )

    # Mock: Extract role from email domain or default to clinician
    # In production: Call Supabase signInWithPassword and get JWT
    role = "clinician"  # Default for spoke users
    if "paramedic" in email.lower():
        role = "paramedic"

    # Spoke users must be paramedic or clinician
    if role not in ["paramedic", "clinician"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Spoke interface is for district hospital staff only.",
        )

    # In production with Supabase configured:
    # - Call Supabase signInWithPassword
    # - Get JWT token from response
    # - Verify role from JWT claims
    # - Set token as httponly cookie
    # For now, just redirect to the spoke dashboard
    response = RedirectResponse(url="/spoke/", status_code=status.HTTP_303_SEE_OTHER)
    # In production: response.set_cookie("access_token", jwt_token, httponly=True, secure=True)
    return response


@router.post("/hub/login")
async def hub_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
):
    """Handle hub specialist login (specialist role only).

    Authenticates with Supabase and redirects to hub dashboard on success.
    Only allows specialist role to access the hub interface.
    """
    # For demo purposes, we'll validate the email/password format
    # In production, this would call Supabase Auth API
    if not email or not password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Email and password required"
        )

    # Mock: Extract role from email domain or default to specialist
    # In production: Call Supabase signInWithPassword and get JWT
    role = "specialist"  # Hub users are specialists
    if "clinician" in email.lower() or "paramedic" in email.lower():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Hub interface is for specialist neurologists only.",
        )

    # Hub users must be specialist
    if role != "specialist":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Hub interface is for specialist neurologists only.",
        )

    # In production with Supabase configured:
    # - Call Supabase signInWithPassword
    # - Get JWT token from response
    # - Verify role from JWT claims
    # - Set token as httponly cookie
    # For now, just redirect to the hub dashboard
    response = RedirectResponse(url="/hub/", status_code=status.HTTP_303_SEE_OTHER)
    # In production: response.set_cookie("access_token", jwt_token, httponly=True, secure=True)
    return response


@router.post("/logout")
async def logout(request: Request):
    """Handle logout for both spoke and hub users."""
    # Clear the authentication cookie
    response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    # In production: response.delete_cookie("access_token")
    return response
