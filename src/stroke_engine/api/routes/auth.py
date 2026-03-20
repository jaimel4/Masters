"""Authentication routes for spoke and hub login flows.

Demo credentials (for testing):
    Spoke:  spoke@demo.com / demo
    Hub:    hub@demo.com / demo

In production, replace with Supabase signInWithPassword + JWT cookies.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Form, Request, status
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates

templates_dir = Path(__file__).parent.parent.parent / "ui" / "templates"
templates = Jinja2Templates(directory=str(templates_dir))

router = APIRouter(prefix="/api/auth", tags=["auth"])

# Demo accounts — replace with Supabase Auth in production
DEMO_ACCOUNTS = {
    "spoke@demo.com": {"password": "demo", "role": "clinician", "name": "Dr. Thabo Molefe"},
    "paramedic@demo.com": {"password": "demo", "role": "paramedic", "name": "Sipho Nkosi"},
    "hub@demo.com": {"password": "demo", "role": "specialist", "name": "Prof. Lerato Ndaba"},
}


def get_current_role(request: Request) -> str | None:
    """Read the user role from the session cookie."""
    return request.cookies.get("user_role")


def get_current_user_name(request: Request) -> str | None:
    """Read the user display name from the session cookie."""
    return request.cookies.get("user_name")


@router.post("/spoke/login")
async def spoke_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
):
    """Authenticate spoke clinician and set session cookie."""
    account = DEMO_ACCOUNTS.get(email.lower())

    if not account or account["password"] != password:
        return templates.TemplateResponse(
            "spoke/login.html",
            {"request": request, "error": "Invalid email or password"},
            status_code=401,
        )

    if account["role"] not in ("clinician", "paramedic"):
        return templates.TemplateResponse(
            "spoke/login.html",
            {"request": request, "error": "This account does not have spoke access"},
            status_code=403,
        )

    response = RedirectResponse(url="/spoke/", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie("user_role", account["role"], httponly=True, max_age=86400)
    response.set_cookie("user_name", account["name"], httponly=True, max_age=86400)
    response.set_cookie("user_email", email.lower(), httponly=True, max_age=86400)
    return response


@router.post("/hub/login")
async def hub_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
):
    """Authenticate hub specialist and set session cookie."""
    account = DEMO_ACCOUNTS.get(email.lower())

    if not account or account["password"] != password:
        return templates.TemplateResponse(
            "hub/login.html",
            {"request": request, "error": "Invalid email or password"},
            status_code=401,
        )

    if account["role"] != "specialist":
        return templates.TemplateResponse(
            "hub/login.html",
            {"request": request, "error": "This account does not have hub access"},
            status_code=403,
        )

    response = RedirectResponse(url="/hub/", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie("user_role", account["role"], httponly=True, max_age=86400)
    response.set_cookie("user_name", account["name"], httponly=True, max_age=86400)
    response.set_cookie("user_email", email.lower(), httponly=True, max_age=86400)
    return response


@router.post("/logout")
async def logout(request: Request):
    """Clear session cookies and redirect to landing page."""
    response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie("user_role")
    response.delete_cookie("user_name")
    response.delete_cookie("user_email")
    return response
