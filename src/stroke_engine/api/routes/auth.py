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

from stroke_engine.core.config import get_settings

templates_dir = Path(__file__).parent.parent.parent / "ui" / "templates"
templates = Jinja2Templates(directory=str(templates_dir))

router = APIRouter(prefix="/api/auth", tags=["auth"])

# Demo accounts — replace with Supabase Auth in production
# Hospitals and names are fictional but representative of SA public health system.
DEMO_ACCOUNTS = {
    # Spoke clinicians (district/regional hospitals)
    "molefe@khayelitsha.demo": {
        "password": "demo",
        "role": "clinician",
        "name": "Dr. Thabo Molefe",
        "facility": "Khayelitsha District Hospital",
    },
    "davids@mitchells.demo": {
        "password": "demo",
        "role": "clinician",
        "name": "Dr. Fatima Davids",
        "facility": "Mitchells Plain District Hospital",
    },
    "mkhize@george.demo": {
        "password": "demo",
        "role": "clinician",
        "name": "Dr. Nompumelelo Mkhize",
        "facility": "George Hospital",
    },
    "botha@paarl.demo": {
        "password": "demo",
        "role": "clinician",
        "name": "Dr. Johan Botha",
        "facility": "Paarl Hospital",
    },
    # Paramedic
    "nkosi@wc-ems.demo": {
        "password": "demo",
        "role": "paramedic",
        "name": "Sipho Nkosi",
        "facility": "Western Cape EMS",
    },
    # Hub specialists (academic/tertiary hospitals)
    "ndaba@tygerberg.demo": {
        "password": "demo",
        "role": "specialist",
        "name": "Prof. Lerato Ndaba",
        "facility": "Tygerberg Hospital",
    },
    "roux@grooteschuur.demo": {
        "password": "demo",
        "role": "specialist",
        "name": "Dr. Pieter le Roux",
        "facility": "Groote Schuur Hospital",
    },
    # Legacy accounts (kept for backward compat)
    "spoke@demo.com": {
        "password": "demo",
        "role": "clinician",
        "name": "Dr. Thabo Molefe",
        "facility": "Khayelitsha District Hospital",
    },
    "paramedic@demo.com": {
        "password": "demo",
        "role": "paramedic",
        "name": "Sipho Nkosi",
        "facility": "Western Cape EMS",
    },
    "hub@demo.com": {
        "password": "demo",
        "role": "specialist",
        "name": "Prof. Lerato Ndaba",
        "facility": "Tygerberg Hospital",
    },
}

# South African hospitals for the telestroke network
SA_SPOKE_HOSPITALS = [
    {"name": "Khayelitsha District Hospital", "tier": "district", "province": "Western Cape"},
    {"name": "Mitchells Plain District Hospital", "tier": "district", "province": "Western Cape"},
    {"name": "Karl Bremer Hospital", "tier": "regional", "province": "Western Cape"},
    {"name": "New Somerset Hospital", "tier": "district", "province": "Western Cape"},
    {"name": "Victoria Hospital", "tier": "district", "province": "Western Cape"},
    {"name": "Paarl Hospital", "tier": "regional", "province": "Western Cape"},
    {"name": "Worcester Hospital", "tier": "regional", "province": "Western Cape"},
    {"name": "George Hospital", "tier": "regional", "province": "Western Cape"},
    {"name": "Mthatha General Hospital", "tier": "regional", "province": "Eastern Cape"},
    {"name": "Frere Hospital", "tier": "regional", "province": "Eastern Cape"},
    {"name": "Tshepong Hospital", "tier": "regional", "province": "North West"},
    {"name": "Rob Ferreira Hospital", "tier": "regional", "province": "Mpumalanga"},
    {"name": "Mankweng Hospital", "tier": "regional", "province": "Limpopo"},
]

SA_HUB_HOSPITALS = [
    {"name": "Tygerberg Hospital", "province": "Western Cape"},
    {"name": "Groote Schuur Hospital", "province": "Western Cape"},
    {"name": "Charlotte Maxeke Johannesburg Academic Hospital", "province": "Gauteng"},
    {"name": "Chris Hani Baragwanath Academic Hospital", "province": "Gauteng"},
    {"name": "Steve Biko Academic Hospital", "province": "Gauteng"},
    {"name": "Inkosi Albert Luthuli Central Hospital", "province": "KwaZulu-Natal"},
    {"name": "Universitas Academic Hospital", "province": "Free State"},
]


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
    settings = get_settings()

    if not settings.demo_mode:
        # In production, demo accounts are disabled. Supabase auth must be used instead.
        return templates.TemplateResponse(
            "spoke/login.html",
            {"request": request, "error": "Demo login is disabled. Use institutional credentials."},
            status_code=403,
        )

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

    _secure = not settings.debug
    response = RedirectResponse(url="/spoke/", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        "user_role", account["role"], httponly=True, samesite="lax", secure=_secure, max_age=86400
    )
    response.set_cookie(
        "user_name", account["name"], httponly=True, samesite="lax", secure=_secure, max_age=86400
    )
    response.set_cookie(
        "user_email", email.lower(), httponly=True, samesite="lax", secure=_secure, max_age=86400
    )
    response.set_cookie(
        "user_facility",
        account.get("facility", ""),
        httponly=True,
        samesite="lax",
        secure=_secure,
        max_age=86400,
    )
    return response


@router.post("/hub/login")
async def hub_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
):
    """Authenticate hub specialist and set session cookie."""
    settings = get_settings()

    if not settings.demo_mode:
        # In production, demo accounts are disabled. Supabase auth must be used instead.
        return templates.TemplateResponse(
            "hub/login.html",
            {"request": request, "error": "Demo login is disabled. Use institutional credentials."},
            status_code=403,
        )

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

    _secure = not settings.debug
    response = RedirectResponse(url="/hub/", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        "user_role", account["role"], httponly=True, samesite="lax", secure=_secure, max_age=86400
    )
    response.set_cookie(
        "user_name", account["name"], httponly=True, samesite="lax", secure=_secure, max_age=86400
    )
    response.set_cookie(
        "user_email", email.lower(), httponly=True, samesite="lax", secure=_secure, max_age=86400
    )
    response.set_cookie(
        "user_facility",
        account.get("facility", ""),
        httponly=True,
        samesite="lax",
        secure=_secure,
        max_age=86400,
    )
    return response


@router.post("/logout")
async def logout(request: Request):
    """Clear session cookies and redirect to landing page."""
    response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie("user_role")
    response.delete_cookie("user_name")
    response.delete_cookie("user_email")
    response.delete_cookie("user_facility")
    return response
