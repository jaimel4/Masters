"""Middleware for role-based access control and CSRF protection on UI routes."""

import hmac

from fastapi import Request, status
from fastapi.responses import RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

from stroke_engine.api.dependencies import (
    CSRF_COOKIE_NAME,
    CSRF_FORM_FIELD,
    CSRF_HEADER_NAME,
    generate_csrf_token,
    set_csrf_cookie,
)


class CSRFMiddleware(BaseHTTPMiddleware):
    """Double-submit cookie CSRF protection for UI form routes.

    - On GET requests: sets a CSRF cookie if not already present.
    - On POST/PUT/DELETE to UI routes: validates the CSRF token from
      the form body or X-CSRF-Token header against the cookie.
    - API routes (/api/) are exempt (they use Bearer tokens or API keys).
    """

    # Routes exempt from CSRF (login forms that create the session)
    EXEMPT_PATHS = {"/spoke/login", "/hub/login"}

    async def dispatch(self, request: Request, call_next):
        """Validate CSRF on state-changing UI requests."""
        path = request.url.path
        method = request.method.upper()

        # Skip non-UI routes (API, static, docs)
        if (
            path.startswith("/api/")
            or path.startswith("/static/")
            or path
            in (
                "/docs",
                "/redoc",
                "/openapi.json",
                "/health",
            )
        ):
            return await call_next(request)

        # On GET: ensure CSRF cookie is set
        if method == "GET":
            response = await call_next(request)
            if not request.cookies.get(CSRF_COOKIE_NAME):
                token = generate_csrf_token()
                set_csrf_cookie(response, token)
            return response

        # On POST/PUT/DELETE: validate CSRF (except exempt paths)
        if method in ("POST", "PUT", "DELETE") and path not in self.EXEMPT_PATHS:
            cookie_token = request.cookies.get(CSRF_COOKIE_NAME)
            if not cookie_token:
                return RedirectResponse(url=path, status_code=status.HTTP_303_SEE_OTHER)

            # Read form token from header first (non-destructive)
            form_token = request.headers.get(CSRF_HEADER_NAME)

            # Fall back to reading form body (caches on request._form)
            if not form_token:
                content_type = request.headers.get("content-type", "")
                if (
                    "application/x-www-form-urlencoded" in content_type
                    or "multipart/form-data" in content_type
                ):
                    body = await request.body()
                    from urllib.parse import parse_qs

                    parsed = parse_qs(body.decode())
                    form_token = parsed.get(CSRF_FORM_FIELD, [None])[0]

            if not form_token or not hmac.compare_digest(cookie_token, form_token):
                return RedirectResponse(url=path, status_code=status.HTTP_303_SEE_OTHER)

        return await call_next(request)


class RoleAccessMiddleware(BaseHTTPMiddleware):
    """Enforce role-based access control for spoke and hub routes.

    In production, this would verify JWT tokens from cookies and check roles.
    For now, this serves as a placeholder showing the access control structure.
    """

    # Map URL prefixes to allowed roles
    PROTECTED_ROUTES = {
        "/spoke/": ["paramedic", "clinician"],
        "/hub/": ["specialist"],
    }

    async def dispatch(self, request: Request, call_next):
        """Check if the user has permission to access the requested route."""
        path = request.url.path

        # Allow login pages and public routes
        if path in [
            "/spoke/login",
            "/hub/login",
            "/",
            "/health",
            "/docs",
            "/redoc",
            "/openapi.json",
        ]:
            return await call_next(request)

        # Allow static files and API routes
        if path.startswith("/static/") or path.startswith("/api/"):
            return await call_next(request)

        # Check protected routes
        for route_prefix, allowed_roles in self.PROTECTED_ROUTES.items():
            if path.startswith(route_prefix):
                # Check role from cookie (set at login)
                user_role = request.cookies.get("user_role", None)

                # Determine login page for this route
                login_url = "/spoke/login" if route_prefix == "/spoke/" else "/hub/login"

                # If no role and trying to access protected route, redirect to login
                if not user_role or user_role not in allowed_roles:
                    return RedirectResponse(url=login_url, status_code=status.HTTP_303_SEE_OTHER)

        # Allow the request to proceed
        return await call_next(request)
