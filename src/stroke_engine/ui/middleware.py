"""Middleware for role-based access control on UI routes."""

from fastapi import Request, status
from fastapi.responses import RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware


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
                # In production: Extract role from JWT token in cookie
                # For now: Check X-User-Role header (set by login)
                user_role = request.headers.get("X-User-Role", None)

                # If no role and trying to access protected route, redirect to login
                if not user_role:
                    if route_prefix == "/spoke/":
                        return RedirectResponse(
                            url="/spoke/login", status_code=status.HTTP_303_SEE_OTHER
                        )
                    elif route_prefix == "/hub/":
                        return RedirectResponse(
                            url="/hub/login", status_code=status.HTTP_303_SEE_OTHER
                        )

                # Check if user's role is allowed
                if user_role not in allowed_roles:
                    # Wrong role for this interface
                    if route_prefix == "/spoke/":
                        return RedirectResponse(
                            url="/spoke/login", status_code=status.HTTP_303_SEE_OTHER
                        )
                    elif route_prefix == "/hub/":
                        return RedirectResponse(
                            url="/hub/login", status_code=status.HTTP_303_SEE_OTHER
                        )

        # Allow the request to proceed
        return await call_next(request)
