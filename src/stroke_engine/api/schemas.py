"""
API request/response schemas and error models.

Structured error responses for consistent 4xx/5xx handling and OpenAPI docs.
"""

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Structured error response for all API errors."""

    error: str = Field(description="Short error type (e.g. 'Not Found')")
    detail: str = Field(description="Human-readable message")
    code: str | None = Field(
        default=None,
        description="Machine-readable code: NOT_FOUND, VALIDATION_ERROR, UNAUTHORIZED, INTERNAL_ERROR",
    )
    errors: list[dict] | None = Field(
        default=None,
        description="Per-field validation errors when code=VALIDATION_ERROR",
    )


# HTTP status -> error code mapping for consistency
ERROR_CODES: dict[int, str] = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    422: "VALIDATION_ERROR",
    500: "INTERNAL_ERROR",
    501: "NOT_IMPLEMENTED",
}
