"""add version and last_modified to telestroke sessions

Adds optimistic and pessimistic concurrency control fields to telestroke_sessions:
- version: Integer field that increments on each update for optimistic locking
- last_modified: Timestamp that auto-updates on each change

Revision ID: 61b7744b9cfb
Revises: 7c5747f97119
Create Date: 2026-03-26 14:05:38.326817

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "61b7744b9cfb"
down_revision: str | Sequence[str] | None = "7c5747f97119"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # Add version field for optimistic concurrency control (default to 1 for existing rows)
    op.add_column(
        "telestroke_sessions",
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
    )

    # Add last_modified timestamp (default to current time for existing rows)
    op.add_column(
        "telestroke_sessions",
        sa.Column(
            "last_modified",
            sa.DateTime(),
            nullable=False,
            server_default=sa.func.current_timestamp(),
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("telestroke_sessions", "last_modified")
    op.drop_column("telestroke_sessions", "version")
