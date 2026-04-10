"""add database indexes for query performance

Revision ID: c7d3f8e5a2b4
Revises: b6f9d2a1e4c3
Create Date: 2026-04-10 10:30:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c7d3f8e5a2b4"
down_revision: str | Sequence[str] | None = "b6f9d2a1e4c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema - add indexes for frequently queried fields."""
    # Cases table indexes
    # created_at is used for sorting in list queries (ORDER BY created_at DESC)
    op.create_index("ix_cases_created_at", "cases", ["created_at"], unique=False)

    # Telestroke sessions table indexes
    # case_id is used for foreign key lookups
    # Already has index=True in ORM definition, but ensure it exists
    op.create_index(
        "ix_telestroke_sessions_case_id", "telestroke_sessions", ["case_id"], unique=False
    )

    # status is frequently filtered (e.g., get active sessions)
    op.create_index(
        "ix_telestroke_sessions_status", "telestroke_sessions", ["status"], unique=False
    )

    # initiated_at is used for sorting and time-based queries
    op.create_index(
        "ix_telestroke_sessions_initiated_at", "telestroke_sessions", ["initiated_at"], unique=False
    )

    # Audit logs table indexes
    # event_type is frequently filtered
    op.create_index("ix_audit_logs_event_type", "audit_logs", ["event_type"], unique=False)

    # timestamp is used for sorting and time-range queries
    op.create_index("ix_audit_logs_timestamp", "audit_logs", ["timestamp"], unique=False)

    # case_id for case-specific audit queries
    op.create_index("ix_audit_logs_case_id", "audit_logs", ["case_id"], unique=False)


def downgrade() -> None:
    """Downgrade schema - remove indexes."""
    op.drop_index("ix_audit_logs_case_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_timestamp", table_name="audit_logs")
    op.drop_index("ix_audit_logs_event_type", table_name="audit_logs")
    op.drop_index("ix_telestroke_sessions_initiated_at", table_name="telestroke_sessions")
    op.drop_index("ix_telestroke_sessions_status", table_name="telestroke_sessions")
    op.drop_index("ix_telestroke_sessions_case_id", table_name="telestroke_sessions")
    op.drop_index("ix_cases_created_at", table_name="cases")
