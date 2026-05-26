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
    op.execute("CREATE INDEX IF NOT EXISTS ix_cases_created_at ON cases (created_at)")
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_telestroke_sessions_case_id ON telestroke_sessions (case_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_telestroke_sessions_status ON telestroke_sessions (status)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_telestroke_sessions_initiated_at ON telestroke_sessions (initiated_at)"
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_audit_logs_event_type ON audit_logs (event_type)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_audit_logs_timestamp ON audit_logs (timestamp)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_audit_logs_case_id ON audit_logs (case_id)")


def downgrade() -> None:
    """Downgrade schema - remove indexes."""
    op.drop_index("ix_audit_logs_case_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_timestamp", table_name="audit_logs")
    op.drop_index("ix_audit_logs_event_type", table_name="audit_logs")
    op.drop_index("ix_telestroke_sessions_initiated_at", table_name="telestroke_sessions")
    op.drop_index("ix_telestroke_sessions_status", table_name="telestroke_sessions")
    op.drop_index("ix_telestroke_sessions_case_id", table_name="telestroke_sessions")
    op.drop_index("ix_cases_created_at", table_name="cases")
