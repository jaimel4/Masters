# Concurrency Control Implementation

## Overview

This document describes the concurrency control mechanisms implemented for the Stroke Decision Engine, specifically for telestroke session updates.

## Implementation Date

2026-03-26

## Components

### 1. Async Audit Middleware

**Location**: `src/stroke_engine/audit/middleware.py`

The audit middleware has been converted to use FastAPI's BackgroundTasks to write audit logs asynchronously. This prevents blocking the response while writing to the database.

**Key Changes**:
- Audit log writes are scheduled as background tasks
- Database session management uses context managers for proper cleanup
- Request/response pipeline is not blocked by audit logging

**Usage**:
```python
# Middleware is registered automatically in main.py
# No code changes needed in routes
```

**Testing**: See `tests/unit/test_audit.py::TestAuditMiddleware`

### 2. Pessimistic Locking for Telestroke Sessions

**Location**: `src/stroke_engine/db/repository.py::TelestrokeSessionRepository`

Telestroke sessions now support both optimistic and pessimistic locking to prevent race conditions during concurrent updates.

#### Pessimistic Locking (SELECT ... FOR UPDATE)

Use when you need to guarantee exclusive access to a session before making critical updates:

```python
from stroke_engine.db.repository import TelestrokeSessionRepository
from stroke_engine.db.session import SessionLocal

db = SessionLocal()
try:
    repo = TelestrokeSessionRepository(db)

    # Acquire exclusive lock before updating
    session = repo.update_with_lock(session_id, updated_session)

    db.commit()
finally:
    db.close()
```

**When to use pessimistic locking**:
- Status transitions (initiated → connected → completed)
- Recording specialist decisions
- Marking transfer decisions
- Any critical update where race conditions must be prevented

#### Optimistic Concurrency Control (Version Field)

Use when you want to detect concurrent modifications without locking:

```python
# Fetch session and current version
db_session = repo.get(session_id)
current_version = db_session.version

# Update with version check
updated = repo.update(session_id, session, expected_version=current_version)

if updated is None:
    # Version mismatch: another transaction modified the session
    # Handle conflict (retry, notify user, etc.)
    pass
```

**When to use optimistic locking**:
- Non-critical updates where conflicts are rare
- Read-heavy workloads with occasional updates
- When you want to avoid holding database locks

### 3. Database Schema Changes

**Migration**: `alembic/versions/61b7744b9cfb_add_version_and_last_modified_to_.py`

New fields added to `telestroke_sessions` table:

| Field | Type | Description |
|-------|------|-------------|
| `version` | Integer | Auto-increments on each update. Used for optimistic concurrency control. Default: 1 |
| `last_modified` | DateTime | Auto-updates to current timestamp on each change. For audit and debugging. |

**Apply migration**:
```bash
alembic upgrade head
```

### 4. API Impact

No breaking changes to existing API endpoints. The version and last_modified fields are internal to the repository layer and not exposed in the domain model.

WebSocket handlers and API routes can use the new locking methods as needed for critical operations.

## Testing

### Audit Middleware Tests
- `tests/unit/test_audit.py::TestAuditMiddleware::test_log_audit_entry_function`
- `tests/unit/test_audit.py::TestAuditMiddleware::test_get_audit_db_context_manager`

### Pessimistic Locking Tests
- `tests/unit/test_database.py::TestTelestrokeSessionLocking::test_get_with_for_update`
- `tests/unit/test_database.py::TestTelestrokeSessionLocking::test_update_with_lock`
- `tests/unit/test_database.py::TestTelestrokeSessionLocking::test_version_increments_on_update`
- `tests/unit/test_database.py::TestTelestrokeSessionLocking::test_optimistic_concurrency_version_check`

All tests pass with 765 tests collected, 760 passed, 5 skipped.

## Performance Considerations

### Audit Middleware
- **Before**: Synchronous DB write blocked response (~10-50ms overhead)
- **After**: Background task, zero blocking (~0ms overhead)

### Pessimistic Locking
- **Pros**: Guarantees no race conditions, simple to reason about
- **Cons**: Potential for deadlocks if misused, reduced concurrency
- **Best practice**: Use only for critical sections, hold locks as briefly as possible

### Optimistic Locking
- **Pros**: No locking overhead, high concurrency
- **Cons**: Must handle version conflicts, may require retry logic
- **Best practice**: Use for non-critical updates, implement retry with backoff

## Future Enhancements

1. Add WebSocket integration with locking (Task #1)
2. Consider distributed locking for multi-instance deployments (Redis, etc.)
3. Add metrics/monitoring for lock contention and conflict rates
4. Implement automatic retry logic for optimistic lock conflicts

## References

- SQLAlchemy locking: https://docs.sqlalchemy.org/en/20/orm/queryguide/query.html#sqlalchemy.orm.Query.with_for_update
- FastAPI BackgroundTasks: https://fastapi.tiangolo.com/tutorial/background-tasks/
- Optimistic vs Pessimistic Locking: https://en.wikipedia.org/wiki/Optimistic_concurrency_control
