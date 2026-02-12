"""Database module for the Stroke Decision Engine.

Provides SQLite persistence using SQLAlchemy ORM.
"""

from stroke_engine.db.models import (
    Base,
    CaseORM,
    DecisionORM,
    TelestrokeSessionORM,
    TriageCaseORM,
    TriageResultORM,
)
from stroke_engine.db.repository import (
    CaseRepository,
    DecisionRepository,
    TelestrokeSessionRepository,
    TriageCaseRepository,
    TriageResultRepository,
)
from stroke_engine.db.session import SessionLocal, create_tables, drop_tables, engine, get_db

__all__ = [
    "Base",
    "CaseORM",
    "DecisionORM",
    "TelestrokeSessionORM",
    "TriageCaseORM",
    "TriageResultORM",
    "CaseRepository",
    "DecisionRepository",
    "TelestrokeSessionRepository",
    "TriageCaseRepository",
    "TriageResultRepository",
    "SessionLocal",
    "engine",
    "get_db",
    "create_tables",
    "drop_tables",
]
