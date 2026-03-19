"""
Database session management for the Stroke Decision Engine.

Provides SQLite connection and session factory with async support preparation.
"""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from stroke_engine.core.config import get_settings
from stroke_engine.db.models import Base

# Get database URL from settings
settings = get_settings()


def get_database_url() -> str:
    """Get the database URL, creating directory if needed for SQLite."""
    url = settings.database_url
    if url.startswith("sqlite"):
        db_path = Path(url.replace("sqlite:///", ""))
        # Create directory if it doesn't exist
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return url


# Configure engine based on database type
connect_args = {}
if settings.database_url.startswith("sqlite"):
    connect_args["check_same_thread"] = False  # Needed for SQLite with FastAPI

# Create engine
engine = create_engine(
    get_database_url(),
    connect_args=connect_args,
    echo=settings.debug,  # Log SQL in debug mode
)

# Session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def create_tables() -> None:
    """Create all database tables."""
    Base.metadata.create_all(bind=engine)


def drop_tables() -> None:
    """Drop all database tables (use with caution!)."""
    Base.metadata.drop_all(bind=engine)


def check_db_connectivity() -> bool:
    """Verify database is reachable (for readiness probes)."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def get_db() -> Generator[Session, None, None]:
    """
    Dependency that provides a database session.

    Usage in FastAPI:
        @app.get("/cases")
        def list_cases(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
