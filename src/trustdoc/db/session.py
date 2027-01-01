import os
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from trustdoc.db.models import Base


def get_database_url(default_storage_dir: Path) -> str:
    """Resolve TRUSTDOC_DATABASE_URL (PostgreSQL/SQLite) or default to local SQLite."""
    env_url = os.environ.get("TRUSTDOC_DATABASE_URL", "").strip()
    if env_url:
        return env_url
    default_storage_dir.mkdir(parents=True, exist_ok=True)
    db_file = (default_storage_dir / "trustdoc.db").resolve()
    return f"sqlite:///{db_file}"


def create_db_engine_and_sessionmaker(
    database_url: str,
) -> tuple[Engine, sessionmaker[Session]]:
    """Create a SQLAlchemy engine + sessionmaker and ensure tables exist."""
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(database_url, future=True, connect_args=connect_args)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return engine, session_factory
