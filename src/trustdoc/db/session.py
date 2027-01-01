import os
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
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
        connect_args["timeout"] = 30.0

    engine = create_engine(database_url, future=True, connect_args=connect_args)
    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA busy_timeout=30000;")
            cursor.close()

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return engine, session_factory
