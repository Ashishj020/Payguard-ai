from __future__ import annotations

import logging
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.database.models import Base

logger = logging.getLogger(__name__)

_engine = None
_SessionLocal = None
_db_mode = "uninitialized"


def _build_engine():
    global _db_mode
    settings = get_settings()
    url = settings.DATABASE_URL

    # Try configured URL first (e.g. PostgreSQL in Docker/production)
    if url.startswith("postgresql"):
        try:
            eng = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 3})
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            _db_mode = "postgresql_live"
            logger.info("Connected to PostgreSQL database.")
            return eng
        except Exception as exc:
            logger.warning("PostgreSQL unreachable (%s); falling back to local SQLite.", exc)
            fallback_path = settings.data_dir_path / "payguard.db"
            fallback_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{fallback_path.as_posix()}"

    if url.startswith("sqlite"):
        _db_mode = "sqlite_local_fallback"
        # Ensure parent directory exists
        if ":///" in url:
            from pathlib import Path

            p = Path(url.split(":///", 1)[1])
            p.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})

    _db_mode = "configured_sql"
    return create_engine(url, pool_pre_ping=True)


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        _engine = _build_engine()
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def init_db() -> None:
    eng = get_engine()
    Base.metadata.create_all(bind=eng)


def get_db_mode() -> str:
    if _engine is None:
        get_engine()
    return _db_mode


def get_db() -> Generator[Session, None, None]:
    if _SessionLocal is None:
        get_engine()
    assert _SessionLocal is not None
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
