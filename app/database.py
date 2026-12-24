"""Database engine/session management.

Production uses Neon free-tier PostgreSQL through ``DATABASE_URL``.  Local
development and tests can fall back to SQLite simply by leaving
``DATABASE_URL`` unset (``sqlite:///./local_dev.db``).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .config import get_settings


class Base(DeclarativeBase):
    """Declarative base shared by every ORM model."""


def normalize_database_url(database_url: str | None) -> str:
    """Normalize Postgres URLs for psycopg 3 and preserve/require SSL.

    - ``postgres://`` and ``postgresql://`` become ``postgresql+psycopg://``.
    - An existing ``sslmode`` query parameter (e.g. Neon's ``require``) is
      preserved verbatim.
    - Remote PostgreSQL URLs without ``sslmode`` get ``sslmode=require``.
    - Empty input falls back to local SQLite for development only.
    """

    raw = (database_url or "").strip()
    if not raw:
        raw = "sqlite:///./local_dev.db"

    if raw.startswith("postgres://"):
        raw = "postgresql+psycopg://" + raw[len("postgres://") :]
    elif raw.startswith("postgresql://"):
        raw = "postgresql+psycopg://" + raw[len("postgresql://") :]
    elif raw.startswith("postgresql+psycopg2://"):
        raw = "postgresql+psycopg://" + raw[len("postgresql+psycopg2://") :]

    if raw.startswith("postgresql+psycopg://"):
        parsed = make_url(raw)
        host = (parsed.host or "").lower()
        local_hosts = {"", "localhost", "127.0.0.1", "::1"}
        if host not in local_hosts and "sslmode" not in parsed.query:
            parsed = parsed.update_query_dict({"sslmode": "require"})
            raw = parsed.render_as_string(hide_password=False)
    return raw


def build_engine(database_url: str | None = None) -> Engine:
    """Build a tuned SQLAlchemy engine for Postgres (Neon) or SQLite."""

    url = normalize_database_url(
        database_url if database_url is not None else get_settings().database_url
    )

    if url.startswith("sqlite"):
        kwargs: dict = {
            "connect_args": {"check_same_thread": False},
            "future": True,
        }
        if ":memory:" in url or url in {"sqlite://", "sqlite:///:memory:"}:
            kwargs["poolclass"] = StaticPool
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

        return engine

    # Neon free tier scales to zero.  pool_pre_ping discards dead idle
    # connections transparently, pool_recycle avoids holding stale sockets,
    # and the small pool keeps the Render free 512 MB footprint tiny.
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=3,
        max_overflow=2,
        pool_timeout=30,
        future=True,
    )


_engine: Engine = build_engine()
SessionLocal = sessionmaker(
    bind=_engine,
    class_=Session,
    autoflush=False,
    expire_on_commit=False,
)


def get_engine() -> Engine:
    """Return the currently configured engine."""

    return _engine


def configure_database(database_url: str | None) -> Engine:
    """(Re)bind the global engine/session factory.

    Used by tests and local tools so they can point at an isolated SQLite file
    without re-importing the application.
    """

    global _engine
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:
            pass
    _engine = build_engine(database_url)
    SessionLocal.configure(bind=_engine)
    return _engine


def init_db() -> None:
    """Create all tables if they do not exist (zero manual migrations)."""

    from . import models  # noqa: F401  (register mappers on Base.metadata)

    Base.metadata.create_all(bind=_engine)


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Transactional session scope for scripts and background helpers."""

    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a request-scoped session."""

    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
