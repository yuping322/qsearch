"""Database engine, session factory, and FastAPI dependency."""

import logging
import os
import threading

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from qsearch.infra.models import Base

logger = logging.getLogger(__name__)

_engine = None
_session_factory = None

# BUG-AUDIT (2026-06-07): the module-level ``_engine`` /
# ``_session_factory`` were read and assigned without a lock. On
# concurrent FastAPI startup (e.g. multiple uvicorn workers
# importing this module in parallel, or a multi-threaded test
# runner importing ``qsearch.infra.db`` for the first time in
# several threads), two threads could both observe ``_engine is
# None``, both call ``create_async_engine(...)``, and the second
# assignment would leak the first engine's connection pool. The
# standard fix is a single ``threading.Lock`` serializing the
# init paths. The lock is only acquired on the cold path; the hot
# path is a single ``if not None: return`` after the lock.
_db_init_lock = threading.Lock()


def _get_engine():
    global _engine
    # Fast path: no lock acquisition when already initialized.
    if _engine is not None:
        return _engine
    with _db_init_lock:
        # Re-check under the lock (double-checked locking).
        if _engine is None:
            url = os.environ.get("DATABASE_URL") or "sqlite+aiosqlite:///./qsearch.db"
            kwargs: dict = {"echo": False}
            if "postgresql" in url:
                kwargs["pool_size"] = 5
                kwargs["max_overflow"] = 10
            elif "sqlite" in url:
                from sqlalchemy.pool import StaticPool
                kwargs["connect_args"] = {"check_same_thread": False}
                kwargs["poolclass"] = StaticPool
            _engine = create_async_engine(url, **kwargs)
    return _engine


def _get_session_factory():
    global _session_factory
    if _session_factory is not None:
        return _session_factory
    with _db_init_lock:
        if _session_factory is None:
            _session_factory = async_sessionmaker(
                _get_engine(), class_=AsyncSession, expire_on_commit=False
            )
    return _session_factory


async def get_db():
    """FastAPI dependency that yields an async DB session."""
    factory = _get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db():
    """Create all tables (dev convenience). Use Alembic for production."""
    engine = _get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_migrate_add_columns)
    logger.info("Database tables created/verified")


def _migrate_add_columns(connection):
    """Add columns that were added after initial table creation."""
    import sqlalchemy as sa
    inspector = sa.inspect(connection)
    _add_column_if_missing(
        connection, inspector, "submitted_alphas", "tag",
        "ALTER TABLE submitted_alphas ADD COLUMN tag VARCHAR(100)",
    )
    _add_column_if_missing(
        connection, inspector, "users", "is_admin",
        "ALTER TABLE users ADD COLUMN is_admin BOOLEAN DEFAULT 0 NOT NULL",
    )


def _add_column_if_missing(connection, inspector, table, column, ddl):
    import sqlalchemy as sa
    if inspector.has_table(table):
        cols = [c["name"] for c in inspector.get_columns(table)]
        if column not in cols:
            connection.execute(sa.text(ddl))
            logger.info(f"Migration: added column {table}.{column}")


async def close_db():
    """Close the engine connection pool.

    BUG-AUDIT (2026-06-07, BUG-DB-2): the previous implementation
    held ``_db_init_lock`` (a ``threading.Lock``) across an
    ``await _engine.dispose()``. The lock is sync — holding it
    during a coroutine yield blocks the event loop for any other
    coroutine that needs ``_get_engine`` / ``_get_session_factory``
    during shutdown. The fix: snapshot the engine reference,
    release the lock, then await the dispose.
    """
    global _engine, _session_factory
    # Snapshot under the lock, then release before awaiting.
    with _db_init_lock:
        engine_to_dispose = _engine
        _engine = None
        _session_factory = None
    if engine_to_dispose is not None:
        await engine_to_dispose.dispose()
