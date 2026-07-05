"""Metrics rebuild utilities for the Factor Zoo database.

This module provides functions to rebuild or recompute metrics for existing
entries in the AlphaZoo database after schema changes or metric corrections.
"""

from __future__ import annotations

import sqlite3
import logging
import re
import threading

_WRITE_DB_CONN = None
_WRITE_DB_PATH: str | None = None
_WRITE_DB_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


def _get_write_conn(db_path: str, delete_mode: bool = False) -> sqlite3.Connection:
    """Get a write connection to the AlphaZoo database.

    Args:
        db_path: Path to the SQLite database.
        delete_mode: If True, delete the existing database and create a fresh one
                     with journal_mode=DELETE (for rebuild scenarios).

    Returns:
        A sqlite3.Connection with WAL mode configured (or DELETE if delete_mode=True).
    """
    global _WRITE_DB_CONN, _WRITE_DB_PATH

    with _WRITE_DB_LOCK:
        if delete_mode:
            import os as _os
            if _os.path.exists(db_path):
                _os.remove(db_path)
            conn = sqlite3.connect(db_path, check_same_thread=False, timeout=60)
            conn.execute("PRAGMA journal_mode=DELETE")
            _WRITE_DB_CONN = conn
            _WRITE_DB_PATH = db_path
            return conn

        # Reuse existing connection for the same path (under lock)
        if _WRITE_DB_CONN is not None and _WRITE_DB_PATH == db_path:
            return _WRITE_DB_CONN

        conn = sqlite3.connect(db_path, check_same_thread=False, timeout=60)
        conn.execute("PRAGMA journal_mode=WAL")
        _WRITE_DB_CONN = conn
        _WRITE_DB_PATH = db_path
        return conn


def _update_entry_in_db(zoo, entry_id: str, metrics: dict) -> bool:
    """Update metrics for an existing entry in the zoo database.

    Updates individual metric columns (ic_mean, rank_ic, ic_ir, etc.)
    and sets metric_path to 'full' after a successful update.

    Args:
        zoo: An AlphaZoo-like object with a _db_execute method.
        entry_id: The entry identifier.
        metrics: Dictionary of metric name -> value pairs.

    Returns:
        True if the update was successful.
    """
    try:
        set_parts = []
        values = []
        # BUG-AUDIT (BUG-28, 2026-06-10): SQL injection guard — metric keys
        # from user-supplied dicts are concatenated into SET clause column
        # names. Validate each key matches ``[a-zA-Z_][a-zA-Z0-9_]*`` so a
        # malicious or malformed key (e.g. ``rank_ic = 0.1; DROP TABLE``)
        # cannot execute arbitrary SQL. This is defence-in-depth: the
        # primary call sites (smart_pipeline P6 metric backfill) only
        # pass well-known metric names, but a future caller or an
        # LLM-generated metrics dict could inject SQL.
        _VALID_KEY_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
        for key, val in metrics.items():
            if not _VALID_KEY_RE.match(key):
                logger.warning(
                    "[BUG-28] Invalid metric key %r — skipping",
                    key,
                )
                continue
            set_parts.append(f"{key} = ?")
            values.append(val)
        set_parts.append("metric_path = 'full'")
        sql = f"UPDATE alpha_zoo SET {', '.join(set_parts)} WHERE id = ?"
        values.append(entry_id)
        zoo._db_execute(sql, values)
        # BUG-AUDIT (BUG-29, 2026-06-10): the previous code called
        # ``zoo._conn.commit()`` directly, which runs OUTSIDE
        # ``zoo._lock`` — a concurrent thread executing a read or write
        # in ``_db_execute`` (which DOES hold the lock) can interleave
        # between the UPDATE and the COMMIT, producing a torn
        # transaction. Use ``zoo._db_commit()`` which holds the same
        # RLock as ``_db_execute``, making the UPDATE + COMMIT atomic
        # w.r.t. other threads. Fall back to direct commit for duck-typed
        # zoo-like objects that don't have ``_db_commit``.
        if hasattr(zoo, '_db_commit'):
            zoo._db_commit()
        elif hasattr(zoo, '_conn') and hasattr(zoo._conn, 'commit'):
            zoo._conn.commit()
        logger.info("Updated metrics for entry %s: %d fields", entry_id, len(metrics))
        return True
    except Exception as e:
        logger.warning("Failed to update metrics for entry %s: %s", entry_id, e)
        return False
