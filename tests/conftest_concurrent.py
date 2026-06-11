"""Shared concurrency test utilities — process-level helpers, DB fixture setup.

All functions here are module-level (pickle-safe for multiprocessing).
"""

import logging
import os
import sqlite3
import time
from multiprocessing import Event, Queue
from pathlib import Path

logger = logging.getLogger(__name__)


# ── SQLite test databases ──────────────────────────────────────────────


def create_test_ger_db(db_path: str) -> None:
    """Create a test ger.db with WAL mode + busy_timeout."""
    os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
    for ext in ("", "-wal", "-shm"):
        p = db_path + ext
        if os.path.exists(p):
            os.remove(p)
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS rollout_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT NOT NULL,
            pool TEXT,
            score REAL,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS region_stats (
            region TEXT PRIMARY KEY,
            count INTEGER DEFAULT 0,
            avg_ic REAL DEFAULT 0.0,
            avg_ir REAL DEFAULT 0.0
        )
    """)
    conn.commit()
    conn.close()


def create_test_hypothesis_db(db_path: str) -> None:
    """Create a test hypothesis_zoo.db with WAL mode + busy_timeout."""
    os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
    for ext in ("", "-wal", "-shm"):
        p = db_path + ext
        if os.path.exists(p):
            os.remove(p)
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hypotheses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT,
            pool TEXT,
            score REAL,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    conn.close()


# ── DB stress-test workers (must be module-level for multiprocessing) ──


def _ger_writer_worker(
    db_path: str,
    worker_id: int,
    n_ops: int,
    ready: Event,
    done: Event,
    error_q: Queue,
) -> None:
    """Worker: INSERT *n_ops* rows into ger.db under WAL."""
    try:
        conn = sqlite3.connect(db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        ready.set()
        for i in range(n_ops):
            conn.execute(
                "INSERT INTO rollout_records (expression, pool, score) VALUES (?, ?, ?)",
                (f"stress_expr_{worker_id}_{i}", f"pool_{worker_id}", float(worker_id * 100 + i)),
            )
            conn.commit()
            time.sleep(0.001)  # tiny interleaving
    except Exception as e:
        error_q.put(("writer", worker_id, str(e)))
    finally:
        done.set()


def _ger_reader_worker(
    db_path: str,
    worker_id: int,
    n_ops: int,
    ready: Event,
    done: Event,
    error_q: Queue,
) -> None:
    """Worker: SELECT + PRAGMA integrity_check on ger.db under WAL."""
    try:
        conn = sqlite3.connect(db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        ready.set()
        for i in range(n_ops):
            conn.execute("SELECT COUNT(*) FROM rollout_records").fetchall()
            if i % 5 == 0:
                conn.execute("PRAGMA integrity_check").fetchall()
            time.sleep(0.002)  # tiny interleaving
    except Exception as e:
        error_q.put(("reader", worker_id, str(e)))
    finally:
        done.set()


# ── File-based resource lock stress workers ────────────────────────────


def _lock_contention_worker(
    resource_name: str,
    lock_type: str,  # "hard" or "try"
    timeout_s: float,
    hold_s: float,
    ready: Event,
    result_q: Queue,
) -> None:
    """Worker: acquire a resource lock and hold it.

    lock_type: "hard" → resource_lock (blocks until timeout, then raises)
               "try"  → try_resource_lock (yields False on timeout)
    """
    from qsearch.pipeline._single_instance import resource_lock, try_resource_lock

    try:
        if lock_type == "hard":
            with resource_lock(resource_name, timeout_s=timeout_s):
                ready.set()
                time.sleep(hold_s)
                result_q.put(("acquired", None))
        else:
            with try_resource_lock(resource_name, timeout_s=timeout_s) as acquired:
                ready.set()
                if acquired:
                    time.sleep(hold_s)
                    result_q.put(("acquired", True))
                else:
                    result_q.put(("timeout", False))
    except RuntimeError as e:
        result_q.put(("runtime_error", str(e)))
    except Exception as e:
        result_q.put(("error", str(e)))


# ── Shared resource integrity check ───────────────────────────────────


def check_db_integrity(db_path: str) -> bool:
    """Verify a SQLite DB is readable and not corrupted."""
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("SELECT 1")
        rows = conn.execute("PRAGMA integrity_check").fetchall()
        conn.close()
        return all(row[0] == "ok" for row in rows)
    except Exception:
        return False
