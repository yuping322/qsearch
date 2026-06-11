"""DB connection, WAL checkpoint, and backup utilities for zoo_admin.

Centralized from scripts/cleanup_alpha_zoo.py, scripts/merge_to_zoo.py,
scripts/re_eval_all.py. Used by every service that touches alpha_zoo.db.
"""
from __future__ import annotations

import logging
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Connection
# ═══════════════════════════════════════════════════════════════════════


@contextmanager
def open_db(db_path: str | Path, mode: str = "ro") -> Iterator[sqlite3.Connection]:
    """Open alpha_zoo.db in read-only or read-write URI mode.

    Args:
        db_path: Path to the SQLite database.
        mode: "ro" (read-only) or "rw" (read-write). Default "ro" is safest.

    Yields:
        sqlite3.Connection with row_factory=sqlite3.Row.

    Raises:
        FileNotFoundError: If db_path does not exist (mode="ro").
    """
    p = Path(db_path).resolve()
    if mode == "ro" and not p.exists():
        raise FileNotFoundError(f"alpha_zoo.db not found: {p}")
    uri = f"file:{p}?mode={mode}"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def is_connection_ok(db_path: str | Path) -> bool:
    """Quick liveness check: open + close in rw mode."""
    try:
        with open_db(db_path, mode="rw"):
            return True
    except Exception:  # noqa: BLE001
        return False


# ═══════════════════════════════════════════════════════════════════════
# WAL & Backup
# ═══════════════════════════════════════════════════════════════════════


def checkpoint_wal(db_path: str | Path) -> bool:
    """Issue PRAGMA wal_checkpoint(TRUNCATE) so the on-disk .db file is current.

    Returns True on success, False on error (logged and swallowed).
    """
    p = Path(db_path)
    if not p.exists():
        return False
    try:
        conn = sqlite3.connect(str(p))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("wal_checkpoint failed for %s: %r", p, e)
        return False


def backup_db(
    db_path: str | Path,
    backup_dir: str | Path = "backups",
    prefix: str = "alpha_zoo",
) -> Path | None:
    """Copy db → <backup_dir>/<prefix>_pre_<ts>.db (and clear wal/shm sidecars).

    Returns the backup path, or None on failure.

    Centralizes the backup logic from cleanup_alpha_zoo.py and merge_to_zoo.py
    so that any destructive operation (cleanup, merge, rebuild) goes through
    the same checkpoint + copy + cleanup-wal pattern.
    """
    p = Path(db_path).resolve()
    if not p.exists():
        logger.warning("DB not found: %s, skipping backup", p)
        return None

    bd = Path(backup_dir).resolve()
    bd.mkdir(parents=True, exist_ok=True)

    # 1) Checkpoint WAL so backup reflects committed state
    checkpoint_wal(p)

    # 2) Remove wal/shm sidecars (they will be rebuilt from the .db on next open)
    for ext in ("-wal", "-shm"):
        side = p.with_name(p.name + ext)
        if side.exists():
            try:
                side.unlink()
            except OSError as e:
                logger.debug("could not remove %s: %r", side, e)

    # 3) Copy
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = bd / f"{prefix}_pre_{ts}.db"
    try:
        shutil.copy2(p, dst)
        logger.info("Backup written: %s (%d bytes)", dst, dst.stat().st_size)
        return dst
    except Exception as e:  # noqa: BLE001
        logger.warning("Backup copy failed: %r", e)
        return None


def vacuum(conn: sqlite3.Connection) -> None:
    """Run VACUUM in autocommit mode (sqlite3 is in transaction by default)."""
    conn.isolation_level = None
    try:
        conn.execute("VACUUM")
    finally:
        conn.isolation_level = ""  # restore default


def list_backups(backup_dir: str | Path = "backups", prefix: str | None = None) -> list[Path]:
    """List backup files, newest first. Optionally filtered by prefix."""
    bd = Path(backup_dir)
    if not bd.exists():
        return []
    pat = f"{prefix}_*.db" if prefix else "*.db"
    return sorted(bd.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)


def prune_backups(backup_dir: str | Path, keep_last: int, prefix: str | None = None) -> int:
    """Keep only the most recent `keep_last` backups. Returns number deleted."""
    backups = list_backups(backup_dir, prefix=prefix)
    to_delete = backups[keep_last:]
    n = 0
    for p in to_delete:
        try:
            p.unlink()
            n += 1
        except OSError as e:
            logger.warning("could not delete %s: %r", p, e)
    return n
