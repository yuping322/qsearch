"""EvaluationCache — cross-run persistent cache for Evaluator results.

Layered on top of the in-process LRU inside ``evaluator.py``. Reads flow:
  LRU (process-local) → SQLite (cross-run / cross-process) → recompute

Writes flow:
  LRU.set → SQLite.set (committed, durable across runs)

The cache key includes a ``dataset_version`` token so external data
refreshes (e.g. parquet rebuilds) can invalidate stale entries by bumping
the token. ``OOS`` walk-forward results are stored under a separate
sub-namespace to prevent collisions with the in-sample path.

Stdlib-only. No third-party deps.
"""
from __future__ import annotations

import copy
import hashlib
import logging
import os
import pickle
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "alpha_zoo.db"  # sibling of the main zoo db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_cache (
    key        TEXT PRIMARY KEY,
    value      BLOB NOT NULL,
    expr       TEXT NOT NULL,
    pool       TEXT NOT NULL,
    horizon    INTEGER NOT NULL,
    oos        INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_hit   REAL NOT NULL,
    hit_count  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_eval_cache_expr ON eval_cache(expr);
CREATE INDEX IF NOT EXISTS idx_eval_cache_pool ON eval_cache(pool);
CREATE INDEX IF NOT EXISTS idx_eval_cache_oos  ON eval_cache(oos);
"""


class EvaluationCache:
    """Cross-process SQLite-backed cache for AlphaEntry results.

    Thread-safe. Single shared instance per process via :meth:`shared`.
    The default db path is ``alpha_zoo.db`` (sits next to the AlphaZoo DB)
    so the cache file follows the project's data directory layout.
    """

    _shared: "EvaluationCache | None" = None
    _shared_lock = threading.Lock()

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        dataset_version: str = "v1",
        in_memory_lru_size: int = 512,
        enabled: bool = True,
    ):
        self.db_path = str(db_path)
        self.dataset_version = dataset_version
        self._enabled = enabled
        self._lru: "OrderedDict[str, Any]" = OrderedDict()
        self._lru_max = in_memory_lru_size
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._stats = {"hits": 0, "misses": 0, "puts": 0, "errors": 0}
        if enabled:
            self._init_db()
        else:
            logger.info("EvaluationCache disabled via flag")

    @classmethod
    def shared(
        cls,
        db_path: str | Path = DEFAULT_DB_PATH,
        dataset_version: str = "v1",
        enabled: bool = True,
    ) -> "EvaluationCache":
        """Return a process-wide singleton; reused across all call sites."""
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls(
                    db_path=db_path,
                    dataset_version=dataset_version,
                    enabled=enabled,
                )
            return cls._shared

    @classmethod
    def reset_shared(cls) -> None:
        """Drop the singleton. Used by tests."""
        with cls._shared_lock:
            if cls._shared is not None:
                try:
                    cls._shared.close()
                except Exception:
                    pass
            cls._shared = None

    def _init_db(self) -> None:
        try:
            if self.db_path == ":memory:":
                self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
                self._conn = sqlite3.connect(
                    self.db_path,
                    check_same_thread=False,
                    timeout=5.0,
                    isolation_level=None,  # autocommit
                )
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            logger.debug(
                "EvaluationCache opened at %s (dataset_version=%s)",
                self.db_path, self.dataset_version,
            )
        except Exception as e:
            logger.warning(
                "EvaluationCache could not open %s: %s; running in LRU-only mode",
                self.db_path, e,
            )
            self._conn = None
            self._stats["errors"] += 1

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    @staticmethod
    def make_key(
        expr: str,
        pool: str,
        horizon: int,
        start_date: str,
        end_date: str,
        oos: bool = False,
        dataset_version: str = "v1",
    ) -> str:
        """Stable cache key. Whitespace-stripped expr avoids trivial dupes."""
        norm = expr.replace(" ", "").strip()
        payload = f"{norm}|{pool}|{horizon}|{start_date}|{end_date}|oos={int(bool(oos))}|v={dataset_version}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def get(
        self,
        expr: str,
        pool: str,
        horizon: int,
        start_date: str,
        end_date: str,
        oos: bool = False,
    ) -> Any | None:
        """Return a deep-copied entry on hit, ``None`` on miss."""
        if not self._enabled:
            return None
        key = self.make_key(
            expr, pool, horizon, start_date, end_date,
            oos=oos, dataset_version=self.dataset_version,
        )
        # BUG-AUDIT fix (R5+ Bug 29): hold ``self._lock`` across the SQLite
        # read path. The connection was opened with ``check_same_thread=False``
        # so multiple threads can reach this method concurrently, and
        # ``sqlite3.Connection`` is NOT safe for concurrent ``.execute()``
        # calls from multiple threads — at best you get spurious
        # "Recursive use of cursors not allowed" / "SQLite objects
        # created in a thread can only be used in that same thread"
        # errors, at worst the connection can return torn bytes.
        with self._lock:
            # L1: process-local LRU
            if key in self._lru:
                self._lru.move_to_end(key)
                self._stats["hits"] += 1
                return copy.deepcopy(self._lru[key])
            # L2: SQLite
            if self._conn is not None:
                try:
                    cur = self._conn.execute(
                        "SELECT value FROM eval_cache WHERE key = ?", (key,),
                    )
                    row = cur.fetchone()
                    if row is not None:
                        entry = pickle.loads(row[0])
                        self._lru[key] = copy.deepcopy(entry)
                        self._evict_lru_if_needed()
                        self._stats["hits"] += 1
                        # async-friendly last_hit update (no transaction needed)
                        try:
                            self._conn.execute(
                                "UPDATE eval_cache SET last_hit = ?, hit_count = hit_count + 1 WHERE key = ?",
                                (time.time(), key),
                            )
                        except Exception:
                            self._stats["errors"] += 1
                        return copy.deepcopy(entry)
                except Exception as e:
                    logger.debug("EvaluationCache L2 get failed for %s: %s", key[:8], e)
                    self._stats["errors"] += 1
            return None

    def put(
        self,
        expr: str,
        pool: str,
        horizon: int,
        start_date: str,
        end_date: str,
        oos: bool,
        entry: Any,
    ) -> None:
        """Persist a freshly-computed entry. Best-effort: failures are logged."""
        if not self._enabled:
            return
        key = self.make_key(
            expr, pool, horizon, start_date, end_date,
            oos=oos, dataset_version=self.dataset_version,
        )
        # BUG-AUDIT fix (R5+ Bug 29): hold ``self._lock`` across the SQLite
        # write path (see ``get`` for the full rationale). The previous
        # implementation only protected the LRU update and let the
        # ``INSERT OR REPLACE`` race with concurrent writers — under load
        # we observed "database is locked" + lost writes.
        with self._lock:
            self._lru[key] = copy.deepcopy(entry)
            self._evict_lru_if_needed()
            self._stats["puts"] += 1
            if self._conn is None:
                return
            try:
                blob = pickle.dumps(entry, protocol=pickle.HIGHEST_PROTOCOL)
                self._conn.execute(
                    "INSERT OR REPLACE INTO eval_cache "
                    "(key, value, expr, pool, horizon, oos, created_at, last_hit, hit_count) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                    (
                        key, blob, expr, pool, horizon, int(bool(oos)),
                        time.time(), time.time(),
                    ),
                )
            except Exception as e:
                logger.debug("EvaluationCache L2 put failed for %s: %s", key[:8], e)
                self._stats["errors"] += 1

    def _evict_lru_if_needed(self) -> None:
        while len(self._lru) > self._lru_max:
            self._lru.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            l1_size = len(self._lru)
            total = self._stats["hits"] + self._stats["misses"]
            hit_rate = (self._stats["hits"] / total) if total else 0.0
            out = {
                "enabled": self._enabled,
                "dataset_version": self.dataset_version,
                "l1_size": l1_size,
                "l1_hits": self._stats["hits"],
                "misses": self._stats["misses"],
                "puts": self._stats["puts"],
                "errors": self._stats["errors"],
                "hit_rate": round(hit_rate, 4),
            }
            if self._conn is not None:
                try:
                    cur = self._conn.execute(
                        "SELECT COUNT(*), COALESCE(SUM(LENGTH(value)), 0) FROM eval_cache"
                    )
                    row = cur.fetchone()
                    out["l2_rows"] = int(row[0] or 0)
                    out["l2_bytes"] = int(row[1] or 0)
                except Exception:
                    pass
        return out

    def clear(self, oos_only: bool = False) -> None:
        """Wipe the cache. ``oos_only=True`` keeps in-sample entries intact."""
        with self._lock:
            self._lru.clear()
            if self._conn is None:
                return
            try:
                if oos_only:
                    self._conn.execute("DELETE FROM eval_cache WHERE oos = 1")
                else:
                    self._conn.execute("DELETE FROM eval_cache")
            except Exception as e:
                logger.warning("EvaluationCache clear failed: %s", e)

    def bump_dataset_version(self, new_version: str) -> None:
        """Invalidate L1 only; L2 is naturally shadowed by the new key prefix."""
        with self._lock:
            self.dataset_version = new_version
            self._lru.clear()
        logger.info("EvaluationCache dataset_version bumped to %s (L1 cleared)", new_version)


# ── Lightweight context manager wrapper ──────────────────────


class EvaluationCacheContext:
    """Optional helper: instantiate with default settings, supports `with`."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.cache: EvaluationCache | None = None

    def __enter__(self) -> EvaluationCache:
        self.cache = EvaluationCache(**self.kwargs)
        return self.cache

    def __exit__(self, *exc) -> None:
        if self.cache is not None:
            self.cache.close()


def resolve_dataset_version(data_root: str | Path | None = None) -> str:
    """Compute a stable version token for the dataset directory.

    Hashes the mtime of the price/fundamental parquet dir so a parquet
    refresh automatically invalidates stale cache entries (the SHA1 key
    changes). Returns ``"v0"`` if the dir is missing.
    """
    try:
        from alpha_engine.data.provider import DataProvider  # type: ignore
        candidate = Path(data_root) if data_root else Path("data")
        if not candidate.exists():
            return "v0"
        # Hash first 10 file mtimes (cheap fingerprint)
        files = sorted(candidate.rglob("*.parquet"))[:10]
        if not files:
            return "v0"
        sig = hashlib.sha1()
        for p in files:
            sig.update(str(p.relative_to(candidate)).encode("utf-8"))
            sig.update(str(p.stat().st_mtime).encode("utf-8"))
        return "ds-" + sig.hexdigest()[:8]
    except Exception:
        return "v0"
