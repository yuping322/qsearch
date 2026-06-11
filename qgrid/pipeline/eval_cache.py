"""EvalCache — shared expression evaluation cache with optional SQLite persistence.

Backported from v2 to v1. Cache key = (normalized_expression, pool, horizon).
Replaces the 3-layer duplicate evaluation (MCTS internal, zoo.add gate, P6 validation).
Thread-safe for read operations; caching is best-effort.
"""
from __future__ import annotations

import json
import logging
import pickle
import re
import threading
from collections import OrderedDict
from typing import Any, Callable


_WS = re.compile(r"\s+")


def _normalize(expr: str) -> str:
    """Normalize an expression for consistent cache keys."""
    s = _WS.sub("", expr or "")
    return s.replace(" ,", ",").replace(", ", ",").strip()


def _key_to_json(key: tuple) -> str:
    """Serialize a cache key tuple to JSON string."""
    return json.dumps(key, ensure_ascii=False)


def _key_from_json(s: str) -> tuple:
    """Deserialize a JSON string back to a cache key tuple."""
    return tuple(json.loads(s))


class EvalCache:
    """LRU cache for factor expression evaluations.

    Supports optional SQLite persistence via the *sqlite_path* parameter.
    When enabled, :meth:`persist` writes all cache entries to SQLite and
    :meth:`restore` loads them on startup.

    Thread-safe: all in-memory state mutations are guarded by
    ``self._lock`` (an RLock so nested public calls don't deadlock).

    Usage::
        cache = EvalCache(max_size=10_000)
        result = cache.get_or_compute(expr, pool, horizon, compute_fn)

        # With persistence:
        cache = EvalCache(max_size=10_000, sqlite_path="/tmp/eval_cache.db")
        cache.restore()  # load previous session
        result = cache.get_or_compute(expr, pool, horizon, compute_fn)
        cache.persist()  # save for next session
    """

    def __init__(self, max_size: int = 10_000, sqlite_path: str | None = None) -> None:
        # BUG-AUDIT (2026-06-05): guard the in-memory cache + dirty set
        # with an RLock so concurrent get_or_compute / persist / restore
        # calls from multiple worker threads do not race on the LRU
        # order or drop dirty keys.
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple, Any] = OrderedDict()
        self._max = max_size
        self._sqlite_path = sqlite_path
        self._dirty: set[tuple] = set()  # keys modified since last persist
        self.hit_count = 0
        self.miss_count = 0
        self._restored_count = 0
        self._persisted_count = 0

    def get_or_compute(
        self,
        expr: str,
        pool: str,
        horizon: int,
        compute: Callable[[], Any] | None = None,
    ) -> Any:
        """Return cached value or compute and cache it."""
        key = (_normalize(expr), pool, horizon)
        with self._lock:
            if key in self._cache:
                self.hit_count += 1
                self._cache.move_to_end(key)
                return self._cache[key]
            self.miss_count += 1
        # Compute outside the lock — compute_fn may itself be slow and
        # releasing the lock lets concurrent lookups proceed.
        result = compute() if compute is not None else None
        with self._lock:
            self._cache[key] = result
            self._dirty.add(key)
            if len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return result

    def trim_lru(self, keep_ratio: float = 0.25) -> int:
        """Evict LRU entries until the cache is at most ``keep_ratio`` of its size.

        The LRU ordering means entries at the front of the OrderedDict are
        the oldest. We evict oldest entries until ``len(self._cache) <=
        keep_ratio * original_size`` (with a minimum-survivors guard of 10
        so we never empty the cache entirely on a tiny cache).

        Returns the number of entries removed.
        """
        with self._lock:
            before = len(self._cache)
            target = max(10, int(before * keep_ratio))
            while len(self._cache) > target:
                self._cache.popitem(last=False)
            # Clean up dirty set to match
            self._dirty &= set(self._cache.keys())
            removed = before - len(self._cache)
        if removed > 0:
            logger = logging.getLogger(__name__)
            logger.info("[EvalCache] trim_lru: removed %d entries (kept %d)", removed, len(self._cache))
        return removed

    def clear(self) -> None:
        """Clear all in-memory cache entries.

        Called by PipelineContext.close() to free memory at end of pipeline run.
        Does NOT affect persisted SQLite data.
        """
        with self._lock:
            self._cache.clear()
            self._dirty.clear()

    def persist(self) -> bool:
        """Write all dirty cache entries to SQLite *sqlite_path*.

        Returns True on success, False if SQLite is unavailable or *sqlite_path* was not configured.
        """
        with self._lock:
            if not self._sqlite_path or not self._dirty:
                return False
            dirty_keys = list(self._dirty)
            rows = []
            for key in dirty_keys:
                if key not in self._cache:
                    continue
                rows.append((_key_to_json(key), pickle.dumps(self._cache[key])))
        if not rows:
            return False
        try:
            import sqlite3

            con = sqlite3.connect(self._sqlite_path)
            try:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS eval_cache ("
                    "  key TEXT PRIMARY KEY, value BLOB, ts TEXT DEFAULT CURRENT_TIMESTAMP)"
                )
                con.executemany(
                    "INSERT OR REPLACE INTO eval_cache (key, value) VALUES (?, ?)", rows
                )
                con.commit()
            finally:
                con.close()
            with self._lock:
                self._persisted_count += len(rows)
                # BUG-AUDIT (BUG-28, 2026-06-05): remove only the keys
                # we actually wrote to SQLite from self._dirty — a
                # concurrent get_or_compute() that landed in the window
                # between snapshot and persist must keep its dirty flag
                # so the next persist() call picks it up. A bare
                # clear-all of the dirty set would silently drop that
                # concurrent dirty flag and the entry would be lost on
                # the next process restart.
                self._dirty -= set(dirty_keys)
            return True
        except Exception:
            logger = logging.getLogger(__name__)
            logger.error("[EvalCache] persist failed", exc_info=True)
            return False

    def restore(self) -> int:
        """Load all cache entries from SQLite *sqlite_path*.

        Returns the number of entries restored, or 0 on failure.
        """
        if not self._sqlite_path:
            return 0
        try:
            import sqlite3

            con = sqlite3.connect(self._sqlite_path)
            try:
                cursor = con.execute("SELECT key, value FROM eval_cache")
                rows = cursor.fetchall()
            finally:
                con.close()
            with self._lock:
                count = 0
                for key_json, value_blob in rows:
                    key = _key_from_json(key_json)
                    if key not in self._cache:
                        self._cache[key] = pickle.loads(value_blob)
                        count += 1
                self._restored_count = count
            return count
        except Exception:
            logger = logging.getLogger(__name__)
            logger.error("[EvalCache] restore failed", exc_info=True)
            return 0


__all__ = ["EvalCache", "_normalize", "_key_to_json", "_key_from_json"]
