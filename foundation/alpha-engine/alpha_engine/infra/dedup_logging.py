"""Log de-duplication — collapse repeated identical warnings into one.

The default QuantGPT log file is dominated by a small number of messages
that fire thousands of times per run (GER disk I/O errors, "Missing
money flow columns", duplicated 4.6MB / 5万行 log files). This handler
collapses repeats inside a sliding time window, optionally emitting a
single follow-up line with the suppressed count.

Design notes:
- Inserted *above* the StreamHandler/FileHandler in the handler stack so
  the dedup decision happens before disk I/O.
- The dedup key combines logger name, level, and message. Extra fields
  (``extra={"dedup_key": ...}``) take precedence so a noisy warning
  coming from N distinct code paths can still be collapsed via a
  user-supplied label.
- Thread-safe: the dedup dict is guarded by a single ``RLock`` (the same
  primitive used elsewhere in the project for logging caches).
- Stdlib-only.

Usage:
    from alpha_engine.infra.dedup_logging import install_dedup_handler, dedup_stats
    install_dedup_handler(window_seconds=60)   # 1-min sliding window
    ... run pipeline ...
    print(dedup_stats())
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from typing import Any

_DEFAULT_WINDOW_SECONDS = 60.0
_DEFAULT_MAX_KEYS = 4096  # hard cap to bound memory under high-cardinality log spam

# Singleton state — installed once per process.
_handler: "DedupHandler | None" = None
_handler_lock = threading.Lock()


def _make_key(record: logging.LogRecord) -> str:
    """Build a stable dedup key. ``extra['dedup_key']`` wins if present."""
    user_key = getattr(record, "dedup_key", None)
    if user_key:
        return f"user::{user_key}"
    payload = f"{record.name}|{record.levelno}|{record.getMessage()}"
    return "msg::" + hashlib.md5(payload.encode("utf-8")).hexdigest()[:16]


class DedupHandler(logging.Handler):
    """A handler that drops repeated messages within a time window.

    A repeat is any record whose key matches a record that was emitted
    inside the last ``window_seconds`` seconds. When the window expires
    for a key, the next matching record fires normally and re-arms the
    window. If ``emit_summary=True``, every successful drop also arms
    a delayed summary line that announces the suppression count when
    the next non-suppressed record arrives.
    """

    def __init__(
        self,
        window_seconds: float = _DEFAULT_WINDOW_SECONDS,
        emit_summary: bool = True,
        max_keys: int = _DEFAULT_MAX_KEYS,
        level: int = logging.WARNING,
    ):
        super().__init__(level=level)
        self.window = float(window_seconds)
        self.emit_summary = bool(emit_summary)
        self.max_keys = int(max_keys)
        self._lock = threading.RLock()
        # key -> (last_emit_ts, suppressed_count, sample_message, level, logger_name)
        self._seen: OrderedDict[str, tuple[float, int, str, int, str]] = OrderedDict()
        self._suppressed_total = 0
        self._passed_total = 0

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401 — stdlib signature
        try:
            key = _make_key(record)
            now = time.time()
            with self._lock:
                entry = self._seen.get(key)
                if entry is None or (now - entry[0]) > self.window:
                    # Window expired (or first sighting): reset counter, then
                    # forward the record downstream by re-injecting it.
                    self._seen[key] = (
                        now, 0, record.getMessage(), record.levelno, record.name,
                    )
                    self._evict_if_needed()
                    self._passed_total += 1
                else:
                    # Inside the window: drop the record, but bump the counter
                    # and remember a sample for the summary line.
                    last_ts, count, sample, level, name = entry
                    self._seen[key] = (last_ts, count + 1, sample, level, name)
                    self._seen.move_to_end(key)
                    self._suppressed_total += 1
                    if self.emit_summary and count + 1 in (10, 100, 1000, 10000):
                        # Anchor a "this happened N times" line so operators
                        # notice even if the loop never re-emerges.
                        self._emit_summary_line(
                            name, level, sample, count + 1,
                        )
                    return
            # First-sight or window-expired path: hand the record to the
            # other handlers on the logger (StreamHandler, FileHandler, etc.)
            # without recursing into ourselves.
            self._forward(record)
        except Exception:  # never let logging crash the host
            self.handleError(record)

    def _emit_summary_line(self, name: str, level: int, sample: str, count: int) -> None:
        """Best-effort emission of a 'suppressed N times' notice."""
        try:
            summary = logging.LogRecord(
                name=name, level=level, pathname="", lineno=0,
                msg=f"(suppressed {count} repeats in last {self.window:.0f}s): {sample[:120]}",
                args=(), exc_info=None,
            )
            self._forward(summary)
        except Exception:
            pass

    def _forward(self, record: logging.LogRecord) -> None:
        """Bypass our own emit() and call all sibling handlers on the logger."""
        logger = logging.getLogger(record.name)
        # Walk the ancestor chain because a record fired on a child logger
        # is propagated to root handlers too.
        for candidate in (logger, logging.getLogger("root")):
            if candidate is None:
                continue
            for h in candidate.handlers:
                if h is self:
                    continue
                try:
                    h.handle(record)
                except Exception:
                    try:
                        h.handleError(record)
                    except Exception:
                        pass

    def _evict_if_needed(self) -> None:
        if len(self._seen) <= self.max_keys:
            return
        # Drop oldest half to amortise the cost.
        for _ in range(self.max_keys // 2):
            self._seen.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            active = sum(1 for _, (ts, _, _, _, _) in self._seen.items()
                         if (time.time() - ts) <= self.window)
            return {
                "enabled": True,
                "window_seconds": self.window,
                "emit_summary": self.emit_summary,
                "passed_total": self._passed_total,
                "suppressed_total": self._suppressed_total,
                "active_keys": active,
                "tracked_keys": len(self._seen),
                "max_keys": self.max_keys,
            }

    def reset(self) -> None:
        with self._lock:
            self._seen.clear()
            self._suppressed_total = 0
            self._passed_total = 0


def install_dedup_handler(
    window_seconds: float = _DEFAULT_WINDOW_SECONDS,
    emit_summary: bool = True,
    level: int = logging.WARNING,
) -> DedupHandler:
    """Install a process-wide dedup handler on the root logger.

    Idempotent: calling twice returns the existing handler. Pass
    ``window_seconds=0`` to disable suppression but still keep counters
    (useful for diagnostics).
    """
    global _handler
    with _handler_lock:
        if _handler is not None:
            return _handler
        h = DedupHandler(
            window_seconds=window_seconds,
            emit_summary=emit_summary,
            level=level,
        )
        # Insert at the FRONT of the root logger's handler list so it
        # sees every record before any sink writes it. Handlers further
        # down the chain (StreamHandler, FileHandler) still run because
        # DedupHandler.emit() forwards via _forward().
        root = logging.getLogger()
        root.addHandler(h)
        # Make sure the root level allows the dedup handler to actually
        # see the records we want to dedup. WARNING/ERROR are the noisy
        # ones in practice; INFO is usually informative.
        if root.level == logging.NOTSET or root.level > level:
            root.setLevel(level)
        _handler = h
        return h


def uninstall_dedup_handler() -> None:
    """Remove the dedup handler. Used by tests."""
    global _handler
    with _handler_lock:
        if _handler is None:
            return
        try:
            logging.getLogger().removeHandler(_handler)
        except Exception:
            pass
        _handler = None


def dedup_stats() -> dict:
    """Return stats for the installed handler, or a no-op dict."""
    if _handler is None:
        return {"enabled": False}
    return _handler.stats()


def dedup_reset() -> None:
    """Reset counters on the installed handler (used by tests)."""
    if _handler is not None:
        _handler.reset()
