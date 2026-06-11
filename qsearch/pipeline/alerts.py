"""Pipeline alerts — surface silent skips so ops can notice.

The 2026-06-04 audit (commits 794b28c, e407b19) flagged several
"silent skip" patterns in the Smart Pipeline where a critical
phase produced 0 outputs and the run continued without any
operator-visible signal. The most damaging case is P6 KB
writeback: when the upstream phases (P3/P4) all reject and
``top_factors`` ends up empty, the pipeline logs
"Gate: no factors to review" at INFO and exits P6 with no
indication that the research loop is now effectively dead.

This module provides:

  - ``PipelineAlert`` — a structured dataclass for an alert.
  - ``record_alert()`` / ``drain_alerts()`` — capture/retrieve
    alerts (used by tests and by the metrics export).
  - ``alert_zero_candidates()`` — the canonical "0 candidates"
    alert that P6 (and other stages) should fire when they
    produce nothing.
  - ``has_alerts()`` — quick predicate for callers.

The alert sink is *both* a logger (always) and an in-memory
list (for tests + metrics). The logger always fires; the
in-memory list is for programmatic access.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


# ── Data type ───────────────────────────────────────────────────────

@dataclass
class PipelineAlert:
    """A single pipeline alert.

    Attributes:
        alert_type: Short identifier (e.g. "zero_candidates",
            "phase_failed", "calibration_stale"). Used as a
            label in metric systems.
        stage: Pipeline stage that emitted it (e.g. "P6",
            "P3", "P4", "P5"). Empty if not stage-specific.
        message: Human-readable explanation.
        count: Numeric severity hint (0 for "no outputs",
            duration, etc.).
        context: Free-form structured fields (pool, run_id,
            upstream_phase, etc.).
        timestamp: ISO-8601 UTC time when the alert was
            recorded. Defaults to now().
    """
    alert_type: str
    stage: str
    message: str
    count: int = 0
    context: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ── In-memory alert sink (for tests + metrics) ──────────────────────

_alert_lock = threading.Lock()
_alerts: list[PipelineAlert] = []
_alert_counters: dict[str, int] = {}
_alert_file_path: str | None = None


def set_alert_file_path(path: str) -> None:
    """Set a file path for alert persistence (JSON Lines format)."""
    global _alert_file_path
    _alert_file_path = path


def get_alert_counters() -> dict[str, int]:
    """Return a snapshot of the per-alert_type counters."""
    with _alert_lock:
        return dict(_alert_counters)


def _persist_alert_to_disk(alert: PipelineAlert) -> None:
    """Append an alert as a JSON line to the alert file.

    BUG-AUDIT (2026-06-06, BUG-46): the previous version called
    ``os.makedirs(os.path.dirname(path), ...)`` without importing
    ``os``. When ``set_alert_file_path(...)`` was configured with a
    directory that did not yet exist, the first ``record_alert(...)``
    call would crash with ``NameError: name 'os' is not defined`` and
    take down the alert sink. The fix imports ``os`` at module top.
    """
    path = _alert_file_path
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'a') as f:
            f.write(json.dumps(asdict(alert)) + '\n')
    except OSError as _perr:
        logger.warning("[Alerts] Failed to persist alert to %s: %s", path, _perr)


def record_alert(alert: PipelineAlert) -> None:
    """Persist an alert to the in-memory sink + log it + persist to disk.

    The log line is always emitted (operator-visible). The
    in-memory copy is for tests and the metrics export.
    The disk copy (JSON Lines, if configured) survives restarts.
    """
    with _alert_lock:
        _alerts.append(alert)
        _alert_counters[alert.alert_type] = _alert_counters.get(alert.alert_type, 0) + 1
    _persist_alert_to_disk(alert)
    # Always log at WARNING. Operators tail INFO logs but a
    # WARNING is a "stop and look" signal.
    # BUG-AUDIT (2026-06-05): ``is_followup`` is not a field of
    # PipelineAlert — referencing ``alert.is_followup`` would raise
    # AttributeError on every record_alert() call. The field is
    # intentionally not part of the schema; drop it from the log
    # line rather than crashing the alert sink. If a followup
    # variant is added later it should be added to the dataclass.
    logger.warning(
        "[ALERT %s stage=%s count=%d] %s ctx=%s",
        alert.alert_type,
        alert.stage,
        alert.count,
        alert.message,
        alert.context,
    )


def drain_alerts() -> list[PipelineAlert]:
    """Return all recorded alerts and clear the sink.

    Returns a copy — callers can mutate the returned list
    without affecting the sink.
    """
    with _alert_lock:
        out = list(_alerts)
        _alerts.clear()
        return out


def has_alerts() -> bool:
    """Predicate: are there un-drained alerts in the sink?"""
    with _alert_lock:
        return bool(_alerts)


def clear_alerts() -> None:
    """Clear the in-memory alert sink. Intended for tests."""
    with _alert_lock:
        _alerts.clear()


# ── Canonical alert helpers ────────────────────────────────────────

def alert_zero_candidates(
    stage: str,
    upstream_stages: list[str] | None = None,
    pool: str = "",
    run_id: str = "",
    extra: dict[str, Any] | None = None,
) -> PipelineAlert:
    """Emit the canonical "0 candidates" alert.

    This is the alert that the 2026-06-04 audit said should
    fire whenever a pipeline stage produces 0 outputs in a
    way that materially affects the research loop:

      - P6 KB writeback: no factors survived the LLM gate +
        validation gate. The KB is silently unchanged.
      - P3 MCTS: produced 0 candidates from any theme. The
        downstream GA / DiffSearch / KB are all blind to
        the theme's research direction.
      - P4 GA: 0 candidates survived. Same downstream effect.

    Args:
        stage: Stage emitting the alert (e.g. "P6", "P3", "P4").
        upstream_stages: Names of stages whose outputs are
            being summarized. Optional, for context only.
        pool: Stock pool the run is targeting.
        run_id: Optional run identifier for log correlation.
        extra: Additional context fields.

    Returns:
        The PipelineAlert that was recorded.
    """
    ctx: dict[str, Any] = {}
    if upstream_stages:
        ctx["upstream_stages"] = list(upstream_stages)
    if pool:
        ctx["pool"] = pool
    if run_id:
        ctx["run_id"] = run_id
    if extra:
        ctx.update(extra)

    alert = PipelineAlert(
        alert_type="zero_candidates",
        stage=stage,
        message=(
            f"{stage} produced 0 candidates — research loop is "
            f"effectively stopped for this run. Check upstream "
            f"phases ({', '.join(upstream_stages) if upstream_stages else 'n/a'}) "
            f"and the pool config."
        ),
        count=0,
        context=ctx,
    )
    record_alert(alert)
    return alert
