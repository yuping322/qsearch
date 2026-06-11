"""Calibration drift detection.

The ``calibration.py`` constants (``LOCAL_CALIBRATION_CAP``,
``LOCAL_CALIBRATION_SLOPE``, ``LOCAL_CALIBRATION_FLOOR``) are
empirically fit against a sample of (local IC, cloud IC) pairs from
quant-gpt.com. The 2026-06-03 fit used 19 factors on csi1000; the
fit ages out the moment:

  1. New data is available (and the old fit is stale)
  2. The data distribution shifts (e.g. quant-gpt.com changes
     their IC computation, or a regime change makes the old
     slope overconfident)

If we don't detect either, we silently keep using a stale fit and
either over-accept (cap too high) or over-reject (cap too low)
factors against the cloud gate.

This module provides:

  - ``CalibrationSnapshot`` — a single fit, persisted with its
    fit date, sample size, and source.
  - ``DriftReport`` — comparison result between a new snapshot
    and the previous one.
  - ``check_calibration_health()`` — entry point: returns
    ``(is_stale, is_drifted, alerts)`` so the pipeline can log /
    alert when the calibration needs a refit.

The 2026-06-04 R4 audit (commit 794b28c) noted that the existing
141 regression tests are mostly "read the source code and assert
on patterns" — they don't catch *behavior drift* of an empirical
fit. This module is the *testability* layer for that fit.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from qsearch.core.calibration import (
    LOCAL_CALIBRATION_CAP,
    LOCAL_CALIBRATION_FLOOR,
    LOCAL_CALIBRATION_SLOPE,
)
from qsearch.core.thresholds import CLOUD_IR_CALIBRATION_SLOPE

logger = logging.getLogger(__name__)


# ── Configuration ─────────────────────────────────────────────────────

# After this many days, a calibration snapshot is considered stale
# and a refit is recommended. The 2026-06-03 fit age-out is ~30 days
# because the cloud IC ceiling is sensitive to quant-gpt.com's
# data refresh cycle (roughly monthly).
DEFAULT_MAX_AGE_DAYS = 30

# Maximum allowed relative change in the IC slope between snapshots.
# 0.5 = 50%. A 50% slope change is the empirical threshold above
# which the new fit would materially disagree with the old on
# borderline factors.
DEFAULT_SLOPE_TOLERANCE = 0.5

# Maximum allowed absolute change in the IC cap. 0.01 = 1 absolute
# IC point. Larger than this and the cloud-pass gate flips on/off
# for borderline factors.
DEFAULT_CAP_TOLERANCE = 0.01

# Default location for the drift-detection history database.
# Override via ``QUANTGPT_CALIBRATION_DB`` env var.
DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "data", "calibration_drift.db",
)


# ── Data types ───────────────────────────────────────────────────────

@dataclass
class CalibrationSnapshot:
    """A single empirical fit of the local→cloud calibration.

    Attributes:
        fit_date: ISO-8601 date string (YYYY-MM-DD) when the fit
            was performed. Used to compute age for staleness.
        ic_cap: Predicted cloud IC ceiling (LOCAL_CALIBRATION_CAP).
        ic_slope: Below-cap slope (LOCAL_CALIBRATION_SLOPE).
        ir_slope: IR scaling factor (currently 0.4 in calibrate_ir).
        n_samples: Number of (local, cloud) pairs used for the fit.
        source: Free-form description of where the fit came from
            (e.g. "2026-06-03 csi1000 19-factor fit").
        metadata: Optional extra fields for future expansion.
    """
    fit_date: str
    ic_cap: float
    ic_slope: float
    ir_slope: float = field(default=CLOUD_IR_CALIBRATION_SLOPE)
    n_samples: int = 0
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def age_days(self, as_of: datetime | None = None) -> float:
        """Return the age of this snapshot in days."""
        ref = as_of or datetime.now(timezone.utc)
        try:
            fit_dt = datetime.strptime(self.fit_date, "%Y-%m-%d").replace(
                tzinfo=timezone.utc,
            )
        except (ValueError, TypeError):
            return float("inf")
        return (ref - fit_dt).total_seconds() / 86400.0


@dataclass
class DriftReport:
    """Result of comparing a new snapshot to the previous one.

    Attributes:
        is_stale: True if the previous snapshot is older than
            ``max_age_days`` (or no previous snapshot exists).
        is_drifted: True if the new snapshot deviates from the
            previous by more than the configured tolerances.
        alerts: Human-readable list of issues found. Empty if
            the calibration is healthy.
        previous: The previous snapshot, or None.
        current: The snapshot under check.
    """
    is_stale: bool
    is_drifted: bool
    alerts: list[str] = field(default_factory=list)
    previous: CalibrationSnapshot | None = None
    current: CalibrationSnapshot | None = None

    @property
    def is_healthy(self) -> bool:
        return not (self.is_stale or self.is_drifted)


# ── Core check ───────────────────────────────────────────────────────

def check_calibration_health(
    current: CalibrationSnapshot,
    previous: CalibrationSnapshot | None = None,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    slope_tolerance: float = DEFAULT_SLOPE_TOLERANCE,
    cap_tolerance: float = DEFAULT_CAP_TOLERANCE,
    as_of: datetime | None = None,
    db_path: str | None = None,
) -> DriftReport:
    """Compare ``current`` to ``previous`` and return a DriftReport.

    Args:
        current: The new snapshot to check.
        previous: The previous snapshot. If None, the function
            falls back to ``load_latest_snapshot()`` (no-op if
            no history is persisted yet). When ``previous is None`` the
            function honours a caller-supplied ``db_path`` so tests can
            run against an empty temp DB without touching the
            production drift history.
        max_age_days: Snapshots older than this are flagged stale.
        slope_tolerance: Relative change in IC slope above this
            triggers a drift alert.
        cap_tolerance: Absolute change in IC cap above this
            triggers a drift alert.
        as_of: Reference "now" (for testing). Defaults to utcnow().

    Returns:
        DriftReport with is_stale, is_drifted, alerts populated.
    """
    if previous is None:
        # Pass through the caller's ``db_path`` (default None) so tests
        # can use a temp DB and confirm the "no previous" branch without
        # polluting or depending on the production drift history.
        previous = load_latest_snapshot(db_path=db_path)

    alerts: list[str] = []
    is_stale = False
    is_drifted = False

    # ── 1) Staleness check ──────────────────────────────────────────
    if previous is None:
        alerts.append(
            "No previous calibration snapshot found. A new fit is "
            "recommended before relying on cloud-pass prediction."
        )
        is_stale = True
    else:
        age = previous.age_days(as_of=as_of)
        if age > max_age_days:
            alerts.append(
                f"Previous calibration is {age:.1f} days old "
                f"(>{max_age_days} day threshold). Refit recommended."
            )
            is_stale = True

    # ── 2) Drift check (only if we have both snapshots) ─────────────
    if previous is not None:
        # IC slope: relative change. A 50% drop would mean the
        # new fit predicts half the cloud IC for the same local IC.
        if previous.ic_slope != 0:
            slope_change = abs(
                (current.ic_slope - previous.ic_slope) / previous.ic_slope
            )
        else:
            slope_change = abs(current.ic_slope)
        if slope_change > slope_tolerance:
            alerts.append(
                f"IC slope drifted {slope_change:.1%} "
                f"({previous.ic_slope:.3f} → {current.ic_slope:.3f}, "
                f"tolerance {slope_tolerance:.0%})"
            )
            is_drifted = True

        # IC cap: absolute change. The cap directly determines
        # whether a borderline factor passes the cloud gate.
        cap_change = abs(current.ic_cap - previous.ic_cap)
        if cap_change > cap_tolerance:
            alerts.append(
                f"IC cap drifted {cap_change:.3f} "
                f"({previous.ic_cap:.3f} → {current.ic_cap:.3f}, "
                f"tolerance {cap_tolerance:.3f})"
            )
            is_drifted = True

        # IR slope: relative change. Cloud IR is noisier than IC,
        # so we use the same tolerance but warn separately.
        # BUG-AUDIT (2026-06-12, BUG-CAL-IR-ZERO-PREV): mirror the IC
        # slope check above — when ``previous.ir_slope == 0`` (a
        # degenerate / uninitialised fit), the relative-change
        # expression is undefined, but the IR gate's behaviour can
        # still flip dramatically when the new fit introduces a
        # non-zero slope (the IR gate goes from "always reject" to
        # "potentially accept"). Treat the *absolute* current IR
        # slope as the change metric in that case so this
        # transition is visible. Without this, a 0 → 0.4 transition
        # was silently accepted because the ``previous.ir_slope != 0``
        # guard short-circuited the whole block.
        if previous.ir_slope != 0:
            ir_change = abs(
                (current.ir_slope - previous.ir_slope) / previous.ir_slope
            )
        else:
            ir_change = abs(current.ir_slope)
        if ir_change > slope_tolerance:
            alerts.append(
                f"IR slope drifted {ir_change:.1%} "
                f"({previous.ir_slope:.3f} → {current.ir_slope:.3f})"
            )
            is_drifted = True

    return DriftReport(
        is_stale=is_stale,
        is_drifted=is_drifted,
        alerts=alerts,
        previous=previous,
        current=current,
    )


# ── Persistence ──────────────────────────────────────────────────────

# Module-level lock to prevent concurrent SQLite writes from
# multiple pipeline instances corrupting the drift history.
_drift_db_lock = threading.Lock()


def _resolve_db_path(db_path: str | None = None) -> str:
    """Resolve the drift-detection DB path, honoring env override."""
    if db_path:
        return db_path
    env = os.environ.get("QUANTGPT_CALIBRATION_DB")
    if env:
        return env
    return os.path.abspath(DEFAULT_DB_PATH)


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the drift history table if it doesn't exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS calibration_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fit_date TEXT NOT NULL,
            ic_cap REAL NOT NULL,
            ic_slope REAL NOT NULL,
            ir_slope REAL NOT NULL,
            n_samples INTEGER NOT NULL,
            source TEXT NOT NULL,
            metadata TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def save_snapshot(
    snapshot: CalibrationSnapshot,
    db_path: str | None = None,
) -> int:
    """Persist a snapshot to the drift history DB.

    Returns the row id of the inserted snapshot.
    """
    path = _resolve_db_path(db_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _drift_db_lock:
        conn = sqlite3.connect(path, check_same_thread=False)
        try:
            _ensure_schema(conn)
            cur = conn.execute(
                """
                INSERT INTO calibration_snapshots
                    (fit_date, ic_cap, ic_slope, ir_slope,
                     n_samples, source, metadata, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.fit_date,
                    snapshot.ic_cap,
                    snapshot.ic_slope,
                    snapshot.ir_slope,
                    snapshot.n_samples,
                    snapshot.source,
                    json.dumps(snapshot.metadata or {}),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)
        finally:
            conn.close()


def load_latest_snapshot(
    db_path: str | None = None,
) -> CalibrationSnapshot | None:
    """Load the most recent snapshot, or None if the history is empty."""
    path = _resolve_db_path(db_path)
    if not os.path.exists(path):
        return None
    with _drift_db_lock:
        conn = sqlite3.connect(path, check_same_thread=False)
        try:
            _ensure_schema(conn)
            row = conn.execute(
                """
                SELECT fit_date, ic_cap, ic_slope, ir_slope,
                       n_samples, source, metadata
                FROM calibration_snapshots
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            try:
                metadata = json.loads(row[6] or "{}")
            except (ValueError, TypeError):
                metadata = {}
            return CalibrationSnapshot(
                fit_date=row[0],
                ic_cap=row[1],
                ic_slope=row[2],
                ir_slope=row[3],
                n_samples=row[4],
                source=row[5],
                metadata=metadata,
            )
        finally:
            conn.close()


def load_snapshot_history(
    limit: int = 50,
    db_path: str | None = None,
) -> list[CalibrationSnapshot]:
    """Return up to ``limit`` most-recent snapshots, newest first."""
    path = _resolve_db_path(db_path)
    if not os.path.exists(path):
        return []
    with _drift_db_lock:
        conn = sqlite3.connect(path, check_same_thread=False)
        try:
            _ensure_schema(conn)
            rows = conn.execute(
                """
                SELECT fit_date, ic_cap, ic_slope, ir_slope,
                       n_samples, source, metadata
                FROM calibration_snapshots
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for row in rows:
                try:
                    metadata = json.loads(row[6] or "{}")
                except (ValueError, TypeError):
                    metadata = {}
                out.append(
                    CalibrationSnapshot(
                        fit_date=row[0],
                        ic_cap=row[1],
                        ic_slope=row[2],
                        ir_slope=row[3],
                        n_samples=row[4],
                        source=row[5],
                        metadata=metadata,
                    )
                )
            return out
        finally:
            conn.close()


# ── Convenience: build a snapshot from the current fit constants ────

def current_default_snapshot(
    fit_date: str | None = None,
    n_samples: int = 0,
    source: str = "core/calibration.py defaults",
) -> CalibrationSnapshot:
    """Build a CalibrationSnapshot from the current core/calibration.py
    constants. Use this when you don't have a fresh fit handy but want
    to compare against history.
    """
    return CalibrationSnapshot(
        fit_date=fit_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        ic_cap=LOCAL_CALIBRATION_CAP,
        ic_slope=LOCAL_CALIBRATION_SLOPE,
        ir_slope=CLOUD_IR_CALIBRATION_SLOPE,  # SSOT: see qsearch.core.thresholds
        n_samples=n_samples,
        source=source,
        metadata={"ic_floor": LOCAL_CALIBRATION_FLOOR},
    )
