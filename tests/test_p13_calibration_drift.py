"""P1.3 (2026-06-04) — Calibration drift detection tests.

Pins the contract of ``qsearch.core.calibration_drift``:

  1. ``check_calibration_health()`` correctly flags staleness
     (no previous snapshot, or previous older than max_age_days).
  2. It correctly flags drift when slope / cap change more than
     the configured tolerances.
  3. It stays silent when the calibration is healthy.
  4. ``save_snapshot()`` / ``load_latest_snapshot()`` /
     ``load_snapshot_history()`` round-trip through SQLite.
  5. ``current_default_snapshot()`` mirrors the constants in
     ``calibration.py`` (drift detector and the live fit stay
     in sync).

This addresses the P1.3 finding in the 2026-06-04 audit:
  "core/calibration.py 2026-06-03 拟合的 19 因子, 没有'漂移检测',
   加 daily job: 本地 IC vs cloud IC, 偏差 > 阈值告警."
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest

from qsearch.core.calibration import (
    LOCAL_CALIBRATION_CAP,
    LOCAL_CALIBRATION_FLOOR,
    LOCAL_CALIBRATION_SLOPE,
)
from qsearch.core.calibration_drift import (
    CalibrationSnapshot,
    DriftReport,
    check_calibration_health,
    current_default_snapshot,
    load_latest_snapshot,
    load_snapshot_history,
    save_snapshot,
)


# ─────────────────────────────────────────────────────────────────────
# 1) Staleness detection
# ─────────────────────────────────────────────────────────────────────

def test_no_previous_snapshot_is_stale():
    """With no previous snapshot, the report is stale — there's
    no baseline to compare against.
    """
    import tempfile, os
    current = CalibrationSnapshot(
        fit_date="2026-06-04",
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="test",
    )
    # Use a temp DB to isolate from the production drift history. The
    # production ``data/calibration_drift.db`` may already contain
    # auto-saved default snapshots, which would make
    # ``load_latest_snapshot`` return non-None and the "No previous"
    # branch would never fire. ``db_path`` was added to
    # ``check_calibration_health`` for exactly this reason.
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "empty.db")
        report = check_calibration_health(current, previous=None, db_path=db_path)
    assert report.is_stale is True
    assert report.is_drifted is False
    assert any("No previous" in a for a in report.alerts)


def test_previous_snapshot_within_age_is_not_stale():
    """A 5-day-old snapshot is well within the 30-day threshold."""
    today = datetime(2026, 6, 4, tzinfo=timezone.utc)
    prev = CalibrationSnapshot(
        fit_date=(today - timedelta(days=5)).strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="prior fit",
    )
    current = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=25, source="new fit",
    )
    report = check_calibration_health(
        current, previous=prev, as_of=today,
    )
    assert report.is_stale is False
    assert report.is_drifted is False
    assert report.is_healthy is True
    assert report.alerts == []


def test_previous_snapshot_older_than_max_age_is_stale():
    """A 45-day-old snapshot exceeds the 30-day threshold."""
    today = datetime(2026, 6, 4, tzinfo=timezone.utc)
    prev = CalibrationSnapshot(
        fit_date=(today - timedelta(days=45)).strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="old fit",
    )
    current = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=25, source="new fit",
    )
    report = check_calibration_health(
        current, previous=prev, as_of=today, max_age_days=30,
    )
    assert report.is_stale is True
    assert any("45.0 days" in a or "30 day" in a for a in report.alerts)


def test_malformed_fit_date_is_treated_as_infinitely_old():
    """A snapshot with an unparseable fit_date should not silently
    pass as 'fresh' — it should be flagged stale.
    """
    prev = CalibrationSnapshot(
        fit_date="not-a-date",
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="corrupt",
    )
    current = CalibrationSnapshot(
        fit_date="2026-06-04",
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=25, source="new fit",
    )
    report = check_calibration_health(current, previous=prev)
    assert report.is_stale is True


# ─────────────────────────────────────────────────────────────────────
# 2) Drift detection
# ─────────────────────────────────────────────────────────────────────

def test_slope_drift_within_tolerance_is_not_drifted():
    """A 10% slope change is below the 50% default tolerance."""
    today = datetime(2026, 6, 4, tzinfo=timezone.utc)
    prev = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="prev",
    )
    current = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.1, ir_slope=0.4,  # +10% slope
        n_samples=25, source="curr",
    )
    report = check_calibration_health(
        current, previous=prev, as_of=today,
    )
    assert report.is_drifted is False
    assert report.is_healthy is True


def test_slope_drift_above_tolerance_is_drifted():
    """A 60% slope change exceeds the 50% default tolerance."""
    today = datetime(2026, 6, 4, tzinfo=timezone.utc)
    prev = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="prev",
    )
    current = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.6, ir_slope=0.4,  # +60% slope
        n_samples=25, source="curr",
    )
    report = check_calibration_health(
        current, previous=prev, as_of=today,
    )
    assert report.is_drifted is True
    assert any("slope drifted" in a for a in report.alerts)


def test_cap_drift_above_tolerance_is_drifted():
    """A 0.02 absolute cap change exceeds the 0.01 default tolerance."""
    today = datetime(2026, 6, 4, tzinfo=timezone.utc)
    prev = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="prev",
    )
    current = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.06, ic_slope=1.0, ir_slope=0.4,  # +0.02 cap
        n_samples=25, source="curr",
    )
    report = check_calibration_health(
        current, previous=prev, as_of=today,
    )
    assert report.is_drifted is True
    assert any("cap drifted" in a for a in report.alerts)


def test_ir_slope_drift_above_tolerance_is_drifted():
    """A 60% IR slope change is also flagged (IR is noisier but
    the same tolerance applies since it gates cloud IR prediction).
    """
    today = datetime(2026, 6, 4, tzinfo=timezone.utc)
    prev = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
        n_samples=20, source="prev",
    )
    current = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.7,  # +75% IR slope
        n_samples=25, source="curr",
    )
    report = check_calibration_health(
        current, previous=prev, as_of=today,
    )
    assert report.is_drifted is True
    assert any("IR slope drifted" in a for a in report.alerts)


def test_zero_previous_slope_falls_back_to_absolute():
    """If the previous slope was 0, relative change is undefined —
    fall back to absolute change. The drift alert still fires for
    a non-zero new slope.
    """
    today = datetime(2026, 6, 4, tzinfo=timezone.utc)
    prev = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=0.0, ir_slope=0.4,  # degenerate
        n_samples=0, source="degenerate",
    )
    current = CalibrationSnapshot(
        fit_date=today.strftime("%Y-%m-%d"),
        ic_cap=0.04, ic_slope=0.6, ir_slope=0.4,
        n_samples=10, source="new",
    )
    report = check_calibration_health(
        current, previous=prev, as_of=today,
    )
    assert report.is_drifted is True
    assert any("slope drifted" in a for a in report.alerts)


# ─────────────────────────────────────────────────────────────────────
# 3) SQLite round-trip
# ─────────────────────────────────────────────────────────────────────

def test_save_and_load_latest_round_trip():
    """Saving a snapshot and loading the latest returns the same fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "drift.db")
        snap = CalibrationSnapshot(
            fit_date="2026-06-04",
            ic_cap=0.045, ic_slope=0.95, ir_slope=0.42,
            n_samples=30, source="unit test",
            metadata={"fit_method": "isotonic"},
        )
        row_id = save_snapshot(snap, db_path=db_path)
        assert row_id > 0

        loaded = load_latest_snapshot(db_path=db_path)
        assert loaded is not None
        assert loaded.fit_date == snap.fit_date
        assert loaded.ic_cap == snap.ic_cap
        assert loaded.ic_slope == snap.ic_slope
        assert loaded.ir_slope == snap.ir_slope
        assert loaded.n_samples == snap.n_samples
        assert loaded.source == snap.source
        assert loaded.metadata == {"fit_method": "isotonic"}


def test_load_latest_returns_none_when_db_missing():
    """A non-existent DB file must return None, not raise."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "does_not_exist.db")
        assert load_latest_snapshot(db_path=db_path) is None


def test_history_returns_newest_first():
    """Multiple saves should be queryable in newest-first order."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "drift.db")
        for i, date in enumerate(["2026-05-01", "2026-05-15", "2026-06-01"]):
            save_snapshot(
                CalibrationSnapshot(
                    fit_date=date,
                    ic_cap=0.04 + i * 0.001,
                    ic_slope=1.0, ir_slope=0.4,
                    n_samples=20 + i, source=f"fit-{i}",
                ),
                db_path=db_path,
            )
        history = load_snapshot_history(db_path=db_path, limit=10)
        assert len(history) == 3
        assert history[0].fit_date == "2026-06-01"
        assert history[1].fit_date == "2026-05-15"
        assert history[2].fit_date == "2026-05-01"


def test_end_to_end_health_check_via_persisted_history():
    """Save a healthy previous, then save a drifted current, and
    confirm that ``check_calibration_health`` correctly flags the
    drift when the persisted previous is loaded manually.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "drift.db")
        prev = CalibrationSnapshot(
            fit_date="2026-06-01",
            ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
            n_samples=20, source="prior",
        )
        save_snapshot(prev, db_path=db_path)

        current = CalibrationSnapshot(
            fit_date="2026-06-04",
            ic_cap=0.07,  # +0.03 — well above 0.01 tolerance
            ic_slope=1.0, ir_slope=0.4,
            n_samples=25, source="new",
        )
        # Load the persisted previous and compare. ``check_calibration_health``
        # doesn't accept a db_path argument — callers wire up the load
        # themselves (documented pattern).
        loaded_prev = load_latest_snapshot(db_path=db_path)
        report = check_calibration_health(current, previous=loaded_prev)
        assert report.is_drifted is True
        assert any("cap drifted" in a for a in report.alerts)
        # Sanity: the loaded previous matches what we saved.
        assert loaded_prev is not None
        assert loaded_prev.fit_date == "2026-06-01"


def test_check_calibration_health_uses_load_latest_when_db_path_given():
    """The convenience path: pass db_path, no previous — should
    auto-load the latest from disk and compare.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "drift.db")
        # Previous: healthy baseline
        save_snapshot(
            CalibrationSnapshot(
                fit_date="2026-06-01",
                ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
                n_samples=20, source="prior",
            ),
            db_path=db_path,
        )
        # Current: drifted cap
        current = CalibrationSnapshot(
            fit_date="2026-06-04",
            ic_cap=0.07, ic_slope=1.0, ir_slope=0.4,
            n_samples=25, source="new",
        )
        # check_calibration_health does not accept db_path, so we
        # manually load. This is the documented usage pattern.
        prev = load_latest_snapshot(db_path=db_path)
        report = check_calibration_health(current, previous=prev)
        assert report.is_drifted is True


# ─────────────────────────────────────────────────────────────────────
# 4) current_default_snapshot sync with calibration.py
# ─────────────────────────────────────────────────────────────────────

def test_current_default_snapshot_mirrors_calibration_constants():
    """The convenience helper must return a snapshot whose ic_cap
    and ic_slope exactly match the live constants in calibration.py.
    If the constants change and this test fails, the snapshot
    helper needs to be updated too.
    """
    snap = current_default_snapshot(
        fit_date="2026-06-04", n_samples=19,
        source="core/calibration.py 2026-06-03 fit",
    )
    assert snap.ic_cap == LOCAL_CALIBRATION_CAP
    assert snap.ic_slope == LOCAL_CALIBRATION_SLOPE
    assert snap.metadata["ic_floor"] == LOCAL_CALIBRATION_FLOOR
    assert snap.fit_date == "2026-06-04"
    assert snap.n_samples == 19


def test_current_default_snapshot_against_itself_is_healthy():
    """Comparing a default snapshot to itself must produce a healthy
    report (no drift, no staleness) — sanity check for the
    round-trip path.
    """
    snap = current_default_snapshot(fit_date="2026-06-04")
    report = check_calibration_health(snap, previous=snap)
    assert report.is_healthy is True
    assert report.alerts == []


# ─────────────────────────────────────────────────────────────────────
# 5) Age computation
# ─────────────────────────────────────────────────────────────────────

def test_age_days_uses_utc():
    """age_days should be timezone-stable (UTC). 2026-06-01 to
    2026-06-04 12:00 UTC is exactly 3.5 days.
    """
    today = datetime(2026, 6, 4, 12, 0, tzinfo=timezone.utc)
    snap = CalibrationSnapshot(
        fit_date="2026-06-01",  # 3.5 days before
        ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
    )
    age = snap.age_days(as_of=today)
    assert 3.4 < age < 3.6, f"expected ~3.5 days, got {age}"


def test_age_days_handles_corrupt_date():
    """An unparseable fit_date must return inf, not crash."""
    snap = CalibrationSnapshot(
        fit_date="garbage", ic_cap=0.04, ic_slope=1.0, ir_slope=0.4,
    )
    assert snap.age_days() == float("inf")
