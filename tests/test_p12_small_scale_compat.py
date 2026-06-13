"""P1.2 (2026-06-04) — Small-pool regression tests.

Pins the behavior of the pool-size-aware relaxation logic that was added
in P0.1 + P0.3, so the small pools (small_scale, test, smoke) don't
silently regress to "always rejected by L0 / GA / MCTS".

These tests are *purely about contract*: they do not load parquet data
and they do not invoke the full pipeline. The point is to lock down:

  1. ``_infer_pool_size`` returns the documented sizes for each pool.
  2. ``pool_size_aware_min_stocks`` / ``pool_size_aware_min_dates``
     relax for test pools but keep strict production thresholds.
  3. ``adjusted_ir_threshold`` strictly relaxes below n=1000 and
     returns the unmodified base for n >= 1000.
  4. ``lightweight_filter`` with ``n_stocks=5`` passes a moderate-IR
     factor that would be rejected at n=2000.
  5. ``Evaluator(universe="small_scale")`` builds without raising
     and exposes ``min_stocks_per_date == 2`` (the relaxed floor).
"""

import pytest

from qsearch.core.thresholds import (
    L0_IR_MIN,
    L0_IC_MIN,
    adjusted_ir_threshold,
)
from qsearch.engine.zoo import _POOL_DEFAULT_SIZE, _infer_pool_size
from qsearch.pipeline.seed_utils import (
    _POOL_AWARE_THRESHOLD_POOLS,
    pool_size_aware_min_stocks,
    pool_size_aware_min_dates,
)
from qsearch.services.offline.batch_ic import ICSummary, lightweight_filter


# ─────────────────────────────────────────────────────────────────────
# 1) _infer_pool_size
# ─────────────────────────────────────────────────────────────────────

def test_infer_pool_size_known_pools():
    """The hard-coded pool sizes must match the table in zoo.py."""
    assert _infer_pool_size("small_scale") == 5
    assert _infer_pool_size("test") == 5
    assert _infer_pool_size("sz50") == 50
    assert _infer_pool_size("sh50") == 50
    assert _infer_pool_size("hs300") == 300
    assert _infer_pool_size("csi300") == 300
    assert _infer_pool_size("csi500") == 500
    assert _infer_pool_size("csi1000") == 1000
    assert _infer_pool_size("csi2000") == 2000


def test_infer_pool_size_regex_extraction():
    """Pools with a number suffix (``csi3000``, ``hs500``) are inferred
    by regex extraction. This is the *documented* extension point for
    new pools that haven't been added to the table yet.
    """
    assert _infer_pool_size("csi3000") == 3000
    assert _infer_pool_size("hs500") == 500
    assert _infer_pool_size("csi1500") == 1500


def test_infer_pool_size_unknown_returns_zero():
    """Unknown pools without an extractable number return 0.
    The caller is expected to check for 0 and treat it as
    'no inference possible — keep the strict default'.
    """
    for name in ("smoke", "unknown_pool", "ALL", "foo", "bar"):
        assert _infer_pool_size(name) == 0, (
            f"_infer_pool_size({name!r}) should return 0 (caller must "
            f"check), got {_infer_pool_size(name)}"
        )


def test_infer_pool_size_empty_string_returns_zero():
    """Defensive: empty / None-like inputs must not crash."""
    assert _infer_pool_size("") == 0
    assert _infer_pool_size("   ") == 0  # whitespace only


def test_pool_default_size_table_consistency():
    """Every entry in _POOL_DEFAULT_SIZE must round-trip through
    _infer_pool_size — guards against typos in the table.
    """
    for name, expected in _POOL_DEFAULT_SIZE.items():
        assert _infer_pool_size(name) == expected


# ─────────────────────────────────────────────────────────────────────
# 2) pool_size_aware_min_stocks / min_dates
# ─────────────────────────────────────────────────────────────────────

def test_pool_aware_min_stocks_relaxes_for_test_pools():
    """For small_scale/test/smoke, the threshold drops to
    max(2, n_stocks // 2) — a 5-stock pool yields a 2-stock floor.
    """
    for pool in ("small_scale", "test", "smoke"):
        assert pool_size_aware_min_stocks(pool, 5) == 2, (
            f"{pool} with n_stocks=5 should yield min=2"
        )
        assert pool_size_aware_min_stocks(pool, 100) == 50, (
            f"{pool} with n_stocks=100 should yield min=50"
        )


def test_pool_aware_min_stocks_keeps_strict_for_production_pools():
    """For csi500/csi1000/csi2000/hs300/sz50, the strict GA_MIN_STOCKS
    default (30) is preserved — production IC estimation quality is
    not compromised by the small-pool relaxation.
    """
    for pool in ("csi500", "csi1000", "csi2000", "hs300", "sz50"):
        assert pool_size_aware_min_stocks(pool, 100) == 30, (
            f"{pool} should keep the strict 30-stock floor"
        )


def test_pool_aware_min_stocks_handles_zero():
    """A degenerate n_stocks=0 (data missing) must not crash and must
    not silently return 0 — it should fall back to the strict base.
    """
    assert pool_size_aware_min_stocks("small_scale", 0) == 30
    assert pool_size_aware_min_dates("small_scale", 0) == 60


def test_pool_aware_min_dates_relaxes_for_test_pools():
    """Date counterpart: max(20, n_dates // 2) for test pools."""
    assert pool_size_aware_min_dates("small_scale", 30) == 20
    assert pool_size_aware_min_dates("test", 100) == 50
    assert pool_size_aware_min_dates("smoke", 200) == 100


def test_pool_aware_min_dates_keeps_strict_for_production_pools():
    """Production pools keep the strict GA_MIN_DATES (60) default."""
    for pool in ("csi500", "csi1000", "hs300", "sz50"):
        assert pool_size_aware_min_dates(pool, 200) == 60


# ─────────────────────────────────────────────────────────────────────
# 3) adjusted_ir_threshold
# ─────────────────────────────────────────────────────────────────────

def test_adjusted_ir_threshold_relaxes_below_1000():
    """n_stocks < 1000 must return a strictly smaller threshold than
    the base (sqrt(n/2000) factor < 1). For n=5 (small_scale) and
    n=50 (sz50), the relaxation is severe.
    """
    for n in (5, 50, 100, 300, 500, 999):
        relaxed = adjusted_ir_threshold(n, L0_IR_MIN)
        assert relaxed < L0_IR_MIN, (
            f"adjusted_ir_threshold({n}, L0_IR_MIN) should be < L0_IR_MIN, "
            f"got {relaxed}"
        )
        # The base is preserved up to the sqrt scaling.
        assert relaxed > 0, "relaxed threshold must remain positive"


def test_adjusted_ir_threshold_unchanged_above_1000():
    """n_stocks >= 1000 must return the base unchanged — the
    relaxation is not applied to the largest pools.
    """
    for n in (1000, 1500, 2000, 5000):
        assert adjusted_ir_threshold(n, L0_IR_MIN) == L0_IR_MIN
        assert adjusted_ir_threshold(n, L0_IC_MIN) == L0_IC_MIN


def test_adjusted_ir_threshold_zero_n_returns_base():
    """Defensive: n_stocks=0 or negative must return the base
    (no scaling), not crash or return 0.
    """
    assert adjusted_ir_threshold(0, L0_IR_MIN) == L0_IR_MIN
    assert adjusted_ir_threshold(-1, L0_IR_MIN) == L0_IR_MIN


# ─────────────────────────────────────────────────────────────────────
# 4) lightweight_filter with n_stocks
# ─────────────────────────────────────────────────────────────────────

def test_lightweight_filter_relaxes_for_small_pool():
    """A factor with IR=0.10 (below the strict 0.30) and IC=0.05
    (above the strict 0.02) must pass for n=5 (small_scale) and
    be rejected for n=2000 (csi2000). This is the end-to-end
    contract that the threshold relaxation enables.
    """
    f = ICSummary(
        expression="moderate",
        ic_mean=0.05,  # > L0_IC_MIN
        ic_std=0.10,
        ic_ir=0.10,    # < L0_IR_MIN, > relaxed 0.3*sqrt(5/2000)≈0.015
        ic_win_rate=0.55,
        n_dates=10,
        passed=False,
    )
    assert len(lightweight_filter([f], n_stocks=5)) == 1
    assert len(lightweight_filter([f], n_stocks=2000)) == 0


def test_lightweight_filter_ignores_n_stocks_for_large_pools():
    """For n=2000, the n_stocks argument must be a no-op (the strict
    base is used). For n=None, behavior must match n>=1000 (strict).
    """
    f = ICSummary(
        expression="edge",
        ic_mean=0.04,  # > L0_IC_MIN
        ic_std=0.10,
        ic_ir=0.25,    # < 0.30, but > some relaxed thresholds
        ic_win_rate=0.55,
        n_dates=10,
        passed=False,
    )
    assert len(lightweight_filter([f])) == 0  # n=None → strict
    assert len(lightweight_filter([f], n_stocks=2000)) == 0  # strict
    assert len(lightweight_filter([f], n_stocks=5)) == 1  # relaxed
    assert len(lightweight_filter([f], n_stocks=50)) == 1  # relaxed


# ─────────────────────────────────────────────────────────────────────
# 5) Evaluator construction with small-scale universe
# ─────────────────────────────────────────────────────────────────────

def test_evaluator_small_scale_min_stocks_relaxed():
    """Evaluator constructed with universe='small_scale' must have
    min_stocks_per_date == 2 (the relaxed floor), not the production
    10-stock default. This is the gate that was previously blocking
    small-scale evaluation.
    """
    from qsearch.engine.evaluator import Evaluator

    ev = Evaluator(
        universe="small_scale",
        start_date="2024-01-01",
        end_date="2024-12-31",
        horizon=5,
        use_mock_fallback=True,
    )
    try:
        assert ev.min_stocks_per_date == 2, (
            f"expected small_scale to have min_stocks_per_date=2, "
            f"got {ev.min_stocks_per_date}"
        )
    finally:
        try:
            ev.close()
        except Exception:
            pass


def test_evaluator_production_pool_keeps_strict_floor():
    """Counter-test: production pools (csi1000, etc.) must keep
    the 10-stock per-date floor. The small-pool relaxation must
    not leak into production.
    """
    from qsearch.engine.evaluator import Evaluator

    for pool in ("csi500", "csi1000", "csi2000", "hs300", "sz50"):
        ev = Evaluator(
            universe=pool,
            start_date="2024-01-01",
            end_date="2024-12-31",
            horizon=5,
            use_mock_fallback=True,
        )
        try:
            assert ev.min_stocks_per_date == 10, (
                f"{pool} should keep min_stocks_per_date=10, "
                f"got {ev.min_stocks_per_date}"
            )
        finally:
            try:
                ev.close()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────
# 6) Sanity: the pool set used by the relaxation is documented
# ─────────────────────────────────────────────────────────────────────

def test_pool_aware_threshold_set_is_documented():
    """The relaxation pool set must contain exactly the test pools,
    and it must NOT include any production pool. Guards against
    accidental expansion that would silently lower the bar on
    real research.
    """
    assert _POOL_AWARE_THRESHOLD_POOLS == frozenset({"small_scale", "test", "smoke"}), (
        f"unexpected pool set: {_POOL_AWARE_THRESHOLD_POOLS}"
    )
    for production in ("csi500", "csi1000", "csi2000", "hs300", "sz50"):
        assert production not in _POOL_AWARE_THRESHOLD_POOLS, (
            f"{production!r} is a production pool and must not be "
            f"in the relaxation set"
        )
