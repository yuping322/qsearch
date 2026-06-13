"""Regression: lightweight_filter IR threshold is pool-size aware.

The 2026-06-03 log run showed hs300 (300 stocks) and sz50 (121 stocks)
GA producing factors with rank_ic=0.026-0.036 (real signal) but
ir=0.15-0.20 (below the strict 0.30 L0 threshold), so 0/200 passed L0
on these pools. Rank-IC IR noise scales ~ 1/sqrt(n_stocks), so small
universes need a relaxed threshold.

This test verifies the new pool-size-aware scaling:
  - n_stocks=2000: strict (existing behavior)
  - n_stocks=300 (hs300): relaxed, accepts ir=0.20
  - n_stocks=120 (sz50): more relaxed, accepts ir=0.20
  - n_stocks=None: strict (backward compat)
"""
from qsearch.services.offline.batch_ic import lightweight_filter, ICSummary


def _mk(ic, ir):
    return ICSummary(
        expression="x",
        ic_mean=ic,
        ic_std=0.05,
        ic_ir=ir,
        ic_win_rate=0.5,
        n_dates=100,
        passed=False,
    )


def test_l0_strict_for_large_pool():
    """n_stocks=2000: 0.20 IR < 0.30 threshold, must be rejected."""
    facs = [_mk(0.025, 0.20)]
    assert lightweight_filter(facs, n_stocks=2000) == []
    assert lightweight_filter(facs, n_stocks=1967) == []  # csi2000


def test_l0_relaxed_for_hs300():
    """n_stocks=300: IR threshold should be relaxed, accept 0.20."""
    facs = [_mk(0.025, 0.20)]
    out = lightweight_filter(facs, n_stocks=300)
    assert len(out) == 1, "hs300 (300 stocks) should accept IR=0.20"


def test_l0_relaxed_for_sz50():
    """n_stocks=120: more aggressive relaxation, accept 0.20."""
    facs = [_mk(0.025, 0.20)]
    out = lightweight_filter(facs, n_stocks=120)
    assert len(out) == 1, "sz50 (120 stocks) should accept IR=0.20"


def test_l0_backward_compatible():
    """n_stocks=None: strict (matches pre-fix behavior)."""
    facs = [_mk(0.025, 0.20)]
    assert lightweight_filter(facs, n_stocks=None) == []


def test_l0_relaxation_does_not_lower_ic_floor():
    """The IC floor (0.02) is unchanged — relaxation only affects IR."""
    facs = [_mk(0.015, 0.15)]  # low IC, low IR
    # IC < 0.02 threshold should be rejected regardless of n_stocks
    assert lightweight_filter(facs, n_stocks=120) == []
    assert lightweight_filter(facs, n_stocks=2000) == []


def test_l0_large_pool_still_strict_above_threshold():
    """Large pool with strong IR: passes (sanity check)."""
    facs = [_mk(0.025, 0.50)]
    assert len(lightweight_filter(facs, n_stocks=2000)) == 1
    assert len(lightweight_filter(facs, n_stocks=300)) == 1
    assert len(lightweight_filter(facs, n_stocks=120)) == 1
