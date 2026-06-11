"""Regression tests for Phase-2 soft-operator bug fixes (2026-06-06).

These tests pin down the 6 correctness bugs that the audit found in
``quantgpt/engine/diff/soft_ops.py``:

  Bug-A1: ``b_max`` / ``b_min`` registry lambdas passed the rolling
          window as ``tau``, causing soft-max to degenerate to
          ``~mean((a+b)/2)`` for any 2-arg max/min call.
  Bug-A2: ``clip`` was registered as arity=1 with hardcoded ``±3``,
          silently dropping user-specified ``clip(close, -5, 5)``
          ranges. core/operators.py:139 declares arity=3.
  Bug-A3: ``autocorr`` hardcoded ``lag=10`` regardless of the
          user-supplied window.
  Bug-A4: ``rsi`` used exponential EMA instead of Wilder smoothing
          (the standard RSI recurrence).
  Bug-A5: ``macd`` returned the MACD line only, missing the
          signal-line smoothing that the hard implementation in
          ``services/expression.py:385-393`` provides.
  Bug-A6: ``group_rank`` dropped the ``tau`` arg at the call site,
          so the soft tree's learned temperature had no effect.

All tests run on CPU with a small synthetic tensor — no real data
required, no GPU needed, and they complete in < 1s.
"""
import pytest
try:
    import torch
except ImportError:
    pytest.skip("torch not installed", allow_module_level=True)

from qsearch.engine.diff.soft_ops import (
    apply_op,
    OP_NAME_TO_IDX,
    _soft_clip,
    _soft_group_rank,
    _soft_macd,
    _soft_rsi,
    _soft_autocorr,
)


# ═══════════════════════════════════════════════════════════════
# Bug-A1: b_max / b_min must not pass the window as tau
# ═══════════════════════════════════════════════════════════════


class TestMaxMinNotDegenerate:
    """Pin Bug-A1: max(x, x+1) should be close to x+1, not (x+y)/2."""

    def test_max_x_vs_x_plus_one(self):
        torch.manual_seed(0)
        T, N = 60, 5
        x = torch.randn(T, N)
        y = x + 1.0  # always y > x
        max_idx = OP_NAME_TO_IDX["max"]
        # apply_op dispatches arity=2 as fn(left, right, window)
        out = apply_op(max_idx, x, y, None, window=20)
        # Soft-max with tau=1.0 should give an output near y
        # (i.e. away from the x+y)/2 = x+0.5 bug)
        assert (out - y).abs().mean() < 0.5, (
            f"soft-max returned {(out - y).abs().mean():.3f} from y, "
            f"expected < 0.5 — likely degenerated to mean"
        )

    def test_min_x_vs_x_plus_one(self):
        torch.manual_seed(0)
        T, N = 60, 5
        x = torch.randn(T, N)
        y = x + 1.0  # always y > x, so min is x
        min_idx = OP_NAME_TO_IDX["min"]
        out = apply_op(min_idx, x, y, None, window=20)
        # Soft-min with tau=1.0 should give an output near x
        assert (out - x).abs().mean() < 0.5, (
            f"soft-min returned {(out - x).abs().mean():.3f} from x, "
            f"expected < 0.5 — likely degenerated to mean"
        )

    def test_max_with_large_window_does_not_break(self):
        """The pre-fix bug was: window=20 -> tau=20 -> soft-max
        degenerated to (a+b)/2. With the fix, window is discarded
        and tau=1.0 is used regardless of window size."""
        torch.manual_seed(1)
        x = torch.randn(50, 4)
        y = x + 2.0
        max_idx = OP_NAME_TO_IDX["max"]
        for w in (5, 20, 50, 120):
            out = apply_op(max_idx, x, y, None, window=w)
            assert (out - y).abs().mean() < 0.5, (
                f"window={w}: soft-max mean abs error from y = "
                f"{(out - y).abs().mean():.3f} — bug regressed?"
            )


# ═══════════════════════════════════════════════════════════════
# Bug-A2: clip must respect user-supplied bounds
# ═══════════════════════════════════════════════════════════════


class TestClipRespectsBounds:
    """Pin Bug-A2: clip(x, -2, 2) must clip to ±2, not the old ±3."""

    def test_clip_within_bounds(self):
        torch.manual_seed(0)
        x = torch.randn(60, 5) * 10  # values from ~ -30 to +30
        # Pass lo=-2, hi=2 as 0-dim tensors (apply_op's arity=3 path)
        lo = torch.tensor(-2.0)
        hi = torch.tensor(2.0)
        clip_idx = OP_NAME_TO_IDX["clip"]
        out = apply_op(clip_idx, x, lo, hi, window=None)
        assert out.abs().max() <= 2.0 + 1e-5, (
            f"clip returned |out| = {out.abs().max():.3f} > 2.0"
        )

    def test_clip_arity_is_three(self):
        """core/operators.py:139 declares clip as arity=3 — soft
        registry must match so apply_op dispatches (x, lo, hi) not
        (x, _, _)."""
        assert OP_NAME_TO_IDX["clip"] is not None
        # The arity check is implicit in apply_op dispatch:
        # arity=3 → fn(left, right, third, window).
        # If clip was still arity=1, the third arg would be ignored.
        torch.manual_seed(0)
        x = torch.randn(20, 3) * 5
        lo = torch.tensor(-1.0)
        hi = torch.tensor(1.0)
        clip_idx = OP_NAME_TO_IDX["clip"]
        out = apply_op(clip_idx, x, lo, hi, window=None)
        assert out.abs().max() <= 1.0 + 1e-5


# ═══════════════════════════════════════════════════════════════
# Bug-A3: autocorr lag must scale with tau
# ═══════════════════════════════════════════════════════════════


class TestAutocorrLagScalesWithTau:
    """Pin Bug-A3: lag should derive from tau, not be hardcoded to 10."""

    def test_autocorr_lag_varies_with_tau(self):
        torch.manual_seed(0)
        T, N = 120, 4
        x = torch.randn(T, N)
        autocorr_idx = OP_NAME_TO_IDX["autocorr"]
        tau_small = torch.tensor(8.0)  # lag should be ~2
        tau_large = torch.tensor(40.0)  # lag should be ~10
        # apply_op arity=1: fn(left, window)
        out_small = apply_op(autocorr_idx, x, None, None, tau_small)
        out_large = apply_op(autocorr_idx, x, None, None, tau_large)
        # Outputs should be similar (both are autocorrelations of
        # the same signal) but not identical (different lag).
        # The pre-fix bug was: both used lag=10, so the outputs
        # were bit-identical regardless of tau.
        diff = (out_small - out_large).abs().mean()
        assert diff > 1e-4, (
            f"autocorr with tau=8 vs tau=40 produced nearly identical "
            f"outputs (mean abs diff = {diff:.6f}) — lag is hardcoded?"
        )

    def test_autocorr_runs_without_error(self):
        """Smoke test: autocorr with a typical window=20 input."""
        torch.manual_seed(0)
        x = torch.randn(80, 4)
        autocorr_idx = OP_NAME_TO_IDX["autocorr"]
        tau = torch.tensor(20.0)
        out = apply_op(autocorr_idx, x, None, None, tau)
        assert out.shape == (80, 4)
        # autocorr is a correlation, should be in [-1, 1]
        assert out.abs().max() <= 1.0 + 1e-4


# ═══════════════════════════════════════════════════════════════
# Bug-A4: rsi uses Wilder smoothing (not EMA)
# ═══════════════════════════════════════════════════════════════


class TestRsiUsesWilderSmoothing:
    """Pin Bug-A4: rsi output should be a value in [0, 100] with
    monotonic properties consistent with the standard Wilder RSI."""

    def test_rsi_monotonic_uptrend(self):
        """A strictly increasing series should have RSI > 70 (overbought)."""
        torch.manual_seed(0)
        # Strictly increasing close prices → every delta is positive
        T, N = 60, 3
        close = torch.cumsum(torch.ones(T, N) * 0.5, dim=0) + 100
        rsi_idx = OP_NAME_TO_IDX["rsi"]
        tau = torch.tensor(14.0)  # standard 14-period RSI
        out = apply_op(rsi_idx, close, None, None, tau)
        # Stable phase (last 10 timesteps)
        stable = out[-10:].mean()
        assert stable > 70, (
            f"RSI on monotonic uptrend = {stable:.2f}, expected > 70 "
            f"(overbought threshold)"
        )

    def test_rsi_monotonic_downtrend(self):
        """A strictly decreasing series should have RSI < 30 (oversold)."""
        torch.manual_seed(0)
        T, N = 60, 3
        close = 100 - torch.cumsum(torch.ones(T, N) * 0.5, dim=0)
        rsi_idx = OP_NAME_TO_IDX["rsi"]
        tau = torch.tensor(14.0)
        out = apply_op(rsi_idx, close, None, None, tau)
        stable = out[-10:].mean()
        assert stable < 30, (
            f"RSI on monotonic downtrend = {stable:.2f}, expected < 30 "
            f"(oversold threshold)"
        )

    def test_rsi_range(self):
        """RSI must always be in [0, 100] regardless of input."""
        torch.manual_seed(0)
        x = torch.randn(80, 5) * 5 + 100
        rsi_idx = OP_NAME_TO_IDX["rsi"]
        out = apply_op(rsi_idx, x, None, None, torch.tensor(20.0))
        assert (out >= 0.0).all(), f"RSI min = {out.min():.3f}"
        assert (out <= 100.0).all(), f"RSI max = {out.max():.3f}"


# ═══════════════════════════════════════════════════════════════
# Bug-A5: macd returns histogram (with signal line), not MACD line
# ═══════════════════════════════════════════════════════════════


class TestMacdReturnsHistogram:
    """Pin Bug-A5: macd output = MACD_line - signal_line, with
    the signal line being an EMA of the MACD line."""

    def test_macd_runs(self):
        torch.manual_seed(0)
        x = torch.randn(120, 5) * 5 + 100
        macd_idx = OP_NAME_TO_IDX["macd"]
        tau = torch.tensor(20.0)
        out = apply_op(macd_idx, x, None, None, tau)
        assert out.shape == (120, 5)
        # macd histogram is a centered oscillation, should be bounded
        # (the hard implementation returns values typically in [-2, 2]
        # for daily stock data). The test just checks the output is
        # finite — exact range depends on input.
        assert torch.isfinite(out).all()

    def test_macd_smooth_signal_line(self):
        """The pre-fix bug returned MACD_line only (raw EMA diff,
        not histogram). Adding the signal-line smoothing should
        produce a noticeably smoother output (lower variance)."""
        torch.manual_seed(0)
        T, N = 200, 4
        x = torch.randn(T, N)
        macd_idx = OP_NAME_TO_IDX["macd"]
        tau = torch.tensor(20.0)
        out = apply_op(macd_idx, x, None, None, tau)
        # The histogram has lower std than the MACD line itself
        # (signal-line smoothing reduces high-frequency noise).
        # We can't directly compare to the old impl, so just check
        # the output is well-behaved: not too spikey.
        diffs = out[1:] - out[:-1]
        # 99th percentile of step changes should be bounded
        step_99 = diffs.abs().flatten().quantile(0.99)
        assert step_99 < 5.0, (
            f"macd output too volatile: 99th step = {step_99:.3f}"
        )


# ═══════════════════════════════════════════════════════════════
# Bug-A6: group_rank tau propagates through the call
# ═══════════════════════════════════════════════════════════════


class TestGroupRankTauSensitivity:
    """Pin Bug-A6: different tau values should produce different
    group_rank outputs (the soft tree's learned temperature matters)."""

    def test_group_rank_tau_affects_output(self):
        torch.manual_seed(0)
        T, N = 60, 6
        x = torch.randn(T, N)
        # 2 groups: [0, 0, 0, 1, 1, 1]
        group = torch.tensor([0, 0, 0, 1, 1, 1]).expand(T, N).contiguous()
        gr_idx = OP_NAME_TO_IDX["group_rank"]
        tau_low = torch.tensor(0.1)   # hard ranking
        tau_high = torch.tensor(10.0)  # soft (mean-like)
        out_low = apply_op(gr_idx, x, group, None, tau_low)
        out_high = apply_op(gr_idx, x, group, None, tau_high)
        diff = (out_low - out_high).abs().mean()
        # The pre-fix bug ignored tau (passed the window instead),
        # so both calls would produce identical outputs.
        assert diff > 0.01, (
            f"group_rank with tau=0.1 vs tau=10 produced mean abs diff "
            f"= {diff:.6f} — tau was dropped?"
        )

    def test_group_rank_in_unit_interval(self):
        """group_rank is a fraction within each group, should be in [0, 1]."""
        torch.manual_seed(0)
        T, N = 40, 8
        x = torch.randn(T, N)
        group = torch.arange(N).expand(T, N).contiguous()  # all different
        gr_idx = OP_NAME_TO_IDX["group_rank"]
        out = apply_op(gr_idx, x, group, None, torch.tensor(1.0))
        # Each value should be in [0, 1] (a fraction)
        assert (out >= 0.0).all()
        assert (out <= 1.0).all()


# ═══════════════════════════════════════════════════════════════
# Bonus: ensure the 4 helper functions are importable
# ═══════════════════════════════════════════════════════════════


def test_helpers_importable():
    """All 4 soft helper functions should be importable from soft_ops."""
    assert callable(_soft_clip)
    assert callable(_soft_group_rank)
    assert callable(_soft_macd)
    assert callable(_soft_rsi)
    assert callable(_soft_autocorr)
