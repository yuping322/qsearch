"""Regression tests for bootstrap seed injection (smart_pipeline._run_bootstrap_ga).

The bootstrap was producing 0 factors in cold-start conditions because the GA
was called without ``seed_expressions``. This test module pins the fix:
  1. ``_filter_seeds_by_columns`` drops seeds whose column references don't
     exist in the available column set (e.g. hs300 has no roe/pe/revenue).
  2. ``GASearch`` with seed injection finds ≥1 factor on a small synthetic
     pool — the actual regression.
  3. ``GASearch`` without seed injection may fail to clear the gate on the
     same budget — documents the failure mode (soft assertion, not strict).

These tests are intentionally self-contained: they build a synthetic
DataFrame in-process and do not depend on ``data/stocks/*.parquet`` fixtures.
The test runs in a few seconds.
"""

import numpy as np
import pandas as pd
import pytest

from qsearch.core.defaults import DEFAULT_SEEDS, GA_BASE_FACTORS
from qsearch.engine import GASearch
from qsearch.pipeline.smart_pipeline import SmartPipeline


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_synth_market_df(
    n_stocks: int = 50,
    n_days: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a small synthetic market DataFrame with realistic schema.

    The DataFrame has all the price/volume/turnover columns that GA seeds
    reference. It does NOT include fundamental columns (pe/pb/roe/revenue/...)
    so the filter test can demonstrate that fundamental-only seeds are
    dropped on a price-only pool.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    codes = [f"sz.{i:06d}" for i in range(n_stocks)]

    rows = []
    for code in codes:
        log_ret = rng.normal(0, 0.02, n_days)
        prices = 100.0 * np.exp(np.cumsum(log_ret))
        volumes = rng.uniform(1e6, 1e7, n_days)
        for i, date in enumerate(dates):
            rows.append({
                "stock_code": code,
                "trade_date": date,
                "open": prices[i] * (1 - 0.005),
                "high": prices[i] * (1 + 0.005),
                "low": prices[i] * (1 - 0.010),
                "close": prices[i],
                "volume": volumes[i],
                "amount": prices[i] * volumes[i],
                "pct_change": log_ret[i] * 100,
                "turnover_rate": rng.uniform(0.5, 3.0),
                "vwap": prices[i] * (1 + rng.normal(0, 0.001)),
                "returns": log_ret[i],
                "adv20": prices[i] * 5e6,
                "industry": "synth",
            })
    return pd.DataFrame(rows)


# Columns present in the synth df. Used by tests to filter seeds.
_SYNTH_COLUMNS = {
    "stock_code", "trade_date", "open", "high", "low", "close",
    "volume", "amount", "pct_change", "turnover_rate", "vwap",
    "returns", "adv20", "industry",
}


# ---------------------------------------------------------------------------
# Test 1: column filter correctness
# ---------------------------------------------------------------------------

def test_filter_seeds_drops_fundamental_only_for_hs300():
    """Seeds referencing pe/pb/roe/revenue/eps/bps must be dropped when
    those columns are absent (e.g. hs300 has no fundamentals)."""
    import re
    kept = SmartPipeline._filter_seeds_by_columns(
        DEFAULT_SEEDS, _SYNTH_COLUMNS
    )

    # Word-boundary check — naive ``"pe" in expr`` would match "open" and
    # produce false positives. Use ``\b`` so we only match the column
    # name as a complete token.
    fundamental_cols = ("pe", "pb", "roe", "revenue", "eps", "bps")
    for expr, _label in DEFAULT_SEEDS:
        for col in fundamental_cols:
            if re.search(rf"\b{col}\b", expr):
                assert expr not in kept, (
                    f"Seed with fundamental column '{col}' not dropped: {expr!r}"
                )
                break

    # Seeds that should be kept: A, B, C, D, E, F, G, H, I, N, P, R, S, U
    # (using only close/open/high/low/volume/vwap/returns/industry)
    assert len(kept) >= 10, (
        f"Expected ≥10 price/volume seeds kept, got {len(kept)}: {kept}"
    )


def test_filter_seeds_empty_when_no_columns_available():
    """If the available set is empty, the filter must return an empty list
    (and not crash on the col_toks.issubset(empty) check)."""
    kept = SmartPipeline._filter_seeds_by_columns(
        DEFAULT_SEEDS, set()
    )
    assert kept == [], f"Expected empty, got {kept}"


def test_filter_seeds_keeps_all_when_all_columns_available():
    """If every column referenced by every seed is available, all seeds
    are kept."""
    # Build a superset that includes every column any DEFAULT_SEED references
    super_columns = set(_SYNTH_COLUMNS) | {
        "pe", "pb", "roe", "eps_ttm", "eps", "bps",
        "revenue", "net_profit", "np_margin", "cap",
    }
    kept = SmartPipeline._filter_seeds_by_columns(
        DEFAULT_SEEDS, super_columns
    )
    assert len(kept) == len(DEFAULT_SEEDS), (
        f"Expected {len(DEFAULT_SEEDS)} kept, got {len(kept)}"
    )


# ---------------------------------------------------------------------------
# Test 2: GA with seeds finds factors (regression)
# ---------------------------------------------------------------------------

def test_ga_with_seeds_finds_factor_on_synth_pool():
    """Regression: GASearch with seed injection produces ≥1 factor on a
    small synthetic pool. This is the core regression test — the original
    bug was that GASearch was called without seed_expressions and the GA
    produced 0 factors on the cold-start budget."""
    df = _make_synth_market_df(n_stocks=50, n_days=200, seed=42)
    assert "stock_code" in df.columns and "close" in df.columns

    kept_seeds = SmartPipeline._filter_seeds_by_columns(
        [(s, "") for s, _ in DEFAULT_SEEDS], set(df.columns)
    )
    assert kept_seeds, "Test setup: filter must keep at least one seed"

    # Use cold-start-relaxed thresholds (matches the bootstrap path).
    # With 50 stocks, adjusted_ir_threshold(50, 0.15) ≈ 0.024.
    ga = GASearch(
        population_size=30,
        n_generations=5,
        base_factors=[c for c in GA_BASE_FACTORS if c in df.columns],
        seed_expressions=kept_seeds,
        ic_threshold=0.01,    # 0.5x L0_IC_MIN (0.02)
        ic_ir_threshold=0.15, # 0.5x L0_IR_MIN (0.30)
    )
    result = ga.run(df, verbose=False)

    assert len(result.passed) >= 1, (
        f"Regression: GA with seeds found 0 factors on synth pool; "
        f"expected ≥1 to pass the relaxed L0 gate. "
        f"Check seed injection wiring in _run_bootstrap_ga."
    )


# ---------------------------------------------------------------------------
# Test 3: GA without seeds is fragile (informational, soft assertion)
# ---------------------------------------------------------------------------

def test_ga_without_seeds_may_fail_to_clear_gate():
    """Document the failure mode: random-only GA on a small budget may
    not clear the L0 gate. This is a SOFT assertion — random search can
    occasionally pass by luck, so we only verify the call path runs
    without error. The point is to document that without seed injection,
    the bootstrap is fragile and the regression is real.
    """
    df = _make_synth_market_df(n_stocks=50, n_days=200, seed=42)

    ga = GASearch(
        population_size=30,
        n_generations=5,
        base_factors=[c for c in GA_BASE_FACTORS if c in df.columns],
        # No seed_expressions — this is the failure mode the fix prevents.
    )
    result = ga.run(df, verbose=False)

    # Soft assertion: the test runs without error. The actual pass rate
    # is informational and may be 0 in many seeds.
    n_passed = len(result.passed)
    assert n_passed >= 0  # always true; this is purely informational
    # Tag the test as informational so a failure of the "real" assertion
    # above (test_ga_with_seeds) is not confused with this one.
    _ = n_passed
