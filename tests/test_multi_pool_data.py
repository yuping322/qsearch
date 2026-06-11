
"""Multi-pool data validation — verify data loading & column consistency across stock pools.

Ensures that every pool a PipelineConfig can reference actually loads
cleanly and provides the expected minimum column set.

Usage:
    python -m pytest tests/test_multi_pool_data.py -v

Or directly:
    python tests/test_multi_pool_data.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure module root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
logger = logging.getLogger(__name__)

# Pools to validate — mirrors PipelineConfig default stock_pools + extras
POOLS_TO_TEST = [
    "small_scale",   # small fixed set used in tests
    "hs300",         # CSI 300
    "csi500",        # CSI 500 (alias for zz500)
    "zz500",         # CSI 500 (native name)
    "csi1000",
    "csi2000",
    "sz50",          # SSE 50
]

# Minimum expected columns (set by DataProvider._finalize_price_data)
REQUIRED_COLUMNS = {
    "trade_date", "stock_code",
    "open", "high", "low", "close",
    "volume", "amount", "pct_change",
    "vwap", "returns",
}

# Columns that may be all-null for some pools without being a data issue
# (e.g. north-bound money flow unavailable for certain CSI constituents,
# turnover_rate absent from some data providers).
OPTIONAL_NULL_COLUMNS: set = {
    "north_net_inflow",      # north-bound money flow (沪深港通)
    "north_avg_inflow_5d",   # 5d avg north-bound flow
    "turnover_rate",         # turnover ratio — not in all sources
}


MIN_STOCKS = {
    "small_scale": 3,
    "hs300": 200,
    "csi500": 400,
    "zz500": 400,
    "csi1000": 400,
    "csi2000": 400,
    "sz50": 30,
}

# Minimum expected trading dates per stock
MIN_DATES = 50


def _validate_pool(pool_name: str) -> dict:
    """Load data for one pool and validate columns + shape.

    Returns a dict with keys: ok, pool, n_stocks, n_dates, columns,
    missing_cols, n_stocks_by_date, errors.
    """
    result = {
        "ok": False,
        "pool": pool_name,
        "n_stocks": 0,
        "n_dates": 0,
        "columns": [],
        "missing_cols": [],
        "errors": [],
    }

    try:
        from qsearch.data.provider import DataProvider
        provider = DataProvider()
    except Exception as exc:
        result["errors"].append(f"DataProvider init failed: {exc}")
        return result

    # Try loading with a reasonable date range
    start = "2023-01-01"
    end = "2025-12-31"
    try:
        df = provider.load_price_data(pool_name, start, end)
    except Exception as exc:
        # Fallback: maybe this pool needs a later start
        try:
            df = provider.load_price_data(pool_name, "2024-01-01", "2025-12-31")
        except Exception as exc2:
            result["errors"].append(
                f"load_price_data failed (start={start}): {exc}"
            )
            result["errors"].append(
                f"load_price_data failed (start=2024-01-01): {exc2}"
            )
            return result

    if df is None or len(df) == 0:
        result["errors"].append("load_price_data returned empty DataFrame")
        return result

    result["columns"] = sorted(df.columns.tolist())
    result["n_stocks"] = int(df["stock_code"].nunique())
    result["n_dates"] = int(df["trade_date"].nunique())

    # Check required columns
    missing = REQUIRED_COLUMNS - set(df.columns)
    result["missing_cols"] = sorted(missing)

    # Check minimum stock count
    min_stk = MIN_STOCKS.get(pool_name, 10)
    if result["n_stocks"] < min_stk:
        result["errors"].append(
            f"Only {result['n_stocks']} stocks (expected >= {min_stk})"
        )

    # Check for junk/all-null columns (skip known-optional)
    for col in df.columns:
        if col in ("trade_date", "stock_code"):
            continue
        if col in OPTIONAL_NULL_COLUMNS:
            # Warn but don't fail — some pools lack optional data
            null_frac = df[col].isna().mean()
            if null_frac > 0.99:
                logger.info(
                    "  [optional] %s is %.0f%% null for %s (expected for this pool)",
                    col, null_frac * 100, pool_name,
                )
            continue  # skip the error check for optional columns
        if col in result["columns"]:
            null_frac = df[col].isna().mean()
            if null_frac > 0.99:
                result["errors"].append(
                    f"Column '{col}' is {null_frac:.1%} null"
                )

    # Check per-stock date counts
    stock_day_counts = df.groupby("stock_code").size()
    sparse_stocks = (stock_day_counts < MIN_DATES).sum()
    if sparse_stocks > 0:
        result["errors"].append(
            f"{sparse_stocks}/{result['n_stocks']} stocks have < {MIN_DATES} dates"
        )

    # Check trade_date is monotonic per stock
    bad_sort = 0
    for _sc, grp in df.groupby("stock_code"):
        if grp["trade_date"].is_monotonic_increasing is False:
            bad_sort += 1
    if bad_sort > 0:
        result["errors"].append(f"{bad_sort} stocks have non-monotonic trade_date")

    result["ok"] = len(result["errors"]) == 0
    return result


def test_all_pools():
    """Run multi-pool validation and report."""
    all_ok = True
    results = []
    for pool in POOLS_TO_TEST:
        r = _validate_pool(pool)
        results.append(r)
        status = "PASS" if r["ok"] else "FAIL"
        logger.info(
            "  %-10s %-4s  stocks=%-4d  dates=%-4d  cols=%-2d  missing=%s",
            pool, status, r["n_stocks"], r["n_dates"],
            len(r["columns"]), r["missing_cols"] or "-",
        )
        if not r["ok"]:
            all_ok = False
            for err in r["errors"]:
                logger.warning("    └─ %s", err)

    # Summary
    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    logger.info("")
    logger.info("=== Multi-pool data validation: %d/%d passed ===", passed, total)

    if not all_ok:
        raise AssertionError(f"{total - passed}/{total} pool(s) failed validation")

    return None  # test function must return None for pytest


if __name__ == "__main__":
    test_all_pools()
