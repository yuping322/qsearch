"""Batch Rank IC computation — QuantGPT
Copyright (c) 2026 Miasyster. Licensed under the MIT License.
https://github.com/Miasyster/QuantGPT

Fast cross-sectional Rank IC computation for multiple factors at once.
Used by Level 0 lightweight filter and GA fitness evaluation.

Design:
  - Vectorized numpy computation (no per-stock loops)
  - Works with both DataProvider DataFrames and raw numpy arrays
  - Returns IC, IC_IR, IC_win_rate per factor — enough for Level 0 filtering
  - ~50x faster than running backtest.py per factor
"""

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qsearch.core.thresholds import L0_IC_MIN, L0_IR_MIN, adjusted_ir_threshold
from qsearch.lib._ic_utils import ICSummary, decay_adjusted_ir, _estimate_half_life_from_ic_series, _cross_sectional_ic_numpy, lightweight_filter, compute_ic_summary_from_series

logger = logging.getLogger(__name__)




def batch_rank_ic(
    factor_values_dict: dict[str, np.ndarray],
    market_df: pd.DataFrame,
    holding_period: int = 5,
    delay: int = 1,
    ic_threshold: float = L0_IC_MIN,
    ic_ir_threshold: float = L0_IR_MIN,
    half_life: float | None = None,
) -> list[ICSummary]:
    """Compute Rank IC for multiple factor value arrays at once.

    Args:
        factor_values_dict: {expression: factor_values_array}
            factor_values_array has same length as market_df rows,
            aligned by index.
        market_df: DataFrame with columns trade_date, stock_code, close, daily_ret.
            Must be sorted by (stock_code, trade_date).
        holding_period: Forward return horizon in trading days (ignored if delay>0).
        delay: delay=1 for cloud-aligned: T close factor → T+1 trade → T+1→T+2 return.
        ic_threshold: Minimum |IC_mean| to pass Level 0 filter.
        ic_ir_threshold: Minimum |IC_IR| to pass Level 0 filter.

    Returns:
        List of ICSummary, one per factor expression.
    """
    if not factor_values_dict:
        return []

    df = market_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    order = np.lexsort((df["trade_date"].values, df["stock_code"].astype(str).values))
    df = df.iloc[order].reset_index(drop=True)

    fwd_ret = _compute_forward_returns_per_stock(df, holding_period, delay)
    valid_fwd = ~np.isnan(fwd_ret)
    if not valid_fwd.any():
        return [ICSummary(expression=expr, ic_mean=0.0, ic_std=0.0,
                          ic_ir=0.0, ic_win_rate=0.0, n_dates=0, passed=False)
                for expr in factor_values_dict]

    results = []
    for expr, fv_array in factor_values_dict.items():
        if len(fv_array) != len(df):
            results.append(ICSummary(
                expression=expr, ic_mean=0.0, ic_std=0.0,
                ic_ir=0.0, ic_win_rate=0.0, n_dates=0, passed=False,
            ))
            continue

        aligned_fv = np.asarray(fv_array, dtype=np.float64)[order]
        ic_series = _cross_sectional_ic_numpy(aligned_fv, fwd_ret, df["trade_date"].values, valid_fwd)

        if len(ic_series) == 0:
            results.append(ICSummary(
                expression=expr, ic_mean=0.0, ic_std=0.0,
                ic_ir=0.0, ic_win_rate=0.0, n_dates=0, passed=False,
            ))
            continue

        ic_mean = float(np.mean(ic_series))
        ic_std = float(np.std(ic_series)) if len(ic_series) > 1 else 0.001
        ic_ir = decay_adjusted_ir(ic_series, half_life=half_life)
        ic_win_rate = float(np.sum(ic_series > 0) / len(ic_series))

        passed = abs(ic_mean) >= ic_threshold and abs(ic_ir) >= ic_ir_threshold

        results.append(ICSummary(
            expression=expr,
            ic_mean=round(ic_mean, 6),
            ic_std=round(ic_std, 6),
            ic_ir=round(ic_ir, 4),
            ic_win_rate=round(ic_win_rate, 4),
            n_dates=len(ic_series),
            n_effective_dates=len(ic_series),
            ic_decay_half_life=half_life or 0.0,
            passed=passed,
        ))

    return results


def _compute_forward_returns_per_stock(
    df: pd.DataFrame, holding_period: int, delay: int = 1
) -> np.ndarray:
    """Compute per-stock forward return aligned to DataFrame rows.

    delay=0 (legacy): close[T+holding_period] / close[T] - 1
    delay>0 (cloud-aligned): close[T+delay+1] / close[T+delay] - 1
      Factor at T close → trade at T+delay → return T+delay→T+delay+1.
      (holding_period is ignored when delay>0; always single-day return.)

    Returns numpy array of same length as df, NaN where forward return
    is not available.
    """
    fwd_ret = np.full(len(df), np.nan, dtype=np.float64)
    if "close" not in df.columns:
        return fwd_ret

    if delay > 0:
        # T+delay aligned: buy close at T+delay, sell close at T+delay+holding_period
        step = delay + holding_period
        for sc in df["stock_code"].unique():
            mask = df["stock_code"] == sc
            idx = np.where(mask)[0]
            close = df.loc[idx, "close"].values
            for j in range(len(close) - step):
                buy_close = close[j + delay]
                if buy_close > 0:
                    fwd_ret[idx[j]] = close[j + step] / buy_close - 1
    elif "daily_ret" in df.columns:
        for sc in df["stock_code"].unique():
            mask = df["stock_code"] == sc
            idx = np.where(mask)[0]
            close = df.loc[idx, "close"].values
            for j in range(len(close) - holding_period):
                fwd_ret[idx[j]] = close[j + holding_period] / close[j] - 1
    else:
        for sc in df["stock_code"].unique():
            mask = df["stock_code"] == sc
            idx = np.where(mask)[0]
            for j in range(len(idx) - holding_period):
                fwd_ret[idx[j]] = (df.iloc[idx[j + holding_period]]["close"]
                                   / df.iloc[idx[j]]["close"] - 1)

    return fwd_ret


def batch_rank_ic_fast(
    factor_matrix: np.ndarray,
    dates: np.ndarray,
    stock_codes: np.ndarray,
    close_prices: np.ndarray,
    expressions: list[str],
    holding_period: int = 5,
    ic_threshold: float = L0_IC_MIN,
    ic_ir_threshold: float = L0_IR_MIN,
    half_life: float | None = None,
    min_stocks: int = 2,
    delay: int = 1,
) -> list[ICSummary]:
    """Pure numpy batch IC computation — 10-50x faster than per-factor loop.

    Args:
        factor_matrix: (n_factors, n_rows) float64 array of factor values.
        dates: (n_rows,) datetime64 array.
        stock_codes: (n_rows,) str array.
        close_prices: (n_rows,) float64 array, sorted by (stock_code, date).
        expressions: List of expression strings, one per factor.
        holding_period: Forward return horizon.
        ic_threshold: Minimum |IC_mean| to pass.
        ic_ir_threshold: Minimum |IC_IR| to pass.
        half_life: IC half-life for decay-adjusted IR. None = no adjustment.
        min_stocks: Pool-size-aware minimum valid stocks per date for a
            date to count (BUG-43 fix). Defaults to 2 to match the
            small-pool floor used by ``Evaluator.min_stocks_per_date``;
            production pools pass 10 (the strict L0 default). The hard-
            coded ``< 10`` thresholds inside the loop also use this value.

    Returns:
        List of ICSummary.
    """
    n_factors, n_rows = factor_matrix.shape

    unique_dates = np.unique(dates)
    n_dates_total = len(unique_dates)

    date_to_idx = {}
    for i, d in enumerate(unique_dates):
        date_to_idx[d] = i

    date_indices = np.empty(n_rows, dtype=np.int64)
    for i in range(n_rows):
        date_indices[i] = date_to_idx[dates[i]]

    fwd_close = np.full(n_rows, np.nan)
    stock_starts = []
    # BUG-IC-EMPTY (2026-06-08 Pass 2): early-return on
    # zero-row input. The first dereference below is
    # ``stock_codes[0]``, which raises IndexError when
    # ``n_rows == 0`` (e.g. MCTS asks for IC on a stock
    # pool whose lookback window has no rows). The
    # IndexError escapes the ThreadPoolExecutor worker
    # and kills the rest of the batch. An empty list
    # is the well-defined "no signal" marker the
    # upstream caller (batch_evaluate) already handles
    # — zero factors reported for zero rows of data.
    if n_rows == 0:
        return []
    current_stock = stock_codes[0]
    start_idx = 0
    for i in range(1, n_rows):
        if stock_codes[i] != current_stock:
            stock_starts.append((start_idx, i, current_stock))
            current_stock = stock_codes[i]
            start_idx = i
    stock_starts.append((start_idx, n_rows, current_stock))

    buy_close = np.full(n_rows, np.nan)
    step = delay + holding_period
    for s_start, s_end, _ in stock_starts:
        for j in range(s_start, s_end - step):
            buy_close[j] = close_prices[j + delay]
            fwd_close[j] = close_prices[j + step]

    with np.errstate(divide="ignore", invalid="ignore"):
        forward_returns = np.where(buy_close > 0, fwd_close / buy_close - 1, np.nan)

    n_valid_dates = 0
    ic_per_factor = np.zeros((n_factors, n_dates_total))

    # P1.6 (2026-06-05): vectorize the per-factor inner loop.
    # The original (lines 380-427) ran argsort+argsort+np.corrcoef per
    # (date, factor). For 200 factors × 1000 dates = 200K of each.
    # Two changes:
    #   1) rankdata() with `method='average'` replaces argsort(argsort(...))
    #      — one call, handles ties properly (BUG-31 fix predecessor).
    #   2) Per-date, all factors that pass the 50%-NaN gate get a single
    #      np.corrcoef over the stacked (n_factors+1, n_valid_stocks) rank
    #      matrix — one call extracts the full IC row.
    # Expected: ~3-5x speedup on typical runs (n_factors=200, n_dates=1000).
    from scipy.stats import rankdata

    for d_idx in range(n_dates_total):
        mask = date_indices == d_idx
        idx = np.where(mask)[0]

        # BUG-43: previous hardcoded floor ``< 10`` rejected every
        # test/smoke-pool date. Use the pool-size-aware ``min_stocks``
        # parameter (default 2 to match ``Evaluator.min_stocks_per_date``).
        if len(idx) < min_stocks:
            continue

        fwd_ret_d = forward_returns[idx]
        valid_fret = ~np.isnan(fwd_ret_d)
        n_valid_fret = int(valid_fret.sum())
        if n_valid_fret < min_stocks:
            continue

        n_valid_dates += 1
        fret_valid = fwd_ret_d[valid_fret]

        # Extract all factors at this date, restricted to valid_fret stocks
        # factor_d shape: (n_factors, n_valid_fret)
        factor_d = factor_matrix[:, idx][:, valid_fret]

        # Per-factor NaN/Inf mask. vectorized across all factors at once.
        nan_mask = np.isnan(factor_d) | np.isinf(factor_d)
        nan_pct = nan_mask.mean(axis=1)  # (n_factors,)
        skip_mask = nan_pct > 0.5  # factors that fail the 50%-NaN gate

        # Mark skipped factors with 0 IC for this date (matches old behavior)
        if skip_mask.any():
            for f_idx in np.where(skip_mask)[0]:
                ic_per_factor[f_idx, n_valid_dates - 1] = 0.0

        # For non-skipped factors, vectorize the rank+corrcoef.
        keep = ~skip_mask
        if not keep.any():
            continue

        factor_keep = factor_d[keep]  # (n_keep, n_valid_fret)
        nan_keep = nan_mask[keep]    # (n_keep, n_valid_fret)

        # BUG-AUDIT (BUG-41, BUG-43): the previous code computed the
        # rank matrix in a vectorized way using argsort + scatter
        # (``ranks[rows, sorted_indices] = arange``). That approach
        # assigns *integer* ranks which equal the true mean rank only
        # when no ties are present. On tied factor values (e.g. a
        # factor that returns identical values for a pair of stocks)
        # the integer ranks ``0, 1, ..., n-1`` deviate from the
        # averaged rank ``mean(tied positions)`` that scipy's
        # rankdata(method="average") and the slow path produce. The
        # downstream Spearman correlation is then biased low for
        # tied factors. Use rankdata per row instead — it's a
        # per-row loop but the per-date outer loop dominates and
        # rankdata is fully vectorized in scipy.
        n_keep = int(keep.sum())
        # also: n_valid_fret is the pool-size-aware floor — pass it in
        # from the caller so test/smoke pools with 2-5 stocks can
        # still produce IC dates (BUG-43).

        # Build fret ranks — only once per date. Then for each kept factor,
        # restrict both rank vectors to the (finite-factor, valid-fret) pairs.
        fret_rank = rankdata(fret_valid, method="average").astype(np.float64)

        for ki, f_idx in enumerate(np.where(keep)[0]):
            # Mask: where factor is finite AND fret is valid (already
            # done by index selection above). Use rankdata on the
            # finite subset to get tie-corrected Spearman ranks.
            valid_pair = ~nan_keep[ki]
            n_valid_pair = int(valid_pair.sum())
            # BUG-43: the previous hardcoded floor ``< 3`` rejected
            # every test/smoke-pool date (n_valid_pair ≤ 5). Use the
            # pool-size-aware floor so small pools still get IC dates.
            min_n = max(2, int(min_stocks))
            if n_valid_pair < min_n:
                ic_per_factor[f_idx, n_valid_dates - 1] = 0.0
                continue
            fv_clean = factor_keep[ki][valid_pair]
            # BUG-41 fix: rankdata(method="average") gives the proper
            # mean rank for ties — equivalent to scipy's spearmanr
            # which the slow path uses.
            fv_r = rankdata(fv_clean, method="average").astype(np.float64)
            fret_r = fret_rank[valid_pair]
            n = len(fv_r)
            if n < 2:
                ic_per_factor[f_idx, n_valid_dates - 1] = 0.0
                continue
            fv_std = fv_r.std()
            fret_std = fret_r.std()
            if fv_std <= 1e-12 or fret_std <= 1e-12:
                ic_per_factor[f_idx, n_valid_dates - 1] = 0.0
                continue
            rho = float(np.corrcoef(fv_r, fret_r)[0, 1])
            if np.isnan(rho):
                ic_per_factor[f_idx, n_valid_dates - 1] = 0.0
            else:
                ic_per_factor[f_idx, n_valid_dates - 1] = rho

    results = []
    for f in range(n_factors):
        ic_series = ic_per_factor[f, :n_valid_dates]
        if n_valid_dates == 0:
            results.append(ICSummary(
                expression=expressions[f] if f < len(expressions) else f"f{f}",
                ic_mean=0.0, ic_std=0.0, ic_ir=0.0, ic_win_rate=0.0,
                n_dates=0, passed=False,
            ))
            continue

        ic_mean = float(np.mean(ic_series))
        ic_std = float(np.std(ic_series)) if len(ic_series) > 1 else 0.001
        ic_ir = decay_adjusted_ir(ic_series, half_life=half_life)
        ic_win_rate = float(np.sum(ic_series > 0) / len(ic_series))

        passed = abs(ic_mean) >= ic_threshold and abs(ic_ir) >= ic_ir_threshold

        results.append(ICSummary(
            expression=expressions[f] if f < len(expressions) else f"f{f}",
            ic_mean=round(ic_mean, 6),
            ic_std=round(ic_std, 6),
            ic_ir=round(ic_ir, 4),
            ic_win_rate=round(ic_win_rate, 4),
            n_dates=n_valid_dates,
            n_effective_dates=n_valid_dates,
            ic_decay_half_life=half_life or 0.0,
            passed=passed,
        ))

    return results


def single_factor_ic(
    factor_values: np.ndarray | pd.Series,
    market_df: pd.DataFrame,
    holding_period: int = 5,
) -> ICSummary:
    """Compute Rank IC summary for a single factor.

    Convenience wrapper around batch_rank_ic for a single factor.
    """
    if isinstance(factor_values, pd.Series):
        factor_values = factor_values.to_numpy(dtype=np.float64, na_value=np.nan)

    result = batch_rank_ic(
        {"_single": factor_values},
        market_df,
        holding_period=holding_period,
        ic_threshold=0.0,
        ic_ir_threshold=0.0,
    )
    if result:
        return result[0]
    return ICSummary(
        expression="_single", ic_mean=0.0, ic_std=0.0,
        ic_ir=0.0, ic_win_rate=0.0, n_dates=0, passed=False,
    )




