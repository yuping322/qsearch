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
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alpha_engine.core.thresholds import L0_IC_MIN, L0_IR_MIN, adjusted_ir_threshold

logger = logging.getLogger(__name__)


def _estimate_half_life_from_ic_series(ic_series: np.ndarray) -> float:
    """Estimate IC decay half-life from per-date IC series auto-correlation.

    Uses lag-1 auto-correlation (Bartlett's formula) to estimate effective
    number of independent observations, then converts to half-life consistent
    with :func:`decay_adjusted_ir`.

    N_eff ≈ N * (1 - r1) / (1 + r1)   where r1 = lag-1 auto-correlation

    Then half-life is derived from:  N_eff = N * (1 - exp(-1/hl))
    → hl = -1 / ln(1 - N_eff/N)

    Returns 0.0 when the series is too short (< 10) or the estimate is
    degenerate (r1 near ±1).  A value of 0.0 signals "no adjustment".
    """
    if len(ic_series) < 10:
        return 0.0
    r1 = float(np.corrcoef(ic_series[:-1], ic_series[1:])[0, 1])
    if abs(r1) >= 1.0:
        return 0.0
    n_eff_ratio = (1.0 - r1) / (1.0 + r1)
    n_eff_ratio = max(0.0001, min(1.0, n_eff_ratio))
    with np.errstate(divide='ignore', invalid='ignore'):
        hl = -1.0 / np.log(max(1e-10, 1.0 - n_eff_ratio))
    hl = float(hl)
    return hl if np.isfinite(hl) and hl > 0 else 0.0




def decay_adjusted_ir(
    ic_series: np.ndarray,
    half_life: float | None = None,
    min_dates_for_ir: int = 5,
) -> float:
    """Compute IC IR with optional half-life decay adjustment.

    Standard IR = mean(IC) / std(IC).  When *half_life* is provided, the std
    is computed over effective independent observations rather than raw
    date count, making the IR consistent with the evaluator's ICDecay path.

    When *half_life* is None (default), it is auto-estimated from the
    IC series via :func:`_estimate_half_life_from_ic_series` — matching
    the evaluator's data-driven approach instead of a static config value.

    The adjustment uses N_eff = N * (1 - exp(-1/half_life)) so that
    rapidly-decaying signals (short half_life) are penalized with fewer
    effective observations, matching the evaluator's conservative IR path.
    """
    if len(ic_series) < min_dates_for_ir:
        return 0.0
    ic_mean = float(np.mean(ic_series))
    ic_std = float(np.std(ic_series))
    if ic_std <= 0:
        # BUG-AUDIT (2026-06-05, BUG-39): a constant IC series is
        # mathematically degenerate — IR = finite / 0 is undefined.
        # The previous implementation returned
        # ``ic_mean * sqrt(n)`` for the non-zero-mean case, which
        # inflated a constant IC=0.02 with n=500 to IR=0.447 and
        # could pass L0 IR (>=0.3) on the strength of a degenerate
        # signal. Treat constant-IC as no signal: return 0.0 in
        # both branches and warn so operators can spot the
        # upstream cause (calculation bug, data degeneracy, or a
        # factor that always returns the same sign).
        if ic_mean != 0.0:
            logger.warning(
                "[decay_adjusted_ir] constant IC series detected "
                "(ic_mean=%.6f, n=%d) — IR undefined, returning 0.0",
                ic_mean, len(ic_series),
            )
        return 0.0
    if half_life is None:
        half_life = _estimate_half_life_from_ic_series(ic_series)
    if half_life is not None and half_life > 0:
        # BUG-AUDIT (2026-06-05, BUG-22): the previous form used
        # ``n_eff = N * (1 - exp(-1/half_life))`` and divided
        # ``ic_std`` by ``sqrt(n_eff / N)``. Two coupled errors:
        #
        #   (1) The exponent was inverted. For half_life → ∞ (no
        #       decay) we want n_eff → N, but the old form gave
        #       n_eff → 0. The correct direction is
        #       ``n_eff = N * (1 - exp(-half_life / N))`` so
        #       n_eff → N for long half_life (matches the naive
        #       IR) and n_eff → 0 for half_life → 0 (a single
        #       observation is all we have).
        #
        #   (2) The std direction was inverted. With the corrected
        #       n_eff we have n_eff < N for short half_life, so
        #       the std denominator should be INFLATED by
        #       ``sqrt(N / n_eff)`` (multiply, not divide) to
        #       penalise weak signals. For n_eff ≈ N (long
        #       half_life) the multiplier is ≈ 1.
        n_eff = len(ic_series) * (1.0 - np.exp(-float(half_life) / len(ic_series)))
        ic_std = ic_std * np.sqrt(len(ic_series) / max(n_eff, 1e-12))
    return ic_mean / ic_std if ic_std > 0 else 0.0


@dataclass
class ICSummary:
    expression: str
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_win_rate: float
    n_dates: int
    passed: bool
    n_effective_dates: int = 0
    ic_decay_half_life: float = 0.0


def batch_rank_ic(
    factor_values_dict: dict[str, np.ndarray],
    market_df: pd.DataFrame,
    holding_period: int = 5,
    delay: int = 0,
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
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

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

        ic_series = _cross_sectional_ic_numpy(fv_array, fwd_ret, df["trade_date"].values, valid_fwd)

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
    df: pd.DataFrame, holding_period: int, delay: int = 0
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
        # Cloud-aligned: buy close at T+delay, sell close at T+delay+1
        step = delay + 1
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


def _cross_sectional_ic_numpy(
    factor_values: np.ndarray,
    forward_returns: np.ndarray,
    dates: np.ndarray,
    valid_mask: np.ndarray,
    min_stocks: int = 10,
    return_n_effective: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Compute per-date Spearman rank IC using numpy (vectorized by date)."""
    unique_dates = np.unique(dates)
    ic_list = []

    for d in unique_dates:
        mask = (dates == d) & valid_mask
        idx = np.where(mask)[0]
        if len(idx) < min_stocks:
            continue

        fv = factor_values[idx]
        fr = forward_returns[idx]
        joint_valid = np.isfinite(fv) & np.isfinite(fr)
        fv_clean = fv[joint_valid]
        fr_clean = fr[joint_valid]

        if len(fv_clean) < min_stocks:
            continue

        if fv_clean.std() == 0 or fr_clean.std() == 0:
            continue

        corr, _ = spearmanr(fv_clean, fr_clean)
        if not np.isnan(corr):
            ic_list.append(corr)

    ic_arr = np.array(ic_list, dtype=np.float64)
    if return_n_effective:
        n_effective = sum(1 for d in unique_dates if sum((dates == d) & valid_mask) >= min_stocks)
        return ic_arr, n_effective
    return ic_arr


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

    for s_start, s_end, _ in stock_starts:
        for j in range(s_start, s_end - holding_period):
            fwd_close[j] = close_prices[j + holding_period]

    with np.errstate(divide="ignore", invalid="ignore"):
        forward_returns = np.where(close_prices > 0, fwd_close / close_prices - 1, np.nan)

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
            if fv_std == 0 or fret_std == 0:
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

        nonzero = ic_series[ic_series != 0] if np.any(ic_series != 0) else ic_series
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


def lightweight_filter(
    factors: list[ICSummary],
    ic_threshold: float = L0_IC_MIN,
    ic_ir_threshold: float = L0_IR_MIN,
    n_stocks: int | None = None,
    use_decay_adjusted_ir: bool = False,
) -> list[ICSummary]:
    """Apply Level 0 lightweight filter to a list of IC summaries.

    Keeps factors where |IC_mean| >= threshold AND |IC_IR| >= threshold.

    The IR threshold is pool-size adaptive: when ``n_stocks`` is provided
    and below the breakpoint (1000 by default), it is scaled by
    sqrt(n_stocks / 2000) — the empirical noise floor of rank-IC IR
    (noise ~ 1/sqrt(n_stocks)). See ``adjusted_ir_threshold`` in
    ``quantgpt.core.thresholds`` for the exact curve.

    Downstream L1/L2/cloud gates keep their strict (unscaled) thresholds.
    """
    effective_ir = adjusted_ir_threshold(n_stocks, ic_ir_threshold)
    if effective_ir != ic_ir_threshold:
        logger.info(
            f"[L0] n_stocks={n_stocks}, IR threshold relaxed "
            f"{ic_ir_threshold:.2f}→{effective_ir:.2f}"
        )
    return [
        f for f in factors
        if abs(f.ic_mean) >= ic_threshold and abs(f.ic_ir) >= effective_ir
    ]


def compute_ic_summary_from_series(
    ic_series: np.ndarray,
    expression: str,
    half_life: float | None = None,
    ic_threshold: float = L0_IC_MIN,
    ic_ir_threshold: float = L0_IR_MIN,
) -> ICSummary:
    """Build an ICSummary from a pre-computed IC series, with optional decay-adjusted IR.

    Args:
        ic_series: Per-date IC values.
        expression: Factor expression string.
        half_life: IC half-life for decay-adjusted IR.  None = no adjustment.
        ic_threshold: |IC_mean| must be >= this to pass.
        ic_ir_threshold: |IC_IR| must be >= this to pass.

    Returns:
        ICSummary with decay-adjusted IR when half_life is provided.
    """
    if len(ic_series) == 0:
        return ICSummary(
            expression=expression,
            ic_mean=0.0, ic_std=0.0, ic_ir=0.0, ic_win_rate=0.0,
            n_dates=0, n_effective_dates=0,
            ic_decay_half_life=half_life or 0.0,
            passed=False,
        )
    ic_mean = float(np.mean(ic_series))
    ic_std = float(np.std(ic_series))
    ic_ir = decay_adjusted_ir(ic_series, half_life=half_life)
    ic_win_rate = float(np.sum(ic_series > 0) / len(ic_series))
    passed = abs(ic_mean) >= ic_threshold and abs(ic_ir) >= ic_ir_threshold
    return ICSummary(
        expression=expression,
        ic_mean=round(ic_mean, 6),
        ic_std=round(ic_std, 6),
        ic_ir=round(ic_ir, 4),
        ic_win_rate=round(ic_win_rate, 4),
        n_dates=len(ic_series),
        n_effective_dates=len(ic_series),
        ic_decay_half_life=half_life or 0.0,
        passed=passed,
    )
