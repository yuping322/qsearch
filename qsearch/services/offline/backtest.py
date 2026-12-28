"""Factor group backtest engine (long-only, A-share) — QuantGPT
Copyright (c) 2026 Miasyster. Licensed under the MIT License.
https://github.com/Miasyster/QuantGPT

Splits stocks into quantile groups by factor value on rebalance dates,
holds each group for holding_period days, computes daily equal-weighted
returns per group. The strategy return is the top group's daily return.
"""

import logging
import threading

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from qsearch.lib.expression import parse_expression

logger = logging.getLogger(__name__)

_api_context = threading.local()


def _require_api_context():
    if not getattr(_api_context, "active", False):
        raise RuntimeError(
            "run_factor_backtest must be called through the API task system. "
            "Direct calls are forbidden. Submit via /api/v1/auto_backtest."
        )


def enable_api_context():
    _api_context.active = True


def disable_api_context():
    _api_context.active = False


from contextlib import contextmanager


@contextmanager
def api_context():
    enable_api_context()
    try:
        yield
    finally:
        disable_api_context()


def _empty_backtest_result() -> dict:
    """Return a backtest result dict populated with NaN/zero metrics.

    Used when data is insufficient to run a real backtest (e.g. too few stocks
    or dates for the chosen holding_period). The ``_insufficient_data`` flag
    is set so callers can distinguish this from a genuine zero-return backtest.
    """
    return {
        "strategy_returns": pd.Series(dtype=float),
        "group_returns": {},
        "top_group_sharpe": 0.0,
        "monotonicity_score": 0.0,
        "spread": 0.0,
        "cost_adjusted": 0.0,
        "turnover": 0.0,
        "_insufficient_data": True,
    }


def run_factor_backtest(
    market_df: pd.DataFrame,
    expression: str | None = None,
    n_groups: int = 5,
    holding_period: int = 5,
    delay: int = 0,
    cost_rate: float = 0.003,
    neutralize_industry: bool = True,
    neutralize_cap: bool = True,
    precomputed_factor: pd.Series | None = None,
    trading_days_per_year: int = 252,
    rebalance_anchor: str | None = None,
    universe: str | None = None,
    universe_dir: str | None = None,
    flip_direction: bool = False,
) -> dict:
    """Run quantile group backtest on a factor expression (long-only).

    IMPORTANT: Must be called through API task system. Direct calls raise RuntimeError.

    Strategy: on each rebalance date (every holding_period trading days),
    rank all stocks by factor value, split into n_groups quantile groups,
    hold each group until next rebalance. Report daily returns for each group.

    The "strategy" return series is the top group (highest factor values).

    Args:
        market_df: DataFrame with columns trade_date, stock_code, open, high,
                   low, close, volume, amount, pct_change.
        expression: Factor expression string. Can be None if precomputed_factor is provided.
        n_groups: Number of quantile groups.
        holding_period: Days between rebalances.
        delay: Trading-day gap between factor observation and trade execution.
               delay=1 (cloud-aligned): factor at T close → trade at T+1 close,
               forward return = close[T+2]/close[T+1] - 1.
               delay=0 (legacy): factor at T close → forward return to T+holding_period.
        cost_rate: Single rebalance cost rate (default 0.3% = commission + stamp tax + slippage).
        precomputed_factor: Pre-computed factor values (Series indexed like market_df).
                           If provided, expression is ignored.
        universe: Optional universe name (e.g. "hs300") for survivorship-bias-free filtering.
                  Loads historical constituents from data/universe/{universe}_{YYYY-MM}.txt.
        universe_dir: Override universe directory (default: data/universe/).

    Returns:
        Dict with keys: strategy_returns (daily Series), group_returns,
        top_group_sharpe, monotonicity_score, spread, cost_adjusted, etc.
    """
    _require_api_context()

    # Normalize trade_date and sort chronologically per stock before any PIT filter
    market_df = market_df.copy()
    market_df["trade_date"] = pd.to_datetime(market_df["trade_date"], errors="coerce")
    if getattr(market_df["trade_date"].dt, "tz", None) is not None:
        market_df["trade_date"] = market_df["trade_date"].dt.tz_localize(None)
    market_df = market_df.sort_values(["stock_code", "trade_date"])

    # Minimum liquidity (strictly PIT causal expanding mean, never full-sample future mean)
    if "amount" in market_df.columns:
        daily_amount = market_df.groupby("stock_code", sort=False)["amount"].transform(
            lambda s: s.expanding(min_periods=1).mean()
        )
        market_df = market_df[daily_amount >= 5_000_000].copy()

    # Survivorship-bias-free universe filtering: keep only stocks that were
    # constituents of the given index at each point in time.
    if universe:
        from pathlib import Path
        udir = Path(universe_dir) if universe_dir else Path(__file__).resolve().parents[2] / "data" / "universe"
        market_df["_universe_month"] = market_df["trade_date"].dt.strftime("%Y-%m")
        universe_cache: dict[str, set] = {}
        def _in_universe(stock: str, month: str) -> bool:
            if month not in universe_cache:
                path = udir / f"{universe}_{month}.txt"
                if path.exists():
                    universe_cache[month] = set(line.strip() for line in path.read_text().splitlines() if line.strip())
                else:
                    universe_cache[month] = set()
            return stock in universe_cache[month]
        mask = market_df.apply(lambda r: _in_universe(r["stock_code"], r["_universe_month"]), axis=1)
        market_df = market_df[mask].drop(columns=["_universe_month"])
        logger.info(f"[Backtest] Universe filter '{universe}': {len(market_df)} rows remaining")

    # 1. Compute factor values

    if precomputed_factor is not None:
        market_df["factor_value"] = precomputed_factor.reindex(market_df.index) if hasattr(precomputed_factor, 'reindex') else precomputed_factor
    elif expression is not None:
        # BUG-RB-READ3 (2026-06-08 Pass 2): route the
        # ``RUST_ENABLED`` check through the lock-protected
        # helper. ``run_factor_backtest`` is the public API
        # used by /api/v1/auto_backtest and smart_pipeline
        # P3.5 — a concurrent ``_record_backtest_crash`` flip
        # can desync the bare-global read from the writer.
        from qsearch.infra.rust_bridge import _is_rust_enabled, eval_factor_expression
        if _is_rust_enabled():
            market_df["factor_value"] = eval_factor_expression(market_df, expression)
        else:
            factor_func = parse_expression(expression)
            market_df["factor_value"] = _safe_apply_factor(market_df, factor_func)
    else:
        raise ValueError("必须提供 expression 或 precomputed_factor")

    # Save raw factor values for IC computation (before neutralization).
    # IC should be computed on raw values (industry standard), while group
    # formation uses neutralized values to control sector/cap risk.
    raw_factor_for_ic = market_df["factor_value"].copy()

    # 1b. Neutralize factor values (optional)
    if neutralize_industry or neutralize_cap:
        from qsearch.lib.industry import neutralize_factor
        market_df["factor_value"] = neutralize_factor(
            market_df["factor_value"],
            market_df,
            industry=neutralize_industry,
            market_cap=neutralize_cap,
        )

    # 3. Compute daily returns from close prices (T-1 close → T close)
    market_df["daily_ret"] = (
        market_df.groupby("stock_code")["close"]
        .pct_change(fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
    )
    market_df["factor_value"] = pd.to_numeric(market_df["factor_value"], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )

    # 4. Identify rebalance dates
    all_dates = sorted(market_df["trade_date"].dropna().unique())
    if not all_dates:
        return _empty_backtest_result()
    if rebalance_anchor and holding_period > 1:
        anchor_ts = pd.Timestamp(rebalance_anchor)
        if anchor_ts.tzinfo is not None:
            anchor_ts = anchor_ts.tz_localize(None)
        first_date = all_dates[0]
        if anchor_ts <= first_date:
            bdays_gap = len(pd.bdate_range(anchor_ts, first_date, inclusive="left"))
            offset = bdays_gap % holding_period
        else:
            offset = 0
        rebalance_dates = all_dates[offset::holding_period]
    else:
        rebalance_dates = all_dates[::holding_period]

    # 5. On each rebalance date, assign groups based on factor value
    #    Build a mapping: (trade_date, stock_code) -> group
    work = market_df[["trade_date", "stock_code", "factor_value", "daily_ret", "close"]].dropna(
        subset=["factor_value"]
    ).copy()

    # Determine grouping strategy: rank-based by default (aligned with WQ BRAIN)
    effective_groups = n_groups
    use_value_grouping = False
    distinct_counts = work.groupby("trade_date")["factor_value"].nunique()
    median_distinct = int(distinct_counts.median()) if len(distinct_counts) > 0 else 0

    if median_distinct < n_groups and median_distinct >= 2:
        effective_groups = median_distinct
        use_value_grouping = True
        logger.warning(
            f"Factor has only ~{median_distinct} distinct values per date, "
            f"reducing groups from {n_groups} to {effective_groups}, using value-based grouping"
        )

    def _assign_group(vals: pd.Series) -> pd.Series:
        if use_value_grouping:
            sorted_uniques = sorted(vals.dropna().unique())
            if len(sorted_uniques) < 2:
                return pd.Series(np.nan, index=vals.index)
            mapping = {v: i for i, v in enumerate(sorted_uniques)}
            return vals.map(mapping)
        try:
            ranks = vals.rank(method="first")
            return pd.cut(ranks, bins=effective_groups, labels=False)
        except ValueError:
            return pd.Series(np.nan, index=vals.index)

    # Assign groups only on rebalance dates, then forward-fill to holding period
    rebal_data = work[work["trade_date"].isin(rebalance_dates)].copy()
    rebal_data["_group"] = rebal_data.groupby("trade_date")["factor_value"].transform(_assign_group)
    rebal_data = rebal_data.dropna(subset=["_group"])
    rebal_data["_group"] = rebal_data["_group"].astype(int)

    # Build stock->group assignment that persists from rebalance to next rebalance
    # Vectorized: build a lookup DataFrame indexed by (trade_date, stock_code)
    group_lookup = rebal_data.set_index(["trade_date", "stock_code"])["_group"]

    rebalance_dates_set = sorted(set(rebal_data["trade_date"].unique()))
    if len(rebalance_dates_set) < 2:
        n_stocks = market_df["stock_code"].nunique()
        n_dates = len(market_df["trade_date"].unique())
        logger.warning(
            f"[Backtest] Insufficient data for backtest: "
            f"{len(rebalance_dates_set)} rebalance dates < 2 required "
            f"(n_stocks={n_stocks}, n_dates={n_dates}, holding_period={holding_period}). "
            f"Returning empty result."
        )
        return _empty_backtest_result()

    # Build efficient lookup: for each date, find the most recent rebalance date
    # Use side="left" so that on the rebalance date T itself, the lookup returns
    # the *previous* rebalance date. This ensures the new grouping only takes
    # effect from T+1 onward, avoiding look-ahead bias (factor computed at T close
    # → position entered at T+1 open → T+1 return is the first attributed).
    rebal_arr = np.array(rebalance_dates_set, dtype="datetime64[ns]")

    # Vectorized searchsorted instead of per-row apply
    trade_dates = work["trade_date"].values.astype("datetime64[ns]")
    indices = np.searchsorted(rebal_arr, trade_dates, side="left") - 1
    valid_mask = (indices >= 0) & (indices < len(rebal_arr))
    work = work[valid_mask].copy()
    work["_rebal_date"] = rebal_arr[indices[valid_mask]]
    work = work.dropna(subset=["daily_ret"])

    # Vectorized merge instead of per-row dict lookup
    work = work.merge(
        group_lookup.rename("_group"),
        left_on=["_rebal_date", "stock_code"],
        right_index=True,
        how="left",
    )
    work = work.dropna(subset=["_group"])
    work["_group"] = work["_group"].astype(int)

    if work["_group"].nunique() < 2:
        # BUG-R16-02 (2026-06-08): the previous form raised a hard
        # ``ValueError`` when only one effective group survived. That
        # crashed callers that expect an empty / "insufficient data"
        # result (e.g. ``scripts/run_10jqka_mining.py`` checks
        # ``result.get("_insufficient_data")``). Per CLAUDE.md rule
        # "don't silently return [] from validation" we must signal
        # insufficiency via the existing flag rather than throwing.
        logger.warning(
            "[Backtest] Only %d effective group(s) survived — "
            "returning empty result (insufficient data).",
            int(work["_group"].nunique()),
        )
        return _empty_backtest_result()

    # 6. Daily equal-weighted group returns
    daily_group_ret = (
        work.groupby(["trade_date", "_group"])["daily_ret"]
        .mean()
        .unstack(fill_value=0)
    )

    actual_groups = sorted(daily_group_ret.columns)

    # 6a. Transaction cost deduction
    cost_adjusted = False
    total_cost_drag = 0.0
    if cost_rate > 0:
        per_group_turnover = _calc_per_group_turnover(work, rebalance_dates_set, actual_groups)
        # For each group, on the first trading day after each rebalance, deduct turnover * cost_rate
        for g in actual_groups:
            if g not in per_group_turnover or per_group_turnover[g].empty:
                continue
            for rebal_date, turnover_val in per_group_turnover[g].items():
                if turnover_val <= 0:
                    continue
                cost = turnover_val * cost_rate
                # Find the first trading day AFTER rebal_date in daily_group_ret
                future_dates = daily_group_ret.index[daily_group_ret.index > rebal_date]
                if len(future_dates) > 0:
                    first_day = future_dates[0]
                    daily_group_ret.loc[first_day, g] -= cost
                    total_cost_drag += cost
        cost_adjusted = True

    top_g = actual_groups[-1]
    bot_g = actual_groups[0]

    # Direction is NEVER auto-flipped: that would be look-ahead bias because
    # the decision uses the full backtest result. Callers can request a flip
    # explicitly via `flip_direction=True` if they have an external signal
    # about the factor's sign (e.g. known negative-alpha).
    flipped = False
    if flip_direction:
        top_mean = daily_group_ret[top_g].mean()
        bot_mean = daily_group_ret[bot_g].mean()
        if bot_mean > top_mean:
            flipped = True
            top_g, bot_g = bot_g, top_g
            logger.info("Factor direction flipped by explicit request: low factor values outperform high values")

    # 7. Strategy = best-performing group (long-only, A-share)
    strategy_series = daily_group_ret[top_g].copy()
    strategy_series.name = "strategy"
    strategy_series.index = pd.to_datetime(strategy_series.index)

    # Also compute long-short for metrics (informational only)
    ls_series = daily_group_ret[top_g] - daily_group_ret[bot_g]

    # 8. Metrics
    annualize = np.sqrt(trading_days_per_year)
    strat_mean, strat_std = strategy_series.mean(), strategy_series.std()
    top_sharpe = float((strat_mean / strat_std * annualize) if strat_std > 0 else 0.0)

    ls_mean, ls_std = ls_series.mean(), ls_series.std()
    ls_sharpe = float((ls_mean / ls_std * annualize) if ls_std > 0 else 0.0)
    ls_annual = -1.0 if (1.0 + ls_mean) <= 0.0 else float((1.0 + ls_mean) ** trading_days_per_year - 1.0)

    group_means = [float(daily_group_ret[g].mean()) for g in actual_groups]
    mono = _calc_monotonicity(group_means)

    # If flipped, reverse group_means for spread calculation so spread is always positive
    spread = float(group_means[-1] - group_means[0])
    if flipped:
        spread = -spread

    # 9. IC / Rank IC / IR / IC win rate
    # Use raw (pre-neutralization) factor values for IC — industry standard.
    # Neutralization is for portfolio construction only, not IC measurement.
    # Primary IC metric is Rank IC (Spearman) — more robust to outliers,
    # consistent with industry convention (Barra, etc.).
    work_ic = work.copy()
    work_ic["factor_value"] = raw_factor_for_ic.reindex(work_ic.index)
    pearson_ic_series, rank_ic_series = _calc_ic_series(work_ic, holding_period, delay)
    # Main IC metrics use Rank IC (Spearman)
    ic_mean = float(rank_ic_series.mean()) if len(rank_ic_series) > 0 else 0.0
    ic_std = float(rank_ic_series.std()) if len(rank_ic_series) > 0 else 0.0
    ic_ir = float(ic_mean / ic_std) if ic_std > 0 else 0.0
    ic_win_rate = float((rank_ic_series > 0).sum() / len(rank_ic_series)) if len(rank_ic_series) > 0 else 0.0
    rank_ic_mean = ic_mean  # same as ic_mean now (both Spearman)

    # 10. Turnover rate (daily, WQ BRAIN-aligned)
    turnover = _calc_turnover(work, top_g, rebalance_dates_set, holding_period)

    group_ret_summary = {}
    for g in actual_groups:
        s = daily_group_ret[g]
        std = s.std()
        group_ret_summary[int(g)] = {
            "group": f"G{int(g)+1}",
            "mean_return": float(s.mean()),
            "annual_return": -1.0 if (1.0 + s.mean()) <= 0.0 else float((1.0 + s.mean()) ** trading_days_per_year - 1.0),
            "sharpe": float((s.mean() / std * annualize) if std > 0 else 0.0),
            "max_drawdown": float(_calc_max_drawdown(s)),
        }

    # 11. Stock factor data — extract latest rebalance factor values + period returns
    stock_factor_data = None
    if len(rebalance_dates_set) > 0:
        last_rebal = rebalance_dates_set[-1]
        last_rebal_data = rebal_data[rebal_data["trade_date"] == last_rebal].copy()
        if not last_rebal_data.empty:
            # Percentile rank: high rank = stronger signal (direction-aware)
            last_rebal_data["factor_rank"] = last_rebal_data["factor_value"].rank(
                ascending=(not flipped), pct=True
            )
            # Per-stock cumulative return over the backtest period (vectorized)
            period_ret_by_stock = (
                work.groupby("stock_code")["daily_ret"]
                .agg(lambda s: float((1 + s).prod() - 1))
            )
            sorted_data = last_rebal_data.sort_values("factor_rank", ascending=False)
            sorted_data["period_return"] = sorted_data["stock_code"].map(period_ret_by_stock).fillna(0.0)
            sorted_data["group"] = sorted_data["_group"].astype(int)
            sorted_data["group_label"] = (sorted_data["group"] + 1).apply("G{}".format)
            stocks_list = sorted_data[[
                "stock_code", "factor_value", "factor_rank", "group", "group_label", "period_return"
            ]].to_dict("records")
            stock_factor_data = {
                "rebalance_date": str(last_rebal.date()) if hasattr(last_rebal, 'date') else str(last_rebal)[:10],
                "flipped": flipped,
                "total_stock_count": len(last_rebal_data),
                "stocks": stocks_list,
            }

    # 12. WorldQuant Fitness (approx, based on group backtest metrics)
    wq_fitness = 0.0
    if ls_sharpe != 0 and turnover > 0:
        effective_turnover = max(turnover, 0.125)
        wq_fitness = float(ls_sharpe * np.sqrt(abs(ls_annual) / effective_turnover))

    wq_brain: dict = {}

    return {
        "strategy_returns": strategy_series,
        "ls_returns": ls_series,  # kept for backward compat
        "group_returns": group_ret_summary,
        "long_short_sharpe": ls_sharpe,
        "long_short_annual": ls_annual,
        "top_group_sharpe": top_sharpe,
        "monotonicity_score": float(mono),
        "spread": spread,
        "flipped": flipped,
        "ic_mean": ic_mean,
        "rank_ic_mean": rank_ic_mean,
        "ic_ir": ic_ir,
        "ic_win_rate": ic_win_rate,
        "turnover": turnover,
        "wq_fitness": round(wq_fitness, 4),
        "wq_brain": wq_brain,
        "cost_adjusted": cost_adjusted,
        "cost_rate": cost_rate,
        "total_cost_drag": round(total_cost_drag, 6),
        "_factor_df": work[["trade_date", "stock_code", "factor_value", "daily_ret"]].copy(),
        "_stock_factor_data": stock_factor_data,
    }


def _safe_apply_factor(df: pd.DataFrame, factor_func) -> pd.Series:
    """Apply factor function to a DataFrame, returning NaN on error."""
    try:
        result = factor_func(df)
        if isinstance(result, pd.Series):
            result.index = df.index
        return result
    except Exception as e:
        logger.warning(f"Factor computation failed: {e}")
        return pd.Series(np.nan, index=df.index)


def _calc_max_drawdown(returns: pd.Series) -> float:
    """Calculate max drawdown from a return series."""
    cumulative = (1 + returns).cumprod()
    peak = cumulative.cummax()
    safe_peak = peak.where(peak > 0.0, np.nan)
    drawdown = (cumulative - peak) / safe_peak
    return float(drawdown.min()) if not drawdown.dropna().empty else 0.0


def _calc_ic_series(
    work: pd.DataFrame, holding_period: int, delay: int = 0
) -> tuple:
    """Calculate per-period IC and Rank IC series.

    IC = Pearson correlation between factor value and forward N-day return
    Rank IC = Spearman rank correlation (more robust to outliers)

    Cloud-aligned mode (delay=1):
      Factor at T close → trade at T+delay close (T+1) → return T+1→T+delay+1 (T+1→T+2).
      This prevents look-ahead bias: the factor cannot "see" the overnight gap.

    Legacy mode (delay=0):
      Factor at T close → forward return T→T+holding_period.
      No gap between factor observation and trade execution.

    Returns (ic_series, rank_ic_series) as pd.Series indexed by date.
    """
    work = work.copy()
    work = work.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    all_dates = sorted(work["trade_date"].unique())

    if delay > 0:
        # Cloud-aligned: buy at T+delay close, sell at T+delay+1 close
        # date_buy_map:  T → T+delay   (the close we buy at)
        # date_sell_map: T → T+delay+1 (the close we sell at)
        date_buy_map = {all_dates[i]: all_dates[i + delay]
                        for i in range(len(all_dates) - delay)}
        date_sell_map = {all_dates[i]: all_dates[i + delay + 1]
                         for i in range(len(all_dates) - delay - 1)}

        work["_buy_date"] = work["trade_date"].map(date_buy_map)
        work["_sell_date"] = work["trade_date"].map(date_sell_map)

        buy_close = work[["trade_date", "stock_code", "close"]].rename(
            columns={"trade_date": "_buy_date", "close": "_buy_close"})
        sell_close = work[["trade_date", "stock_code", "close"]].rename(
            columns={"trade_date": "_sell_date", "close": "_sell_close"})

        work = work.merge(buy_close, on=["_buy_date", "stock_code"], how="left")
        work = work.merge(sell_close, on=["_sell_date", "stock_code"], how="left")
        work["fwd_ret"] = np.where(
            work["_buy_close"] > 0,
            work["_sell_close"] / work["_buy_close"] - 1,
            np.nan)
        work.drop(columns=["_buy_date", "_sell_date", "_buy_close", "_sell_close"], inplace=True)
    else:
        # Legacy: factor at T → forward return to T+holding_period
        date_fwd_map = {all_dates[i]: all_dates[i + holding_period]
                        for i in range(len(all_dates) - holding_period)}

        work["_fwd_date"] = work["trade_date"].map(date_fwd_map)
        future_close = work[["trade_date", "stock_code", "close"]].rename(
            columns={"trade_date": "_fwd_date", "close": "_fwd_close"})
        work = work.merge(future_close, on=["_fwd_date", "stock_code"], how="left")
        work["fwd_ret"] = np.where(
            work["close"] > 0, work["_fwd_close"] / work["close"] - 1, np.nan)
        work.drop(columns=["_fwd_date", "_fwd_close"], inplace=True)

    valid = work.dropna(subset=["factor_value", "fwd_ret"])
    if valid.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    def _pearson(g):
        fv = g["factor_value"].to_numpy(dtype=float)
        fr = g["fwd_ret"].to_numpy(dtype=float)
        fin = np.isfinite(fv) & np.isfinite(fr)
        fv, fr = fv[fin], fr[fin]
        if len(fv) < 10 or np.std(fv) <= 1e-12 or np.std(fr) <= 1e-12:
            return np.nan
        corr = float(np.corrcoef(fv, fr)[0, 1])
        return corr if np.isfinite(corr) else np.nan

    def _spearman(g):
        fv = g["factor_value"].to_numpy(dtype=float)
        fr = g["fwd_ret"].to_numpy(dtype=float)
        fin = np.isfinite(fv) & np.isfinite(fr)
        fv, fr = fv[fin], fr[fin]
        if len(fv) < 10 or np.std(fv) <= 1e-12 or np.std(fr) <= 1e-12:
            return np.nan
        corr, _ = sp_stats.spearmanr(fv, fr)
        return float(corr) if np.isfinite(corr) else 0.0

    ic_series = valid.groupby("trade_date")[["factor_value", "fwd_ret"]].apply(_pearson).dropna()
    rank_ic_series = valid.groupby("trade_date")[["factor_value", "fwd_ret"]].apply(_spearman).dropna()
    return ic_series, rank_ic_series


def _calc_turnover(
    work: pd.DataFrame, top_group: int, rebalance_dates: list,
    holding_period: int = 1,
) -> float:
    """Calculate average daily turnover for the top group (WQ BRAIN-aligned).

    Per-rebalance turnover = (entering + exiting) / avg_portfolio_size.
    Daily turnover = per_rebalance / holding_period.
    """
    if len(rebalance_dates) < 2:
        return 0.0

    top_holdings = {}
    for d in rebalance_dates:
        day_data = work[(work["_rebal_date"] == d) & (work["_group"] == top_group)]
        top_holdings[d] = set(day_data["stock_code"].unique())

    turnovers = []
    sorted_dates = sorted(top_holdings.keys())
    for i in range(1, len(sorted_dates)):
        prev = top_holdings[sorted_dates[i - 1]]
        curr = top_holdings[sorted_dates[i]]
        avg_size = (len(prev) + len(curr)) / 2
        if avg_size == 0:
            continue
        entering = len(curr - prev)
        exiting = len(prev - curr)
        turnovers.append((entering + exiting) / avg_size)

    per_rebal = float(np.mean(turnovers)) if turnovers else 0.0
    return per_rebal / holding_period


def _calc_monotonicity(group_means: list[float]) -> float:
    """Spearman rank correlation between group index and mean return."""
    if len(group_means) < 3:
        return 0.0
    arr = np.asarray(group_means, dtype=float)
    if not np.all(np.isfinite(arr)) or np.ptp(arr) == 0.0:
        return 0.0
    ranks = list(range(len(group_means)))
    corr, _ = sp_stats.spearmanr(ranks, arr)
    return abs(corr) if not np.isnan(corr) else 0.0


def _calc_per_group_turnover(
    work: pd.DataFrame,
    rebalance_dates: list,
    n_groups: int | list[int],
) -> dict[int, pd.Series]:
    """Calculate turnover per group on each rebalance date.

    Returns:
        Dict mapping group_id -> Series indexed by rebalance_date with turnover values.
    """
    group_ids = list(range(n_groups)) if isinstance(n_groups, int) else list(n_groups)
    # Build holdings per (rebal_date, group)
    holdings: dict[tuple, set] = {}
    for d in rebalance_dates:
        for g in group_ids:
            day_data = work[(work["_rebal_date"] == d) & (work["_group"] == g)]
            holdings[(d, g)] = set(day_data["stock_code"].unique())

    sorted_dates = sorted(set(d for d, _ in holdings))
    result = {}
    for g in group_ids:
        turnovers = {}
        for i in range(1, len(sorted_dates)):
            prev = holdings.get((sorted_dates[i - 1], g), set())
            curr = holdings.get((sorted_dates[i], g), set())
            if len(prev) == 0 and len(curr) == 0:
                turnovers[sorted_dates[i]] = 0.0
                continue
            union = prev | curr
            changed = len(prev.symmetric_difference(curr))
            turnovers[sorted_dates[i]] = changed / len(union) if len(union) > 0 else 0.0
        result[g] = pd.Series(turnovers, dtype=float)
    return result
