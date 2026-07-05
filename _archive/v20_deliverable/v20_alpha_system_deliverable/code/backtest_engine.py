"""
V20+ Alpha System — Backtest Engine

Computes factor values from parsed expressions, runs weekly rebalancing,
and evaluates factor IC (information coefficient) and portfolio returns.
"""

import sys, os, time, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from scipy.stats import spearmanr

from config import (
    QSEARCH_DIR, CACHE_DIR, TEST_START,
    N_PICKS, DIR_ORDER, DIR_NAMES, IC_MIN_SAMPLES, USE_CACHE,
)
from factor_definitions import FACTORS, get_factor_names


def compute_factor_values(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all factor values for every stock-day.

    Parses each factor expression into a callable using qsearch's expression parser,
    evaluates it on the DataFrame, and returns a MultiIndex DataFrame.

    Returns:
        DataFrame with (trade_date, stock_code) index and factor-name columns.
    """
    sys.path.insert(0, QSEARCH_DIR)
    from qsearch.lib.expression import parse_expression

    all_factors = {}
    n_ok = 0
    n_fail = 0

    for name, expr, _dir, _desc, _ref in FACTORS:
        cache_path = os.path.join(CACHE_DIR, f"{name}.parquet")

        # Try loading from cache
        if USE_CACHE and os.path.exists(cache_path):
            try:
                fdf = pd.read_parquet(cache_path)
                fdf = fdf.set_index(["trade_date", "stock_code"])["value"]
                all_factors[name] = fdf
                n_ok += 1
                continue
            except Exception:
                pass

        # Compute fresh
        try:
            fn = parse_expression(expr)
            values = fn(df)
            if values is None:
                n_fail += 1
                continue

            if isinstance(values, pd.Series) and isinstance(values.index, pd.MultiIndex):
                ser = values
            else:
                ser = pd.Series(values.values, index=pd.MultiIndex.from_frame(df[["trade_date", "stock_code"]]))
            ser = ser.dropna()
            all_factors[name] = ser

            # Save to cache
            out = pd.DataFrame({"value": ser.values}, index=ser.index).reset_index()
            out.to_parquet(cache_path, index=False)
            n_ok += 1
        except Exception as e:
            n_fail += 1

    result = pd.DataFrame(all_factors)
    print(f"  Factor matrix: {result.shape} ({n_ok}/{len(FACTORS)} factors OK, {n_fail} failed)")
    return result


def find_rebalance_dates(factor_df: pd.DataFrame) -> list:
    """Select weekly rebalance dates (prefer Thu/Fri each ISO week)."""
    all_dates = sorted(factor_df.index.get_level_values("trade_date").unique())
    week_map = {}
    for d in all_dates:
        if d < pd.Timestamp(TEST_START):
            continue
        wk = d.isocalendar().week
        yr = d.isocalendar().year
        key = (yr, wk)
        if key not in week_map or d.weekday() in [3, 4]:  # prefer Thu(3) / Fri(4)
            week_map[key] = d
        elif d > week_map[key]:
            week_map[key] = d
    return sorted(week_map.values())


def compute_weekly(rebalance_dates: list, factor_df: pd.DataFrame,
                   fwd_ret_df: pd.DataFrame) -> pd.DataFrame:
    """Run weekly backtest: IC analysis + top-N portfolio simulation.

    For each rebalance date:
      1. Get factor values for all stocks on that date
      2. Get forward 5-day returns, convert from % to decimal, clip extremes
      3. Compute per-factor Spearman rank IC vs forward returns
      4. Compute direction-level composite IC
      5. Build z-score composite score → select top N stocks
      6. Record portfolio return (equal-weighted mean of top N)
    """
    from data_loader import scale_and_clip_fwd_ret

    weeks = []
    all_fwd_dates = sorted(fwd_ret_df["trade_date"].unique())

    for rdate in rebalance_dates:
        if rdate not in factor_df.index.get_level_values("trade_date"):
            continue

        xs = factor_df.xs(rdate, level="trade_date")
        if len(xs) < 20:
            continue

        # Get forward returns for this date (with one-date fallback)
        fwd = fwd_ret_df[fwd_ret_df["trade_date"] == rdate]
        if fwd.empty:
            idx = all_fwd_dates.index(rdate) if rdate in all_fwd_dates else -1
            if 0 <= idx + 1 < len(all_fwd_dates):
                fwd = fwd_ret_df[fwd_ret_df["trade_date"] == all_fwd_dates[idx + 1]]
            if fwd.empty:
                continue

        ret_raw = fwd.set_index("stock_code")["fwd_ret"]
        ret_map = scale_and_clip_fwd_ret(ret_raw)

        common = xs.index.intersection(ret_map.index)
        if len(common) < 10:
            continue

        xs = xs.loc[common]
        rets = ret_map.loc[common]

        # ── Per-factor Rank IC ──
        ics = {}
        for col in xs.columns:
            vals = xs[col].dropna()
            if len(vals) < IC_MIN_SAMPLES:
                continue
            common2 = vals.index.intersection(rets.index)
            if len(common2) < IC_MIN_SAMPLES:
                continue
            rho, _ = spearmanr(vals.loc[common2], rets.loc[common2])
            ics[col] = rho

        # ── Direction composite IC ──
        dir_ics = {}
        for pfx in DIR_ORDER:
            dcols = [c for c in ics if c.startswith(pfx)]
            if dcols:
                dir_ics[pfx] = np.nanmean([ics[c] for c in dcols])

        overall_ic = np.nanmean(list(ics.values())) if ics else 0

        # ── Z-score composite selection ──
        zs = pd.DataFrame(index=xs.index)
        for col in xs.columns:
            vals = xs[col]
            zs[col] = (vals - vals.mean()) / (vals.std() + 1e-10)

        dir_scores = {}
        for pfx in DIR_ORDER:
            dcols = [c for c in zs.columns if c.startswith(pfx)]
            if dcols:
                dir_scores[pfx] = zs[dcols].mean(axis=1)
        dir_df = pd.DataFrame(dir_scores)
        composite = dir_df.mean(axis=1)

        top = composite.nlargest(N_PICKS)
        port_ret = rets.loc[top.index].mean()
        median_ret = rets.loc[top.index].median()
        win_rate = (rets.loc[top.index] > 0).mean()
        bm_ret = rets.mean()  # Equal-weight CSI500 benchmark

        weeks.append({
            "date": rdate,
            "factor_ic_mean": overall_ic,
            "factor_ic_std": np.std(list(ics.values())),
            "n_factors": len(ics),
            **{f"ic_{p}": dir_ics.get(p, np.nan) for p in DIR_ORDER},
            "port_ret": port_ret,       # Decimal (0.01 = 1%)
            "med_ret": median_ret,
            "bm_ret": bm_ret,
            "excess": port_ret - bm_ret,
            "win_rate": win_rate,
            "n_stocks": len(common),
        })

    return pd.DataFrame(weeks)


def compute_factor_ic_ranking(weekly: pd.DataFrame, factor_df: pd.DataFrame,
                               fwd_ret_df: pd.DataFrame) -> list:
    """Compute per-factor IC across all weeks and return sorted ranking."""
    from data_loader import scale_and_clip_fwd_ret

    all_factor_ics = {col: [] for col in factor_df.columns}
    all_fwd_dates = sorted(fwd_ret_df["trade_date"].unique())

    for _, r in weekly.iterrows():
        date = r["date"]
        if date not in factor_df.index.get_level_values("trade_date"):
            continue
        xs = factor_df.xs(date, level="trade_date")
        fwd = fwd_ret_df[fwd_ret_df["trade_date"] == date]
        if fwd.empty:
            continue
        ret_map = scale_and_clip_fwd_ret(fwd.set_index("stock_code")["fwd_ret"])

        for col in factor_df.columns:
            vals = xs[col].dropna()
            common = vals.index.intersection(ret_map.index)
            if len(common) >= IC_MIN_SAMPLES:
                rho, _ = spearmanr(vals.loc[common], ret_map.loc[common])
                all_factor_ics[col].append(rho)

    ranking = [(col, np.mean(ics), np.std(ics),
                np.mean([1 for v in ics if v > 0]), len(ics))
               for col, ics in all_factor_ics.items() if len(ics) >= 3]
    ranking.sort(key=lambda x: x[1] or 0, reverse=True)
    return ranking


def compute_summary_stats(weekly: pd.DataFrame) -> dict:
    """Compute overall performance summary from weekly results."""
    valid = weekly.dropna(subset=["port_ret"])
    if len(valid) == 0:
        return {}

    avg_ret = valid["port_ret"].mean()
    avg_bm = valid["bm_ret"].mean()
    avg_excess = valid["excess"].mean()
    avg_wr = valid["win_rate"].mean()
    cum_ret = (1 + valid["port_ret"]).prod() - 1
    cum_bm = (1 + valid["bm_ret"]).prod() - 1

    ret_std = valid["port_ret"].std()
    excess_std = valid["excess"].std()
    sharpe = avg_ret / ret_std * np.sqrt(52) if ret_std > 0 else 0
    info_r = avg_excess / excess_std * np.sqrt(52) if excess_std > 0 else 0

    return {
        "n_weeks": len(valid),
        "avg_ret": avg_ret,
        "avg_bm": avg_bm,
        "avg_excess": avg_excess,
        "win_rate": avg_wr,
        "cum_ret": cum_ret,
        "cum_bm": cum_bm,
        "sharpe": sharpe,
        "info_ratio": info_r,
        "positive_weeks": int((valid["port_ret"] > 0).sum()),
        "start_date": str(valid["date"].min().date()),
        "end_date": str(valid["date"].max().date()),
    }
