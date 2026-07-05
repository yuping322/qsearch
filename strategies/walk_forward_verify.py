#!/usr/bin/env python3
"""
Walk-Forward Validation for QSearch Strategies
===============================================
Tests strategy robustness by training on past data,
testing on future data, and rolling forward.

Usage:
    python strategies/walk_forward_verify.py --strategy resonance --pool csi1000
    python strategies/walk_forward_verify.py --strategy lhb --n_splits 4
    python strategies/walk_forward_verify.py --strategy resonance --pool csi1000 --n_splits 4 --verbose
"""

import sys
import os
import warnings
import json
import time
from itertools import product
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import glob as _glob
import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(ROOT, "output", "walk_forward")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Factor expressions ───────────────────────────────
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


# ═══════════════════════════════════════════════════════
#  Data Loading
# ═══════════════════════════════════════════════════════

def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end, universe_date=start)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            avail = [c for c in ["buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount"]
                     if c in mf.columns]
            df = df.merge(mf[["stock_code", "trade_date"] + avail],
                          on=["stock_code", "trade_date"], how="left")
    except Exception:
        pass
    return df


def load_lhb_data(start="2020-01-01", end="2025-12-31"):
    path = os.path.join(ROOT, "data/tushare/lhb_detail/lhb_detail_full.parquet")
    if not os.path.exists(path):
        print("  LHB data not found", flush=True)
        return None
    lhb = pd.read_parquet(path)
    lhb["dt"] = pd.to_datetime(lhb["上榜日"])
    lhb = lhb[(lhb["dt"] >= start) & (lhb["dt"] <= end)].copy()

    def mc(c):
        n = int(c)
        if (600000 <= n <= 609999) or (601000 <= n <= 605999) or \
           (688000 <= n <= 689999) or (603000 <= n <= 603999):
            return f"sh.{c}"
        return f"sz.{c}"
    lhb["sc"] = lhb["代码"].apply(mc)

    stk_dir = os.path.join(ROOT, "data/stocks")
    files = sorted(_glob.glob(os.path.join(stk_dir, "*.parquet")))
    dfs = []
    for f in files:
        sc = os.path.basename(f).replace("_", ".").replace(".parquet", "")
        try:
            dfs.append(pd.read_parquet(f, columns=["stock_code", "trade_date", "close", "open"]))
        except Exception:
            pass
    if not dfs:
        return None
    ohlcv = pd.concat(dfs, ignore_index=True)
    ohlcv["dt"] = pd.to_datetime(ohlcv["trade_date"])
    ohlcv = ohlcv[(ohlcv["dt"] >= start) & (ohlcv["dt"] <= end)].copy()
    ohlcv = ohlcv.sort_values(["stock_code", "dt"]).reset_index(drop=True)
    for fwd in [1, 5]:
        ohlcv[f"fwd{fwd}_t1"] = ohlcv.groupby("stock_code")["close"].transform(
            lambda x, f=fwd: x.shift(-1 - f) / x.shift(-1) - 1)

    return {"lhb": lhb, "ohlcv": ohlcv}


# ═══════════════════════════════════════════════════════
#  Resonance Strategy (F7+F15)
# ═══════════════════════════════════════════════════════

def compute_resonance_signal(df):
    F7 = cf(df, F7_EXPR)
    F15 = cf(df, F15_EXPR)
    df["F7"] = np.asarray(F7, dtype=float)
    df["F15"] = np.asarray(F15, dtype=float)
    df["SCORE"] = np.where(
        (df["F7"] > 0) & (df["F15"] > 0),
        (df["F7"] + df["F15"]) / 2,
        -999.0
    )
    return df


def resonance_backtest(df, dates, holding=5, top_n=10, cost=0.0015):
    rb_dates = dates[::holding]
    trades = []
    daily_rets = []
    daily_nav_vals = [1.0]
    daily_bm_vals = [1.0]
    daily_dates_list = [dates[0]]

    for i, rb in enumerate(rb_dates):
        if i + 1 >= len(rb_dates):
            break
        nxt = rb_dates[i + 1]

        rb_slice = df[df["trade_date"] == rb].dropna(subset=["SCORE"]).copy()
        if len(rb_slice) < top_n:
            _fill_cash(daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list,
                       df, dates, rb, nxt)
            continue

        vals = rb_slice["SCORE"].values
        idx = np.argsort(-vals)[:top_n]
        selected = rb_slice.iloc[idx].dropna(subset=["close"])
        codes_sel = selected["stock_code"].unique().tolist()

        if len(codes_sel) < min(top_n, 3):
            _fill_cash(daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list,
                       df, dates, rb, nxt)
            continue

        hold_dates = [d for d in dates if rb < d <= nxt]
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct):
                    continue
                day_rets.append(float(pct) / 100)
            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav_vals.append(daily_nav_vals[-1] * (1 + port_ret))
            bm_ret = pd.to_numeric(hd_slice["pct_change"], errors="coerce").mean() / 100
            daily_bm_vals.append(daily_bm_vals[-1] * (1 + bm_ret) if pd.notna(bm_ret) else daily_bm_vals[-1])
            daily_dates_list.append(hd)

        period_rets = []
        for sc in codes_sel:
            entry_c = selected[selected["stock_code"] == sc]["close"].values
            if len(entry_c) == 0 or np.isnan(entry_c[0]) or entry_c[0] == 0:
                continue
            ex_rows = df[(df["stock_code"] == sc) & (df["trade_date"] > rb) & (df["trade_date"] <= nxt)]
            if len(ex_rows) == 0:
                continue
            exit_c = ex_rows["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append(exit_c / entry_c[0] - 1 - cost * 2)

        if period_rets:
            avg_ret = float(np.mean(period_rets))
            trades.append({
                "entry_date": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit_date": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n_stocks": len(period_rets),
                "avg_ret": round(avg_ret, 6),
            })

    return _compute_metrics(trades, daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list)


def _fill_cash(daily_rets, nav_vals, bm_vals, dates_list, df, dates, rb, nxt):
    hold_dates = [d for d in dates if rb < d <= nxt]
    for hd in hold_dates:
        daily_rets.append(0.0)
        nav_vals.append(nav_vals[-1])
        hd_slice = df[df["trade_date"] == hd]
        bm_ret = pd.to_numeric(hd_slice["pct_change"], errors="coerce").mean() / 100
        bm_vals.append(bm_vals[-1] * (1 + bm_ret) if pd.notna(bm_ret) else bm_vals[-1])
        dates_list.append(hd)


# ═══════════════════════════════════════════════════════
#  LHB Strategy
# ═══════════════════════════════════════════════════════

BEST_REASONS = [
    "日收盘价格涨幅偏离值达到7%的前三只证券",
    "连续三个交易日内，涨幅偏离值累计达到20%的证券",
    "非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计",
    "日涨幅偏离值达到7%的前五只证券",
]


def lhb_backtest(lhb_data, dates, top_n=3, min_ratio=10, entry_mode="close"):
    lhb = lhb_data["lhb"]
    ohlcv = lhb_data["ohlcv"]

    buy = lhb[lhb["龙虎榜净买额"] > 0].copy()
    is_best = buy["上榜原因"].isin(BEST_REASONS)
    is_high_pct = buy["净买额占总成交比"].fillna(0) > min_ratio
    buy = buy[is_best & is_high_pct].copy()
    buy = buy.sort_values("净买额占总成交比", ascending=False)

    merged = buy.merge(
        ohlcv[["stock_code", "dt", "fwd5_t1"]],
        left_on=["sc", "dt"], right_on=["stock_code", "dt"], how="left"
    )

    step_dates = sorted(merged["dt"].unique())[::5]
    trades = []
    daily_rets = []
    daily_nav_vals = [1.0]
    daily_bm_vals = [1.0]
    daily_dates_list = []

    for d in step_dates:
        grp = merged[merged["dt"] == d].sort_values("净买额占总成交比", ascending=False)
        picks = grp.head(top_n).dropna(subset=["fwd5_t1"])
        if len(picks) == 0:
            continue

        avg_ret = picks["fwd5_t1"].mean()
        trades.append({
            "entry_date": str(d.date()) if hasattr(d, "date") else str(d),
            "n_stocks": len(picks),
            "avg_ret": round(avg_ret, 6),
        })
        daily_rets.append(avg_ret)
        daily_nav_vals.append(daily_nav_vals[-1] * (1 + avg_ret))
        daily_bm_vals.append(daily_bm_vals[-1])
        daily_dates_list.append(d)

    return _compute_metrics(trades, daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list)


# ═══════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════

def _compute_metrics(trades, daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list):
    if len(trades) == 0:
        return {"n_trades": 0, "win_rate": 0.0, "daily_sharpe": 0.0,
                "ann_return": 0.0, "total_return": 0.0, "max_dd": 0.0,
                "avg_trade_ret": 0.0, "profit_ratio": 0.0,
                "trades": [], "nav": {"nav": [], "benchmark": [], "dates": []}}

    trade_rets = np.array([t["avg_ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav_vals)
    bm_arr = np.array(daily_bm_vals)

    wins = trade_rets > 0

    metrics = {
        "n_trades": len(trade_rets),
        "n_wins": int(wins.sum()),
        "n_losses": int((~wins).sum()),
        "win_rate": round(float(wins.mean()), 4),
        "avg_trade_ret": round(float(trade_rets.mean()), 6),
        "avg_win": round(float(trade_rets[wins].mean()), 6) if wins.sum() > 0 else 0,
        "avg_loss": round(float(trade_rets[~wins].mean()), 6) if (~wins).sum() > 0 else 0,
        "profit_ratio": round(abs(trade_rets[wins].mean() / trade_rets[~wins].mean()), 4)
            if wins.sum() > 0 and (~wins).sum() > 0 else 999,
        "total_return": round(float(nav_arr[-1] - 1), 4),
        "ann_return": round(float((1 + daily_arr.mean()) ** 252 - 1), 4),
        "daily_sharpe": round(daily_arr.mean() / max(daily_arr.std(), 1e-10) * np.sqrt(252), 4),
        "max_dd": round(float(((nav_arr / np.maximum.accumulate(nav_arr)) - 1).min()), 6),
        "benchmark_nav": round(float(bm_arr[-1]), 4),
        "bm_total_return": round(float(bm_arr[-1] - 1), 4),
    }

    return {
        "metrics": metrics,
        "trades": trades,
        "nav": {
            "dates": [str(d.date()) if hasattr(d, "date") else str(d) for d in daily_dates_list],
            "nav": [round(float(x), 6) for x in nav_arr],
            "benchmark": [round(float(x), 6) for x in bm_arr],
        },
    }


def apply_slippage(result, slippage_bps=20):
    m = result["metrics"].copy()
    slippage = slippage_bps / 10000
    m["avg_trade_ret"] = round(m["avg_trade_ret"] - slippage, 6)
    m["ann_return"] = round(m["ann_return"] - slippage * 252, 4)
    m["win_rate"] = max(0.0, m["win_rate"])
    trades = []
    for t in result["trades"]:
        t2 = t.copy()
        t2["avg_ret"] = round(t["avg_ret"] - slippage, 6)
        trades.append(t2)
    return {"metrics": m, "trades": trades}


# ═══════════════════════════════════════════════════════
#  Date Window Utilities
# ═══════════════════════════════════════════════════════

def parse_date(d):
    if isinstance(d, str):
        return pd.Timestamp(d)
    return pd.Timestamp(d)


def create_windows_from_dates(all_dates, n_splits=4, train_years=2, test_years=1):
    dates_sorted = sorted(pd.Timestamp(d) for d in all_dates)
    total_years = train_years + test_years
    total_days = total_years * 252
    step_days = test_years * 252

    if len(dates_sorted) < total_days:
        n_splits = max(1, len(dates_sorted) // step_days - 1)

    windows = []
    for i in range(n_splits):
        train_end_idx = len(dates_sorted) - (n_splits - i) * step_days
        train_start_idx = train_end_idx - train_years * 252
        test_end_idx = train_end_idx + step_days

        if train_start_idx < 0 or test_end_idx > len(dates_sorted):
            continue

        windows.append((
            dates_sorted[train_start_idx],
            dates_sorted[min(train_end_idx - 1, len(dates_sorted) - 1)],
            dates_sorted[train_end_idx],
            dates_sorted[min(test_end_idx - 1, len(dates_sorted) - 1)],
        ))
    return windows


def create_windows_from_years(train_years=2, test_years=1, n_splits=4,
                              overall_start="2020-01-01", overall_end="2025-12-31"):
    start_dt = pd.Timestamp(overall_start)
    end_dt = pd.Timestamp(overall_end)
    step_days = int(test_years * 252)
    train_days = int(train_years * 252)
    windows = []
    cur = start_dt
    for _ in range(n_splits):
        train_end = cur + pd.Timedelta(days=train_days)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.Timedelta(days=step_days - 1)
        if test_end > end_dt:
            break
        windows.append((cur, train_end, test_start, test_end))
        cur += pd.Timedelta(days=step_days)
    return windows


# ═══════════════════════════════════════════════════════
#  Walk-Forward Validation
# ═══════════════════════════════════════════════════════

class WalkForwardValidator:
    """Walk-forward validation framework."""

    def __init__(self, strategy_name="resonance", pool="csi1000", verbose=False):
        self.strategy_name = strategy_name
        self.pool = pool
        self.verbose = verbose
        self._data_cache = {}

    def get_strategy_func(self):
        if self.strategy_name == "resonance":
            return self._run_resonance
        elif self.strategy_name == "lhb":
            return self._run_lhb
        raise ValueError(f"Unknown strategy: {self.strategy_name}")

    def get_default_param_grid(self):
        if self.strategy_name == "resonance":
            return {
                "top_n": [5, 10, 15],
                "holding": [5, 10],
                "pool": [self.pool],
            }
        elif self.strategy_name == "lhb":
            return {
                "top_n": [1, 3, 5],
                "min_ratio": [10, 15, 20],
                "entry_mode": ["close", "open", "open_filtered"],
            }
        return {}

    def _run_resonance(self, params):
        pool = params.get("pool", self.pool)
        start = params["start"]
        end = params["end"]
        top_n = params["top_n"]
        holding = params["holding"]

        cache_key = (pool, str(start), str(end))
        if cache_key not in self._data_cache:
            df = load_data(pool, str(start), str(end))
            if df is None or len(df) == 0:
                return None
            df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
            has_mf = any(c in df.columns for c in ["buy_lg_vol", "buy_lg_amount"])
            if not has_mf:
                return None
            df = compute_resonance_signal(df)
            dates = sorted(df["trade_date"].unique())
            self._data_cache[cache_key] = (df, dates)
        else:
            df, dates = self._data_cache[cache_key]

        result = resonance_backtest(df, dates, holding=holding, top_n=top_n)
        return {
            **result,
            "dates": (str(start), str(end)),
            "params": params,
        }

    def _run_lhb(self, params):
        start = params["start"]
        end = params["end"]
        top_n = params["top_n"]
        min_ratio = params["min_ratio"]

        cache_key = ("lhb", str(start), str(end))
        if cache_key not in self._data_cache:
            data = load_lhb_data(str(start), str(end))
            if data is None:
                return None
            self._data_cache[cache_key] = data
        else:
            data = self._data_cache[cache_key]

        result = lhb_backtest(data, None, top_n=top_n, min_ratio=min_ratio)
        return {
            **result,
            "dates": (str(start), str(end)),
            "params": params,
        }

    def grid_search(self, param_grid, start, end):
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combinations = list(product(*values))

        if self.verbose:
            print(f"  Grid search: {len(combinations)} combos", flush=True)

        best_metric = -999
        best_params = None
        best_result = None
        results = []

        for combo in combinations:
            params = dict(zip(keys, combo))
            params["start"] = start
            params["end"] = end

            result = self.get_strategy_func()(params)
            if result is None or result["metrics"]["n_trades"] < 5:
                continue

            sharpe = result["metrics"]["daily_sharpe"]
            wr = result["metrics"]["win_rate"]
            score = sharpe * 0.6 + wr * 0.4

            results.append({"params": params, "score": score, "sharpe": sharpe, "win_rate": wr})

            if score > best_metric:
                best_metric = score
                best_params = {k: v for k, v in params.items() if k not in ("start", "end")}
                best_result = result

        if self.verbose and results:
            results.sort(key=lambda x: -x["score"])
            print(f"  Top 3: {results[:3]}", flush=True)

        return best_params, best_result

    def validate(self, param_grid=None, n_splits=4, train_years=2, test_years=1,
                 overall_start="2021-01-01", overall_end="2025-12-31"):
        if param_grid is None:
            param_grid = self.get_default_param_grid()

        all_windows = create_windows_from_years(
            train_years=train_years, test_years=test_years,
            n_splits=n_splits,
            overall_start=overall_start, overall_end=overall_end
        )

        if len(all_windows) == 0:
            print("Error: no windows generated", flush=True)
            return None

        print(f"\n{'=' * 70}")
        print(f"  Walk-Forward: {self.strategy_name} @ {self.pool}")
        print(f"  {len(all_windows)} windows, train={train_years}y, test={test_years}y")
        print(f"{'=' * 70}", flush=True)

        oos_results = []
        is_results = []
        window_summaries = []

        for w_idx, (ts, te, os_s, os_e) in enumerate(all_windows):
            te_str = str(te.date())
            ts_str = str(ts.date())
            os_s_str = str(os_s.date())
            os_e_str = str(os_e.date())

            print(f"\n  Window {w_idx + 1}/{len(all_windows)}: "
                  f"train {ts_str}~{te_str}, test {os_s_str}~{os_e_str}", flush=True)

            t0 = time.time()
            best_params, is_result = self.grid_search(param_grid, ts_str, te_str)
            elapsed = time.time() - t0

            if best_params is None:
                print(f"  ✗ No valid params found for window {w_idx + 1}", flush=True)
                continue

            is_metrics = is_result["metrics"]
            is_results.append(is_metrics)

            print(f"  Best params: {best_params}", flush=True)
            if self.verbose:
                print(f"  IS: Sharpe={is_metrics['daily_sharpe']:.3f}, "
                      f"WinRate={is_metrics['win_rate']:.1%}, "
                      f"n_trades={is_metrics['n_trades']}", flush=True)

            oos_params = {**best_params, "start": os_s_str, "end": os_e_str}
            oos_result = self.get_strategy_func()(oos_params)

            if oos_result is None or oos_result["metrics"]["n_trades"] < 1:
                print(f"  ✗ No OOS trades for window {w_idx + 1}", flush=True)
                continue

            oos_metrics = oos_result["metrics"]
            oos_results.append(oos_metrics)

            oos_after = apply_slippage(oos_result, slippage_bps=20)
            oos_after_metrics = oos_after["metrics"]

            wr_gap = is_metrics["win_rate"] - oos_metrics["win_rate"]
            sharpe_gap = is_metrics["daily_sharpe"] - oos_metrics["daily_sharpe"]

            print(f"  OOS: Sharpe={oos_metrics['daily_sharpe']:.3f}, "
                  f"WinRate={oos_metrics['win_rate']:.1%}, "
                  f"n_trades={oos_metrics['n_trades']}", flush=True)
            print(f"  OOS (slip20bp): Sharpe={oos_after_metrics['daily_sharpe']:.3f}, "
                  f"WinRate={oos_after_metrics['win_rate']:.1%}", flush=True)
            print(f"  Gap: WinRate {is_metrics['win_rate']:.1%} → {oos_metrics['win_rate']:.1%} "
                  f"({wr_gap:+.1%}pp), "
                  f"Sharpe {is_metrics['daily_sharpe']:.3f} → {oos_metrics['daily_sharpe']:.3f} "
                  f"({sharpe_gap:+.3f})", flush=True)
            print(f"  ⏱ {elapsed:.1f}s", flush=True)

            window_summaries.append({
                "window": w_idx + 1,
                "train": f"{ts_str}~{te_str}",
                "test": f"{os_s_str}~{os_e_str}",
                "best_params": best_params,
                "is": is_metrics,
                "oos": oos_metrics,
                "oos_after_slippage": oos_after_metrics,
                "wr_gap_pp": round(wr_gap * 100, 2),
                "sharpe_gap": round(sharpe_gap, 4),
            })

        if len(oos_results) == 0:
            print("\nNo valid OOS results across all windows.", flush=True)
            return None

        combined = self._combine_results(oos_results, is_results, window_summaries)
        return combined

    def _combine_results(self, oos_results, is_results, window_summaries):
        def avg_metric(results, key):
            vals = [r[key] for r in results]
            return round(float(np.mean(vals)), 4)

        def wavg_metric(results, key, weight_key="n_trades"):
            total_w = sum(r.get(weight_key, 1) for r in results)
            if total_w == 0:
                return 0.0
            wsum = sum(r[key] * r.get(weight_key, 1) for r in results)
            return round(wsum / total_w, 4)

        oos_n = len(oos_results)
        is_n = len(is_results)

        combined_oos = {
            "n_windows": oos_n,
            "avg_win_rate": avg_metric(oos_results, "win_rate"),
            "wavg_win_rate": wavg_metric(oos_results, "win_rate"),
            "avg_sharpe": avg_metric(oos_results, "daily_sharpe"),
            "wavg_sharpe": wavg_metric(oos_results, "daily_sharpe"),
            "avg_ann_return": avg_metric(oos_results, "ann_return"),
            "avg_total_return": avg_metric(oos_results, "total_return"),
            "avg_max_dd": avg_metric(oos_results, "max_dd"),
            "avg_n_trades": avg_metric(oos_results, "n_trades"),
            "total_trades": sum(r["n_trades"] for r in oos_results),
        }

        combined_is = {
            "n_windows": is_n,
            "avg_win_rate": avg_metric(is_results, "win_rate"),
            "wavg_win_rate": wavg_metric(is_results, "win_rate"),
            "avg_sharpe": avg_metric(is_results, "daily_sharpe"),
            "wavg_sharpe": wavg_metric(is_results, "daily_sharpe"),
            "avg_ann_return": avg_metric(is_results, "ann_return"),
            "avg_total_return": avg_metric(is_results, "total_return"),
            "avg_max_dd": avg_metric(is_results, "max_dd"),
            "avg_n_trades": avg_metric(is_results, "n_trades"),
            "total_trades": sum(r["n_trades"] for r in is_results),
        }

        wr_gap = round(combined_is["avg_win_rate"] - combined_oos["avg_win_rate"], 4)
        sharpe_gap = round(combined_is["avg_sharpe"] - combined_oos["avg_sharpe"], 4)

        return {
            "config": {
                "strategy": self.strategy_name,
                "pool": self.pool,
                "n_windows": oos_n,
            },
            "is_summary": combined_is,
            "oos_summary": combined_oos,
            "oos_after_slippage": None,
            "gaps": {
                "win_rate_gap_pp": round(wr_gap * 100, 2),
                "sharpe_gap": round(sharpe_gap, 4),
                "ann_return_gap": round(combined_is["avg_ann_return"] - combined_oos["avg_ann_return"], 4),
                "max_dd_gap": round(combined_is["avg_max_dd"] - combined_oos["avg_max_dd"], 6),
            },
            "windows": window_summaries,
        }

    def report(self, results):
        if results is None:
            print("\nNo results to report.", flush=True)
            return

        print(f"\n{'=' * 70}")
        print(f"  Walk-Forward Validation Report")
        print(f"  Strategy: {results['config']['strategy']} @ {results['config']['pool']}")
        print(f"  Windows: {results['config']['n_windows']}")
        print(f"{'=' * 70}")

        print(f"\n  ┌─────────────────────┬──────────┬──────────┬──────────┐")
        print(f"  │ Metric              │ IS (avg)  │ OOS (avg)│   Gap    │")
        print(f"  ├─────────────────────┼──────────┼──────────┼──────────┤")

        is_ = results["is_summary"]
        oos_ = results["oos_summary"]
        gaps = results["gaps"]

        for label, is_key, oos_key, gap_key, fmt in [
            ("Win Rate",        "avg_win_rate", "avg_win_rate", "win_rate_gap_pp", "{:.1%}"),
            ("Sharpe",          "avg_sharpe",   "avg_sharpe",   "sharpe_gap",      "{:.3f}"),
            ("Ann Return",      "avg_ann_return", "avg_ann_return", "ann_return_gap", "{:.1%}"),
            ("Max DD",          "avg_max_dd",   "avg_max_dd",   "max_dd_gap",      "{:.1%}"),
            ("Avg Trades/Window","avg_n_trades", "avg_n_trades", None,            "{:.0f}"),
        ]:
            is_val = is_.get(is_key, 0)
            oos_val = oos_.get(oos_key, 0)
            if gap_key:
                gap_val = gaps.get(gap_key, 0)
                if "%" in fmt:
                    gap_str = f"{gap_val:+.1%}" if "pp" not in gap_key else f"{gap_val:+.1f}pp"
                else:
                    gap_str = f"{gap_val:+.3f}"
            else:
                gap_str = "   -    "

            if "%" in fmt:
                is_str = fmt.format(is_val)
                oos_str = fmt.format(oos_val)
            else:
                is_str = fmt.format(is_val)
                oos_str = fmt.format(oos_val)

            print(f"  │ {label:<20} │ {is_str:>8} │ {oos_str:>8} │ {gap_str:>8} │")

        print(f"  └─────────────────────┴──────────┴──────────┴──────────┘")

        print(f"\n  Total IS trades: {is_['total_trades']:,}")
        print(f"  Total OOS trades: {oos_['total_trades']:,}")

        wr_gap = gaps.get("win_rate_gap_pp", 0)
        if abs(wr_gap) < 5:
            grade = "✓ Acceptable (gap < 5pp)"
        elif abs(wr_gap) < 10:
            grade = "⚠ Moderate overfitting (gap 5-10pp)"
        else:
            grade = "✗ Severe overfitting (gap > 10pp)"
        print(f"\n  Overfitting Grade: {grade}")

        print(f"\n  Window Details:")
        for w in results["windows"]:
            print(f"    W{w['window']}: train {w['train']} | test {w['test']}")
            print(f"      params={w['best_params']}")
            print(f"      IS: WR={w['is']['win_rate']:.1%} S={w['is']['daily_sharpe']:.3f} "
                  f"n={w['is']['n_trades']}")
            print(f"      OOS: WR={w['oos']['win_rate']:.1%} S={w['oos']['daily_sharpe']:.3f} "
                  f"n={w['oos']['n_trades']}")
            print(f"      Gap: WR {w['wr_gap_pp']:+.1f}pp, Sharpe {w['sharpe_gap']:+.3f}")

        print(f"\n{'=' * 70}", flush=True)


# ═══════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Walk-Forward Validation for QSearch Strategies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python strategies/walk_forward_verify.py --strategy resonance --pool csi1000
  python strategies/walk_forward_verify.py --strategy lhb --n_splits 4
  python strategies/walk_forward_verify.py --strategy resonance --pool csi500 --n_splits 3 --verbose
        """
    )
    parser.add_argument("--strategy", choices=["resonance", "lhb"], default="resonance")
    parser.add_argument("--pool", default="csi1000", choices=["csi500", "csi1000", "hs300", "csi2000"])
    parser.add_argument("--n_splits", type=int, default=4, help="Number of walk-forward windows")
    parser.add_argument("--train_years", type=int, default=2, help="Training window length (years)")
    parser.add_argument("--test_years", type=int, default=1, help="Testing window length (years)")
    parser.add_argument("--start", default="2021-01-01", help="Overall data start date")
    parser.add_argument("--end", default="2025-12-31", help="Overall data end date")
    parser.add_argument("--output", default=None, help="Output file path (default: auto)")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()

    if args.verbose:
        print(f"Walk-Forward Validator: {args.strategy} @ {args.pool}", flush=True)
        print(f"  Windows: {args.n_splits}, train={args.train_years}y test={args.test_years}y", flush=True)
        print(f"  Period: {args.start} ~ {args.end}", flush=True)

    validator = WalkForwardValidator(
        strategy_name=args.strategy,
        pool=args.pool,
        verbose=args.verbose,
    )

    results = validator.validate(
        n_splits=args.n_splits,
        train_years=args.train_years,
        test_years=args.test_years,
        overall_start=args.start,
        overall_end=args.end,
    )

    validator.report(results)

    output_path = args.output or os.path.join(
        OUTPUT_DIR,
        f"wf_{args.strategy}_{args.pool}_{args.n_splits}w_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    if results:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to: {output_path}", flush=True)


if __name__ == "__main__":
    main()
