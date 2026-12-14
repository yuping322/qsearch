#!/usr/bin/env python3
"""Academic Factor Backtester — Tier 2 strategies needing multi-step logic.

Usage:
    python strategies/academic_backtest.py
"""
import os, sys, json, warnings, math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

from qsearch.data.provider import DataProvider
from qsearch.strategy._grading import grade_aplus

provider = DataProvider()
OUTPUT_DIR = "output"


def load_csi500(start="2005-01-01", end="2026-06-08"):
    df = provider.load_price_data(universe="csi500", start_date=start, end_date=end)
    df = df.sort_values(["stock_code", "trade_date"])
    df["returns"] = df.groupby("stock_code")["close"].pct_change()
    return df


from quant_core.evaluation import (
    annualized_volatility as _qc_ann_vol,
    sharpe_ratio as _qc_sharpe,
)


def compute_sharpe(series, annual_factor=252):
    if len(series) < 5 or series.std() == 0:
        return 0.0
    val = _qc_sharpe(series, periods_per_year=annual_factor)
    return 0.0 if np.isnan(val) else float(val)


def compute_volatility(series, annual_factor=252):
    if len(series) < 5:
        return 0.0
    val = _qc_ann_vol(series, periods_per_year=annual_factor)
    return 0.0 if np.isnan(val) else float(val)


def print_results(name, daily_ret, freq="daily"):
    sharpe = compute_sharpe(daily_ret)
    vol = compute_volatility(daily_ret)
    ann_ret = daily_ret.mean() * 252
    print(f"  {name:<30} sharpe={sharpe:+.3f}  vol={vol:.1f}%  ret={ann_ret*100:.2f}%  obs={len(daily_ret)}")
    return {"name": name, "sharpe": round(sharpe, 3), "volatility": round(vol*100, 1),
            "annual_return": round(ann_ret*100, 2), "n_obs": len(daily_ret)}


# ──── 1. 月末效应 ────
def month_end_effect(df):
    dates = sorted(df["trade_date"].unique())
    trading_days = set(pd.to_datetime(dates))
    date_df = pd.DataFrame({"trade_date": list(trading_days)})
    date_df["month"] = date_df["trade_date"].dt.month
    date_df["year"] = date_df["trade_date"].dt.year

    month_ends = set()
    for (yr, mon), grp in date_df.groupby(["year", "month"]):
        top3 = grp.nlargest(3, "trade_date")["trade_date"].tolist()
        month_ends.update(top3)
    month_starts = set()
    for (yr, mon), grp in date_df.groupby(["year", "month"]):
        bot3 = grp.nsmallest(3, "trade_date")["trade_date"].tolist()
        month_starts.update(bot3)

    hold_days = month_ends | month_starts
    daily_rets = []
    for d in sorted(trading_days):
        day_data = df[df["trade_date"] == d]
        if len(day_data) == 0:
            continue
        if d in hold_days:
            daily_rets.append(day_data["returns"].mean())
        else:
            daily_rets.append(0.0)
    return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])


# ──── 2. 发薪日异常 ────
def payday_anomaly(df):
    dates = sorted(df["trade_date"].unique())
    trading_days = set(pd.to_datetime(dates))
    payday_signals = set()
    for d in pd.to_datetime(dates):
        if d.day in (8, 9, 10, 11, 12):
            payday_signals.add(d)
        if d.day in (23, 24, 25, 26, 27):
            payday_signals.add(d)
    daily_rets = []
    for d in sorted(trading_days):
        day_data = df[df["trade_date"] == d]
        if len(day_data) == 0:
            continue
        if d in payday_signals:
            daily_rets.append(day_data["returns"].mean())
        else:
            daily_rets.append(0.0)
    return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])


# ──── 3. 一月晴雨表 ────
def january_barometer(df):
    dates = sorted(df["trade_date"].unique())
    trading_days = set(pd.to_datetime(dates))
    df_dates = pd.DataFrame({"trade_date": list(trading_days)})
    df_dates["year"] = df_dates["trade_date"].dt.year
    df_dates["month"] = df_dates["trade_date"].dt.month

    jan_rets = {}
    for yr in range(2005, 2027):
        jan_days = df_dates[(df_dates["year"] == yr) & (df_dates["month"] == 1)]["trade_date"]
        if len(jan_days) == 0:
            continue
        jan_data = df[df["trade_date"].isin(jan_days)]
        if len(jan_data) == 0:
            continue
        jan_cumul = (1 + jan_data.groupby("stock_code")["returns"].mean()).mean() - 1
        jan_rets[yr] = jan_cumul

    signal_map = {yr: 1 if ret > 0 else -1 for yr, ret in jan_rets.items()}
    daily_rets = []
    for d in sorted(trading_days):
        yr, month = d.year, d.month
        if month == 1:
            continue
        if yr not in signal_map:
            continue
        day_data = df[df["trade_date"] == d]
        if len(day_data) == 0:
            continue
        daily_rets.append(day_data["returns"].mean() * signal_map[yr])
    return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])


# ──── 4. 期权到期周效应 ────
def options_expiry_week(df):
    import calendar
    dates = sorted(df["trade_date"].unique())
    trading_days = set(pd.to_datetime(dates))
    expiry_weeks = set()
    for d in pd.to_datetime(dates):
        yr, mon = d.year, d.month
        cal = calendar.monthcalendar(yr, mon)
        if len(cal) < 3:
            continue
        third_fri = None
        for week_idx, week in enumerate(cal):
            if week_idx >= 2 and week[calendar.FRIDAY] != 0:
                third_fri = pd.Timestamp(year=yr, month=mon, day=week[calendar.FRIDAY])
                break
        if third_fri is None:
            continue
        for offset in range(-3, 4):
            candidate = third_fri + timedelta(days=offset)
            if candidate in trading_days:
                expiry_weeks.add(candidate)
    daily_rets = []
    for d in sorted(trading_days):
        day_data = df[df["trade_date"] == d]
        if len(day_data) == 0:
            continue
        if d in expiry_weeks:
            daily_rets.append(day_data["returns"].mean())
        else:
            daily_rets.append(0.0)
    return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])


# ──── 5. 行业动量轮动 ────
def industry_momentum_rotation(df, top_k=5):
    dates = sorted(df["trade_date"].unique())
    trading_days = set(pd.to_datetime(dates))
    df_dates = pd.DataFrame({"trade_date": list(trading_days)})
    df_dates["year_month"] = df_dates["trade_date"].dt.to_period("M")
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    try:
        ind_df = provider.load_industry_map()
        df = df.merge(ind_df, on="stock_code", how="left")
    except:
        df["industry"] = "unknown"

    daily_rets = []
    for ym, grp in df_dates.groupby("year_month"):
        month_dates = sorted(grp["trade_date"].tolist())
        if len(month_dates) < 3:
            continue
        rebal_date = month_dates[0]
        lookback_end = rebal_date - timedelta(days=1)
        lookback_start = rebal_date - timedelta(days=126)
        lookback_df = df[(df["trade_date"] >= lookback_start) & (df["trade_date"] < rebal_date)]
        if len(lookback_df) < 100:
            continue
        ind_stocks = lookback_df.groupby(["industry", "stock_code"]).agg(
            first_close=("close", "first"), last_close=("close", "last")
        ).reset_index()
        ind_stocks["ret"] = ind_stocks["last_close"] / ind_stocks["first_close"] - 1
        ind_mom = ind_stocks.groupby("industry")["ret"].mean().sort_values()
        if len(ind_mom) < top_k * 2 + 1:
            continue
        long_inds = set(ind_mom.index[-top_k:].tolist())
        short_inds = set(ind_mom.index[:top_k].tolist())
        signal = {}
        for ind in long_inds:
            signal[ind] = 1
        for ind in short_inds:
            signal[ind] = -1
        for d in month_dates:
            day_data = df[df["trade_date"] == d].copy()
            if len(day_data) == 0 or "industry" not in day_data.columns:
                continue
            day_data["weight"] = day_data["industry"].map(signal).fillna(0)
            w_sum = day_data["weight"].abs().sum()
            if w_sum > 0:
                day_data["weight"] = day_data["weight"] / w_sum
                daily_rets.append((day_data["returns"] * day_data["weight"]).sum())
    return pd.Series(daily_rets)


# ──── 6. 动量与反转+波动率组合 ────
def momentum_reversal_vol_combo(df):
    df = df.sort_values(["trade_date", "stock_code"]).copy()
    dates = sorted(df["trade_date"].unique())

    def safe_series(arr, n):
        a = arr.dropna().values
        if len(a) >= n:
            return a[-n:]
        return None

    daily_rets = []
    rebal_dates = [d for i, d in enumerate(dates) if i >= 60 and i % 20 == 0]

    for rebal_date in rebal_dates:
        hist = df[df["trade_date"] < rebal_date]
        if len(hist) < 1000:
            continue
        stocks = hist["stock_code"].unique()
        sig_rows = []
        for code in stocks:
            sdf = hist[hist["stock_code"] == code].sort_values("trade_date")
            if len(sdf) < 60:
                continue
            closes = sdf["close"].dropna().values
            rets = sdf["returns"].dropna().values
            if len(closes) < 22 or len(rets) < 20:
                continue
            mom = closes[-2] / closes[-22] - 1
            rev = closes[-2] / closes[-7] - 1 if len(closes) >= 7 else None
            vol = rets[-20:].std()
            if rev is None:
                continue
            sig_rows.append({"stock_code": code, "mom": mom, "rev": rev, "vol": vol})
        if len(sig_rows) < 30:
            continue
        sig_df = pd.DataFrame(sig_rows).dropna()
        if len(sig_df) < 30:
            continue
        mom_h = sig_df["mom"].quantile(0.7)
        mom_l = sig_df["mom"].quantile(0.3)
        vol_th = sig_df["vol"].quantile(0.5)
        rev_l = sig_df["rev"].quantile(0.3)
        rev_h = sig_df["rev"].quantile(0.7)
        long_codes = sig_df[(sig_df["mom"] > mom_h) & (sig_df["rev"] < rev_l) & (sig_df["vol"] < vol_th)]["stock_code"].tolist()
        short_codes = sig_df[(sig_df["mom"] < mom_l) & (sig_df["rev"] > rev_h) & (sig_df["vol"] < vol_th)]["stock_code"].tolist()
        signal = {s: 1 for s in long_codes}
        for s in short_codes:
            signal[s] = -1
        idx = dates.index(rebal_date)
        next_dates = [d for d in dates[idx+1:idx+21] if d in df["trade_date"].values]
        for d in next_dates:
            day_data = df[df["trade_date"] == d]
            day_data = day_data[day_data["stock_code"].isin(signal.keys())]
            if len(day_data) == 0:
                continue
            w = day_data["stock_code"].map(signal).fillna(0).values.astype(float)
            w_sum = np.abs(w).sum()
            if w_sum > 0:
                w = w / w_sum
                daily_rets.append((day_data["returns"].values * w).sum())
    return pd.Series(daily_rets)


# ──── 7. 12月周期效应 ────
def december_cycle(df):
    dates = sorted(df["trade_date"].unique())
    trading_days = set(pd.to_datetime(dates))
    dec_first = set()
    dec_second = set()
    for d in pd.to_datetime(dates):
        if d.month != 12:
            continue
        if d.day <= 15:
            dec_first.add(d)
        else:
            dec_second.add(d)
    daily_rets = []
    for d in sorted(trading_days):
        day_data = df[df["trade_date"] == d]
        if len(day_data) == 0:
            continue
        ret = day_data["returns"].mean()
        if d in dec_first:
            daily_rets.append(-ret)
        elif d in dec_second:
            daily_rets.append(ret)
        else:
            daily_rets.append(0.0)
    return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])


if __name__ == "__main__":
    print("=" * 65)
    print("  Academic Factor Backtester — Tier 2 (Custom Strategies)")
    print("=" * 65)
    print("\n  Loading CSI500 data (2005-2026)...")
    df = load_csi500()
    print(f"  Loaded: {len(df):,} rows, {df['stock_code'].nunique()} stocks")
    print(f"  Date range: {df['trade_date'].min()} ~ {df['trade_date'].max()}")
    results = []
    tests = [
        ("月末效应", month_end_effect),
        ("发薪日异常", payday_anomaly),
        ("一月晴雨表", january_barometer),
        ("期权到期周效应", options_expiry_week),
        ("12月周期效应", december_cycle),
    ]
    for name, func in tests:
        print(f"\n  ──────────────────────────────────────────────────")
        print(f"  Running: {name}")
        try:
            daily_ret = func(df)
            result = print_results(name, daily_ret)
            results.append(result)
        except Exception as e:
            print(f"  ✖ {name} failed: {e}")
            import traceback; traceback.print_exc()

    print(f"\n  ──────────────────────────────────────────────────")
    print(f"  Running: 行业动量轮动")
    try:
        daily_ret = industry_momentum_rotation(df)
        result = print_results("行业动量轮动系统", daily_ret)
        results.append(result)
    except Exception as e:
        print(f"  ✖ 行业动量轮动 failed: {e}")

    print(f"\n  ──────────────────────────────────────────────────")
    print(f"  Running: 动量与反转+波动率组合")
    try:
        daily_ret = momentum_reversal_vol_combo(df)
        result = print_results("动量与反转+波动率组合", daily_ret)
        results.append(result)
    except Exception as e:
        print(f"  ✖ 动量与反转+波动率组合 failed: {e}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, "academic_backtest_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  Done! Results saved to {path}")
    print(f"  {'='*50}")
