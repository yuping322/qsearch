#!/usr/bin/env python3
"""Fixed-hold overlap backtest for the current beta->alpha selector.

This is a more realistic capacity check than daily basket replacement:
- signal generated at close on date T
- enter at T+1
- hold for N trading days
- rebalance every R trading days

The script evaluates a simple regime selector:
    if mom_gate > hv_gate: use mtrend alpha
    else: use regime alpha

and reports long-short PnL, yearly stats, and a rough turnover proxy based
on entry basket changes at rebalance points.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FACTOR_DIR = PROJECT_ROOT.parent / "analysis_v2" / "data_cache" / "factors"
MARKET_DIR = PROJECT_ROOT.parent / "analysis_v2" / "data_cache" / "market_data" / "daily" / "stock_daily"


def load_factor_panel(cols: list[str]) -> pd.DataFrame:
    pieces = []
    for pq in sorted(FACTOR_DIR.rglob("factors.parquet")):
        try:
            df = pd.read_parquet(pq, columns=["date", "symbol", *cols])
        except Exception:
            continue
        keep = [c for c in cols if c in df.columns]
        if not keep:
            continue
        pieces.append(df[["date", "symbol", *keep]].copy())
    if not pieces:
        raise RuntimeError("No factor rows loaded")
    panel = pd.concat(pieces, ignore_index=True).drop_duplicates(["date", "symbol"], keep="last")
    panel["date"] = pd.to_datetime(panel["date"])
    return panel.set_index(["date", "symbol"]).sort_index()


def load_close_matrix() -> pd.DataFrame:
    pieces = []
    for d in sorted(MARKET_DIR.glob("date=*")):
        ds = d.name.replace("date=", "")
        pq = d / "data.parquet"
        if not pq.exists():
            continue
        try:
            df = pd.read_parquet(pq, columns=["symbol", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["date"] = pd.to_datetime(ds)
        pieces.append(df)
    if not pieces:
        raise RuntimeError("No close price rows loaded")
    df = pd.concat(pieces, ignore_index=True)
    df = df.dropna(subset=["close"]).drop_duplicates(["date", "symbol"], keep="last")
    return df.pivot(index="date", columns="symbol", values="close").sort_index()


def zscore_by_date(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = panel[cols].copy()
    for c in cols:
        out[c] = out[c].groupby(level="date").transform(lambda x: (x - x.mean()) / (x.std() + 1e-12))
    return out.replace([np.inf, -np.inf], np.nan)


def summarize(arr: np.ndarray, annual_factor: float = 252.0) -> dict:
    if len(arr) == 0:
        return {"mean": 0.0, "sharpe": 0.0, "win": 0.0, "n": 0}
    std = arr.std(ddof=0)
    sharpe = float(arr.mean() / (std + 1e-12) * np.sqrt(annual_factor))
    return {"mean": float(arr.mean()), "sharpe": sharpe, "win": float((arr > 0).mean()), "n": int(len(arr))}


def build_regime_selector(panel: pd.DataFrame) -> pd.Series:
    mom = zscore_by_date(panel, ["factor_basis_mom_ic"])["factor_basis_mom_ic"]
    hv = zscore_by_date(panel, ["factor_hv_iv_lowvol"])["factor_hv_iv_lowvol"]
    mtrend = zscore_by_date(panel, ["factor_basis_mtrend_lowvol"])["factor_basis_mtrend_lowvol"]
    regime = zscore_by_date(panel, ["factor_basis_regime_lowvol"])["factor_basis_regime_lowvol"]

    mom_day = mom.groupby(level="date").mean()
    hv_day = hv.groupby(level="date").mean()
    diff = (mom_day - hv_day).sort_index().rolling(3, min_periods=1).mean()

    selector = pd.Series(index=panel.index, dtype=float)
    for dt in mom_day.index.intersection(hv_day.index):
        if diff.loc[dt] >= 0:
            selector.loc[panel.index.get_level_values("date") == dt] = mtrend.loc[panel.index.get_level_values("date") == dt]
        else:
            selector.loc[panel.index.get_level_values("date") == dt] = regime.loc[panel.index.get_level_values("date") == dt]
    return selector


def simulate_overlap(selector: pd.Series, close_px: pd.DataFrame, hold_days: int, rebalance: int, top_pct: float) -> tuple[pd.DataFrame, dict]:
    # entry signal date -> long/short baskets
    daily_baskets: dict[pd.Timestamp, tuple[list[str], list[str]]] = {}
    scores = selector.dropna().reset_index()
    scores.columns = ["date", "symbol", "score"]
    for dt, g in scores.groupby("date"):
        g = g.sort_values("score", ascending=False)
        if len(g) < 30:
            continue
        n = max(1, int(len(g) * top_pct))
        long_syms = g.head(n)["symbol"].tolist()
        short_syms = g.tail(n)["symbol"].tolist()
        daily_baskets[pd.Timestamp(dt)] = (long_syms, short_syms)

    dates = list(close_px.index)
    if len(dates) < hold_days + 2:
        raise RuntimeError("Insufficient price dates")
    rebal_idx = [i for i, dt in enumerate(dates[:-hold_days]) if i % rebalance == 0 and dt in daily_baskets]

    rows = []
    active: list[tuple[int, list[str], list[str]]] = []  # (expire_idx, longs, shorts)
    prev_top: set[str] | None = None
    prev_bot: set[str] | None = None
    turnovers = []

    for i, dt in enumerate(dates[1:], start=1):
        # add new cohort at today's close signal, entering next day returns
        sig_dt = dates[i - 1]
        if (i - 1) in rebal_idx:
            longs, shorts = daily_baskets[sig_dt]
            active.append((i - 1 + hold_days, longs, shorts))
            top_set, bot_set = set(longs), set(shorts)
            if prev_top is not None:
                to = 1 - len(top_set & prev_top) / max(1, len(top_set))
                bo = 1 - len(bot_set & prev_bot) / max(1, len(bot_set))
                turnovers.append((to + bo) / 2)
            prev_top, prev_bot = top_set, bot_set

        # prune expired cohorts
        active = [(exp, l, s) for exp, l, s in active if exp >= i]

        # daily portfolio return from active cohorts
        long_rets = []
        short_rets = []
        day_ret = close_px.loc[dt] / close_px.loc[dates[i - 1]] - 1
        for _, longs, shorts in active:
            l = [x for x in longs if x in day_ret.index and pd.notna(day_ret.loc[x])]
            s = [x for x in shorts if x in day_ret.index and pd.notna(day_ret.loc[x])]
            if l:
                long_rets.append(float(day_ret.loc[l].mean()))
            if s:
                short_rets.append(float(day_ret.loc[s].mean()))
        if not long_rets or not short_rets:
            continue
        rows.append({
            "date": dt,
            "long_ret": float(np.mean(long_rets)),
            "short_ret": float(np.mean(short_rets)),
            "ls_ret": float(np.mean(long_rets) - np.mean(short_rets)),
            "n_active": int(len(active)),
            "n_baskets": int(len(active)),
        })

    perf = pd.DataFrame(rows)
    meta = {
        "avg_turnover_proxy": float(np.mean(turnovers)) if turnovers else 0.0,
        "median_turnover_proxy": float(np.median(turnovers)) if turnovers else 0.0,
        "n_rebalances": int(len(turnovers)),
    }
    return perf, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Fixed-hold overlap backtest for beta->alpha selector")
    ap.add_argument("--hold-days", type=int, default=3)
    ap.add_argument("--rebalance", type=int, default=3)
    ap.add_argument("--top-pct", type=float, default=0.2)
    args = ap.parse_args()

    cols = ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol", "factor_hv_iv_lowvol", "factor_basis_regime_lowvol"]
    panel = load_factor_panel(cols)
    close = load_close_matrix()
    panel = panel.join(
        (close.stack(dropna=True).rename("close")).rename_axis(index=["date", "symbol"]),
        how="inner",
    )
    panel = panel.drop(columns=["close"])
    selector = build_regime_selector(panel)

    perf, meta = simulate_overlap(selector, close, hold_days=args.hold_days, rebalance=args.rebalance, top_pct=args.top_pct)

    if perf.empty:
        print("no_port")
        return 1

    perf["year"] = pd.to_datetime(perf["date"]).dt.year
    print("full", summarize(perf["ls_ret"].to_numpy(), annual_factor=252 / args.rebalance))
    print("turnover", meta)
    for yr, g in perf.groupby("year"):
        print(yr, summarize(g["ls_ret"].to_numpy(), annual_factor=252 / args.rebalance))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
