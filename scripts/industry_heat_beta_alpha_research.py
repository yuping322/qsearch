#!/usr/bin/env python3
"""Industry heat beta gate + intra-industry alpha research.

This script is a lightweight research harness. It builds:
- industry heat daily state
- candidate alpha factors inside hot industries
- a simple D3/D5 basket backtest

The goal is to validate the short-cycle thesis:
    first identify hot industries, then rank stocks within those industries.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "industry_heat_beta_alpha_research"
sys.path.insert(0, str(ROOT / "short_alpha_admission_system" / "src"))

from short_alpha_admission.data import daily_basic, hsgt, industry, limit_panel, moneyflow, stock_panel, universe, zscore


def _to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _rank_ic(frame: pd.DataFrame, factor: str, ret: str) -> float:
    vals = []
    for _, g in frame.groupby("trade_date"):
        sub = g[[factor, ret]].dropna()
        if len(sub) < 10:
            continue
        vals.append(sub[factor].corr(sub[ret], method="spearman"))
    vals = pd.Series(vals).dropna()
    return float(vals.mean()) if not vals.empty else float("nan")


def _cost_adjust(ret: pd.Series, cost_bps: float) -> pd.Series:
    return ret - cost_bps / 10000.0


def build_panel(root: Path, start: str, end: str | None, pool: str) -> pd.DataFrame:
    codes = universe(root, pool)
    panel = stock_panel(root, codes, start, end)
    if panel.empty:
        return panel
    panel["trade_date"] = _to_datetime(panel["trade_date"])
    panel = panel.sort_values(["stock_code", "trade_date"]).copy()
    g = panel.groupby("stock_code", group_keys=False)
    panel["ret_1d"] = g["close"].pct_change()
    panel["ret_3d"] = g["close"].pct_change(3)
    panel["ret_5d"] = g["close"].pct_change(5)
    panel["fwd_ret_1d"] = g["close"].shift(-1) / panel["close"] - 1
    panel["fwd_ret_3d"] = g["close"].shift(-3) / panel["close"] - 1
    panel["fwd_ret_5d"] = g["close"].shift(-5) / panel["close"] - 1
    panel["next_open_ret"] = g["open"].shift(-1) / panel["close"] - 1
    if "vwap" in panel.columns:
        vwap_med = pd.to_numeric(panel["vwap"], errors="coerce").div(pd.to_numeric(panel["close"], errors="coerce")).replace([np.inf, -np.inf], np.nan).median()
        if pd.notna(vwap_med) and vwap_med < 0.3:
            panel["vwap"] = panel["vwap"] * 10.0
    panel["next_vwap_ret"] = g["vwap"].shift(-1) / panel["close"] - 1
    if "vwap" not in panel.columns:
        panel["vwap"] = panel["amount"] / panel["volume"].replace(0, np.nan)
    panel["is_st"] = panel["is_st"] if "is_st" in panel.columns else pd.Series(False, index=panel.index)
    panel["is_st"] = pd.to_numeric(panel["is_st"], errors="coerce").fillna(False).astype(bool)
    panel["is_tradeable"] = True

    ind = industry(root)
    if not ind.empty:
        panel = panel.merge(ind, on="stock_code", how="left")
    panel["industry_l2"] = panel.get("industry_l2", panel.get("industry", "UNKNOWN")).fillna("UNKNOWN")
    db = daily_basic(root, codes)
    if not db.empty:
        keep = [c for c in ["stock_code", "trade_date", "circ_mv", "total_mv", "turnover_rate_f", "turnover_rate", "volume_ratio"] if c in db.columns]
        panel = panel.merge(db[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    if "turnover_rate_f" in panel.columns and "turnover_rate" not in panel.columns:
        panel["turnover_rate"] = panel["turnover_rate_f"]
    panel["turnover_rate"] = pd.to_numeric(panel.get("turnover_rate"), errors="coerce")

    lim = limit_panel(root, codes)
    if not lim.empty:
        keep = [c for c in ["stock_code", "trade_date", "up_limit", "down_limit"] if c in lim.columns]
        panel = panel.merge(lim[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    up_limit = panel["up_limit"] if "up_limit" in panel.columns else pd.Series(np.nan, index=panel.index)
    down_limit = panel["down_limit"] if "down_limit" in panel.columns else pd.Series(np.nan, index=panel.index)
    panel["is_limit_up"] = up_limit.notna() & panel["close"].ge(up_limit * 0.999)
    panel["is_limit_down"] = down_limit.notna() & panel["close"].le(down_limit * 1.001)
    panel["close_to_high20"] = panel["close"] / panel.groupby("stock_code")["close"].transform(lambda s: s.rolling(20, min_periods=5).max()).replace(0, np.nan)
    panel["pullback_3d"] = panel["ret_3d"] - panel["ret_1d"]
    panel["amount_z20"] = panel.groupby("stock_code")["amount"].transform(lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0))
    mf = moneyflow(root, codes)
    if not mf.empty:
        keep = [c for c in ["stock_code", "trade_date", "net_mf_amount", "buy_lg_amount", "sell_lg_amount"] if c in mf.columns]
        panel = panel.merge(mf[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
        panel["mf_ratio"] = pd.to_numeric(panel.get("net_mf_amount"), errors="coerce") / pd.to_numeric(panel.get("amount"), errors="coerce").replace(0, np.nan)
    else:
        panel["mf_ratio"] = np.nan
    nb = hsgt(root)
    if not nb.empty:
        keep = [c for c in ["trade_date", "north_money", "south_money"] if c in nb.columns]
        nb = nb[keep].copy()
        nb["trade_date"] = pd.to_datetime(nb["trade_date"], errors="coerce")
        for c in ["north_money", "south_money"]:
            if c in nb.columns:
                nb[c] = pd.to_numeric(nb[c], errors="coerce")
        panel = panel.merge(nb.drop_duplicates("trade_date"), on="trade_date", how="left")
    else:
        panel["north_money"] = np.nan
        panel["south_money"] = np.nan
    return panel


def build_heat(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = panel.groupby(["trade_date", "industry_l2"], dropna=False)
    ind = g.agg(
        n_stocks=("stock_code", "nunique"),
        ind_ret_1d=("ret_1d", "mean"),
        ind_ret_3d=("ret_3d", "mean"),
        ind_ret_5d=("ret_5d", "mean"),
        ind_up_ratio=("ret_1d", lambda s: float((s > 0).mean())),
        ind_gt3_ratio=("ret_1d", lambda s: float((s > 0.03).mean())),
        ind_gt5_ratio=("ret_1d", lambda s: float((s > 0.05).mean())),
        ind_new_high_ratio=("close", lambda s: float((s >= s.max()).mean())),
        ind_limit_up_count=("is_limit_up", "sum"),
        ind_limit_down_count=("is_limit_down", "sum"),
        ind_amount=("amount", "sum"),
        ind_turnover=("turnover_rate", "mean"),
        ind_flow=("mf_ratio", "sum"),
        ind_dispersion=("ret_1d", lambda s: float(s.quantile(0.9) - s.quantile(0.1))),
        north_money=("north_money", "mean"),
    ).reset_index()
    market = panel.groupby("trade_date").agg(market_ret=("ret_1d", "mean"), market_amount=("amount", "sum")).reset_index()
    ind = ind.merge(market, on="trade_date", how="left")
    ind["ind_excess_1d"] = ind["ind_ret_1d"] - ind["market_ret"]
    ind["ind_amount_z20"] = ind.groupby("industry_l2")["ind_amount"].transform(lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0))
    ind["ind_turnover_z20"] = ind.groupby("industry_l2")["ind_turnover"].transform(lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0))
    ind["ind_breadth"] = (ind["ind_up_ratio"] + ind["ind_gt3_ratio"] + ind["ind_new_high_ratio"]) / 3.0
    ind["ind_limit_net"] = (ind["ind_limit_up_count"] - ind["ind_limit_down_count"]) / ind["n_stocks"].replace(0, np.nan)
    if "north_money" in ind.columns:
        ind["north_money_z20"] = ind.groupby("industry_l2")["north_money"].transform(
            lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0)
        )
    else:
        ind["north_money_z20"] = np.nan
    ind["heat_score"] = (
        zscore(ind["ind_excess_1d"].fillna(0))
        + zscore(ind["ind_breadth"].fillna(0))
        + zscore(ind["ind_amount_z20"].fillna(0))
        + zscore(ind["ind_limit_up_count"].fillna(0))
        + zscore(ind["north_money_z20"].fillna(0))
        - zscore(ind["ind_dispersion"].fillna(0))
    )
    heat_pct = ind.groupby("trade_date")["heat_score"].transform(lambda s: s.rank(pct=True))
    ind["heat_state"] = "retreat"
    ind.loc[(heat_pct >= 0.8) & (ind["ind_breadth"] >= ind.groupby("trade_date")["ind_breadth"].transform("median")), "heat_state"] = "diffusion"
    ind.loc[(heat_pct >= 0.8) & (ind["ind_breadth"] < ind.groupby("trade_date")["ind_breadth"].transform("median")), "heat_state"] = "climax"
    ind.loc[(heat_pct < 0.4) & (ind["ind_excess_1d"] >= 0), "heat_state"] = "ignition"
    if "north_money" in ind.columns:
        ind["north_money"] = pd.to_numeric(ind["north_money"], errors="coerce")
    if "north_money_z20" in ind.columns:
        ind["north_money_z20"] = pd.to_numeric(ind["north_money_z20"], errors="coerce")
    return ind, market


def add_alpha_factors(panel: pd.DataFrame, heat: pd.DataFrame) -> pd.DataFrame:
    df = panel.merge(heat[["trade_date", "industry_l2", "heat_state", "heat_score"]], on=["trade_date", "industry_l2"], how="left")
    df["is_hot_industry"] = df["heat_state"].eq("diffusion")
    df["rs_3d"] = df["ret_3d"] - df.groupby("trade_date")["ret_3d"].transform("mean")
    df["rs_5d"] = df["ret_5d"] - df.groupby("trade_date")["ret_5d"].transform("mean")
    df["industry_rs_3d"] = df["ret_3d"] - df.groupby(["trade_date", "industry_l2"])["ret_3d"].transform("mean")
    df["industry_rs_5d"] = df["ret_5d"] - df.groupby(["trade_date", "industry_l2"])["ret_5d"].transform("mean")
    df["turnover_reverse"] = -df["turnover_rate"]
    df["low_turn_strong"] = (
        zscore(df["industry_rs_3d"].fillna(0))
        + zscore(df["industry_rs_5d"].fillna(0))
        + zscore(df["turnover_reverse"].fillna(0))
        + zscore(df["close_to_high20"].fillna(0))
    )
    df["pullback_strong"] = (
        zscore(df["industry_rs_5d"].fillna(0))
        + zscore((-df["pullback_3d"]).fillna(0))
        + zscore(df["mf_ratio"].fillna(0))
        + zscore(df["close_to_high20"].fillna(0))
    )
    df["beta_gate"] = zscore(df["heat_score"].fillna(0))
    return df


def factor_board(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fac in ["low_turn_strong", "pullback_strong", "beta_gate"]:
        for ret in ["fwd_ret_3d", "fwd_ret_5d", "next_open_ret", "next_vwap_ret"]:
            sub = df[df["is_hot_industry"] | (fac == "beta_gate")].copy()
            ic = _rank_ic(sub, fac, ret)
            grp = sub.dropna(subset=[fac, ret]).copy()
            if grp.empty:
                continue
            q = grp.groupby("trade_date")[fac].transform(lambda s: s.rank(pct=True))
            grp["q"] = q
            top = grp[grp["q"] >= 0.8][ret]
            bot = grp[grp["q"] <= 0.2][ret]
            rows.append({
                "factor": fac,
                "ret_horizon": ret,
                "rank_ic": ic,
                "top_mean": float(top.mean()) if len(top) else np.nan,
                "bot_mean": float(bot.mean()) if len(bot) else np.nan,
                "spread": float(top.mean() - bot.mean()) if len(top) and len(bot) else np.nan,
                "n_rows": int(len(grp)),
                "n_days": int(grp["trade_date"].nunique()),
            })
    return pd.DataFrame(rows).sort_values(["factor", "ret_horizon"])


def strategy_backtest(df: pd.DataFrame, top_industries: int, top_names: int, hold_days: int, cost_bps: float, exec_mode: str) -> pd.DataFrame:
    rows = []
    # select diffusion industries only
    heat = df[df["heat_state"].eq("diffusion")].copy()
    if heat.empty:
        return pd.DataFrame()
    heat["industry_rank"] = heat.groupby("trade_date")["heat_score"].rank(ascending=False, method="first")
    hot_ind = heat[heat["industry_rank"] <= top_industries].copy()
    # simple daily selection within hot industries
    for dt, g in hot_ind.groupby("trade_date"):
        cand = g.dropna(subset=["low_turn_strong", "pullback_strong"]).copy()
        if cand.empty:
            continue
        cand["combo"] = 0.6 * cand["low_turn_strong"] + 0.4 * cand["pullback_strong"]
        selected = cand.sort_values("combo", ascending=False).groupby("industry_l2", group_keys=False).head(top_names)
        if selected.empty:
            continue
        # execution choice
        if exec_mode == "open":
            ret = selected["next_open_ret"]
        else:
            ret = selected["next_vwap_ret"]
        gross = float(ret.mean())
        net = gross - cost_bps / 10000.0
        rows.append({
            "trade_date": dt,
            "n_names": int(len(selected)),
            "n_industries": int(selected["industry_l2"].nunique()),
            "gross_ret": gross,
            "net_ret": net,
            "benchmark": float(selected["ind_excess_1d"].mean()) if "ind_excess_1d" in selected else np.nan,
            "avg_amount_cny_m": float(pd.to_numeric(selected["amount"], errors="coerce").mean()),
        })
    return pd.DataFrame(rows)


def metrics(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    if s.empty:
        return {"n_days": 0, "mean": np.nan, "sharpe": np.nan, "max_drawdown": np.nan, "win_rate": np.nan}
    nav = (1 + s).cumprod()
    dd = nav / nav.cummax() - 1
    return {
        "n_days": int(len(s)),
        "mean": float(s.mean()),
        "sharpe": float(s.mean() / (s.std(ddof=0) + 1e-12) * np.sqrt(252)),
        "max_drawdown": float(dd.min()),
        "win_rate": float((s > 0).mean()),
        "total_return": float(nav.iloc[-1] - 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--pool", default="csi1000")
    ap.add_argument("--cost-bps", type=float, default=15.0)
    ap.add_argument("--top-industries", type=int, default=5)
    ap.add_argument("--top-names", type=int, default=10)
    ap.add_argument("--hold-days", type=int, default=3)
    ap.add_argument("--exec-mode", choices=["open", "vwap"], default="vwap")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    panel = build_panel(ROOT, args.start, args.end, args.pool)
    if panel.empty:
        raise SystemExit("empty panel")
    heat, market = build_heat(panel)
    df = add_alpha_factors(panel, heat)

    heat.to_csv(OUT / "industry_heat_daily.csv", index=False)
    factor = factor_board(df)
    factor.to_csv(OUT / "factor_board.csv", index=False)

    heat_state_report = (
        heat.groupby("heat_state")
        .agg(
            days=("trade_date", "nunique"),
            mean_heat=("heat_score", "mean"),
            mean_excess_1d=("ind_excess_1d", "mean"),
            mean_ret_3d=("ind_ret_3d", "mean"),
            mean_ret_5d=("ind_ret_5d", "mean"),
            mean_north_money=("north_money", "mean"),
        )
        .reset_index()
        .sort_values("mean_heat", ascending=False)
    )
    heat_state_report.to_csv(OUT / "heat_state_report.csv", index=False)

    if "north_money" in panel.columns:
        north_report = panel.groupby("trade_date").agg(
            north_money=("north_money", "sum"),
            south_money=("south_money", "sum"),
            market_ret=("ret_1d", "mean"),
        ).reset_index()
        north_report["north_money_z20"] = (
            north_report["north_money"] - north_report["north_money"].rolling(20, min_periods=5).mean()
        ) / north_report["north_money"].rolling(20, min_periods=5).std(ddof=0)
        north_report.to_csv(OUT / "north_money_report.csv", index=False)

    # year split diagnostics
    df["year"] = pd.to_datetime(df["trade_date"]).dt.year
    strat = strategy_backtest(df, args.top_industries, args.top_names, args.hold_days, args.cost_bps, args.exec_mode)
    if strat.empty:
        raise SystemExit("empty strategy")
    strat["trade_date"] = pd.to_datetime(strat["trade_date"])
    strat = strat.sort_values("trade_date")
    strat["net_ret"] = _cost_adjust(strat["gross_ret"], args.cost_bps)
    strat.to_csv(OUT / "strategy_daily.csv", index=False)
    yearly = strat.assign(year=strat["trade_date"].dt.year).groupby("year")["net_ret"].apply(lambda s: pd.Series(metrics(s))).reset_index()
    yearly.to_csv(OUT / "strategy_yearly.csv", index=False)
    board = pd.DataFrame([metrics(strat["net_ret"])])
    board["avg_names"] = strat["n_names"].mean()
    board["avg_industries"] = strat["n_industries"].mean()
    board["cost_bps"] = args.cost_bps
    board["exec_mode"] = args.exec_mode
    board.to_csv(OUT / "strategy_board.csv", index=False)

    cost_rows = []
    for cost in [0, 10, 15, 30]:
        net = strat["gross_ret"] - cost / 10000.0
        m = metrics(net)
        m["cost_bps"] = cost
        cost_rows.append(m)
    pd.DataFrame(cost_rows).to_csv(OUT / "cost_sensitivity.csv", index=False)

    print("factor_board")
    print(factor.sort_values(["factor", "ret_horizon"]).to_string(index=False))
    print("\nstrategy_board")
    print(board.to_string(index=False))
    print("\nyearly")
    print(yearly.to_string(index=False))
    print("\nheat_state")
    print(heat_state_report.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
