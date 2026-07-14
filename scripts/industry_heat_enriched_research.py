#!/usr/bin/env python3
"""Industry beta gate + intra-industry alpha research with extra confirmation data.

This is a lightweight research harness for the short-cycle theme:
1. identify hot industries
2. validate extra confirmation sources on top of the hot-state gate
3. test simple intra-industry alpha ranks

The new data sources included here are:
- margin_detail
- forecast
- express
- fina_indicator
- block_trade
- hsgt_top10

The script is intentionally research-oriented: it writes a few compact CSVs
instead of building a production module.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "industry_heat_enriched_research"
sys.path.insert(0, str(ROOT / "short_alpha_admission_system" / "src"))

from short_alpha_admission.data import (  # noqa: E402
    block_trade,
    daily_basic,
    express,
    fina_indicator,
    forecast,
    hsgt,
    hsgt_top10,
    industry,
    limit_panel,
    margin_detail,
    moneyflow,
    keyword_news,
    repurchase,
    stk_holdernumber,
    top10_floatholders,
    top10_holders,
    stock_panel,
    ths_member,
    ths_theme,
    universe,
    zscore,
)


def _to_dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _latest_snapshot(events: pd.DataFrame, date_col: str, value_cols: list[str]) -> pd.DataFrame:
    if events.empty:
        return events
    keep = ["stock_code", date_col, *value_cols]
    keep = [c for c in keep if c in events.columns]
    events = events[keep].dropna(subset=["stock_code", date_col]).copy()
    events[date_col] = _to_dt(events[date_col])
    events = events.sort_values(["stock_code", date_col])
    return events


def _rank_ic(frame: pd.DataFrame, factor: str, ret: str) -> float:
    vals = []
    for _, g in frame.groupby("trade_date"):
        sub = g[[factor, ret]].dropna()
        if len(sub) < 10:
            continue
        vals.append(sub[factor].corr(sub[ret], method="spearman"))
    vals = pd.Series(vals).dropna()
    return float(vals.mean()) if not vals.empty else float("nan")


def build_panel(root: Path, start: str, end: str | None, pool: str) -> pd.DataFrame:
    codes = universe(root, pool)
    panel = stock_panel(root, codes, start, end)
    if panel.empty:
        return panel
    panel["trade_date"] = _to_dt(panel["trade_date"])
    panel = panel.sort_values(["stock_code", "trade_date"]).copy()
    g = panel.groupby("stock_code", group_keys=False)
    panel["ret_1d"] = g["close"].pct_change()
    panel["ret_3d"] = g["close"].pct_change(3)
    panel["ret_5d"] = g["close"].pct_change(5)
    panel["fwd_ret_3d"] = g["close"].shift(-3) / panel["close"] - 1
    panel["fwd_ret_5d"] = g["close"].shift(-5) / panel["close"] - 1
    panel["next_open_ret"] = g["open"].shift(-1) / panel["close"] - 1
    if "vwap" not in panel.columns:
        panel["vwap"] = panel["amount"] / panel["volume"].replace(0, np.nan)
    else:
        vwap_med = pd.to_numeric(panel["vwap"], errors="coerce").div(pd.to_numeric(panel["close"], errors="coerce")).replace([np.inf, -np.inf], np.nan).median()
        if pd.notna(vwap_med) and vwap_med < 0.3:
            panel["vwap"] = pd.to_numeric(panel["vwap"], errors="coerce") * 10.0
    panel["next_vwap_ret"] = g["vwap"].shift(-1) / panel["close"] - 1
    panel["turnover_rate"] = pd.to_numeric(panel.get("turnover_rate"), errors="coerce")
    panel["is_st"] = pd.to_numeric(panel.get("is_st"), errors="coerce").fillna(False).astype(bool) if "is_st" in panel.columns else False

    ind = industry(root)
    if not ind.empty:
        panel = panel.merge(ind, on="stock_code", how="left")
    panel["industry_l2"] = panel.get("industry_l2", panel.get("industry", "UNKNOWN")).fillna("UNKNOWN")

    db = daily_basic(root, codes)
    if not db.empty:
        keep = [c for c in ["stock_code", "trade_date", "circ_mv", "total_mv", "turnover_rate_f", "turnover_rate", "volume_ratio"] if c in db.columns]
        panel = panel.merge(db[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    if "turnover_rate" in panel.columns:
        panel["turnover_rate"] = pd.to_numeric(panel["turnover_rate"], errors="coerce")
    elif "turnover_rate_f" in panel.columns:
        panel["turnover_rate"] = pd.to_numeric(panel["turnover_rate_f"], errors="coerce")
    else:
        panel["turnover_rate"] = np.nan

    lim = limit_panel(root, codes)
    if not lim.empty:
        keep = [c for c in ["stock_code", "trade_date", "up_limit", "down_limit"] if c in lim.columns]
        panel = panel.merge(lim[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    panel["is_limit_up"] = panel.get("up_limit").notna() & panel["close"].ge(panel["up_limit"] * 0.999) if "up_limit" in panel.columns else False
    panel["is_limit_down"] = panel.get("down_limit").notna() & panel["close"].le(panel["down_limit"] * 1.001) if "down_limit" in panel.columns else False

    mf = moneyflow(root, codes)
    if not mf.empty:
        keep = [c for c in ["stock_code", "trade_date", "net_mf_amount", "buy_lg_amount", "sell_lg_amount"] if c in mf.columns]
        panel = panel.merge(mf[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
        panel["mf_ratio"] = pd.to_numeric(panel.get("net_mf_amount"), errors="coerce") / pd.to_numeric(panel.get("amount"), errors="coerce").replace(0, np.nan)
    else:
        panel["mf_ratio"] = np.nan

    md = margin_detail(root, codes)
    if not md.empty:
        keep = [c for c in ["stock_code", "trade_date", "rzye", "rzmre"] if c in md.columns]
        md = md[keep].dropna(subset=["stock_code", "trade_date"]).copy()
        md["rzye"] = pd.to_numeric(md.get("rzye"), errors="coerce")
        md["rzmre"] = pd.to_numeric(md.get("rzmre"), errors="coerce")
        md["rzye_chg"] = md.groupby("stock_code")["rzye"].pct_change()
        panel = panel.merge(md.drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    else:
        panel["rzye"] = np.nan
        panel["rzmre"] = np.nan
        panel["rzye_chg"] = np.nan

    # event overlays on announcement dates, treated as public information available after the date
    f = forecast(root, codes)
    if not f.empty:
        f = _latest_snapshot(f, "ann_date", ["type", "p_change_min", "p_change_max", "net_profit_min", "net_profit_max"])
        f["forecast_up"] = pd.to_numeric(f.get("p_change_min"), errors="coerce").gt(0) | pd.to_numeric(f.get("net_profit_min"), errors="coerce").gt(0)
        f["forecast_down"] = pd.to_numeric(f.get("p_change_max"), errors="coerce").lt(0) | pd.to_numeric(f.get("net_profit_max"), errors="coerce").lt(0)
        f["forecast_net"] = f["forecast_up"].astype(float) - f["forecast_down"].astype(float)
        f = f.merge(ind, on="stock_code", how="left", suffixes=("", "_ind"))
        f["trade_date"] = f["ann_date"]
    else:
        f = pd.DataFrame(columns=["stock_code", "trade_date", "forecast_net"])

    e = express(root, codes)
    if not e.empty:
        e = _latest_snapshot(e, "ann_date", ["revenue", "total_assets"])
        e["revenue"] = pd.to_numeric(e.get("revenue"), errors="coerce")
        e["express_score"] = zscore(e["revenue"].fillna(0))
        e = e.merge(ind, on="stock_code", how="left", suffixes=("", "_ind"))
        e["trade_date"] = e["ann_date"]
    else:
        e = pd.DataFrame(columns=["stock_code", "trade_date", "express_score"])

    fi = fina_indicator(root, codes)
    if not fi.empty:
        keep = [c for c in ["stock_code", "pub_date", "stat_date", "roe", "debt_to_assets", "current_ratio", "ocf_to_profit"] if c in fi.columns]
        fi = fi[keep].dropna(subset=["stock_code", "pub_date"]).copy()
        fi["roe"] = pd.to_numeric(fi.get("roe"), errors="coerce")
        fi["debt_to_assets"] = pd.to_numeric(fi.get("debt_to_assets"), errors="coerce")
        fi["quality_score"] = zscore(fi["roe"].fillna(0)) - zscore(fi["debt_to_assets"].fillna(fi["debt_to_assets"].median() if fi["debt_to_assets"].notna().any() else 0))
        fi = fi.merge(ind, on="stock_code", how="left", suffixes=("", "_ind"))
        fi["trade_date"] = fi["pub_date"]
    else:
        fi = pd.DataFrame(columns=["stock_code", "trade_date", "quality_score"])

    bt = block_trade(root)
    if not bt.empty:
        bt = bt.dropna(subset=["stock_code", "trade_date"]).copy()
        bt["amount"] = pd.to_numeric(bt.get("amount"), errors="coerce")
        bt["block_trade_amount"] = bt["amount"]
        bt = bt.merge(ind, on="stock_code", how="left", suffixes=("", "_ind"))
    else:
        bt = pd.DataFrame(columns=["stock_code", "trade_date", "block_trade_amount"])

    top10 = hsgt_top10(root)
    if not top10.empty:
        top10 = top10.dropna(subset=["stock_code", "trade_date"]).copy()
        top10["net_amount"] = pd.to_numeric(top10.get("net_amount"), errors="coerce")
    else:
        top10 = pd.DataFrame(columns=["stock_code", "trade_date", "net_amount"])

    holders = top10_holders(root)
    if not holders.empty:
        holders = holders.dropna(subset=["stock_code", "end_date"]).copy()
        holders["hold_ratio"] = pd.to_numeric(holders.get("hold_ratio"), errors="coerce")
        holders["holder_rank"] = holders.groupby(["stock_code", "end_date"])["hold_ratio"].rank(ascending=False, method="first")
        holders = holders.sort_values(["stock_code", "end_date", "holder_rank"])
        holder_agg = holders.groupby(["stock_code", "end_date"]).agg(
            top_holder_ratio=("hold_ratio", "max"),
            top10_holder_ratio=("hold_ratio", "sum"),
            holder_ratio_std=("hold_ratio", "std"),
        ).reset_index()
    else:
        holder_agg = pd.DataFrame(columns=["stock_code", "end_date", "top_holder_ratio", "top10_holder_ratio", "holder_ratio_std"])

    float_holders = top10_floatholders(root)
    if not float_holders.empty:
        float_holders = float_holders.dropna(subset=["stock_code", "end_date"]).copy()
        float_holders["hold_ratio"] = pd.to_numeric(float_holders.get("hold_ratio"), errors="coerce")
        float_holder_agg = float_holders.groupby(["stock_code", "end_date"]).agg(
            float_top_holder_ratio=("hold_ratio", "max"),
            float_top10_holder_ratio=("hold_ratio", "sum"),
        ).reset_index()
    else:
        float_holder_agg = pd.DataFrame(columns=["stock_code", "end_date", "float_top_holder_ratio", "float_top10_holder_ratio"])

    holdernum = stk_holdernumber(root)
    if not holdernum.empty:
        holdernum = holdernum.dropna(subset=["stock_code", "trade_date"]).copy()
        holdernum["holder_num"] = pd.to_numeric(holdernum.get("holder_num"), errors="coerce")
        holdernum = holdernum.sort_values(["stock_code", "trade_date"])
        holdernum["holder_num_chg"] = holdernum.groupby("stock_code")["holder_num"].diff()
    else:
        holdernum = pd.DataFrame(columns=["stock_code", "trade_date", "holder_num", "holder_num_chg"])

    rep = repurchase(root)
    if not rep.empty:
        rep = rep.dropna(subset=["stock_code"]).copy()
        rep["repurchase_flag"] = 1.0
    else:
        rep = pd.DataFrame(columns=["stock_code", "repurchase_flag"])

    news = keyword_news(root)
    if not news.empty:
        news = news.dropna(subset=["stock_code"]).copy()
        if "发布时间" in news.columns:
            news["trade_date"] = pd.to_datetime(news["发布时间"], errors="coerce")
        elif "trade_date" not in news.columns:
            news["trade_date"] = pd.NaT
        news["news_count"] = 1.0
        pos_words = r"增持|回购|中标|订单|盈利|扭亏|提价|扩产|高增长|超预期|改善"
        neg_words = r"减持|处罚|亏损|下滑|风险|诉讼|终止|减弱|承压|暴雷"
        title = news.get("新闻标题", pd.Series("", index=news.index)).astype(str)
        body = news.get("新闻内容", pd.Series("", index=news.index)).astype(str)
        text = title + " " + body
        news["news_sent"] = text.str.contains(pos_words, regex=True, na=False).astype(float) - text.str.contains(neg_words, regex=True, na=False).astype(float)
    else:
        news = pd.DataFrame(columns=["stock_code", "trade_date", "news_count", "news_sent"])

    panel["float_mv"] = pd.to_numeric(panel.get("circ_mv"), errors="coerce")
    panel["low_turn_strong"] = (
        zscore(panel.groupby("stock_code")["ret_3d"].transform("mean").fillna(0))
        + zscore((-panel["turnover_rate"]).fillna(0))
        + zscore((panel["close"] / panel.groupby("stock_code")["close"].transform(lambda s: s.rolling(20, min_periods=5).max()).replace(0, np.nan)).fillna(0))
    )
    panel["pullback_strong"] = (
        zscore(panel["ret_5d"].fillna(0))
        + zscore((-panel["ret_3d"].fillna(0)))
        + zscore(panel["mf_ratio"].fillna(0))
        + zscore((panel["close"] / panel.groupby("stock_code")["close"].transform(lambda s: s.rolling(20, min_periods=5).max()).replace(0, np.nan)).fillna(0))
    )

    if not holder_agg.empty:
        holder_agg["trade_date"] = pd.to_datetime(holder_agg["end_date"], errors="coerce")
        panel = panel.merge(holder_agg.drop(columns=["end_date"]), on=["stock_code", "trade_date"], how="left")
    if not float_holder_agg.empty:
        float_holder_agg["trade_date"] = pd.to_datetime(float_holder_agg["end_date"], errors="coerce")
        panel = panel.merge(float_holder_agg.drop(columns=["end_date"]), on=["stock_code", "trade_date"], how="left")
    if not holdernum.empty:
        panel = panel.merge(holdernum[["stock_code", "trade_date", "holder_num", "holder_num_chg"]], on=["stock_code", "trade_date"], how="left")
    if not rep.empty:
        panel = panel.merge(rep[["stock_code", "repurchase_flag"]].drop_duplicates("stock_code"), on="stock_code", how="left")
    if not news.empty:
        news["trade_date"] = pd.to_datetime(news["trade_date"], errors="coerce")
        news = news.groupby(["stock_code", "trade_date"], as_index=False).agg(news_count=("news_count", "sum"), news_sent=("news_sent", "sum"))
        panel = panel.merge(news, on=["stock_code", "trade_date"], how="left")
    for col in ["top_holder_ratio", "top10_holder_ratio", "holder_ratio_std", "float_top_holder_ratio", "float_top10_holder_ratio", "holder_num", "holder_num_chg", "repurchase_flag", "news_count", "news_sent"]:
        if col not in panel.columns:
            panel[col] = np.nan
    return panel, f, e, fi, bt, top10


def build_heat(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby(["trade_date", "industry_l2"], dropna=False)
    ind = g.agg(
        n_stocks=("stock_code", "nunique"),
        ind_ret_1d=("ret_1d", "mean"),
        ind_ret_3d=("ret_3d", "mean"),
        ind_ret_5d=("ret_5d", "mean"),
        up_ratio=("ret_1d", lambda s: float((s > 0).mean())),
        gt3_ratio=("ret_1d", lambda s: float((s > 0.03).mean())),
        high_ratio=("close", lambda s: float((s >= s.max()).mean())),
        limit_up_count=("is_limit_up", "sum"),
        limit_down_count=("is_limit_down", "sum"),
        amount=("amount", "sum"),
        turnover=("turnover_rate", "mean"),
        mf_ratio=("mf_ratio", "mean"),
        rzye_chg=("rzye_chg", "mean"),
    ).reset_index()
    market = panel.groupby("trade_date").agg(mkt_ret=("ret_1d", "mean"), mkt_amount=("amount", "sum")).reset_index()
    ind = ind.merge(market, on="trade_date", how="left")
    ind["excess_1d"] = ind["ind_ret_1d"] - ind["mkt_ret"]
    ind["breadth"] = (ind["up_ratio"] + ind["gt3_ratio"] + ind["high_ratio"]) / 3.0
    ind["limit_net"] = (ind["limit_up_count"] - ind["limit_down_count"]) / ind["n_stocks"].replace(0, np.nan)
    ind["amount_z20"] = ind.groupby("industry_l2")["amount"].transform(lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0))
    ind["turnover_z20"] = ind.groupby("industry_l2")["turnover"].transform(lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0))
    ind["heat_score"] = zscore(ind["excess_1d"].fillna(0)) + zscore(ind["breadth"].fillna(0)) + zscore(ind["amount_z20"].fillna(0)) + zscore(ind["limit_up_count"].fillna(0)) - zscore(ind["turnover_z20"].fillna(0))
    pct = ind.groupby("trade_date")["heat_score"].transform(lambda s: s.rank(pct=True))
    ind["heat_state"] = "retreat"
    ind.loc[(pct >= 0.8) & (ind["breadth"] >= ind.groupby("trade_date")["breadth"].transform("median")), "heat_state"] = "diffusion"
    ind.loc[(pct >= 0.8) & (ind["breadth"] < ind.groupby("trade_date")["breadth"].transform("median")), "heat_state"] = "climax"
    ind.loc[(pct < 0.4) & (ind["excess_1d"] >= 0), "heat_state"] = "ignition"
    return ind


def _strategy_backtest(df: pd.DataFrame, top_industries: int, top_names: int, cost_bps: float) -> pd.DataFrame:
    rows = []
    hot = df[df["heat_state"].eq("diffusion")].copy()
    if hot.empty:
        return pd.DataFrame()
    hot["industry_rank"] = hot.groupby("trade_date")["heat_score"].rank(ascending=False, method="first")
    hot = hot[hot["industry_rank"] <= top_industries].copy()
    for dt, g in hot.groupby("trade_date"):
        cand = g.dropna(subset=["low_turn_strong", "pullback_strong"]).copy()
        if cand.empty:
            continue
        cand["combo"] = 0.65 * cand["low_turn_strong"] + 0.35 * cand["pullback_strong"]
        sel = cand.sort_values("combo", ascending=False).groupby("industry_l2", group_keys=False).head(top_names)
        if sel.empty:
            continue
        gross = float(sel["next_open_ret"].mean())
        rows.append({
            "trade_date": dt,
            "n_names": int(len(sel)),
            "n_industries": int(sel["industry_l2"].nunique()),
            "gross_ret": gross,
            "net_ret": gross - cost_bps / 10000.0,
            "avg_amount": float(pd.to_numeric(sel["amount"], errors="coerce").mean()),
        })
    return pd.DataFrame(rows)


def _daily_state_ic(panel: pd.DataFrame, factor: str, target: str = "excess_1d") -> dict:
    sub = panel.dropna(subset=[factor, target]).copy()
    if sub.empty:
        return {"factor": factor, "rank_ic": np.nan, "n_rows": 0, "n_days": 0}
    vals = []
    for _, g in sub.groupby("trade_date"):
        tmp = g[[factor, target]].dropna()
        if len(tmp) < 5:
            continue
        vals.append(tmp[factor].corr(tmp[target], method="spearman"))
    vals = pd.Series(vals).dropna()
    return {
        "factor": factor,
        "rank_ic": float(vals.mean()) if not vals.empty else np.nan,
        "n_rows": int(len(sub)),
        "n_days": int(sub["trade_date"].nunique()),
    }


def _metrics(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna().sort_index()
    if s.empty:
        return {"n_days": 0, "mean": np.nan, "sharpe": np.nan, "max_drawdown": np.nan, "win_rate": np.nan, "total_return": np.nan}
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
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    panel, f, e, fi, bt, top10 = build_panel(ROOT, args.start, args.end, args.pool)
    heat = build_heat(panel)
    df = panel.merge(heat[["trade_date", "industry_l2", "heat_state", "heat_score", "breadth", "excess_1d"]], on=["trade_date", "industry_l2"], how="left")
    df["is_hot_industry"] = df["heat_state"].eq("diffusion")

    # daily industry overlay for extra data sources
    overlays = []
    if not f.empty:
        overlays.append(f.groupby(["trade_date", "industry_l2"], dropna=False).agg(forecast_net=("forecast_net", "mean")).reset_index())
    if not e.empty:
        overlays.append(e.groupby(["trade_date", "industry_l2"], dropna=False).agg(express_score=("express_score", "mean")).reset_index())
    if not fi.empty:
        overlays.append(fi.groupby(["trade_date", "industry_l2"], dropna=False).agg(quality_score=("quality_score", "mean")).reset_index())
    if not bt.empty:
        overlays.append(bt.groupby(["trade_date", "industry_l2"], dropna=False).agg(block_trade_amount=("block_trade_amount", "sum")).reset_index())
    if not top10.empty:
        overlays.append(top10.groupby(["trade_date", "stock_code"], dropna=False).agg(north_net=("net_amount", "mean")).reset_index())

    if overlays:
        from functools import reduce
        merged_overlay = reduce(lambda l, r: l.merge(r, how="outer"), overlays)
    else:
        merged_overlay = pd.DataFrame()

    heat_state_report = (
        heat.groupby("heat_state")
        .agg(
            days=("trade_date", "nunique"),
            mean_heat=("heat_score", "mean"),
            mean_excess_1d=("excess_1d", "mean"),
            mean_ret_3d=("ind_ret_3d", "mean"),
            mean_ret_5d=("ind_ret_5d", "mean"),
        )
        .reset_index()
        .sort_values("mean_heat", ascending=False)
    )

    factor_rows = []
    for fac in ["low_turn_strong", "pullback_strong"]:
        for ret in ["fwd_ret_3d", "fwd_ret_5d", "next_open_ret", "next_vwap_ret"]:
            sub = df[df["is_hot_industry"]].dropna(subset=[fac, ret]).copy()
            if sub.empty:
                continue
            ic = _rank_ic(sub, fac, ret)
            q = sub.groupby("trade_date")[fac].transform(lambda s: s.rank(pct=True))
            top = sub.loc[q >= 0.8, ret].mean()
            bot = sub.loc[q <= 0.2, ret].mean()
            factor_rows.append({"factor": fac, "ret_horizon": ret, "rank_ic": ic, "top_mean": top, "bot_mean": bot, "spread": top - bot, "n_rows": int(len(sub)), "n_days": int(sub["trade_date"].nunique())})
    factor_board = pd.DataFrame(factor_rows).sort_values(["factor", "ret_horizon"])

    # extra source board
    source_rows = []
    if not f.empty:
        source_rows.append({"source": "forecast", "rows": int(len(f)), "stocks": int(f["stock_code"].nunique()), "days": int(f["trade_date"].nunique()), "signal": float(pd.to_numeric(f.get("forecast_net"), errors="coerce").mean())})
    if not e.empty:
        source_rows.append({"source": "express", "rows": int(len(e)), "stocks": int(e["stock_code"].nunique()), "days": int(e["trade_date"].nunique()), "signal": float(pd.to_numeric(e.get("express_score"), errors="coerce").mean())})
    if not fi.empty:
        source_rows.append({"source": "fina_indicator", "rows": int(len(fi)), "stocks": int(fi["stock_code"].nunique()), "days": int(fi["trade_date"].nunique()), "signal": float(pd.to_numeric(fi.get("quality_score"), errors="coerce").mean())})
    if not bt.empty:
        source_rows.append({"source": "block_trade", "rows": int(len(bt)), "stocks": int(bt["stock_code"].nunique()), "days": int(bt["trade_date"].nunique()), "signal": float(pd.to_numeric(bt.get("block_trade_amount"), errors="coerce").mean())})
    if not top10.empty:
        source_rows.append({"source": "hsgt_top10", "rows": int(len(top10)), "stocks": int(top10["stock_code"].nunique()), "days": int(top10["trade_date"].nunique()), "signal": float(pd.to_numeric(top10.get("net_amount"), errors="coerce").mean())})
    source_board = pd.DataFrame(source_rows)

    source_ic_rows = []
    if not f.empty:
        f2 = heat.merge(f[["trade_date", "industry_l2", "forecast_net"]].dropna(), on=["trade_date", "industry_l2"], how="inner")
        source_ic_rows.append(_daily_state_ic(f2, "forecast_net", "excess_1d"))
    if not fi.empty:
        fi2 = heat.merge(fi[["trade_date", "industry_l2", "quality_score"]].dropna(), on=["trade_date", "industry_l2"], how="inner")
        source_ic_rows.append(_daily_state_ic(fi2, "quality_score", "excess_1d"))
    if not bt.empty:
        bt2 = heat.merge(bt[["trade_date", "industry_l2", "block_trade_amount"]].dropna(), on=["trade_date", "industry_l2"], how="inner")
        source_ic_rows.append(_daily_state_ic(bt2, "block_trade_amount", "excess_1d"))
    if not top10.empty:
        # top10 is stock-level, so treat it as a stock-level confirmation overlay
        top10["net_amount"] = pd.to_numeric(top10.get("net_amount"), errors="coerce")
        source_ic_rows.append({"factor": "hsgt_top10_net_amount", "rank_ic": np.nan, "n_rows": int(len(top10)), "n_days": int(top10["trade_date"].nunique())})
    source_ic_board = pd.DataFrame(source_ic_rows)

    strategy = _strategy_backtest(df, args.top_industries, args.top_names, args.cost_bps)
    if not strategy.empty:
        strategy = strategy.sort_values("trade_date").reset_index(drop=True)
    strat_metrics = _metrics(strategy.set_index("trade_date")["net_ret"]) if not strategy.empty else _metrics(pd.Series(dtype=float))

    yearly_rows = []
    if not strategy.empty:
        for year, g in strategy.assign(year=strategy["trade_date"].dt.year).groupby("year"):
            m = _metrics(g["net_ret"])
            m["year"] = int(year)
            yearly_rows.append(m)
    yearly = pd.DataFrame(yearly_rows)

    heat.to_csv(OUT / "industry_heat_daily.csv", index=False)
    df.to_csv(OUT / "stock_panel_enriched.csv", index=False)
    if not merged_overlay.empty:
        merged_overlay.to_csv(OUT / "source_overlay_daily.csv", index=False)
    heat_state_report.to_csv(OUT / "heat_state_report.csv", index=False)
    factor_board.to_csv(OUT / "factor_board.csv", index=False)
    source_board.to_csv(OUT / "source_board.csv", index=False)
    if not source_ic_board.empty:
        source_ic_board.to_csv(OUT / "source_ic_board.csv", index=False)
    strategy.to_csv(OUT / "strategy_daily.csv", index=False)
    pd.DataFrame([strat_metrics]).to_csv(OUT / "strategy_board.csv", index=False)
    if not yearly.empty:
        yearly.to_csv(OUT / "yearly_board.csv", index=False)

    print("heat_state")
    print(heat_state_report.to_string(index=False))
    print("\nfactor_board")
    print(factor_board.to_string(index=False))
    print("\nsource_board")
    print(source_board.to_string(index=False))
    if not source_ic_board.empty:
        print("\nsource_ic_board")
        print(source_ic_board.to_string(index=False))
    print("\nstrategy_board")
    print(pd.DataFrame([strat_metrics]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
