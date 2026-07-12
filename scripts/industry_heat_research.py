#!/usr/bin/env python3
"""Industry heat diffusion + intra-industry alpha research starter.

Outputs:
- industry heat daily panel
- heat-state grouped forward returns
- intra-industry candidate factor IC board
- simple beta+alpha basket backtest for a few candidate rules
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "industry_heat_research"


def to_stock_code(code: str) -> str:
    if not isinstance(code, str):
        code = str(code)
    code = code.strip()
    if "." in code and code[-2:].upper() in {"SH", "SZ", "BJ"}:
        body, suffix = code.split(".", 1)
        return f"{suffix.lower()}.{body.zfill(6)}"
    digits = "".join(ch for ch in code if ch.isdigit())
    if len(digits) < 6:
        return ""
    digits = digits[-6:]
    prefix = "sh" if digits.startswith(("5", "6", "9")) else "sz"
    return f"{prefix}.{digits}"


def read_universe() -> list[str]:
    files = sorted((DATA / "stocks").glob("*.parquet"))
    return [p.stem.replace("_", ".") for p in files]


def cross_z(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def choose_turnover_col(df: pd.DataFrame) -> str | None:
    for c in ["turnover_rate", "turnover_rate_db", "turnover_rate_px"]:
        if c in df.columns:
            return c
    return None


def load_stock_panel(start: str, end: str | None) -> pd.DataFrame:
    frames = []
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else None
    for path in sorted((DATA / "stocks").glob("*.parquet")):
        df = pd.read_parquet(path)
        if "trade_date" not in df.columns:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df = df[df["trade_date"] >= start_ts]
        if end_ts is not None:
            df = df[df["trade_date"] <= end_ts]
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        raise RuntimeError("No stock panel loaded")
    panel = pd.concat(frames, ignore_index=True)
    panel["stock_code"] = panel["stock_code"].map(to_stock_code)
    panel = panel.sort_values(["stock_code", "trade_date"])
    return panel


def add_labels(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["stock_code", "trade_date"]).copy()
    g = panel.groupby("stock_code", group_keys=False)
    panel["ret_1d"] = g["close"].pct_change()
    panel["ret_3d"] = g["close"].pct_change(3)
    panel["ret_5d"] = g["close"].pct_change(5)
    panel["fwd_ret_1d"] = g["close"].shift(-1) / panel["close"] - 1
    panel["fwd_ret_3d"] = g["close"].shift(-3) / panel["close"] - 1
    panel["fwd_ret_5d"] = g["close"].shift(-5) / panel["close"] - 1
    panel["fwd_ret_10d"] = g["close"].shift(-10) / panel["close"] - 1
    panel["next_open_ret"] = g["open"].shift(-1) / panel["close"] - 1
    panel["next_vwap_ret"] = g["vwap"].shift(-1) / panel["close"] - 1
    panel["amount"] = pd.to_numeric(panel.get("amount"), errors="coerce")
    panel["volume"] = pd.to_numeric(panel.get("volume"), errors="coerce")
    if "turnover_rate" in panel.columns:
        panel["turnover_rate_px"] = pd.to_numeric(panel["turnover_rate"], errors="coerce")
    else:
        panel["turnover_rate_px"] = np.nan
    if "vwap" not in panel.columns and {"amount", "volume"}.issubset(panel.columns):
        panel["vwap"] = panel["amount"] / panel["volume"].replace(0, np.nan)
    return panel


def load_industry() -> pd.DataFrame:
    path = DATA / "industry" / "industry_2026-06.parquet"
    df = pd.read_parquet(path)
    df["stock_code"] = df["stock_code"].map(to_stock_code)
    if "industry_l2" not in df.columns:
        df["industry_l2"] = df["industry"]
    if "industry_l1" not in df.columns:
        df["industry_l1"] = df["industry"]
    stock_basic = DATA / "tushare" / "stock_basic" / "static.parquet"
    if stock_basic.exists():
        sb = pd.read_parquet(stock_basic)
        if "stock_code" in sb.columns and "industry" in sb.columns:
            sb["stock_code"] = sb["stock_code"].map(to_stock_code)
            sb = sb[["stock_code", "industry"]].drop_duplicates("stock_code")
            df = df.merge(sb, on="stock_code", how="left", suffixes=("", "_sb"))
            df["industry"] = df["industry"].fillna(df.get("industry_sb"))
            if "industry_sb" in df.columns:
                df = df.drop(columns=["industry_sb"])
    return df[["stock_code", "industry_l1", "industry_l2", "industry", "industry_code"]]


def load_daily_basic() -> pd.DataFrame:
    path = DATA / "tushare" / "daily_basic" / "all_daily_basic.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if "ts_code" in df.columns and "stock_code" not in df.columns:
        df["stock_code"] = df["ts_code"].map(to_stock_code)
    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    return df


def load_moneyflow() -> pd.DataFrame:
    frames = []
    for path in sorted((DATA / "tushare" / "moneyflow").glob("*.parquet")):
        df = pd.read_parquet(path)
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        if "stock_code" not in df.columns:
            df["stock_code"] = path.stem.replace("_", ".")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_limits() -> pd.DataFrame:
    frames = []
    for path in sorted((DATA / "tushare" / "stk_limit").glob("*.parquet")):
        df = pd.read_parquet(path)
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        if "stock_code" not in df.columns:
            df["stock_code"] = path.stem.replace("_", ".")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_panel(start: str, end: str | None) -> pd.DataFrame:
    panel = load_stock_panel(start, end)
    panel = add_labels(panel)
    ind = load_industry()
    panel = panel.merge(ind, on="stock_code", how="left")
    panel["industry_l2"] = panel["industry_l2"].fillna(panel["industry"]).fillna("UNKNOWN")
    db = load_daily_basic()
    if not db.empty:
        keep = [c for c in ["stock_code", "trade_date", "circ_mv", "total_mv", "turnover_rate", "volume_ratio", "pe", "pb"] if c in db.columns]
        panel = panel.merge(db[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
        if "turnover_rate_y" in panel.columns:
            panel = panel.rename(columns={"turnover_rate_y": "turnover_rate_db"})
        if "turnover_rate_x" in panel.columns:
            panel = panel.rename(columns={"turnover_rate_x": "turnover_rate_px"})
        if "turnover_rate" not in panel.columns and "turnover_rate_db" in panel.columns:
            panel["turnover_rate"] = panel["turnover_rate_db"]
        elif "turnover_rate" not in panel.columns:
            panel["turnover_rate"] = panel.get("turnover_rate_px")
    mf = load_moneyflow()
    if not mf.empty:
        mf_cols = [c for c in ["stock_code", "trade_date", "net_mf_amount", "buy_lg_amount", "sell_lg_amount", "buy_elg_vol", "sell_elg_vol"] if c in mf.columns]
        panel = panel.merge(mf[mf_cols].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    limits = load_limits()
    if not limits.empty:
        lim_cols = [c for c in ["stock_code", "trade_date", "up_limit", "down_limit"] if c in limits.columns]
        panel = panel.merge(limits[lim_cols].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
        panel["is_limit_up"] = panel["close"] >= panel["up_limit"] * 0.999
        panel["is_limit_down"] = panel["close"] <= panel["down_limit"] * 1.001
    else:
        panel["is_limit_up"] = False
        panel["is_limit_down"] = False
    panel["is_st"] = panel.get("is_st", False)
    panel["is_tradeable"] = (
        ~panel["is_limit_up"].fillna(False)
        & ~panel["is_limit_down"].fillna(False)
        & ~panel["is_st"].fillna(False)
        & panel["close"].gt(0)
    )
    return panel


def build_industry_heat(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = panel.groupby(["trade_date", "industry_l2"], dropna=False)
    ind = g.agg(
        n_stocks=("stock_code", "nunique"),
        circ_mv=("circ_mv", "sum"),
        total_mv=("total_mv", "sum"),
        ind_ret_1d=("ret_1d", "mean"),
        ind_ret_3d=("ret_3d", "mean"),
        ind_ret_5d=("ret_5d", "mean"),
        ind_median_ret=("ret_1d", "median"),
        ind_up_ratio=("ret_1d", lambda s: float((s > 0).mean())),
        ind_pos3_ratio=("ret_1d", lambda s: float((s > 0.03).mean())),
        ind_gt3_ratio=("ret_1d", lambda s: float((s > 0.03).mean())),
        ind_gt5_ratio=("ret_1d", lambda s: float((s > 0.05).mean())),
        ind_new_high_ratio=("close", lambda s: float((s >= s.max()).mean())),
        ind_limit_up_count=("is_limit_up", "sum"),
        ind_limit_down_count=("is_limit_down", "sum"),
        ind_amount=("amount", "sum"),
        ind_turnover=("turnover_rate", "mean"),
        ind_flow=("net_mf_amount", "sum"),
        ind_dispersion=("ret_1d", lambda s: float(s.quantile(0.9) - s.quantile(0.1))),
    ).reset_index()
    market = panel.groupby("trade_date").agg(market_ret=("ret_1d", "mean"), market_amount=("amount", "sum")).reset_index()
    ind = ind.merge(market, on="trade_date", how="left")
    ind["ind_excess_ret"] = ind["ind_ret_1d"] - ind["market_ret"]
    ind["ind_amount_z20"] = ind.groupby("industry_l2")["ind_amount"].transform(lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0))
    ind["ind_turnover_change"] = ind.groupby("industry_l2")["ind_turnover"].transform(lambda s: s - s.rolling(20, min_periods=5).mean())
    ind["ind_flow_ratio"] = ind["ind_flow"] / ind["ind_amount"].replace(0, np.nan)
    ind["ind_limit_breadth"] = (ind["ind_limit_up_count"] - ind["ind_limit_down_count"]) / ind["n_stocks"].replace(0, np.nan)
    ind["ind_breadth"] = (ind["ind_up_ratio"] + ind["ind_pos3_ratio"] + ind["ind_new_high_ratio"]) / 3.0
    ind["ind_heat_score"] = (
        cross_z(ind["ind_excess_ret"])
        + cross_z(ind["ind_up_ratio"])
        + cross_z(ind["ind_pos3_ratio"])
        + cross_z(ind["ind_gt3_ratio"])
        + cross_z(ind["ind_gt5_ratio"])
        + cross_z(ind["ind_breadth"].fillna(0))
        + cross_z(ind["ind_amount_z20"].fillna(0))
        + cross_z(ind["ind_limit_up_count"].fillna(0))
        - cross_z(ind["ind_dispersion"].fillna(0))
    )
    ind["heat_state"] = "climax"
    heat_q = ind.groupby("trade_date")["ind_heat_score"].transform(lambda s: s.rank(pct=True))
    ind.loc[(heat_q >= 0.8) & (ind["ind_dispersion"] <= ind.groupby("trade_date")["ind_dispersion"].transform("median")), "heat_state"] = "diffusion"
    ind.loc[(heat_q >= 0.8) & (ind["ind_up_ratio"] <= 0.4), "heat_state"] = "climax"
    ind.loc[(heat_q < 0.4) & (ind["ind_excess_ret"] < 0), "heat_state"] = "retreat"
    ind.loc[(heat_q < 0.4) & (ind["ind_excess_ret"] >= 0), "heat_state"] = "ignition"
    return ind, market


def ic_by_group(panel: pd.DataFrame, factor: str, horizon: str) -> float:
    vals = []
    for _, g in panel.groupby("trade_date"):
        sub = g[[factor, horizon]].dropna()
        if len(sub) < 20:
            continue
        ic = sub[factor].corr(sub[horizon], method="spearman")
        if np.isfinite(ic):
            vals.append(ic)
    return float(np.nanmean(vals)) if vals else float("nan")


def factor_board(panel: pd.DataFrame, top_industries: set[str]) -> pd.DataFrame:
    work = panel[panel["industry_l2"].isin(top_industries) & panel["is_tradeable"]].copy()
    turn_col = choose_turnover_col(work)
    if turn_col is None:
        work["turnover_rate_eff"] = np.nan
        turn_col = "turnover_rate_eff"
    work["industry_ret_3d"] = work.groupby(["trade_date", "industry_l2"])["ret_3d"].transform("mean")
    work["industry_ret_5d"] = work.groupby(["trade_date", "industry_l2"])["ret_5d"].transform("mean")
    work["ind_alpha_3d"] = work["fwd_ret_3d"] - work["industry_ret_3d"]
    work["ind_alpha_5d"] = work["fwd_ret_5d"] - work["industry_ret_5d"]
    work["rel_str_3d"] = work["ret_3d"] - work["industry_ret_3d"]
    work["rel_str_5d"] = work["ret_5d"] - work["industry_ret_5d"]
    work["turnover_rank"] = work.groupby("trade_date")[turn_col].transform(lambda s: s.rank(pct=True))
    work["cap_rank"] = work.groupby("trade_date")["circ_mv"].transform(lambda s: s.rank(pct=True))
    work["day_high"] = work.groupby("trade_date")["high"].transform("max")
    work["near_high"] = 1 - (work["close"] / work["day_high"]).replace([np.inf, -np.inf], np.nan)
    work["vwap_gap"] = work["close"] / work["vwap"] - 1
    work["low_turn_strong"] = (
        work["rel_str_3d"].fillna(0)
        - work["turnover_rank"].fillna(0.5)
        - work["near_high"].fillna(0)
        - work["vwap_gap"].abs().fillna(0)
    )
    work["pullback_strong"] = (
        work["rel_str_5d"].fillna(0)
        - work["ret_1d"].fillna(0)
        - work["turnover_rank"].fillna(0.5) * 0.3
    )
    work["moneyflow_hold"] = work["net_mf_amount"].fillna(0) / work["amount"].replace(0, np.nan)
    work["beta_mom5_gate"] = work.groupby(["trade_date", "industry_l2"])["ret_5d"].transform("mean")
    work["limit_hot_gate"] = work.groupby(["trade_date", "industry_l2"])["is_limit_up"].transform("sum") / work.groupby(["trade_date", "industry_l2"])["stock_code"].transform("nunique").replace(0, np.nan)
    rows = []
    for name, factor, horizon in [
        ("low_turn_strong", "low_turn_strong", "ind_alpha_3d"),
        ("pullback_strong", "pullback_strong", "ind_alpha_3d"),
        ("moneyflow_hold", "moneyflow_hold", "ind_alpha_3d"),
        ("beta_mom5_gate", "beta_mom5_gate", "ind_alpha_3d"),
        ("limit_hot_gate", "limit_hot_gate", "ind_alpha_3d"),
        ("low_turn_strong_5d", "low_turn_strong", "ind_alpha_5d"),
        ("pullback_strong_5d", "pullback_strong", "ind_alpha_5d"),
        ("moneyflow_hold_5d", "moneyflow_hold", "ind_alpha_5d"),
    ]:
        rows.append(
            {
                "factor": name,
                "horizon": horizon,
                "mean_rank_ic": ic_by_group(work, factor, horizon),
                "sample_days": int(work["trade_date"].nunique()),
                "sample_rows": int(len(work)),
            }
        )
    return pd.DataFrame(rows)


def heat_group_report(ind: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in ["ind_ret_1d", "ind_ret_3d", "ind_ret_5d"]:
        q = ind.groupby("trade_date")[horizon].transform(lambda s: s.rank(pct=True))
        tmp = ind.copy()
        tmp["bucket"] = pd.cut(q, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=[1, 2, 3, 4, 5], include_lowest=True)
        for bucket, g in tmp.groupby("bucket"):
            if g.empty:
                continue
            rows.append(
                {
                    "horizon": horizon,
                    "bucket": int(bucket),
                    "n_rows": int(len(g)),
                    "mean_excess": float(g["ind_excess_ret"].mean()),
                    "mean_up_ratio": float(g["ind_up_ratio"].mean()),
                    "mean_dispersion": float(g["ind_dispersion"].mean()),
                    "mean_limit_up": float(g["ind_limit_up_count"].mean()),
                }
            )
    return pd.DataFrame(rows)


def basket_backtest(panel: pd.DataFrame, ind: pd.DataFrame, top_k: int, hold_days: int) -> pd.DataFrame:
    ind_score = ind[["trade_date", "industry_l2", "ind_heat_score", "heat_state"]].copy()
    selected = []
    for d, g in ind_score.groupby("trade_date"):
        top = g[g["heat_state"].eq("diffusion")].nlargest(top_k, "ind_heat_score")
        if top.empty:
            continue
        selected.append(top[["trade_date", "industry_l2"]])
    if not selected:
        return pd.DataFrame()
    selected = pd.concat(selected, ignore_index=True)
    work = panel.merge(selected, on=["trade_date", "industry_l2"], how="inner")
    work = work[work["is_tradeable"]].copy()
    turn_col = choose_turnover_col(work)
    if turn_col is None:
        work["turnover_rate_eff"] = np.nan
        turn_col = "turnover_rate_eff"
    work["industry_ret_3d"] = work.groupby(["trade_date", "industry_l2"])["ret_3d"].transform("mean")
    work["industry_ret_5d"] = work.groupby(["trade_date", "industry_l2"])["ret_5d"].transform("mean")
    work["rel_str_3d"] = work["ret_3d"] - work["industry_ret_3d"]
    work["rel_str_5d"] = work["ret_5d"] - work["industry_ret_5d"]
    work["turnover_rank"] = work.groupby("trade_date")[turn_col].transform(lambda s: s.rank(pct=True))
    work["day_high"] = work.groupby("trade_date")["high"].transform("max")
    work["near_high"] = 1 - (work["close"] / work["day_high"]).replace([np.inf, -np.inf], np.nan)
    work["vwap_gap"] = work["close"] / work["vwap"] - 1
    work["score_low_turn"] = (
        work["rel_str_3d"].fillna(0)
        - work["turnover_rank"].fillna(0.5)
        - work["near_high"].fillna(0)
        - work["vwap_gap"].abs().fillna(0)
    )
    work["score_pullback"] = work["rel_str_5d"].fillna(0) - work["ret_1d"].fillna(0) - work["turnover_rank"].fillna(0.5) * 0.3
    work["score_flow"] = work["net_mf_amount"].fillna(0) / work["amount"].replace(0, np.nan)
    rows = []
    for trade_date, g in work.groupby("trade_date"):
        for factor in ["score_low_turn", "score_pullback", "score_flow"]:
            sub = g[[factor, "fwd_ret_3d", "fwd_ret_5d", "industry_l2"]].dropna(subset=[factor, "fwd_ret_3d"])
            if sub.empty:
                continue
            pick = sub.nlargest(max(1, min(20, len(sub))), factor)
            rows.append(
                {
                    "trade_date": trade_date,
                    "factor": factor,
                    "n_picks": int(len(pick)),
                    "mean_fwd_ret_3d": float(pick["fwd_ret_3d"].mean()),
                    "mean_fwd_ret_5d": float(pick["fwd_ret_5d"].mean()),
                    "mean_industry_l2": int(pick["industry_l2"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def basket_daily_series(panel: pd.DataFrame, ind: pd.DataFrame, top_k: int) -> pd.DataFrame:
    ind_score = ind[["trade_date", "industry_l2", "ind_heat_score", "heat_state"]].copy()
    selected = []
    for d, g in ind_score.groupby("trade_date"):
        top = g[g["heat_state"].eq("diffusion")].nlargest(top_k, "ind_heat_score")
        if top.empty:
            continue
        selected.append(top[["trade_date", "industry_l2"]])
    if not selected:
        return pd.DataFrame()
    selected = pd.concat(selected, ignore_index=True)
    work = panel.merge(selected, on=["trade_date", "industry_l2"], how="inner")
    work = work[work["is_tradeable"]].copy()
    turn_col = choose_turnover_col(work)
    if turn_col is None:
        work["turnover_rate_eff"] = np.nan
        turn_col = "turnover_rate_eff"
    work["industry_ret_3d"] = work.groupby(["trade_date", "industry_l2"])["ret_3d"].transform("mean")
    work["rel_str_3d"] = work["ret_3d"] - work["industry_ret_3d"]
    work["turnover_rank"] = work.groupby("trade_date")[turn_col].transform(lambda s: s.rank(pct=True))
    work["day_high"] = work.groupby("trade_date")["high"].transform("max")
    work["near_high"] = 1 - (work["close"] / work["day_high"]).replace([np.inf, -np.inf], np.nan)
    work["vwap_gap"] = work["close"] / work["vwap"] - 1
    work["score_low_turn"] = (
        work["rel_str_3d"].fillna(0)
        - work["turnover_rank"].fillna(0.5)
        - work["near_high"].fillna(0)
        - work["vwap_gap"].abs().fillna(0)
    )
    daily = []
    for trade_date, g in work.groupby("trade_date"):
        sub = g.dropna(subset=["score_low_turn", "fwd_ret_3d"])
        if sub.empty:
            continue
        pick = sub.nlargest(max(1, min(20, len(sub))), "score_low_turn")
        daily.append(
            {
                "trade_date": trade_date,
                "n_picks": int(len(pick)),
                "mean_fwd_ret_3d": float(pick["fwd_ret_3d"].mean()),
                "mean_alpha_3d": float((pick["fwd_ret_3d"] - pick["industry_ret_3d"]).mean()),
                "mean_industry_l2": int(pick["industry_l2"].nunique()),
                "mean_turnover_rank": float(pick["turnover_rank"].mean()),
            }
        )
    return pd.DataFrame(daily)


def yearly_industry_report(ind: pd.DataFrame) -> pd.DataFrame:
    tmp = ind.copy()
    tmp["year"] = pd.to_datetime(tmp["trade_date"]).dt.year
    rows = []
    for (year, bucket), g in tmp.groupby(["year", "heat_state"], dropna=False):
        if g.empty:
            continue
        rows.append(
            {
                "year": int(year),
                "heat_state": str(bucket),
                "n_rows": int(len(g)),
                "mean_ind_excess_ret": float(g["ind_excess_ret"].mean()),
                "mean_up_ratio": float(g["ind_up_ratio"].mean()),
                "mean_limit_up": float(g["ind_limit_up_count"].mean()),
                "mean_dispersion": float(g["ind_dispersion"].mean()),
                "mean_heat_score": float(g["ind_heat_score"].mean()),
            }
        )
    return pd.DataFrame(rows)


def yearly_board_report(panel: pd.DataFrame, top_k_industries: int = 5) -> pd.DataFrame:
    rows = []
    tmp = panel.copy()
    tmp["year"] = pd.to_datetime(tmp["trade_date"]).dt.year
    for year, py in tmp.groupby("year"):
        ind, _ = build_industry_heat(py)
        top_inds = set(
            ind.sort_values(["trade_date", "ind_heat_score"], ascending=[True, False])
            .groupby("trade_date")
            .head(top_k_industries)["industry_l2"]
            .dropna()
            .unique()
        )
        board = factor_board(py, top_inds)
        if board.empty:
            continue
        best = board.sort_values("mean_rank_ic", ascending=False).iloc[0]
        rows.append(
            {
                "year": int(year),
                "best_factor": best["factor"],
                "best_horizon": best["horizon"],
                "best_mean_rank_ic": float(best["mean_rank_ic"]),
                "top_factor_count": int(len(board)),
            }
        )
    return pd.DataFrame(rows)


def beta_gate_report(ind: pd.DataFrame) -> pd.DataFrame:
    tmp = ind.copy()
    tmp["year"] = pd.to_datetime(tmp["trade_date"]).dt.year
    rows = []
    for (year, state), g in tmp.groupby(["year", "heat_state"], dropna=False):
        if g.empty:
            continue
        rows.append(
            {
                "year": int(year),
                "heat_state": str(state),
                "n_rows": int(len(g)),
                "mean_heat_score": float(g["ind_heat_score"].mean()),
                "mean_excess_ret": float(g["ind_excess_ret"].mean()),
                "mean_breadth": float(g["ind_breadth"].mean()),
                "mean_limit_breadth": float(g["ind_limit_breadth"].mean()),
                "mean_dispersion": float(g["ind_dispersion"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--top-k-industries", type=int, default=5)
    ap.add_argument("--hold-days", type=int, default=5)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    panel = build_panel(args.start, args.end)
    ind, market = build_industry_heat(panel)

    heat_group = heat_group_report(ind)
    heat_year = yearly_industry_report(ind)
    beta_gate = beta_gate_report(ind)
    top_inds = set(
        ind.sort_values(["trade_date", "ind_heat_score"], ascending=[True, False])
        .groupby("trade_date")
        .head(args.top_k_industries)["industry_l2"]
        .dropna()
        .unique()
    )
    board = factor_board(panel, top_inds)
    board_year = yearly_board_report(panel, args.top_k_industries)
    basket = basket_backtest(panel, ind, args.top_k_industries, args.hold_days)
    basket_daily = basket_daily_series(panel, ind, args.top_k_industries)

    ind.to_parquet(OUT / "industry_heat_panel.parquet", index=False)
    market.to_csv(OUT / "market_panel.csv", index=False)
    heat_group.to_csv(OUT / "heat_group_report.csv", index=False)
    heat_year.to_csv(OUT / "heat_year_report.csv", index=False)
    beta_gate.to_csv(OUT / "beta_gate_report.csv", index=False)
    board.to_csv(OUT / "candidate_factor_board.csv", index=False)
    board_year.to_csv(OUT / "candidate_factor_year_report.csv", index=False)
    basket.to_csv(OUT / "basket_backtest.csv", index=False)
    basket_daily.to_csv(OUT / "basket_daily.csv", index=False)

    print("Industry heat research starter finished.")
    print(f"rows_panel={len(panel)} rows_industry={len(ind)} rows_board={len(board)} rows_basket={len(basket)}")
    if not board.empty:
        print(board.sort_values("mean_rank_ic", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
