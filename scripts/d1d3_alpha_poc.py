#!/usr/bin/env python3
"""
D1/D3 short-horizon alpha proof-of-concept.

This script is intentionally self-contained: it builds a compact research
panel from local cached data, evaluates the proposed D1/D3 factor families,
and writes the requested PoC artifacts under output/d1d3_alpha_poc/.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "d1d3_alpha_poc"


@dataclass(frozen=True)
class Config:
    pools: tuple[str, ...]
    start: str
    end: str | None
    top_n: int
    cost: float
    min_amount: float


def to_ts_code(stock_code: str) -> str:
    if "." in stock_code and stock_code[:2] in {"sh", "sz"}:
        prefix, code = stock_code.split(".", 1)
        return f"{code}.{prefix.upper()}"
    return stock_code


def to_stock_code(code: str) -> str:
    if not isinstance(code, str):
        code = str(code)
    code = code.strip()
    if "." in code and code[-2:].upper() in {"SH", "SZ", "BJ"}:
        body, suffix = code.split(".", 1)
        return f"{suffix.lower()}.{body.zfill(6)}"
    digits = re.sub(r"\D", "", code)
    if len(digits) < 6:
        return ""
    digits = digits[-6:]
    prefix = "sh" if digits.startswith(("5", "6", "9")) else "sz"
    return f"{prefix}.{digits}"


def read_universe(pool: str, preferred_month: str = "2026-06") -> list[str]:
    path = DATA / "universe" / f"{pool}_{preferred_month}.txt"
    if not path.exists():
        candidates = sorted((DATA / "universe").glob(f"{pool}_*.txt"))
        if not candidates:
            raise FileNotFoundError(f"No universe file for {pool}")
        path = candidates[-1]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def cross_z(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def summarize_source(name: str, path: Path, df: pd.DataFrame | None, date_col: str = "trade_date") -> dict:
    rec = {"source": name, "path": str(path.relative_to(ROOT)), "exists": path.exists()}
    if df is None or df.empty:
        rec.update({"rows": 0, "stocks": 0, "start": None, "end": None, "missing_rate": None})
        return rec
    rec["rows"] = int(len(df))
    stock_col = "stock_code" if "stock_code" in df.columns else "ts_code" if "ts_code" in df.columns else None
    rec["stocks"] = int(df[stock_col].nunique()) if stock_col else 0
    if date_col in df.columns:
        dates = pd.to_datetime(df[date_col], errors="coerce")
        rec["start"] = str(dates.min().date()) if dates.notna().any() else None
        rec["end"] = str(dates.max().date()) if dates.notna().any() else None
    else:
        rec["start"] = rec["end"] = None
    rec["missing_rate"] = float(df.isna().mean().mean())
    return rec


def load_stock_panel(codes: Iterable[str], start: str, end: str | None) -> pd.DataFrame:
    frames = []
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else None
    for code in sorted(set(codes)):
        path = DATA / "stocks" / f"{code.replace('.', '_')}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[df["trade_date"] >= start_ts]
        if end_ts is not None:
            df = df[df["trade_date"] <= end_ts]
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        raise RuntimeError("No OHLCV data loaded")
    panel = pd.concat(frames, ignore_index=True)
    panel["stock_code"] = panel["stock_code"].astype(str)
    panel = panel.sort_values(["stock_code", "trade_date"])
    ratio = (panel["vwap"] / panel["close"]).replace([np.inf, -np.inf], np.nan)
    median_ratio = ratio.dropna().median()
    if np.isfinite(median_ratio) and 0.05 < median_ratio < 0.2:
        panel["vwap"] = panel["vwap"] * 10.0
    return panel


def load_per_stock_dir(dirname: str, codes: Iterable[str], columns: list[str] | None = None) -> pd.DataFrame:
    frames = []
    base = DATA / "tushare" / dirname
    for code in sorted(set(codes)):
        path = base / f"{code.replace('.', '_')}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if columns:
            keep = [c for c in columns if c in df.columns]
            df = df[keep]
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def add_labels(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby("stock_code", group_keys=False)
    panel["ret_1d"] = panel["close"].pct_change()
    panel["ret_3d"] = g["close"].pct_change(3)
    panel["ret_5d"] = g["close"].pct_change(5)
    panel["vol20"] = g["ret_1d"].transform(lambda s: s.rolling(20, min_periods=10).std())
    panel["high252"] = g["high"].transform(lambda s: s.rolling(252, min_periods=60).max())
    panel["fwd_ret_1d"] = g["close"].shift(-1) / panel["close"] - 1
    panel["fwd_ret_3d"] = g["close"].shift(-3) / panel["close"] - 1
    panel["fwd_ret_5d"] = g["close"].shift(-5) / panel["close"] - 1
    for h in (1, 3, 5):
        exit_close = g["close"].shift(-h)
        panel[f"exec_open_ret_{h}d"] = exit_close / g["open"].shift(-1) - 1
        panel[f"exec_vwap_ret_{h}d"] = exit_close / g["vwap"].shift(-1) - 1
        panel[f"exec_close_ret_{h}d"] = exit_close / g["close"].shift(-1) - 1
    return panel


def load_industry() -> pd.DataFrame:
    path = DATA / "industry" / "industry_2026-06.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["stock_code", "industry"])
    return pd.read_parquet(path)[["stock_code", "industry"]]


def add_daily_basic(panel: pd.DataFrame, codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["stock_code", "trade_date", "circ_mv", "turnover_rate_f", "volume_ratio", "limit_status"]
    daily_basic = load_per_stock_dir("daily_basic", codes, cols)
    if daily_basic.empty:
        alt = DATA / "tushare" / "daily_basic" / "all_daily_basic.parquet"
        if alt.exists():
            daily_basic = pd.read_parquet(alt)
            daily_basic["stock_code"] = daily_basic["ts_code"].map(to_stock_code)
            daily_basic["trade_date"] = pd.to_datetime(daily_basic["trade_date"])
            daily_basic = daily_basic.rename(columns={"turnover_rate": "turnover_rate_f"})
            daily_basic = daily_basic[[c for c in cols if c in daily_basic.columns]]
    if not daily_basic.empty:
        panel = panel.merge(daily_basic.drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    return panel, daily_basic


def add_moneyflow(panel: pd.DataFrame, codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [
        "stock_code",
        "trade_date",
        "buy_lg_amount",
        "sell_lg_amount",
        "buy_elg_vol",
        "sell_elg_vol",
        "net_mf_vol",
        "net_mf_amount",
    ]
    mf = load_per_stock_dir("moneyflow", codes, cols)
    if not mf.empty:
        mf["mf_delta3"] = mf.sort_values(["stock_code", "trade_date"]).groupby("stock_code")["net_mf_amount"].diff(3)
        panel = panel.merge(mf, on=["stock_code", "trade_date"], how="left")
    return panel, mf


def add_limits(panel: pd.DataFrame, codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    limits = load_per_stock_dir("stk_limit", codes, ["stock_code", "trade_date", "up_limit", "down_limit"])
    if not limits.empty:
        panel = panel.merge(limits.drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
        panel["is_limit_up"] = panel["close"] >= panel["up_limit"] * 0.999
        panel["is_limit_down"] = panel["close"] <= panel["down_limit"] * 1.001
    else:
        panel["is_limit_up"] = False
        panel["is_limit_down"] = False
    market = panel.groupby("trade_date").agg(
        limit_up_count=("is_limit_up", "sum"),
        limit_down_count=("is_limit_down", "sum"),
        n_stocks=("stock_code", "nunique"),
    )
    market["limit_breadth"] = (market["limit_up_count"] - market["limit_down_count"]) / market["n_stocks"].replace(0, np.nan)
    market["limit_expansion"] = market["limit_up_count"].diff()
    panel = panel.merge(market.reset_index(), on="trade_date", how="left")
    return panel, limits


def load_lhb() -> pd.DataFrame:
    path = DATA / "tushare" / "lhb_detail" / "lhb_detail_full.parquet"
    if not path.exists():
        path = DATA / "lhb_full.parquet"
    if not path.exists():
        return pd.DataFrame()
    lhb = pd.read_parquet(path)
    lhb = lhb.rename(
        columns={
            "上榜日": "trade_date",
            "代码": "raw_code",
            "龙虎榜净买额": "lhb_net_buy",
            "龙虎榜买入额": "lhb_buy",
            "龙虎榜卖出额": "lhb_sell",
            "龙虎榜成交额": "lhb_amount",
            "流通市值": "float_mv",
            "换手率": "lhb_turnover",
            "上榜原因": "lhb_reason",
            "解读": "lhb_interpretation",
        }
    )
    lhb["stock_code"] = lhb["raw_code"].map(to_stock_code)
    lhb["trade_date"] = pd.to_datetime(lhb["trade_date"], errors="coerce")
    lhb["inst_buy_count"] = lhb["lhb_interpretation"].astype(str).str.extract(r"(\d+)家机构买入")[0].fillna(0).astype(float)
    lhb["is_inst_buy"] = lhb["lhb_interpretation"].astype(str).str.contains("机构买入", na=False)
    lhb["reason_group"] = np.select(
        [
            lhb["lhb_reason"].astype(str).str.contains("涨幅|收盘价格涨幅", na=False),
            lhb["lhb_reason"].astype(str).str.contains("跌幅|收盘价格跌幅", na=False),
            lhb["lhb_reason"].astype(str).str.contains("连续三个交易日", na=False),
            lhb["lhb_reason"].astype(str).str.contains("换手", na=False),
            lhb["lhb_reason"].astype(str).str.contains("振幅", na=False),
        ],
        ["up", "down", "triple_day", "turnover", "amplitude"],
        default="other",
    )
    for c in ["lhb_net_buy", "lhb_buy", "lhb_sell", "lhb_amount", "float_mv", "lhb_turnover"]:
        lhb[c] = pd.to_numeric(lhb[c], errors="coerce")
    lhb["lhb_net_buy_to_float"] = lhb["lhb_net_buy"] / lhb["float_mv"].replace(0, np.nan)
    keep = [
        "trade_date",
        "stock_code",
        "lhb_net_buy",
        "lhb_buy",
        "lhb_sell",
        "lhb_amount",
        "float_mv",
        "lhb_turnover",
        "lhb_net_buy_to_float",
        "inst_buy_count",
        "is_inst_buy",
        "reason_group",
    ]
    return lhb[keep].dropna(subset=["trade_date", "stock_code"])


def add_lhb(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lhb = load_lhb()
    if lhb.empty:
        panel["lhb_event"] = False
        return panel, lhb
    agg = lhb.groupby(["trade_date", "stock_code"]).agg(
        lhb_event=("lhb_net_buy", "size"),
        lhb_net_buy=("lhb_net_buy", "sum"),
        lhb_buy=("lhb_buy", "sum"),
        lhb_sell=("lhb_sell", "sum"),
        lhb_amount=("lhb_amount", "sum"),
        lhb_net_buy_to_float=("lhb_net_buy_to_float", "mean"),
        inst_buy_count=("inst_buy_count", "sum"),
        is_inst_buy=("is_inst_buy", "max"),
        reason_group=("reason_group", lambda s: s.mode().iat[0] if not s.mode().empty else "other"),
    ).reset_index()
    panel = panel.merge(agg, on=["trade_date", "stock_code"], how="left")
    panel["lhb_event"] = panel["lhb_event"].fillna(0).astype(int) > 0
    return panel, lhb


def build_factors(panel: pd.DataFrame) -> pd.DataFrame:
    panel["f7_52w_high"] = panel["close"] / panel["high252"]
    panel["lowvol20"] = -panel["vol20"]
    panel["rev3"] = -panel["ret_3d"]
    panel["vwap_ratio"] = panel["vwap"] / panel["close"]
    panel["turnover_reverse"] = -panel.get("turnover_rate_f", np.nan)
    panel["neglect"] = panel.groupby("trade_date", group_keys=False)["turnover_rate_f"].transform(lambda s: -cross_z(s)) + panel.groupby(
        "trade_date", group_keys=False
    )["vol20"].transform(lambda s: -cross_z(s))

    if "net_mf_amount" in panel.columns:
        panel["mf_amount_ratio"] = panel["net_mf_amount"] / panel["amount"].replace(0, np.nan)
        for col in ["mf_amount_ratio", "mf_delta3", "ret_3d"]:
            panel[f"z_{col}"] = panel.groupby("trade_date", group_keys=False)[col].transform(cross_z)
        raw_mf_rev = panel["z_mf_amount_ratio"] + panel["z_mf_delta3"] - panel["z_ret_3d"]
        condition = (panel["ret_1d"] < 0) | (panel["ret_3d"] < 0)
        panel["mf_rev"] = raw_mf_rev.where(condition)
    else:
        panel["mf_rev"] = np.nan

    if "lhb_net_buy_to_float" in panel.columns:
        panel["lhb_event_score"] = (
            panel["lhb_net_buy_to_float"].fillna(0) * 100
            + panel["inst_buy_count"].fillna(0) * 0.5
            + panel["lhb_event"].astype(float)
        ).where(panel["lhb_event"])
    else:
        panel["lhb_event_score"] = np.nan

    panel["limit_mom"] = (
        panel["is_limit_up"].astype(float) * 2
        + panel["limit_breadth"].fillna(0) * 20
        + (panel["limit_expansion"].fillna(0) > 0).astype(float)
    )
    panel["limit_reversal"] = (
        panel["is_limit_down"].astype(float) * 2
        - panel["limit_breadth"].fillna(0) * 10
        - (panel["limit_expansion"].fillna(0) < 0).astype(float)
    )
    panel["ind_rev"] = -(
        panel["ret_3d"] - panel.groupby(["trade_date", "industry"])["ret_3d"].transform("mean")
    )
    return panel


def add_factor_momentum_gate(panel: pd.DataFrame, base_factors: list[str]) -> pd.DataFrame:
    """Build a no-lookahead factor lifecycle gate.

    For each date, choose the base factor with the best trailing D3 IC profile
    using only IC observations that would have been known by T close.
    """
    schedules = []
    for factor in base_factors:
        if factor not in panel.columns:
            continue
        ic = daily_ic(panel, factor, "fwd_ret_3d").sort_index()
        if ic.empty:
            continue
        known_ic = ic.shift(3)
        ma20 = known_ic.rolling(20, min_periods=10).mean()
        ma60 = known_ic.rolling(60, min_periods=30).mean()
        improve = ma20 - known_ic.shift(20).rolling(20, min_periods=10).mean()
        score = ma60 + improve
        schedules.append(pd.DataFrame({"trade_date": score.index, "mom_factor": factor, "mom_score": score.values}))
    if not schedules:
        panel["factor_mom"] = np.nan
        return panel
    sched = pd.concat(schedules, ignore_index=True).dropna(subset=["mom_score"])
    if sched.empty:
        panel["factor_mom"] = np.nan
        return panel
    idx = sched.groupby("trade_date")["mom_score"].idxmax()
    best = sched.loc[idx].copy()
    best.loc[best["mom_score"] <= 0, "mom_factor"] = ""
    panel = panel.merge(best[["trade_date", "mom_factor", "mom_score"]], on="trade_date", how="left")
    panel["factor_mom"] = np.nan
    for factor in base_factors:
        mask = panel["mom_factor"].eq(factor)
        if mask.any():
            z = panel.groupby("trade_date", group_keys=False)[factor].transform(cross_z)
            panel.loc[mask, "factor_mom"] = z.loc[mask]
    return panel


def daily_ic(panel: pd.DataFrame, factor: str, ret_col: str) -> pd.Series:
    rows = []
    for dt, g in panel[["trade_date", factor, ret_col]].dropna().groupby("trade_date"):
        if len(g) < 30 or g[factor].nunique() < 5:
            continue
        ic = g[factor].rank().corr(g[ret_col].rank())
        if np.isfinite(ic):
            rows.append((dt, ic))
    return pd.Series(dict(rows)).sort_index()


def period_name(dt: pd.Timestamp) -> str:
    y = dt.year
    if y <= 2023:
        return "train_2021_2023"
    if y == 2024:
        return "valid_2024"
    return "test_2025_2026"


def summarize_ic(panel: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    records = []
    for factor in factors:
        for horizon, ret_col in [(1, "fwd_ret_1d"), (3, "fwd_ret_3d"), (5, "fwd_ret_5d")]:
            ic = daily_ic(panel, factor, ret_col)
            if ic.empty:
                records.append(
                    {
                        "factor": factor,
                        "horizon": horizon,
                        "n_days": 0,
                        "ic_mean": None,
                        "ic_std": None,
                        "ic_ir": None,
                        "pos_rate": None,
                    }
                )
                continue
            rec = {
                "factor": factor,
                "horizon": horizon,
                "n_days": int(ic.count()),
                "ic_mean": float(ic.mean()),
                "ic_std": float(ic.std(ddof=0)),
                "ic_ir": float(ic.mean() / ic.std(ddof=0) * math.sqrt(252)) if ic.std(ddof=0) else None,
                "pos_rate": float((ic > 0).mean()),
            }
            for name, sub in ic.groupby(lambda x: period_name(pd.Timestamp(x))):
                rec[f"{name}_ic"] = float(sub.mean())
                rec[f"{name}_days"] = int(sub.count())
            records.append(rec)
    return pd.DataFrame(records)


def top_group_stats(panel: pd.DataFrame, factor: str, ret_col: str, top_n: int, benchmark_col: str | None = None) -> dict:
    rows = []
    cols = ["trade_date", "stock_code", factor, ret_col]
    if benchmark_col and benchmark_col not in cols:
        cols.append(benchmark_col)
    for dt, g in panel[cols].dropna(subset=[factor, ret_col]).groupby("trade_date"):
        if len(g) < max(top_n, 30):
            continue
        top = g.nlargest(top_n, factor)
        bm_col = benchmark_col or ret_col
        bm = g[bm_col].mean()
        rows.append({"trade_date": dt, "ret": top[ret_col].mean(), "excess": top[ret_col].mean() - bm})
    if not rows:
        return {
            "n_days": 0,
            "mean_ret": None,
            "mean_excess": None,
            "win_rate": None,
            "sharpe_excess": None,
            "max_drawdown": None,
        }
    df = pd.DataFrame(rows).sort_values("trade_date")
    r = df["excess"].fillna(0)
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1
    return {
        "n_days": int(len(df)),
        "mean_ret": float(df["ret"].mean()),
        "mean_excess": float(df["excess"].mean()),
        "win_rate": float((df["excess"] > 0).mean()),
        "sharpe_excess": float(r.mean() / r.std(ddof=0) * math.sqrt(252)) if r.std(ddof=0) else None,
        "max_drawdown": float(dd.min()) if len(dd) else None,
    }


def event_study(panel: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("mf_rev_top10pct", "mf_rev", lambda g: g["mf_rev"] >= g["mf_rev"].quantile(0.9)),
        ("lhb_any", "lhb_event_score", lambda g: g["lhb_event"].fillna(False)),
        ("lhb_inst_buy", "lhb_event_score", lambda g: g["is_inst_buy"].fillna(False)),
        ("lhb_net_buy_pos", "lhb_event_score", lambda g: g["lhb_net_buy"].fillna(0) > 0),
        ("lhb_triple_day", "lhb_event_score", lambda g: g["reason_group"].eq("triple_day")),
        ("limit_up", "limit_mom", lambda g: g["is_limit_up"].fillna(False)),
        ("limit_down", "limit_reversal", lambda g: g["is_limit_down"].fillna(False)),
        ("limit_expansion_day", "limit_mom", lambda g: g["limit_expansion"].fillna(0) > 0),
    ]
    records = []
    for name, _, selector in specs:
        mask = panel.groupby("trade_date", group_keys=False).apply(selector)
        sub = panel[mask.reindex(panel.index, fill_value=False).astype(bool)].copy()
        if sub.empty:
            records.append({"event": name, "n": 0})
            continue
        for horizon in (1, 3, 5):
            ret = sub[f"fwd_ret_{horizon}d"].dropna()
            bm = panel.groupby("trade_date")[f"fwd_ret_{horizon}d"].mean()
            aligned_bm = sub.set_index("trade_date").index.map(bm).to_numpy()
            excess = sub[f"fwd_ret_{horizon}d"].to_numpy() - aligned_bm
            excess = pd.Series(excess).dropna()
            records.append(
                {
                    "event": name,
                    "horizon": horizon,
                    "n": int(ret.count()),
                    "mean_ret": float(ret.mean()) if ret.count() else None,
                    "mean_excess": float(excess.mean()) if len(excess) else None,
                    "win_rate": float((excess > 0).mean()) if len(excess) else None,
                    "payoff_ratio": float(ret[ret > 0].mean() / abs(ret[ret < 0].mean())) if (ret.gt(0).any() and ret.lt(0).any()) else None,
                }
            )
    return pd.DataFrame(records)


def event_study_yearly(panel: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("mf_rev_top10pct", lambda g: g["mf_rev"] >= g["mf_rev"].quantile(0.9)),
        ("lhb_any", lambda g: g["lhb_event"].fillna(False)),
        ("lhb_inst_buy", lambda g: g["is_inst_buy"].fillna(False)),
        ("lhb_net_buy_pos", lambda g: g["lhb_net_buy"].fillna(0) > 0),
        ("lhb_triple_day", lambda g: g["reason_group"].eq("triple_day")),
        ("limit_up", lambda g: g["is_limit_up"].fillna(False)),
        ("limit_down", lambda g: g["is_limit_down"].fillna(False)),
    ]
    records = []
    bm = panel.groupby("trade_date")["fwd_ret_3d"].mean()
    for name, selector in specs:
        mask = panel.groupby("trade_date", group_keys=False).apply(selector)
        sub = panel[mask.reindex(panel.index, fill_value=False).astype(bool)].copy()
        if sub.empty:
            records.append({"event": name, "year": None, "n": 0})
            continue
        sub["_bm"] = sub["trade_date"].map(bm)
        sub["_excess"] = sub["fwd_ret_3d"] - sub["_bm"]
        sub["year"] = sub["trade_date"].dt.year
        for year, g in sub.groupby("year"):
            records.append(
                {
                    "event": name,
                    "year": int(year),
                    "n": int(g["fwd_ret_3d"].notna().sum()),
                    "mean_ret": float(g["fwd_ret_3d"].mean()),
                    "mean_excess": float(g["_excess"].mean()),
                    "win_rate": float((g["_excess"] > 0).mean()),
                }
            )
    return pd.DataFrame(records)


def cost_sensitivity(panel: pd.DataFrame, factors: list[str], top_n: int) -> pd.DataFrame:
    records = []
    for factor in factors:
        if factor not in panel.columns:
            continue
        for horizon in (1, 3):
            gross_col = f"exec_vwap_ret_{horizon}d"
            for cost in (0.0, 0.001, 0.0015, 0.003):
                tmp = panel.copy()
                tmp["_net"] = tmp[gross_col] - 2 * cost
                stat = top_group_stats(tmp, factor, "_net", top_n, benchmark_col=gross_col)
                records.append({"factor": factor, "horizon": horizon, "cost": cost, **stat})
    return pd.DataFrame(records)


def _daily_filter(panel: pd.DataFrame, col: str, direction: str = "high") -> pd.Series:
    if col not in panel.columns:
        return pd.Series(False, index=panel.index)
    med = panel.groupby("trade_date")[col].transform("median")
    if direction == "high":
        return panel[col] > med
    return panel[col] < med


def event_strategy_specs(panel: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    lhb_combo = panel["is_inst_buy"].fillna(False) | (panel["lhb_net_buy"].fillna(0) > 0)
    lhb_triple_day = panel["reason_group"].eq("triple_day")
    neglect_hi = _daily_filter(panel, "neglect", "high")
    turnover_hi = _daily_filter(panel, "turnover_reverse", "high")
    factor_mom_pos = panel["factor_mom"].fillna(0) > 0
    specs = [
        ("limit_up_all", panel["is_limit_up"].fillna(False)),
        ("limit_up_factor_mom_pos", panel["is_limit_up"].fillna(False) & factor_mom_pos),
        ("limit_up_neglect_hi", panel["is_limit_up"].fillna(False) & neglect_hi),
        ("limit_up_turnover_rev_hi", panel["is_limit_up"].fillna(False) & turnover_hi),
        ("limit_up_factor_mom_neglect", panel["is_limit_up"].fillna(False) & factor_mom_pos & neglect_hi),
        ("lhb_inst_buy_all", panel["is_inst_buy"].fillna(False)),
        ("lhb_inst_buy_factor_mom_pos", panel["is_inst_buy"].fillna(False) & factor_mom_pos),
        ("lhb_inst_buy_neglect_hi", panel["is_inst_buy"].fillna(False) & neglect_hi),
        ("lhb_net_buy_pos_all", panel["lhb_net_buy"].fillna(0) > 0),
        ("lhb_net_buy_pos_factor_mom_pos", (panel["lhb_net_buy"].fillna(0) > 0) & factor_mom_pos),
        ("lhb_net_buy_pos_neglect_hi", (panel["lhb_net_buy"].fillna(0) > 0) & neglect_hi),
        ("lhb_triple_day_all", lhb_triple_day),
        ("lhb_triple_day_net_buy_pos", lhb_triple_day & (panel["lhb_net_buy"].fillna(0) > 0)),
        ("lhb_triple_day_net_buy_pos_neglect_hi", lhb_triple_day & (panel["lhb_net_buy"].fillna(0) > 0) & neglect_hi),
        ("lhb_combo_all", lhb_combo),
        ("lhb_combo_factor_mom_pos", lhb_combo & factor_mom_pos),
        ("lhb_combo_neglect_hi", lhb_combo & neglect_hi),
    ]
    return specs


def _strategy_metrics(daily: pd.Series, event_daily: pd.Series) -> dict:
    daily = daily.sort_index().fillna(0)
    event_daily = event_daily.dropna()
    nav = (1 + daily).cumprod()
    dd = nav / nav.cummax() - 1
    ann_sharpe = float(daily.mean() / daily.std(ddof=0) * math.sqrt(252)) if daily.std(ddof=0) else None
    event_sharpe = float(event_daily.mean() / event_daily.std(ddof=0) * math.sqrt(252)) if event_daily.std(ddof=0) else None
    return {
        "calendar_mean": float(daily.mean()) if len(daily) else None,
        "calendar_sharpe": ann_sharpe,
        "event_day_mean": float(event_daily.mean()) if len(event_daily) else None,
        "event_day_sharpe": event_sharpe,
        "event_day_win_rate": float((event_daily > 0).mean()) if len(event_daily) else None,
        "max_drawdown": float(dd.min()) if len(dd) else None,
        "total_return": float(nav.iloc[-1] - 1) if len(nav) else None,
    }


def event_strategy_report(panel: pd.DataFrame, cost: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    yearly_records = []
    all_dates = pd.Index(sorted(panel["trade_date"].dropna().unique()))
    for name, mask in event_strategy_specs(panel):
        sub = panel[mask.fillna(False)].copy()
        if sub.empty:
            for horizon in (1, 3):
                records.append({"strategy": name, "horizon": horizon, "n_trades": 0})
            continue
        for horizon in (1, 3):
            ret_col = f"exec_vwap_ret_{horizon}d"
            sub_h = sub.dropna(subset=[ret_col]).copy()
            if sub_h.empty:
                records.append({"strategy": name, "horizon": horizon, "n_trades": 0})
                continue
            sub_h["_net"] = sub_h[ret_col] - 2 * cost
            event_daily = sub_h.groupby("trade_date")["_net"].mean().sort_index()
            daily = pd.Series(0.0, index=all_dates)
            daily.loc[event_daily.index] = event_daily.values
            rec = {
                "strategy": name,
                "horizon": horizon,
                "n_trades": int(len(sub_h)),
                "n_event_days": int(event_daily.count()),
                "avg_names_per_event_day": float(sub_h.groupby("trade_date")["stock_code"].nunique().mean()),
                **_strategy_metrics(daily, event_daily),
            }
            records.append(rec)
            sub_h["year"] = sub_h["trade_date"].dt.year
            for year, g in sub_h.groupby("year"):
                yd = g.groupby("trade_date")["_net"].mean().sort_index()
                yearly_records.append(
                    {
                        "strategy": name,
                        "horizon": horizon,
                        "year": int(year),
                        "n_trades": int(len(g)),
                        "n_event_days": int(yd.count()),
                        "event_day_mean": float(yd.mean()),
                        "event_day_win_rate": float((yd > 0).mean()),
                        "event_day_sharpe": float(yd.mean() / yd.std(ddof=0) * math.sqrt(252)) if yd.std(ddof=0) else None,
                    }
                )
    return pd.DataFrame(records), pd.DataFrame(yearly_records)


def add_beta_alpha_features(panel: pd.DataFrame) -> pd.DataFrame:
    valid = panel["industry"].notna() & panel["industry"].ne("UNKNOWN")
    ind = (
        panel.loc[valid]
        .groupby(["trade_date", "industry"])
        .agg(
            ind_ret_1d=("ret_1d", "mean"),
            ind_ret_3d=("ret_3d", "mean"),
            ind_ret_5d=("ret_5d", "mean"),
            ind_limit_up_share=("is_limit_up", "mean"),
            ind_limit_down_share=("is_limit_down", "mean"),
            ind_mf_amount_ratio=("mf_amount_ratio", "mean") if "mf_amount_ratio" in panel.columns else ("ret_1d", "mean"),
            ind_n_stocks=("stock_code", "nunique"),
        )
        .reset_index()
    )
    if ind.empty:
        for col in ["beta_mom3", "beta_mom5", "beta_limit", "beta_mom3_limit", "beta_reversal3", "limit_turnover_event"]:
            panel[col] = np.nan
        return panel

    ind["ind_limit_breadth"] = ind["ind_limit_up_share"] - ind["ind_limit_down_share"]
    for col in ["ind_ret_3d", "ind_ret_5d", "ind_limit_breadth", "ind_mf_amount_ratio"]:
        ind[f"z_{col}"] = ind.groupby("trade_date", group_keys=False)[col].transform(cross_z)
    ind["beta_mom3"] = ind["z_ind_ret_3d"]
    ind["beta_mom5"] = ind["z_ind_ret_5d"]
    ind["beta_limit"] = ind["z_ind_limit_breadth"]
    ind["beta_mom3_limit"] = ind["z_ind_ret_3d"] + ind["z_ind_limit_breadth"]
    ind["beta_reversal3"] = -ind["z_ind_ret_3d"]
    ind["beta_mf"] = ind["z_ind_mf_amount_ratio"]
    beta_cols = [
        "trade_date",
        "industry",
        "ind_ret_3d",
        "ind_ret_5d",
        "ind_limit_breadth",
        "ind_n_stocks",
        "beta_mom3",
        "beta_mom5",
        "beta_limit",
        "beta_mom3_limit",
        "beta_reversal3",
        "beta_mf",
    ]
    panel = panel.merge(ind[beta_cols], on=["trade_date", "industry"], how="left")
    turnover_hi = _daily_filter(panel, "turnover_reverse", "high")
    panel["limit_turnover_event"] = panel["turnover_reverse"].where(panel["is_limit_up"].fillna(False) & turnover_hi)
    inst_buy = panel["is_inst_buy"].fillna(False) if "is_inst_buy" in panel.columns else pd.Series(False, index=panel.index)
    panel["lhb_inst_neglect_event"] = panel["neglect"].where(inst_buy & panel["neglect"].notna())
    return panel


def _top_industry_mask(panel: pd.DataFrame, beta_signal: str, top_k: int) -> pd.Series:
    if beta_signal == "all":
        return pd.Series(True, index=panel.index)
    if beta_signal not in panel.columns:
        return pd.Series(False, index=panel.index)
    ind_scores = (
        panel[["trade_date", "industry", beta_signal, "ind_n_stocks"]]
        .dropna(subset=[beta_signal])
        .drop_duplicates(["trade_date", "industry"])
    )
    ind_scores = ind_scores[ind_scores["ind_n_stocks"].fillna(0) >= 5]
    selected = ind_scores.groupby("trade_date", group_keys=False).apply(lambda g: g.nlargest(top_k, beta_signal))
    keys = pd.MultiIndex.from_frame(selected[["trade_date", "industry"]])
    row_keys = pd.MultiIndex.from_frame(panel[["trade_date", "industry"]])
    return pd.Series(row_keys.isin(keys), index=panel.index)


def _selection_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {
            "n_days": 0,
            "n_trades": 0,
            "avg_names": None,
            "avg_industries": None,
            "mean_ret": None,
            "mean_excess": None,
            "win_rate": None,
            "sharpe_excess": None,
            "max_drawdown": None,
            "total_return": None,
        }
    df = pd.DataFrame(rows).sort_values("trade_date")
    r = df["excess"].fillna(0)
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1
    return {
        "n_days": int(len(df)),
        "n_trades": int(df["n_names"].sum()),
        "avg_names": float(df["n_names"].mean()),
        "avg_industries": float(df["n_industries"].mean()),
        "mean_ret": float(df["ret"].mean()),
        "mean_excess": float(df["excess"].mean()),
        "win_rate": float((df["excess"] > 0).mean()),
        "sharpe_excess": float(r.mean() / r.std(ddof=0) * math.sqrt(252)) if r.std(ddof=0) else None,
        "max_drawdown": float(dd.min()) if len(dd) else None,
        "total_return": float(nav.iloc[-1] - 1) if len(nav) else None,
    }


def _daily_alpha_rows(
    panel: pd.DataFrame,
    alpha: str,
    ret_col: str,
    cost: float,
    top_n: int,
    beta_signal: str = "all",
    top_k: int = 5,
) -> list[dict]:
    rows = []
    if alpha not in panel.columns:
        return rows
    for dt, g_all in panel.dropna(subset=[ret_col]).groupby("trade_date"):
        g = g_all
        if beta_signal != "all":
            if beta_signal not in g.columns:
                continue
            ind_scores = g[["industry", beta_signal, "ind_n_stocks"]].dropna(subset=[beta_signal]).drop_duplicates("industry")
            ind_scores = ind_scores[ind_scores["ind_n_stocks"].fillna(0) >= 5]
            if ind_scores.empty:
                continue
            top_inds = set(ind_scores.nlargest(top_k, beta_signal)["industry"])
            g = g[g["industry"].isin(top_inds)]
        g = g.dropna(subset=[alpha])
        if g.empty:
            continue
        g = g.nlargest(min(top_n, len(g)), alpha)
        net = g[ret_col].mean() - 2 * cost
        bm = g_all[ret_col].mean()
        rows.append(
            {
                "trade_date": dt,
                "year": int(pd.Timestamp(dt).year),
                "ret": float(net),
                "excess": float(net - bm),
                "n_names": int(g["stock_code"].nunique()),
                "n_industries": int(g["industry"].nunique()),
            }
        )
    return rows


def beta_alpha_strategy_report(panel: pd.DataFrame, cost: float, top_n: int, top_k: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    beta_signals = ["beta_mom3", "beta_mom5", "beta_limit", "beta_mom3_limit", "beta_reversal3", "beta_mf"]
    alpha_factors = ["turnover_reverse", "neglect", "mf_rev", "rev3", "limit_turnover_event", "lhb_event_score", "lhb_inst_neglect_event"]
    alpha_factors = [c for c in alpha_factors if c in panel.columns]
    beta_signals = [c for c in beta_signals if c in panel.columns]
    strategy_specs = [("beta_only", sig, "") for sig in beta_signals]
    strategy_specs += [("alpha_only", "all", alpha) for alpha in alpha_factors]
    strategy_specs += [("beta_alpha", sig, alpha) for sig in beta_signals for alpha in alpha_factors]
    rows_by_key: dict[tuple[int, str, str, str], list[dict]] = {
        (horizon, mode, beta_signal, alpha): []
        for horizon in (1, 3)
        for mode, beta_signal, alpha in strategy_specs
    }

    def append_row(key: tuple[int, str, str, str], dt: pd.Timestamp, g: pd.DataFrame, ret_col: str, bm: float) -> None:
        if g.empty:
            return
        net = g[ret_col].mean() - 2 * cost
        rows_by_key[key].append(
            {
                "trade_date": dt,
                "year": int(pd.Timestamp(dt).year),
                "ret": float(net),
                "excess": float(net - bm),
                "n_names": int(g["stock_code"].nunique()),
                "n_industries": int(g["industry"].nunique()),
            }
        )

    for horizon in (1, 3):
        ret_col = f"exec_vwap_ret_{horizon}d"
        for dt, g_all in panel.dropna(subset=[ret_col]).groupby("trade_date"):
            bm = float(g_all[ret_col].mean())
            beta_subsets: dict[str, pd.DataFrame] = {}
            for beta_signal in beta_signals:
                ind_scores = g_all[["industry", beta_signal, "ind_n_stocks"]].dropna(subset=[beta_signal]).drop_duplicates("industry")
                ind_scores = ind_scores[ind_scores["ind_n_stocks"].fillna(0) >= 5]
                if ind_scores.empty:
                    beta_subsets[beta_signal] = g_all.iloc[0:0]
                    continue
                top_inds = set(ind_scores.nlargest(top_k, beta_signal)["industry"])
                beta_subsets[beta_signal] = g_all[g_all["industry"].isin(top_inds)]
                append_row((horizon, "beta_only", beta_signal, ""), dt, beta_subsets[beta_signal], ret_col, bm)

            for alpha in alpha_factors:
                alpha_all = g_all.dropna(subset=[alpha])
                if not alpha_all.empty:
                    alpha_all = alpha_all.nlargest(min(top_n, len(alpha_all)), alpha)
                    append_row((horizon, "alpha_only", "all", alpha), dt, alpha_all, ret_col, bm)
                for beta_signal, beta_subset in beta_subsets.items():
                    sub = beta_subset.dropna(subset=[alpha])
                    if sub.empty:
                        continue
                    sub = sub.nlargest(min(top_n, len(sub)), alpha)
                    append_row((horizon, "beta_alpha", beta_signal, alpha), dt, sub, ret_col, bm)

    records = []
    yearly_records = []
    for horizon, mode, beta_signal, alpha in rows_by_key:
        rows = rows_by_key[(horizon, mode, beta_signal, alpha)]
        records.append(
            {
                "mode": mode,
                "beta_signal": beta_signal,
                "alpha_factor": alpha,
                "top_k_industries": top_k if beta_signal != "all" else None,
                "top_n_stocks": top_n if alpha else None,
                "horizon": horizon,
                **_selection_metrics(rows),
            }
        )
        if rows:
            tmp = pd.DataFrame(rows)
            for year, gy in tmp.groupby("year"):
                yearly_records.append(
                    {
                        "mode": mode,
                        "beta_signal": beta_signal,
                        "alpha_factor": alpha,
                        "horizon": horizon,
                        "year": int(year),
                        **_selection_metrics(gy.drop(columns=["year"]).to_dict(orient="records")),
                    }
                )
    return pd.DataFrame(records), pd.DataFrame(yearly_records)


def factor_state_timing_report(
    research_panel: pd.DataFrame,
    event_panel: pd.DataFrame,
    cost: float,
    top_n: int,
    horizon: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    market = (
        event_panel.groupby("trade_date")
        .agg(
            market_ret_3d=("ret_3d", "mean"),
            market_ret_5d=("ret_5d", "mean"),
            limit_breadth=("limit_breadth", "mean"),
            limit_expansion=("limit_expansion", "mean"),
        )
        .sort_index()
    )
    market["market_up5"] = market["market_ret_5d"] > 0
    market["limit_breadth_pos"] = market["limit_breadth"] > 0
    market["limit_expanding"] = market["limit_expansion"] > 0

    specs = [
        ("turnover_reverse", research_panel, "all", "turnover_reverse"),
        ("neglect", research_panel, "all", "neglect"),
        ("rev3", research_panel, "all", "rev3"),
        ("mf_rev", research_panel, "all", "mf_rev"),
        ("limit_turnover_event", event_panel, "all", "limit_turnover_event"),
        ("beta_mom5_limit_turnover", event_panel, "beta_mom5", "limit_turnover_event"),
        ("beta_mf_limit_turnover", event_panel, "beta_mf", "limit_turnover_event"),
        ("beta_mom3_limit_turnover", event_panel, "beta_mom3", "limit_turnover_event"),
        ("lhb_inst_neglect_event", event_panel, "all", "lhb_inst_neglect_event"),
    ]
    ret_col = f"exec_vwap_ret_{horizon}d"
    records = []
    yearly_records = []

    for strategy, source, beta_signal, alpha in specs:
        if alpha not in source.columns:
            continue
        rows = _daily_alpha_rows(source, alpha, ret_col, cost, top_n, beta_signal=beta_signal)
        if not rows:
            records.append({"strategy": strategy, "gate": "base", "horizon": horizon, "n_days": 0})
            continue
        daily = pd.DataFrame(rows).sort_values("trade_date")
        daily = daily.merge(market.reset_index(), on="trade_date", how="left")
        known = daily["excess"].shift(horizon)
        daily["self_roll5"] = known.rolling(5, min_periods=3).mean()
        daily["self_roll20"] = known.rolling(20, min_periods=8).mean()
        daily["self_hit5"] = (known > 0).astype(float).rolling(5, min_periods=3).mean()
        daily["self_roll5_pos"] = daily["self_roll5"] > 0
        daily["self_roll20_pos"] = daily["self_roll20"] > 0
        daily["self_accel"] = daily["self_roll5"] > daily["self_roll20"]
        daily["self_hit5_hi"] = daily["self_hit5"] > 0.5
        daily["self_hot"] = daily["self_roll5_pos"] & daily["self_hit5_hi"]
        daily["self_hot_market"] = daily["self_hot"] & daily["market_up5"].fillna(False)
        daily["limit_hot"] = daily["limit_breadth_pos"].fillna(False) & daily["limit_expanding"].fillna(False)

        gates = {
            "base": pd.Series(True, index=daily.index),
            "self_roll5_pos": daily["self_roll5_pos"],
            "self_roll20_pos": daily["self_roll20_pos"],
            "self_accel": daily["self_accel"],
            "self_hit5_hi": daily["self_hit5_hi"],
            "self_hot": daily["self_hot"],
            "self_hot_market": daily["self_hot_market"],
            "market_up5": daily["market_up5"].fillna(False),
            "limit_hot": daily["limit_hot"],
        }
        base_metrics = _selection_metrics(daily.to_dict(orient="records"))
        base_excess = base_metrics["mean_excess"]
        for gate, mask in gates.items():
            sub = daily[mask.fillna(False)].copy()
            rec = {
                "strategy": strategy,
                "alpha_factor": alpha,
                "beta_signal": beta_signal,
                "gate": gate,
                "horizon": horizon,
                "active_rate": float(len(sub) / len(daily)) if len(daily) else None,
                **_selection_metrics(sub.to_dict(orient="records")),
            }
            if base_excess is not None and rec["mean_excess"] is not None:
                rec["excess_lift"] = rec["mean_excess"] - base_excess
            records.append(rec)
            if sub.empty:
                continue
            for year, gy in sub.groupby("year"):
                yearly_records.append(
                    {
                        "strategy": strategy,
                        "alpha_factor": alpha,
                        "beta_signal": beta_signal,
                        "gate": gate,
                        "horizon": horizon,
                        "year": int(year),
                        **_selection_metrics(gy.drop(columns=["year"]).to_dict(orient="records")),
                    }
                )
    return pd.DataFrame(records), pd.DataFrame(yearly_records)


def _focused_market_state(event_panel: pd.DataFrame) -> pd.DataFrame:
    market = (
        event_panel.groupby("trade_date")
        .agg(
            market_ret_5d=("ret_5d", "mean"),
            limit_breadth=("limit_breadth", "mean"),
            limit_expansion=("limit_expansion", "mean"),
            limit_up_count=("limit_up_count", "mean"),
            limit_down_count=("limit_down_count", "mean"),
        )
        .sort_index()
    )
    market["market_up5"] = market["market_ret_5d"] > 0
    market["limit_hot"] = (market["limit_breadth"] > 0) & (market["limit_expansion"] > 0)
    return market


def _select_alpha_candidates(
    g_all: pd.DataFrame,
    top_inds: set,
    ret_col: str,
    beta_signal: str,
    turnover_quantile: float,
    min_amount_cny_m: float,
    alpha_mode: str,
) -> pd.DataFrame:
    candidates = g_all[g_all["industry"].isin(top_inds)].dropna(subset=["turnover_reverse", ret_col])
    if candidates.empty:
        return candidates
    candidates = candidates.copy()
    candidates["limit_proximity"] = candidates["close"] / candidates["up_limit"].replace(0, np.nan)
    candidates["close_to_high"] = candidates["close"] / candidates["high"].replace(0, np.nan)
    is_limit_up = candidates["is_limit_up"].fillna(False)

    if alpha_mode == "limit_up":
        mask = is_limit_up
    elif alpha_mode == "near_limit_98":
        mask = (~is_limit_up) & candidates["limit_proximity"].ge(0.98) & candidates["limit_proximity"].lt(0.999)
    elif alpha_mode == "touch_unsealed":
        mask = (~is_limit_up) & candidates["high"].ge(candidates["up_limit"] * 0.999) & candidates["close_to_high"].ge(0.94)
    elif alpha_mode == "strong_close_7":
        mask = (~is_limit_up) & candidates["ret_1d"].ge(0.07) & candidates["close_to_high"].ge(0.97)
    elif alpha_mode == "limit_or_near_98":
        mask = candidates["limit_proximity"].ge(0.98)
    else:
        raise ValueError(f"Unsupported alpha_mode: {alpha_mode}")

    candidates = candidates[mask.fillna(False)]
    if candidates.empty:
        return candidates
    if min_amount_cny_m > 0:
        candidates = candidates[candidates["amount"].fillna(0) * 1000.0 / 1e6 >= min_amount_cny_m]
    if candidates.empty:
        return candidates
    threshold = g_all["turnover_reverse"].quantile(turnover_quantile)
    candidates = candidates[candidates["turnover_reverse"] >= threshold]
    if candidates.empty:
        return candidates
    candidates["expanded_alpha_score"] = (
        candidates["turnover_reverse"].fillna(0)
        + candidates["limit_proximity"].fillna(0)
        + candidates["close_to_high"].fillna(0)
        + candidates[beta_signal].fillna(0) * 0.25
    )
    return candidates


def build_focused_daily_signals(
    event_panel: pd.DataFrame,
    cost: float,
    top_k_industries: int = 5,
    top_n_stocks: int = 30,
    horizon: int = 3,
    beta_signal: str = "beta_mom5",
    turnover_quantile: float = 0.5,
    limit_breadth_min: float = 0.0,
    limit_expansion_min: float = 0.0,
    limit_expansion_max: float | None = None,
    market_ret_5d_min: float | None = None,
    min_amount_cny_m: float = 0.0,
    alpha_mode: str = "limit_up",
    portfolio: str = "focused_beta_mom5_limit_hot_low_turnover",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ret_col = f"exec_vwap_ret_{horizon}d"
    market = _focused_market_state(event_panel)
    trade_dates = pd.Index(sorted(event_panel["trade_date"].dropna().unique()))
    date_index = {dt: i for i, dt in enumerate(trade_dates)}
    daily_records = []
    signal_records = []

    for dt, g_all in event_panel.dropna(subset=[ret_col]).groupby("trade_date"):
        if dt not in market.index:
            continue
        m = market.loc[dt]
        if not (m["limit_breadth"] > limit_breadth_min and m["limit_expansion"] > limit_expansion_min):
            continue
        if limit_expansion_max is not None and m["limit_expansion"] > limit_expansion_max:
            continue
        if market_ret_5d_min is not None and not (m["market_ret_5d"] > market_ret_5d_min):
            continue
        if beta_signal not in g_all.columns:
            continue
        ind_scores = g_all[["industry", beta_signal, "ind_n_stocks"]].dropna(subset=[beta_signal]).drop_duplicates("industry")
        ind_scores = ind_scores[ind_scores["ind_n_stocks"].fillna(0) >= 5]
        if ind_scores.empty:
            continue
        top_inds = set(ind_scores.nlargest(top_k_industries, beta_signal)["industry"])
        candidates = _select_alpha_candidates(
            g_all,
            top_inds,
            ret_col,
            beta_signal,
            turnover_quantile,
            min_amount_cny_m,
            alpha_mode,
        )
        if candidates.empty:
            continue
        selected = candidates.sort_values(["expanded_alpha_score", "turnover_reverse", beta_signal, "amount"], ascending=False).head(top_n_stocks).copy()
        if selected.empty:
            continue
        amount_cny = selected["amount"].astype(float) * 1000.0
        gross = float(selected[ret_col].mean())
        bm = float(g_all[ret_col].mean())
        net = gross - 2 * cost
        n_names = int(selected["stock_code"].nunique())
        cap_2pct = amount_cny * 0.02
        cap_5pct = amount_cny * 0.05
        rec = {
            "portfolio": portfolio,
            "trade_date": dt,
            "date_index": int(date_index.get(dt, -1)),
            "year": int(pd.Timestamp(dt).year),
            "month": pd.Timestamp(dt).strftime("%Y-%m"),
            "n_names": n_names,
            "n_industries": int(selected["industry"].nunique()),
            "gross_ret": gross,
            "ret": net,
            "benchmark": bm,
            "gross_excess": gross - bm,
            "excess": net - bm,
            "avg_beta_signal": float(selected[beta_signal].mean()),
            "avg_beta_mom5": float(selected["beta_mom5"].mean()) if "beta_mom5" in selected.columns else np.nan,
            "avg_ind_ret_5d": float(selected["ind_ret_5d"].mean()),
            "avg_limit_turnover_event": float(selected["turnover_reverse"].mean()),
            "turnover_quantile": turnover_quantile,
            "alpha_mode": alpha_mode,
            "top_k_industries": top_k_industries,
            "top_n_stocks": top_n_stocks,
            "beta_signal": beta_signal,
            "limit_breadth_min": limit_breadth_min,
            "limit_expansion_min": limit_expansion_min,
            "limit_expansion_max": limit_expansion_max,
            "market_ret_5d_min": market_ret_5d_min,
            "min_amount_filter_cny_m": min_amount_cny_m,
            "avg_amount_cny_m": float(amount_cny.mean() / 1e6),
            "avg_limit_proximity": float(selected["limit_proximity"].mean()) if "limit_proximity" in selected.columns else np.nan,
            "avg_close_to_high": float(selected["close_to_high"].mean()) if "close_to_high" in selected.columns else np.nan,
            "avg_ret_1d": float(selected["ret_1d"].mean()) if "ret_1d" in selected.columns else np.nan,
            "median_amount_cny_m": float(amount_cny.median() / 1e6),
            "min_selected_amount_cny_m": float(amount_cny.min() / 1e6),
            "basket_capacity_2pct_cny_m": float(n_names * cap_2pct.min() / 1e6) if n_names else None,
            "basket_capacity_5pct_cny_m": float(n_names * cap_5pct.min() / 1e6) if n_names else None,
            "aggregate_capacity_2pct_cny_m": float(cap_2pct.sum() / 1e6),
            "aggregate_capacity_5pct_cny_m": float(cap_5pct.sum() / 1e6),
            "market_ret_5d": float(market.loc[dt, "market_ret_5d"]),
            "limit_breadth": float(market.loc[dt, "limit_breadth"]),
            "limit_expansion": float(market.loc[dt, "limit_expansion"]),
            "limit_up_count": float(market.loc[dt, "limit_up_count"]),
            "limit_down_count": float(market.loc[dt, "limit_down_count"]),
        }
        daily_records.append(rec)
        for rank, (_, row) in enumerate(selected.iterrows(), start=1):
            signal_records.append(
                {
                    "trade_date": dt,
                    "date_index": int(date_index.get(dt, -1)),
                    "year": int(pd.Timestamp(dt).year),
                    "month": pd.Timestamp(dt).strftime("%Y-%m"),
                    "portfolio": portfolio,
                    "rank": rank,
                    "stock_code": row["stock_code"],
                    "industry": row["industry"],
                    "beta_signal": beta_signal,
                    "beta_value": float(row[beta_signal]) if pd.notna(row[beta_signal]) else np.nan,
                    "beta_mom5": float(row["beta_mom5"]) if "beta_mom5" in row and pd.notna(row["beta_mom5"]) else np.nan,
                    "ind_ret_5d": float(row["ind_ret_5d"]) if pd.notna(row["ind_ret_5d"]) else np.nan,
                    "alpha_mode": alpha_mode,
                    "limit_turnover_event": float(row["turnover_reverse"]) if pd.notna(row["turnover_reverse"]) else np.nan,
                    "limit_proximity": float(row["limit_proximity"]) if "limit_proximity" in row and pd.notna(row["limit_proximity"]) else np.nan,
                    "close_to_high": float(row["close_to_high"]) if "close_to_high" in row and pd.notna(row["close_to_high"]) else np.nan,
                    "ret_1d": float(row["ret_1d"]) if "ret_1d" in row and pd.notna(row["ret_1d"]) else np.nan,
                    "turnover_rate_f": float(row["turnover_rate_f"]) if "turnover_rate_f" in row and pd.notna(row["turnover_rate_f"]) else np.nan,
                    "amount_cny_m": float(row["amount"] * 1000.0 / 1e6) if pd.notna(row["amount"]) else np.nan,
                    "gross_ret_3d": float(row[ret_col]),
                    "net_ret_3d": float(row[ret_col] - 2 * cost),
                }
            )
    return pd.DataFrame(daily_records), pd.DataFrame(signal_records), market.reset_index()


def _metrics_from_daily_frame(df: pd.DataFrame, cost: float | None = None) -> dict:
    if df.empty:
        return _selection_metrics([])
    tmp = df.copy()
    if cost is not None:
        tmp["ret"] = tmp["gross_ret"] - 2 * cost
        tmp["excess"] = tmp["ret"] - tmp["benchmark"]
    rows = tmp[["trade_date", "ret", "excess", "n_names", "n_industries"]].to_dict(orient="records")
    return _selection_metrics(rows)


def focused_nonoverlap_report(daily: pd.DataFrame, cost: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    records = []
    yearly_records = []
    cost_records = []
    if daily.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    for offset in (0, 1, 2):
        sub = daily[daily["date_index"].mod(3).eq(offset)].copy()
        rec = {
            "portfolio": "focused_beta_mom5_limit_hot_low_turnover",
            "offset": offset,
            "cost": cost,
            **_metrics_from_daily_frame(sub),
            "avg_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].mean()) if not sub.empty else None,
            "p10_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].quantile(0.1)) if not sub.empty else None,
            "median_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].median()) if not sub.empty else None,
        }
        records.append(rec)
        for year, gy in sub.groupby("year"):
            yearly_records.append(
                {
                    "portfolio": "focused_beta_mom5_limit_hot_low_turnover",
                    "offset": offset,
                    "year": int(year),
                    "cost": cost,
                    **_metrics_from_daily_frame(gy),
                    "avg_basket_capacity_2pct_cny_m": float(gy["basket_capacity_2pct_cny_m"].mean()),
                    "median_basket_capacity_2pct_cny_m": float(gy["basket_capacity_2pct_cny_m"].median()),
                }
            )
    for test_cost in (0.0, 0.001, 0.0015, 0.003):
        for offset in (0, 1, 2):
            sub = daily[daily["date_index"].mod(3).eq(offset)].copy()
            cost_records.append(
                {
                    "portfolio": "focused_beta_mom5_limit_hot_low_turnover",
                    "offset": offset,
                    "cost": test_cost,
                    **_metrics_from_daily_frame(sub, cost=test_cost),
                }
            )
    return pd.DataFrame(records), pd.DataFrame(yearly_records), pd.DataFrame(cost_records)


def focused_overlap_report(daily: pd.DataFrame, signals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if daily.empty or signals.empty:
        return pd.DataFrame(), pd.DataFrame()
    signal_sets = {dt: set(g["stock_code"]) for dt, g in signals.groupby("trade_date")}
    all_dates = sorted(daily["trade_date"].unique())
    date_to_idx = dict(zip(daily["trade_date"], daily["date_index"]))
    idx_to_date = {idx: dt for dt, idx in date_to_idx.items()}
    rows = []
    prev_set: set[str] | None = None
    for dt in all_dates:
        idx = int(date_to_idx[dt])
        selected = signal_sets.get(dt, set())
        active_sets = [signal_sets.get(idx_to_date.get(idx - lag), set()) for lag in (0, 1, 2)]
        active_tranche_positions = sum(len(s) for s in active_sets)
        active_unique = set().union(*active_sets) if active_sets else set()
        duplicate_positions = active_tranche_positions - len(active_unique)
        jaccard_prev = None
        if prev_set is not None and (selected or prev_set):
            jaccard_prev = len(selected & prev_set) / len(selected | prev_set) if len(selected | prev_set) else 0.0
        rows.append(
            {
                "trade_date": dt,
                "year": int(pd.Timestamp(dt).year),
                "selected_names": len(selected),
                "active_tranche_positions": active_tranche_positions,
                "active_unique_names": len(active_unique),
                "duplicate_positions": duplicate_positions,
                "duplicate_rate": duplicate_positions / active_tranche_positions if active_tranche_positions else 0.0,
                "jaccard_prev_signal": jaccard_prev,
            }
        )
        prev_set = selected
    detail = pd.DataFrame(rows)
    summary_rows = []
    for label, sub in [("all", detail), *[(str(year), g) for year, g in detail.groupby("year")]]:
        summary_rows.append(
            {
                "period": label,
                "n_signal_days": int(len(sub)),
                "avg_selected_names": float(sub["selected_names"].mean()),
                "avg_active_tranche_positions": float(sub["active_tranche_positions"].mean()),
                "avg_active_unique_names": float(sub["active_unique_names"].mean()),
                "max_active_unique_names": int(sub["active_unique_names"].max()),
                "avg_duplicate_rate": float(sub["duplicate_rate"].mean()),
                "avg_jaccard_prev_signal": float(sub["jaccard_prev_signal"].dropna().mean()) if sub["jaccard_prev_signal"].notna().any() else None,
            }
        )
    return pd.DataFrame(summary_rows), detail


def focused_capacity_report(daily: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    rows = []
    for label, sub in [("all", daily), *[(str(year), g) for year, g in daily.groupby("year")]]:
        sig_sub = signals if label == "all" else signals[signals["year"].astype(str).eq(label)]
        rows.append(
            {
                "period": label,
                "n_signal_days": int(len(sub)),
                "n_trades": int(sub["n_names"].sum()),
                "avg_names": float(sub["n_names"].mean()),
                "median_amount_cny_m": float(sig_sub["amount_cny_m"].median()) if not sig_sub.empty else None,
                "p10_amount_cny_m": float(sig_sub["amount_cny_m"].quantile(0.1)) if not sig_sub.empty else None,
                "median_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].median()),
                "p10_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].quantile(0.1)),
                "median_basket_capacity_5pct_cny_m": float(sub["basket_capacity_5pct_cny_m"].median()),
                "p10_basket_capacity_5pct_cny_m": float(sub["basket_capacity_5pct_cny_m"].quantile(0.1)),
                "median_aggregate_capacity_2pct_cny_m": float(sub["aggregate_capacity_2pct_cny_m"].median()),
                "p10_aggregate_capacity_2pct_cny_m": float(sub["aggregate_capacity_2pct_cny_m"].quantile(0.1)),
            }
        )
    return pd.DataFrame(rows)


def focused_weak_period_review(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if daily.empty:
        return pd.DataFrame(), pd.DataFrame()
    weak = daily[daily["year"].isin([2024, 2025])].copy()
    monthly_rows = []
    for month, g in weak.groupby("month"):
        monthly_rows.append(
            {
                "month": month,
                "n_signal_days": int(len(g)),
                "n_trades": int(g["n_names"].sum()),
                "mean_ret": float(g["ret"].mean()),
                "mean_excess": float(g["excess"].mean()),
                "win_rate": float((g["excess"] > 0).mean()),
                "avg_names": float(g["n_names"].mean()),
                "avg_beta_mom5": float(g["avg_beta_mom5"].mean()),
                "avg_limit_breadth": float(g["limit_breadth"].mean()),
                "avg_limit_expansion": float(g["limit_expansion"].mean()),
                "avg_market_ret_5d": float(g["market_ret_5d"].mean()),
                "median_basket_capacity_2pct_cny_m": float(g["basket_capacity_2pct_cny_m"].median()),
            }
        )
    worst_cols = [
        "trade_date",
        "year",
        "n_names",
        "n_industries",
        "ret",
        "excess",
        "benchmark",
        "avg_beta_mom5",
        "avg_ind_ret_5d",
        "limit_breadth",
        "limit_expansion",
        "market_ret_5d",
        "basket_capacity_2pct_cny_m",
    ]
    worst = weak.sort_values("excess").head(30)[worst_cols]
    return pd.DataFrame(monthly_rows), worst


def focused_factor_set_report(event_panel: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    daily, signals, market = build_focused_daily_signals(event_panel, cfg.cost, top_k_industries=5, top_n_stocks=cfg.top_n)
    nonoverlap, nonoverlap_yearly, cost_sens = focused_nonoverlap_report(daily, cfg.cost)
    overlap_summary, overlap_detail = focused_overlap_report(daily, signals)
    capacity = focused_capacity_report(daily, signals)
    weak_monthly, weak_worst = focused_weak_period_review(daily)
    factor_set = pd.DataFrame(
        [
            {
                "factor": "industry_beta_mom5",
                "role": "beta",
                "definition": "每日按行业过去5日平均收益做截面zscore，取Top5行业",
                "data": "OHLCV + static industry map",
            },
            {
                "factor": "limit_hot_state",
                "role": "state_gate",
                "definition": "市场涨停广度为正且涨停数量较前日扩张",
                "data": "stk_limit-derived limit up/down counts",
            },
            {
                "factor": "limit_low_turnover_alpha",
                "role": "stock_alpha",
                "definition": "个股T日涨停，且turnover_reverse高于当日中位数；行业需属于industry_beta_mom5 Top5",
                "data": "OHLCV + daily_basic turnover + stk_limit",
            },
        ]
    )
    return {
        "focused_factor_set": factor_set,
        "focused_daily_signals": daily,
        "focused_stock_signals": signals,
        "focused_market_state": market,
        "focused_nonoverlap_d3_report": nonoverlap,
        "focused_nonoverlap_d3_yearly_report": nonoverlap_yearly,
        "focused_cost_sensitivity": cost_sens,
        "focused_overlap_report": overlap_summary,
        "focused_overlap_detail": overlap_detail,
        "focused_capacity_report": capacity,
        "focused_weak_period_monthly": weak_monthly,
        "focused_weak_period_worst_days": weak_worst,
    }


def focused_iteration_configs() -> list[dict]:
    state_variants = [
        {"state": "limit_hot", "limit_expansion_min": 0.0, "limit_expansion_max": None, "market_ret_5d_min": None},
        {"state": "limit_hot_no_extreme_down", "limit_expansion_min": 0.0, "limit_expansion_max": None, "market_ret_5d_min": -0.03},
        {"state": "limit_hot_market_up", "limit_expansion_min": 0.0, "limit_expansion_max": None, "market_ret_5d_min": 0.0},
        {"state": "expansion_3_80", "limit_expansion_min": 3.0, "limit_expansion_max": 80.0, "market_ret_5d_min": None},
    ]
    beta_mom3_states = [state_variants[0], state_variants[-1]]
    configs = []
    for top_k in (3, 5, 8):
        for top_n in (1, 3, 5, 30):
            for turnover_q in (0.5, 0.7):
                for state in state_variants:
                    configs.append(
                        {
                            "beta_signal": "beta_mom5",
                            "top_k_industries": top_k,
                            "top_n_stocks": top_n,
                            "turnover_quantile": turnover_q,
                            "limit_breadth_min": 0.0,
                            "min_amount_cny_m": 0.0,
                            **state,
                        }
                    )
    for top_k in (3, 5, 8):
        for top_n in (3, 5, 30):
            for turnover_q in (0.5, 0.7):
                for state in beta_mom3_states:
                    configs.append(
                        {
                            "beta_signal": "beta_mom3",
                            "top_k_industries": top_k,
                            "top_n_stocks": top_n,
                            "turnover_quantile": turnover_q,
                            "limit_breadth_min": 0.0,
                            "min_amount_cny_m": 0.0,
                            **state,
                        }
                    )
    for top_k in (3, 5):
        for top_n in (1, 3, 5):
            for turnover_q in (0.5, 0.7):
                for state in (state_variants[0], state_variants[1], state_variants[-1]):
                    configs.append(
                        {
                            "beta_signal": "beta_mom5",
                            "top_k_industries": top_k,
                            "top_n_stocks": top_n,
                            "turnover_quantile": turnover_q,
                            "limit_breadth_min": 0.0,
                            "min_amount_cny_m": 30.0,
                            **state,
                        }
                    )
    for i, cfg in enumerate(configs, start=1):
        cfg["config_id"] = f"iter_{i:04d}"
    return configs


def _focused_offset_metrics(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for offset in (0, 1, 2):
        sub = daily[daily["date_index"].mod(3).eq(offset)].copy()
        rec = {"offset": offset, **_metrics_from_daily_frame(sub)}
        if not sub.empty:
            rec.update(
                {
                    "median_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].median()),
                    "p10_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].quantile(0.1)),
                    "avg_basket_capacity_2pct_cny_m": float(sub["basket_capacity_2pct_cny_m"].mean()),
                }
            )
        rows.append(rec)
    return pd.DataFrame(rows)


def _focused_yearly_metrics(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for offset in (0, 1, 2):
        sub = daily[daily["date_index"].mod(3).eq(offset)].copy()
        for year, gy in sub.groupby("year"):
            rows.append({"offset": offset, "year": int(year), **_metrics_from_daily_frame(gy)})
    return pd.DataFrame(rows)


def _portfolio_name(params: dict) -> str:
    alpha_part = f"_{params.get('alpha_mode', 'limit_up')}" if params.get("alpha_mode", "limit_up") != "limit_up" else ""
    return (
        f"{params['config_id']}_{params['beta_signal']}_k{params['top_k_industries']}"
        f"_n{params['top_n_stocks']}_q{int(params['turnover_quantile'] * 100)}"
        f"_{params['state']}_amt{int(params['min_amount_cny_m'])}{alpha_part}"
    )


def _drawback_tags(row: pd.Series) -> str:
    tags = []
    if row.get("min_offset_excess", 1.0) < 0.01:
        tags.append("alpha偏弱")
    if row.get("empty_signal_rate", 0.0) >= 0.92:
        tags.append("空仓多")
    if row.get("n_trades", 0) < 80 or row.get("n_days", 0) < 50:
        tags.append("样本少")
    if row.get("p10_basket_capacity_2pct_cny_m", np.inf) < 1.0:
        tags.append("容量不足")
    if row.get("avg_names", np.inf) <= 2.0 or row.get("single_name_day_rate", 0.0) >= 0.35:
        tags.append("持仓集中")
    if row.get("worst_offset_mdd", 0.0) < -0.30:
        tags.append("回撤深")
    if row.get("min_2024_2025_excess", 0.0) < 0:
        tags.append("弱期反向")
    if row.get("offset_excess_spread", 0.0) > 0.012:
        tags.append("offset敏感")
    if row.get("worst_day_excess", 0.0) < -0.08:
        tags.append("尾部日亏损")
    return ";".join(tags) if tags else "缺点较少"


def _pick_compromise_configs(board: pd.DataFrame) -> pd.DataFrame:
    if board.empty:
        return pd.DataFrame()
    eligible = board[(board["n_trades"] >= 40) & (board["pos_offsets"] == 3)].copy()
    if eligible.empty:
        eligible = board[board["n_trades"] >= 20].copy()
    if eligible.empty:
        return pd.DataFrame()

    picks = []

    def take(label: str, reason: str, df: pd.DataFrame, sort_cols: list[str], n: int = 8) -> None:
        if df.empty:
            return
        cols = [c for c in sort_cols if c in df.columns]
        if not cols:
            return
        sub = df.sort_values(cols, ascending=[False] * len(cols)).head(n).copy()
        sub["compromise_type"] = label
        sub["selection_reason"] = reason
        picks.append(sub)

    take(
        "高赔率低容量",
        "优先保留超额最强的配置，接受容量小、持仓集中或空仓多。",
        eligible,
        ["alpha_score", "avg_offset_excess", "min_offset_excess"],
    )
    take(
        "容量相对改善但仍不足",
        "优先提高P10篮子容量；本轮没有配置达到100万P10容量门槛，只能视为相对改善。",
        eligible[eligible["p10_basket_capacity_2pct_cny_m"].ge(1.0)]
        if eligible["p10_basket_capacity_2pct_cny_m"].ge(1.0).any()
        else eligible,
        ["capacity_score", "p10_basket_capacity_2pct_cny_m", "min_offset_excess"],
    )
    take(
        "稀疏事件高赔率",
        "承认经常选不出股票，只在事件质量足够高时出手。",
        eligible[eligible["active_rate"].le(0.08)],
        ["min_offset_excess", "alpha_score", "n_trades"],
    )
    take(
        "弱期过滤改善",
        "优先缓解2024/2025弱期反向，接受交易次数减少。",
        eligible[eligible["min_2024_2025_excess"].gt(0)],
        ["weak_period_score", "min_2024_2025_excess", "min_offset_excess"],
    )
    take(
        "覆盖更多但收益稀释",
        "放宽到更多信号日和更多股票，接受收益纯度下降；本轮仍难做到真正分散。",
        eligible[eligible["active_rate"].ge(0.15)] if eligible["active_rate"].ge(0.15).any() else eligible,
        ["coverage_score", "active_rate", "n_trades"],
    )
    take(
        "分散尝试但仍集中",
        "优先提高平均持仓数；本轮没有配置达到日均3只，说明分散不是调参能轻易解决。",
        eligible[eligible["avg_names"].ge(3.0)] if eligible["avg_names"].ge(3.0).any() else eligible,
        ["diversify_score", "avg_names", "min_offset_excess"],
    )
    take(
        "综合可用备选",
        "在收益、容量、空仓和弱期之间做折中。",
        eligible,
        ["compromise_score", "min_offset_excess", "p10_basket_capacity_2pct_cny_m"],
    )
    if not picks:
        return pd.DataFrame()
    return pd.concat(picks, ignore_index=True).drop_duplicates(["compromise_type", "config_id"])


def focused_iteration_report(event_panel: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    board_rows = []
    offset_rows = []
    yearly_rows = []
    daily_by_config: dict[str, pd.DataFrame] = {}
    signal_by_config: dict[str, pd.DataFrame] = {}
    ret_col = "exec_vwap_ret_3d"
    total_trade_dates = int(event_panel.dropna(subset=[ret_col])["trade_date"].nunique())
    configs = focused_iteration_configs()

    for i, params in enumerate(configs, start=1):
        if i == 1 or i % 25 == 0 or i == len(configs):
            print(f"[focused_iteration] {i}/{len(configs)} configs", flush=True)
        portfolio = _portfolio_name(params)
        daily, signals, _ = build_focused_daily_signals(
            event_panel,
            cfg.cost,
            top_k_industries=params["top_k_industries"],
            top_n_stocks=params["top_n_stocks"],
            beta_signal=params["beta_signal"],
            turnover_quantile=params["turnover_quantile"],
            limit_breadth_min=params["limit_breadth_min"],
            limit_expansion_min=params["limit_expansion_min"],
            limit_expansion_max=params["limit_expansion_max"],
            market_ret_5d_min=params["market_ret_5d_min"],
            min_amount_cny_m=params["min_amount_cny_m"],
            portfolio=portfolio,
        )
        if daily.empty:
            continue
        daily_by_config[params["config_id"]] = daily
        signal_by_config[params["config_id"]] = signals
        offset = _focused_offset_metrics(daily)
        yearly = _focused_yearly_metrics(daily)
        if offset.empty:
            continue
        for _, row in offset.iterrows():
            offset_rows.append({"config_id": params["config_id"], "portfolio": portfolio, **params, **row.to_dict()})
        for _, row in yearly.iterrows():
            yearly_rows.append({"config_id": params["config_id"], "portfolio": portfolio, **params, **row.to_dict()})

        total_year_offsets = int(len(yearly)) if not yearly.empty else 0
        pos_year_offsets = int((yearly["mean_excess"] > 0).sum()) if not yearly.empty else 0
        weak = yearly[yearly["year"].isin([2024, 2025])] if not yearly.empty else pd.DataFrame()
        cap = daily["basket_capacity_2pct_cny_m"]
        overlap_summary, _ = focused_overlap_report(daily, signals)
        overlap_all = overlap_summary[overlap_summary["period"].eq("all")]
        avg_duplicate_rate = float(overlap_all["avg_duplicate_rate"].iloc[0]) if not overlap_all.empty else np.nan
        max_active_unique = float(overlap_all["max_active_unique_names"].iloc[0]) if not overlap_all.empty else np.nan
        min_offset_excess = float(offset["mean_excess"].min())
        avg_offset_excess = float(offset["mean_excess"].mean())
        max_offset_excess = float(offset["mean_excess"].max())
        min_offset_sharpe = float(offset["sharpe_excess"].min())
        worst_mdd = float(offset["max_drawdown"].min())
        min_year_excess = float(yearly["mean_excess"].min()) if not yearly.empty else np.nan
        min_weak_excess = float(weak["mean_excess"].min()) if not weak.empty else np.nan
        pos_year_ratio = pos_year_offsets / total_year_offsets if total_year_offsets else np.nan
        median_cap = float(cap.median())
        p10_cap = float(cap.quantile(0.1))
        n_trades = int(daily["n_names"].sum())
        n_days = int(len(daily))
        date_idxs = np.sort(daily["date_index"].dropna().astype(int).unique())
        gaps = np.diff(date_idxs) if len(date_idxs) > 1 else np.array([])
        avg_gap = float(gaps.mean()) if len(gaps) else np.nan
        max_empty_gap = int(gaps.max() - 1) if len(gaps) else None
        active_rate = n_days / total_trade_dates if total_trade_dates else np.nan
        empty_signal_rate = 1.0 - active_rate if np.isfinite(active_rate) else np.nan
        single_name_rate = float(daily["n_names"].le(1).mean())
        thin_basket_rate = float(daily["n_names"].le(3).mean())
        median_stock_amount = float(signals["amount_cny_m"].median()) if not signals.empty else np.nan
        p10_stock_amount = float(signals["amount_cny_m"].quantile(0.1)) if not signals.empty else np.nan
        worst_day_excess = float(daily["excess"].min())
        tail10_day_excess = float(daily["excess"].quantile(0.1))
        offset_spread = max_offset_excess - min_offset_excess
        alpha_score = avg_offset_excess + 0.70 * min_offset_excess + 0.001 * math.log1p(max(n_trades, 0))
        weak_period_score = (
            (min_weak_excess if np.isfinite(min_weak_excess) else 0.0)
            + 0.50 * min_offset_excess
            + 0.005 * (pos_year_ratio if np.isfinite(pos_year_ratio) else 0.0)
        )
        capacity_score = min_offset_excess + 0.002 * math.log1p(max(p10_cap, 0.0)) - 0.002 * abs(worst_mdd)
        diversify_score = min_offset_excess + 0.002 * math.log1p(max(float(daily["n_names"].mean()), 0.0)) - 0.001 * thin_basket_rate
        coverage_score = min_offset_excess + 0.001 * math.log1p(max(n_days, 0)) + 0.010 * (active_rate if np.isfinite(active_rate) else 0.0)
        board_rows.append(
            {
                "config_id": params["config_id"],
                "portfolio": portfolio,
                **params,
                "total_trade_dates": total_trade_dates,
                "n_days": n_days,
                "n_trades": n_trades,
                "avg_names": float(daily["n_names"].mean()),
                "active_rate": active_rate,
                "empty_signal_rate": empty_signal_rate,
                "avg_gap_trade_days": avg_gap,
                "max_empty_gap_trade_days": max_empty_gap,
                "single_name_day_rate": single_name_rate,
                "thin_basket_day_rate": thin_basket_rate,
                "avg_offset_excess": avg_offset_excess,
                "min_offset_excess": min_offset_excess,
                "max_offset_excess": max_offset_excess,
                "offset_excess_spread": offset_spread,
                "min_offset_sharpe": min_offset_sharpe,
                "worst_offset_mdd": worst_mdd,
                "worst_day_excess": worst_day_excess,
                "tail10_day_excess": tail10_day_excess,
                "pos_offsets": int((offset["mean_excess"] > 0).sum()),
                "total_year_offsets": total_year_offsets,
                "pos_year_offsets": pos_year_offsets,
                "pos_year_ratio": pos_year_ratio,
                "min_year_excess": min_year_excess,
                "min_2024_2025_excess": min_weak_excess,
                "median_stock_amount_cny_m": median_stock_amount,
                "p10_stock_amount_cny_m": p10_stock_amount,
                "median_basket_capacity_2pct_cny_m": median_cap,
                "p10_basket_capacity_2pct_cny_m": p10_cap,
                "avg_duplicate_rate": avg_duplicate_rate,
                "max_active_unique_names": max_active_unique,
                "alpha_score": alpha_score,
                "weak_period_score": weak_period_score,
                "capacity_score": capacity_score,
                "diversify_score": diversify_score,
                "coverage_score": coverage_score,
            }
        )

    board = pd.DataFrame(board_rows)
    offsets = pd.DataFrame(offset_rows)
    yearly = pd.DataFrame(yearly_rows)
    if board.empty:
        return {
            "focused_iteration_board": board,
            "focused_iteration_offsets": offsets,
            "focused_iteration_yearly": yearly,
            "focused_iteration_best_configs": pd.DataFrame(),
            "focused_iteration_tradeoff_summary": pd.DataFrame(),
            "focused_iteration_best_daily": pd.DataFrame(),
            "focused_iteration_best_signals": pd.DataFrame(),
        }

    board["drawback_tags"] = board.apply(_drawback_tags, axis=1)
    board["drawback_count"] = board["drawback_tags"].map(lambda x: 0 if x == "缺点较少" else len(str(x).split(";")))
    board["compromise_score"] = (
        board["alpha_score"]
        + 0.002 * np.log1p(board["p10_basket_capacity_2pct_cny_m"].clip(lower=0))
        + 0.003 * board["pos_year_ratio"].fillna(0)
        - 0.003 * board["drawback_count"]
    )
    best = _pick_compromise_configs(board)
    best_ids = set(best["config_id"]) if not best.empty and "config_id" in best.columns else set()
    best_daily = pd.concat([daily_by_config[cid] for cid in best_ids if cid in daily_by_config], ignore_index=True) if best_ids else pd.DataFrame()
    best_signals = pd.concat([signal_by_config[cid] for cid in best_ids if cid in signal_by_config], ignore_index=True) if best_ids else pd.DataFrame()
    tradeoff_rows = []
    if not best.empty:
        for ctype, g in best.groupby("compromise_type"):
            top = g.sort_values("compromise_score", ascending=False).iloc[0]
            tradeoff_rows.append(
                {
                    "compromise_type": ctype,
                    "n_configs": int(g["config_id"].nunique()),
                    "top_config_id": top["config_id"],
                    "top_drawbacks": top["drawback_tags"],
                    "top_avg_offset_excess": float(top["avg_offset_excess"]),
                    "top_min_offset_excess": float(top["min_offset_excess"]),
                    "top_active_rate": float(top["active_rate"]),
                    "top_p10_capacity_2pct_cny_m": float(top["p10_basket_capacity_2pct_cny_m"]),
                    "top_min_2024_2025_excess": float(top["min_2024_2025_excess"]),
                    "selection_reason": top["selection_reason"],
                }
            )
    return {
        "focused_iteration_board": board.sort_values("compromise_score", ascending=False),
        "focused_iteration_offsets": offsets,
        "focused_iteration_yearly": yearly,
        "focused_iteration_best_configs": best,
        "focused_iteration_tradeoff_summary": pd.DataFrame(tradeoff_rows),
        "focused_iteration_best_daily": best_daily,
        "focused_iteration_best_signals": best_signals,
    }


def expanded_alpha_configs() -> list[dict]:
    state_variants = [
        {"state": "limit_hot", "limit_expansion_min": 0.0, "limit_expansion_max": None, "market_ret_5d_min": None},
        {"state": "limit_hot_no_extreme_down", "limit_expansion_min": 0.0, "limit_expansion_max": None, "market_ret_5d_min": -0.03},
        {"state": "expansion_3_80", "limit_expansion_min": 3.0, "limit_expansion_max": 80.0, "market_ret_5d_min": None},
    ]
    alpha_modes = ["limit_up", "near_limit_98", "touch_unsealed", "strong_close_7", "limit_or_near_98"]
    configs = []
    for alpha_mode in alpha_modes:
        for top_k in (5, 8):
            for top_n in (5, 30):
                for turnover_q in (0.5, 0.7):
                    for state in state_variants:
                        for min_amount in (0.0, 30.0):
                            configs.append(
                                {
                                    "alpha_mode": alpha_mode,
                                    "beta_signal": "beta_mom5",
                                    "top_k_industries": top_k,
                                    "top_n_stocks": top_n,
                                    "turnover_quantile": turnover_q,
                                    "limit_breadth_min": 0.0,
                                    "min_amount_cny_m": min_amount,
                                    **state,
                                }
                            )
    for i, cfg in enumerate(configs, start=1):
        cfg["config_id"] = f"exp_{i:04d}"
    return configs


def expanded_alpha_report(event_panel: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    board_rows = []
    offset_rows = []
    yearly_rows = []
    daily_by_config: dict[str, pd.DataFrame] = {}
    signal_by_config: dict[str, pd.DataFrame] = {}
    ret_col = "exec_vwap_ret_3d"
    total_trade_dates = int(event_panel.dropna(subset=[ret_col])["trade_date"].nunique())
    configs = expanded_alpha_configs()

    for i, params in enumerate(configs, start=1):
        if i == 1 or i % 25 == 0 or i == len(configs):
            print(f"[expanded_alpha] {i}/{len(configs)} configs", flush=True)
        portfolio = _portfolio_name(params)
        daily, signals, _ = build_focused_daily_signals(
            event_panel,
            cfg.cost,
            top_k_industries=params["top_k_industries"],
            top_n_stocks=params["top_n_stocks"],
            beta_signal=params["beta_signal"],
            turnover_quantile=params["turnover_quantile"],
            limit_breadth_min=params["limit_breadth_min"],
            limit_expansion_min=params["limit_expansion_min"],
            limit_expansion_max=params["limit_expansion_max"],
            market_ret_5d_min=params["market_ret_5d_min"],
            min_amount_cny_m=params["min_amount_cny_m"],
            alpha_mode=params["alpha_mode"],
            portfolio=portfolio,
        )
        if daily.empty:
            continue
        daily_by_config[params["config_id"]] = daily
        signal_by_config[params["config_id"]] = signals
        offset = _focused_offset_metrics(daily)
        yearly = _focused_yearly_metrics(daily)
        if offset.empty:
            continue
        for _, row in offset.iterrows():
            offset_rows.append({"config_id": params["config_id"], "portfolio": portfolio, **params, **row.to_dict()})
        for _, row in yearly.iterrows():
            yearly_rows.append({"config_id": params["config_id"], "portfolio": portfolio, **params, **row.to_dict()})

        total_year_offsets = int(len(yearly)) if not yearly.empty else 0
        pos_year_offsets = int((yearly["mean_excess"] > 0).sum()) if not yearly.empty else 0
        weak = yearly[yearly["year"].isin([2024, 2025])] if not yearly.empty else pd.DataFrame()
        cap = daily["basket_capacity_2pct_cny_m"]
        overlap_summary, _ = focused_overlap_report(daily, signals)
        overlap_all = overlap_summary[overlap_summary["period"].eq("all")]
        avg_duplicate_rate = float(overlap_all["avg_duplicate_rate"].iloc[0]) if not overlap_all.empty else np.nan
        max_active_unique = float(overlap_all["max_active_unique_names"].iloc[0]) if not overlap_all.empty else np.nan
        min_offset_excess = float(offset["mean_excess"].min())
        avg_offset_excess = float(offset["mean_excess"].mean())
        max_offset_excess = float(offset["mean_excess"].max())
        min_offset_sharpe = float(offset["sharpe_excess"].min())
        worst_mdd = float(offset["max_drawdown"].min())
        min_year_excess = float(yearly["mean_excess"].min()) if not yearly.empty else np.nan
        min_weak_excess = float(weak["mean_excess"].min()) if not weak.empty else np.nan
        pos_year_ratio = pos_year_offsets / total_year_offsets if total_year_offsets else np.nan
        median_cap = float(cap.median())
        p10_cap = float(cap.quantile(0.1))
        n_trades = int(daily["n_names"].sum())
        n_days = int(len(daily))
        date_idxs = np.sort(daily["date_index"].dropna().astype(int).unique())
        gaps = np.diff(date_idxs) if len(date_idxs) > 1 else np.array([])
        avg_gap = float(gaps.mean()) if len(gaps) else np.nan
        max_empty_gap = int(gaps.max() - 1) if len(gaps) else None
        active_rate = n_days / total_trade_dates if total_trade_dates else np.nan
        empty_signal_rate = 1.0 - active_rate if np.isfinite(active_rate) else np.nan
        single_name_rate = float(daily["n_names"].le(1).mean())
        thin_basket_rate = float(daily["n_names"].le(3).mean())
        median_stock_amount = float(signals["amount_cny_m"].median()) if not signals.empty else np.nan
        p10_stock_amount = float(signals["amount_cny_m"].quantile(0.1)) if not signals.empty else np.nan
        worst_day_excess = float(daily["excess"].min())
        tail10_day_excess = float(daily["excess"].quantile(0.1))
        offset_spread = max_offset_excess - min_offset_excess
        alpha_score = avg_offset_excess + 0.70 * min_offset_excess + 0.001 * math.log1p(max(n_trades, 0))
        weak_period_score = (
            (min_weak_excess if np.isfinite(min_weak_excess) else 0.0)
            + 0.50 * min_offset_excess
            + 0.005 * (pos_year_ratio if np.isfinite(pos_year_ratio) else 0.0)
        )
        capacity_score = min_offset_excess + 0.002 * math.log1p(max(p10_cap, 0.0)) - 0.002 * abs(worst_mdd)
        diversify_score = min_offset_excess + 0.002 * math.log1p(max(float(daily["n_names"].mean()), 0.0)) - 0.001 * thin_basket_rate
        coverage_score = min_offset_excess + 0.001 * math.log1p(max(n_days, 0)) + 0.010 * (active_rate if np.isfinite(active_rate) else 0.0)
        board_rows.append(
            {
                "config_id": params["config_id"],
                "portfolio": portfolio,
                **params,
                "total_trade_dates": total_trade_dates,
                "n_days": n_days,
                "n_trades": n_trades,
                "avg_names": float(daily["n_names"].mean()),
                "active_rate": active_rate,
                "empty_signal_rate": empty_signal_rate,
                "avg_gap_trade_days": avg_gap,
                "max_empty_gap_trade_days": max_empty_gap,
                "single_name_day_rate": single_name_rate,
                "thin_basket_day_rate": thin_basket_rate,
                "avg_offset_excess": avg_offset_excess,
                "min_offset_excess": min_offset_excess,
                "max_offset_excess": max_offset_excess,
                "offset_excess_spread": offset_spread,
                "min_offset_sharpe": min_offset_sharpe,
                "worst_offset_mdd": worst_mdd,
                "worst_day_excess": worst_day_excess,
                "tail10_day_excess": tail10_day_excess,
                "pos_offsets": int((offset["mean_excess"] > 0).sum()),
                "total_year_offsets": total_year_offsets,
                "pos_year_offsets": pos_year_offsets,
                "pos_year_ratio": pos_year_ratio,
                "min_year_excess": min_year_excess,
                "min_2024_2025_excess": min_weak_excess,
                "median_stock_amount_cny_m": median_stock_amount,
                "p10_stock_amount_cny_m": p10_stock_amount,
                "median_basket_capacity_2pct_cny_m": median_cap,
                "p10_basket_capacity_2pct_cny_m": p10_cap,
                "avg_duplicate_rate": avg_duplicate_rate,
                "max_active_unique_names": max_active_unique,
                "alpha_score": alpha_score,
                "weak_period_score": weak_period_score,
                "capacity_score": capacity_score,
                "diversify_score": diversify_score,
                "coverage_score": coverage_score,
            }
        )

    board = pd.DataFrame(board_rows)
    offsets = pd.DataFrame(offset_rows)
    yearly = pd.DataFrame(yearly_rows)
    if board.empty:
        return {
            "expanded_alpha_board": board,
            "expanded_alpha_offsets": offsets,
            "expanded_alpha_yearly": yearly,
            "expanded_alpha_best_configs": pd.DataFrame(),
            "expanded_alpha_tradeoff_summary": pd.DataFrame(),
            "expanded_alpha_best_daily": pd.DataFrame(),
            "expanded_alpha_best_signals": pd.DataFrame(),
        }

    board["drawback_tags"] = board.apply(_drawback_tags, axis=1)
    board["drawback_count"] = board["drawback_tags"].map(lambda x: 0 if x == "缺点较少" else len(str(x).split(";")))
    board["compromise_score"] = (
        board["alpha_score"]
        + 0.002 * np.log1p(board["p10_basket_capacity_2pct_cny_m"].clip(lower=0))
        + 0.003 * board["pos_year_ratio"].fillna(0)
        - 0.003 * board["drawback_count"]
    )
    best = _pick_compromise_configs(board)
    expanded_pick = (
        board[
            board["alpha_mode"].ne("limit_up")
            & board["n_trades"].ge(40)
            & board["pos_offsets"].eq(3)
            & board["min_offset_excess"].gt(0.01)
        ]
        .sort_values(["min_offset_excess", "active_rate", "p10_basket_capacity_2pct_cny_m"], ascending=False)
        .head(12)
        .copy()
    )
    if not expanded_pick.empty:
        expanded_pick["compromise_type"] = "扩容补充"
        expanded_pick["selection_reason"] = "非纯涨停候选中仍保持三组offset为正，用于评估是否值得牺牲收益换覆盖。"
        best = pd.concat([best, expanded_pick], ignore_index=True).drop_duplicates(["compromise_type", "config_id"])
    best_ids = set(best["config_id"]) if not best.empty and "config_id" in best.columns else set()
    best_daily = pd.concat([daily_by_config[cid] for cid in best_ids if cid in daily_by_config], ignore_index=True) if best_ids else pd.DataFrame()
    best_signals = pd.concat([signal_by_config[cid] for cid in best_ids if cid in signal_by_config], ignore_index=True) if best_ids else pd.DataFrame()
    tradeoff_rows = []
    if not best.empty:
        for ctype, g in best.groupby("compromise_type"):
            top = g.sort_values("compromise_score", ascending=False).iloc[0]
            tradeoff_rows.append(
                {
                    "compromise_type": ctype,
                    "n_configs": int(g["config_id"].nunique()),
                    "top_config_id": top["config_id"],
                    "top_drawbacks": top["drawback_tags"],
                    "top_alpha_mode": top.get("alpha_mode"),
                    "top_avg_offset_excess": float(top["avg_offset_excess"]),
                    "top_min_offset_excess": float(top["min_offset_excess"]),
                    "top_active_rate": float(top["active_rate"]),
                    "top_p10_capacity_2pct_cny_m": float(top["p10_basket_capacity_2pct_cny_m"]),
                    "top_min_2024_2025_excess": float(top["min_2024_2025_excess"]),
                    "selection_reason": top["selection_reason"],
                }
            )
    return {
        "expanded_alpha_board": board.sort_values("compromise_score", ascending=False),
        "expanded_alpha_offsets": offsets,
        "expanded_alpha_yearly": yearly,
        "expanded_alpha_best_configs": best,
        "expanded_alpha_tradeoff_summary": pd.DataFrame(tradeoff_rows),
        "expanded_alpha_best_daily": best_daily,
        "expanded_alpha_best_signals": best_signals,
    }


def write_focused_markdown(focused: dict[str, pd.DataFrame], cfg: Config) -> None:
    def table(name: str, sort_cols: list[str] | None = None) -> str:
        df = focused.get(name, pd.DataFrame())
        if df.empty:
            return "No data."
        if sort_cols:
            existing = [c for c in sort_cols if c in df.columns]
            if existing:
                df = df.sort_values(existing)
        return df.to_markdown(index=False)

    lines = [
        "# Focused Factor Set: Beta Mom5 + Limit Hot + Low-Turnover Limit-Up",
        "",
        f"Pools: {', '.join(cfg.pools)} | Start: {cfg.start} | End: {cfg.end or 'latest'} | Cost: {cfg.cost:.4f} per side",
        "",
        "## Factor Definitions",
        table("focused_factor_set"),
        "",
        "## Non-Overlapping D3 Offsets",
        table("focused_nonoverlap_d3_report", ["offset"]),
        "",
        "## Non-Overlapping D3 By Year",
        table("focused_nonoverlap_d3_yearly_report", ["offset", "year"]),
        "",
        "## Cost Sensitivity",
        table("focused_cost_sensitivity", ["cost", "offset"]),
        "",
        "## Capacity",
        table("focused_capacity_report", ["period"]),
        "",
        "## Holding Overlap",
        table("focused_overlap_report", ["period"]),
        "",
        "## Weak Period Monthly Review",
        table("focused_weak_period_monthly", ["month"]),
        "",
        "## Worst 2024/2025 Signal Days",
        table("focused_weak_period_worst_days", ["trade_date"]),
    ]
    (OUT / "focused_factor_set.md").write_text("\n".join(lines))


def write_iteration_markdown(iteration: dict[str, pd.DataFrame], cfg: Config) -> None:
    def clipped_table(df: pd.DataFrame, cols: list[str] | None = None, head: int | None = None) -> str:
        if df.empty:
            return "No data."
        out = df.copy()
        if cols:
            out = out[[c for c in cols if c in out.columns]]
        if head:
            out = out.head(head)
        return out.to_markdown(index=False)

    board = iteration.get("focused_iteration_board", pd.DataFrame())
    best = iteration.get("focused_iteration_best_configs", pd.DataFrame())
    tradeoff = iteration.get("focused_iteration_tradeoff_summary", pd.DataFrame())
    offsets = iteration.get("focused_iteration_offsets", pd.DataFrame())
    yearly = iteration.get("focused_iteration_yearly", pd.DataFrame())
    best_ids = set(best["config_id"]) if not best.empty and "config_id" in best.columns else set()
    offsets_best = offsets[offsets["config_id"].isin(best_ids)].copy() if best_ids and not offsets.empty else pd.DataFrame()
    yearly_best = yearly[yearly["config_id"].isin(best_ids)].copy() if best_ids and not yearly.empty else pd.DataFrame()

    best_cols = [
        "compromise_type",
        "config_id",
        "beta_signal",
        "top_k_industries",
        "top_n_stocks",
        "turnover_quantile",
        "state",
        "min_amount_cny_m",
        "n_days",
        "n_trades",
        "avg_names",
        "active_rate",
        "empty_signal_rate",
        "avg_offset_excess",
        "min_offset_excess",
        "min_2024_2025_excess",
        "worst_offset_mdd",
        "p10_basket_capacity_2pct_cny_m",
        "drawback_tags",
        "selection_reason",
    ]
    board_cols = [
        "config_id",
        "beta_signal",
        "top_k_industries",
        "top_n_stocks",
        "turnover_quantile",
        "state",
        "min_amount_cny_m",
        "n_days",
        "n_trades",
        "active_rate",
        "avg_offset_excess",
        "min_offset_excess",
        "min_2024_2025_excess",
        "p10_basket_capacity_2pct_cny_m",
        "drawback_tags",
        "compromise_score",
    ]
    offset_cols = [
        "compromise_type",
        "config_id",
        "offset",
        "n_days",
        "n_trades",
        "mean_excess",
        "win_rate",
        "sharpe_excess",
        "max_drawdown",
        "p10_basket_capacity_2pct_cny_m",
    ]
    if not offsets_best.empty and not best.empty:
        offsets_best = offsets_best.merge(best[["config_id", "compromise_type"]].drop_duplicates(), on="config_id", how="left")
    yearly_cols = [
        "compromise_type",
        "config_id",
        "offset",
        "year",
        "n_days",
        "n_trades",
        "mean_excess",
        "win_rate",
        "sharpe_excess",
        "max_drawdown",
    ]
    if not yearly_best.empty and not best.empty:
        yearly_best = yearly_best.merge(best[["config_id", "compromise_type"]].drop_duplicates(), on="config_id", how="left")

    lines = [
        "# Focused Alpha Iteration: Tradeoffs And Drawbacks",
        "",
        f"Pools: {', '.join(cfg.pools)} | Start: {cfg.start} | End: {cfg.end or 'latest'} | Cost: {cfg.cost:.4f} per side",
        "",
        "## Reading Notes",
        "- This report assumes no D1/D3 alpha is perfect; each candidate is promoted only with explicit defects.",
        "- `empty_signal_rate` measures how often no stock is selected, using all available D3 trade dates as the denominator.",
        "- Capacity uses the conservative basket capacity proxy `selected_names * min(selected_amount) * 2%`.",
        "",
        "## Tradeoff Summary",
        clipped_table(tradeoff),
        "",
        "## Representative Configs With Drawbacks",
        clipped_table(best.sort_values(["compromise_type", "compromise_score"], ascending=[True, False]) if not best.empty else best, best_cols, 60),
        "",
        "## Top Board By Compromise Score",
        clipped_table(board, board_cols, 40),
        "",
        "## Selected Config Offset Detail",
        clipped_table(offsets_best.sort_values(["compromise_type", "config_id", "offset"]) if not offsets_best.empty else offsets_best, offset_cols, 120),
        "",
        "## Selected Config Yearly Detail",
        clipped_table(yearly_best.sort_values(["compromise_type", "config_id", "offset", "year"]) if not yearly_best.empty else yearly_best, yearly_cols, 160),
    ]
    (OUT / "focused_iteration.md").write_text("\n".join(lines))


def write_expanded_alpha_markdown(expanded: dict[str, pd.DataFrame], cfg: Config) -> None:
    def clipped_table(df: pd.DataFrame, cols: list[str] | None = None, head: int | None = None) -> str:
        if df.empty:
            return "No data."
        out = df.copy()
        if cols:
            out = out[[c for c in cols if c in out.columns]]
        if head:
            out = out.head(head)
        return out.to_markdown(index=False)

    board = expanded.get("expanded_alpha_board", pd.DataFrame())
    best = expanded.get("expanded_alpha_best_configs", pd.DataFrame())
    tradeoff = expanded.get("expanded_alpha_tradeoff_summary", pd.DataFrame())
    offsets = expanded.get("expanded_alpha_offsets", pd.DataFrame())
    yearly = expanded.get("expanded_alpha_yearly", pd.DataFrame())
    best_ids = set(best["config_id"]) if not best.empty and "config_id" in best.columns else set()
    offsets_best = offsets[offsets["config_id"].isin(best_ids)].copy() if best_ids and not offsets.empty else pd.DataFrame()
    yearly_best = yearly[yearly["config_id"].isin(best_ids)].copy() if best_ids and not yearly.empty else pd.DataFrame()
    if not offsets_best.empty and not best.empty:
        offsets_best = offsets_best.merge(best[["config_id", "compromise_type"]].drop_duplicates(), on="config_id", how="left")
    if not yearly_best.empty and not best.empty:
        yearly_best = yearly_best.merge(best[["config_id", "compromise_type"]].drop_duplicates(), on="config_id", how="left")

    best_cols = [
        "compromise_type",
        "config_id",
        "alpha_mode",
        "top_k_industries",
        "top_n_stocks",
        "turnover_quantile",
        "state",
        "min_amount_cny_m",
        "n_days",
        "n_trades",
        "avg_names",
        "active_rate",
        "avg_offset_excess",
        "min_offset_excess",
        "min_2024_2025_excess",
        "worst_offset_mdd",
        "p10_basket_capacity_2pct_cny_m",
        "drawback_tags",
        "selection_reason",
    ]
    board_cols = [
        "config_id",
        "alpha_mode",
        "top_k_industries",
        "top_n_stocks",
        "turnover_quantile",
        "state",
        "min_amount_cny_m",
        "n_days",
        "n_trades",
        "avg_names",
        "active_rate",
        "avg_offset_excess",
        "min_offset_excess",
        "min_2024_2025_excess",
        "p10_basket_capacity_2pct_cny_m",
        "drawback_tags",
        "compromise_score",
    ]
    offset_cols = [
        "compromise_type",
        "config_id",
        "alpha_mode",
        "offset",
        "n_days",
        "n_trades",
        "mean_excess",
        "win_rate",
        "sharpe_excess",
        "max_drawdown",
        "p10_basket_capacity_2pct_cny_m",
    ]
    yearly_cols = [
        "compromise_type",
        "config_id",
        "alpha_mode",
        "offset",
        "year",
        "n_days",
        "n_trades",
        "mean_excess",
        "win_rate",
        "sharpe_excess",
        "max_drawdown",
    ]
    mode_summary = pd.DataFrame()
    if not board.empty:
        mode_summary = (
            board.groupby("alpha_mode")
            .agg(
                n_configs=("config_id", "nunique"),
                best_avg_offset_excess=("avg_offset_excess", "max"),
                best_min_offset_excess=("min_offset_excess", "max"),
                median_active_rate=("active_rate", "median"),
                best_p10_capacity_2pct_cny_m=("p10_basket_capacity_2pct_cny_m", "max"),
                best_avg_names=("avg_names", "max"),
            )
            .reset_index()
            .sort_values("best_min_offset_excess", ascending=False)
        )

    lines = [
        "# Expanded Alpha Capacity Iteration",
        "",
        f"Pools: {', '.join(cfg.pools)} | Start: {cfg.start} | End: {cfg.end or 'latest'} | Cost: {cfg.cost:.4f} per side",
        "",
        "## Candidate Modes",
        "- `limit_up`: original low-turnover limit-up alpha.",
        "- `near_limit_98`: close is near upper limit but not sealed.",
        "- `touch_unsealed`: touched upper limit intraday but did not close sealed.",
        "- `strong_close_7`: strong close, 7%+ daily return, close near high.",
        "- `limit_or_near_98`: original plus near-limit expansion.",
        "",
        "## Mode Summary",
        clipped_table(mode_summary),
        "",
        "## Tradeoff Summary",
        clipped_table(tradeoff),
        "",
        "## Representative Configs",
        clipped_table(best.sort_values(["compromise_type", "compromise_score"], ascending=[True, False]) if not best.empty else best, best_cols, 80),
        "",
        "## Top Board",
        clipped_table(board, board_cols, 60),
        "",
        "## Offset Detail",
        clipped_table(offsets_best.sort_values(["compromise_type", "config_id", "offset"]) if not offsets_best.empty else offsets_best, offset_cols, 160),
        "",
        "## Yearly Detail",
        clipped_table(yearly_best.sort_values(["compromise_type", "config_id", "offset", "year"]) if not yearly_best.empty else yearly_best, yearly_cols, 220),
    ]
    (OUT / "expanded_alpha.md").write_text("\n".join(lines))


def _config_id_from_portfolio(portfolio: str) -> str:
    match = re.match(r"^((?:iter|exp)_\d+)", str(portfolio))
    return match.group(1) if match else ""


def _capacity_metric_frame(rows: list[dict], value_col: str, excess_col: str) -> dict:
    if not rows:
        return {
            "n_days": 0,
            "mean_ret": None,
            "mean_excess": None,
            "win_rate": None,
            "sharpe_excess": None,
            "max_drawdown": None,
            "total_return": None,
        }
    df = pd.DataFrame(rows).sort_values("trade_date")
    r = df[excess_col].fillna(0.0)
    nav = (1.0 + r).cumprod()
    dd = nav / nav.cummax() - 1.0
    std = r.std(ddof=0)
    return {
        "n_days": int(len(df)),
        "mean_ret": float(df[value_col].mean()),
        "mean_excess": float(df[excess_col].mean()),
        "win_rate": float((df[excess_col] > 0).mean()),
        "sharpe_excess": float(r.mean() / std * math.sqrt(252)) if std else None,
        "max_drawdown": float(dd.min()) if len(dd) else None,
        "total_return": float(nav.iloc[-1] - 1.0) if len(nav) else None,
    }


def focused_capacity_control_report(
    daily: pd.DataFrame,
    signals: pd.DataFrame,
    best: pd.DataFrame,
    target_capital_m: tuple[float, ...] = (0.3, 0.5, 1.0, 2.0, 5.0, 10.0),
    participation_rates: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> dict[str, pd.DataFrame]:
    if daily.empty or signals.empty:
        return {
            "focused_capacity_control_daily": pd.DataFrame(),
            "focused_capacity_control_report": pd.DataFrame(),
            "focused_capacity_control_yearly": pd.DataFrame(),
            "focused_capacity_control_best": pd.DataFrame(),
        }
    meta_cols = ["portfolio", "trade_date", "benchmark"]
    for col in ("date_index", "year"):
        if col not in signals.columns:
            meta_cols.append(col)
    meta = daily[[c for c in meta_cols if c in daily.columns]].drop_duplicates(["portfolio", "trade_date"])
    sig = signals.merge(meta, on=["portfolio", "trade_date"], how="left")
    sig = sig.dropna(subset=["net_ret_3d", "amount_cny_m", "benchmark", "date_index"])
    if sig.empty:
        return {
            "focused_capacity_control_daily": pd.DataFrame(),
            "focused_capacity_control_report": pd.DataFrame(),
            "focused_capacity_control_yearly": pd.DataFrame(),
            "focused_capacity_control_best": pd.DataFrame(),
        }
    sig["config_id"] = sig["portfolio"].map(_config_id_from_portfolio)
    best_cols = [
        "config_id",
        "compromise_type",
        "drawback_tags",
        "avg_offset_excess",
        "min_offset_excess",
        "p10_basket_capacity_2pct_cny_m",
    ]
    if not best.empty:
        best_meta_src = best[[c for c in best_cols if c in best.columns]].copy()
        agg = {
            "compromise_type": lambda s: ";".join(sorted(set(s.dropna().astype(str)))),
            "drawback_tags": "first",
            "avg_offset_excess": "first",
            "min_offset_excess": "first",
            "p10_basket_capacity_2pct_cny_m": "first",
        }
        best_meta = best_meta_src.groupby("config_id", as_index=False).agg({k: v for k, v in agg.items() if k in best_meta_src.columns})
    else:
        best_meta = pd.DataFrame()
    daily_rows = []
    for (portfolio, trade_date), g in sig.groupby(["portfolio", "trade_date"]):
        g = g.copy()
        n_names = int(g["stock_code"].nunique())
        if n_names <= 0:
            continue
        benchmark = float(g["benchmark"].iloc[0])
        date_index = int(g["date_index"].iloc[0])
        year = int(pd.Timestamp(trade_date).year)
        config_id = _config_id_from_portfolio(portfolio)
        for target_m in target_capital_m:
            target_cny = target_m * 1e6
            desired_per_name = target_cny / n_names
            for participation in participation_rates:
                cap_cny = g["amount_cny_m"].astype(float) * 1e6 * participation
                fill_cny = np.minimum(desired_per_name, cap_cny)
                filled = float(fill_cny.sum())
                if filled <= 0:
                    continue
                pnl = float((fill_cny * g["net_ret_3d"].astype(float)).sum())
                alpha_pnl = float((fill_cny * (g["net_ret_3d"].astype(float) - benchmark)).sum())
                deployed_ret = pnl / filled
                target_ret = pnl / target_cny
                deployed_excess = deployed_ret - benchmark
                target_excess = alpha_pnl / target_cny
                fill_ratio = filled / target_cny
                daily_rows.append(
                    {
                        "config_id": config_id,
                        "portfolio": portfolio,
                        "trade_date": trade_date,
                        "date_index": date_index,
                        "offset": date_index % 3,
                        "year": year,
                        "target_capital_m": target_m,
                        "participation_rate": participation,
                        "n_names": n_names,
                        "filled_capital_m": filled / 1e6,
                        "fill_ratio": fill_ratio,
                        "min_stock_fill_ratio": float((fill_cny / desired_per_name).min()),
                        "cash_ratio": 1.0 - fill_ratio,
                        "deployed_ret": deployed_ret,
                        "deployed_excess": deployed_excess,
                        "target_ret": target_ret,
                        "target_excess": target_excess,
                        "benchmark": benchmark,
                        "target_alpha_pnl_cny": alpha_pnl,
                    }
                )

    cap_daily = pd.DataFrame(daily_rows)
    if cap_daily.empty:
        return {
            "focused_capacity_control_daily": cap_daily,
            "focused_capacity_control_report": pd.DataFrame(),
            "focused_capacity_control_yearly": pd.DataFrame(),
            "focused_capacity_control_best": pd.DataFrame(),
        }

    report_rows = []
    yearly_rows = []
    keys = ["config_id", "portfolio", "target_capital_m", "participation_rate", "offset"]
    for key, g in cap_daily.groupby(keys):
        rec = dict(zip(keys, key))
        target = _capacity_metric_frame(g.to_dict(orient="records"), "target_ret", "target_excess")
        deployed = _capacity_metric_frame(g.to_dict(orient="records"), "deployed_ret", "deployed_excess")
        rec.update(
            {
                "target_mean_ret": target["mean_ret"],
                "target_mean_excess": target["mean_excess"],
                "target_win_rate": target["win_rate"],
                "target_sharpe_excess": target["sharpe_excess"],
                "target_max_drawdown": target["max_drawdown"],
                "target_total_return": target["total_return"],
                "deployed_mean_ret": deployed["mean_ret"],
                "deployed_mean_excess": deployed["mean_excess"],
                "deployed_win_rate": deployed["win_rate"],
                "deployed_sharpe_excess": deployed["sharpe_excess"],
                "deployed_max_drawdown": deployed["max_drawdown"],
                "mean_fill_ratio": float(g["fill_ratio"].mean()),
                "p10_fill_ratio": float(g["fill_ratio"].quantile(0.1)),
                "full_fill_day_rate": float((g["fill_ratio"] >= 0.95).mean()),
                "usable_fill_day_rate": float((g["fill_ratio"] >= 0.80).mean()),
                "avg_filled_capital_m": float(g["filled_capital_m"].mean()),
                "total_alpha_pnl_cny": float(g["target_alpha_pnl_cny"].sum()),
            }
        )
        report_rows.append(rec)
        for year, gy in g.groupby("year"):
            yrec = {**rec, "year": int(year)}
            ytarget = _capacity_metric_frame(gy.to_dict(orient="records"), "target_ret", "target_excess")
            ydeployed = _capacity_metric_frame(gy.to_dict(orient="records"), "deployed_ret", "deployed_excess")
            yrec.update(
                {
                    "target_mean_ret": ytarget["mean_ret"],
                    "target_mean_excess": ytarget["mean_excess"],
                    "target_win_rate": ytarget["win_rate"],
                    "target_sharpe_excess": ytarget["sharpe_excess"],
                    "target_max_drawdown": ytarget["max_drawdown"],
                    "deployed_mean_excess": ydeployed["mean_excess"],
                    "mean_fill_ratio": float(gy["fill_ratio"].mean()),
                    "p10_fill_ratio": float(gy["fill_ratio"].quantile(0.1)),
                    "full_fill_day_rate": float((gy["fill_ratio"] >= 0.95).mean()),
                    "total_alpha_pnl_cny": float(gy["target_alpha_pnl_cny"].sum()),
                }
            )
            yearly_rows.append(yrec)

    report = pd.DataFrame(report_rows)
    yearly = pd.DataFrame(yearly_rows)
    if not best_meta.empty:
        report = report.merge(best_meta, on="config_id", how="left")
        yearly = yearly.merge(best_meta, on="config_id", how="left")

    agg_keys = ["config_id", "portfolio", "target_capital_m", "participation_rate"]
    best_rows = []
    for key, g in report.groupby(agg_keys):
        rec = dict(zip(agg_keys, key))
        rec.update(
            {
                "avg_offset_target_excess": float(g["target_mean_excess"].mean()),
                "min_offset_target_excess": float(g["target_mean_excess"].min()),
                "avg_offset_deployed_excess": float(g["deployed_mean_excess"].mean()),
                "min_offset_deployed_excess": float(g["deployed_mean_excess"].min()),
                "min_offset_fill_ratio": float(g["mean_fill_ratio"].min()),
                "min_offset_p10_fill_ratio": float(g["p10_fill_ratio"].min()),
                "min_full_fill_day_rate": float(g["full_fill_day_rate"].min()),
                "min_usable_fill_day_rate": float(g["usable_fill_day_rate"].min()),
                "worst_target_mdd": float(g["target_max_drawdown"].min()),
                "total_alpha_pnl_cny": float(g["total_alpha_pnl_cny"].sum()),
            }
        )
        best_rows.append(rec)
    best_cap = pd.DataFrame(best_rows)
    if not best_meta.empty and not best_cap.empty:
        best_cap = best_cap.merge(best_meta, on="config_id", how="left")
    if not best_cap.empty:
        best_cap["capacity_control_score"] = (
            best_cap["min_offset_target_excess"]
            + 0.50 * best_cap["avg_offset_target_excess"]
            + 0.004 * best_cap["min_offset_p10_fill_ratio"]
            - 0.003 * best_cap["worst_target_mdd"].abs()
        )
        best_cap = best_cap.sort_values(["target_capital_m", "participation_rate", "capacity_control_score"], ascending=[True, True, False])
    decision = focused_capacity_decision_report(best_cap)

    return {
        "focused_capacity_control_daily": cap_daily,
        "focused_capacity_control_report": report,
        "focused_capacity_control_yearly": yearly,
        "focused_capacity_control_best": best_cap,
        "focused_capacity_decision": decision,
    }


def focused_capacity_decision_report(best_cap: pd.DataFrame) -> pd.DataFrame:
    if best_cap.empty:
        return pd.DataFrame()
    rows = []
    thresholds = [
        ("conservative_p10_fill_80", 0.80),
        ("workable_p10_fill_50", 0.50),
        ("stretch_p10_fill_25", 0.25),
    ]
    for participation, gp in best_cap.groupby("participation_rate"):
        for label, fill_floor in thresholds:
            feasible = gp[(gp["min_offset_target_excess"] > 0) & (gp["min_offset_p10_fill_ratio"] >= fill_floor)].copy()
            if feasible.empty:
                rows.append(
                    {
                        "decision_type": label,
                        "participation_rate": participation,
                        "fill_floor": fill_floor,
                        "config_id": None,
                        "max_target_capital_m": None,
                        "note": "No config passes positive min-offset target excess and fill floor.",
                    }
                )
                continue
            picks = []
            for config_id, gc in feasible.groupby("config_id"):
                top = gc.sort_values(["target_capital_m", "capacity_control_score"], ascending=[False, False]).iloc[0]
                picks.append(top)
            picked = pd.DataFrame(picks).sort_values(["target_capital_m", "capacity_control_score"], ascending=[False, False]).head(10)
            for _, row in picked.iterrows():
                rows.append(
                    {
                        "decision_type": label,
                        "participation_rate": participation,
                        "fill_floor": fill_floor,
                        "config_id": row["config_id"],
                        "compromise_type": row.get("compromise_type"),
                        "max_target_capital_m": row["target_capital_m"],
                        "avg_offset_target_excess": row["avg_offset_target_excess"],
                        "min_offset_target_excess": row["min_offset_target_excess"],
                        "avg_offset_deployed_excess": row["avg_offset_deployed_excess"],
                        "min_offset_p10_fill_ratio": row["min_offset_p10_fill_ratio"],
                        "worst_target_mdd": row["worst_target_mdd"],
                        "capacity_control_score": row["capacity_control_score"],
                        "drawback_tags": row.get("drawback_tags"),
                        "note": "Capacity feasible under this fill floor.",
                    }
                )
    return pd.DataFrame(rows)


def combined_strategy_report(
    main_signals: pd.DataFrame,
    supp_signals: pd.DataFrame,
    main_portfolio: str,
    supp_portfolio: str,
    target_capital_m: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
    participation_rate: float = 0.02,
    main_share_grid: tuple[float, ...] = (0.7, 0.8, 0.9),
) -> dict[str, pd.DataFrame]:
    if main_signals.empty or supp_signals.empty:
        return {
            "combined_strategy_daily": pd.DataFrame(),
            "combined_strategy_report": pd.DataFrame(),
            "combined_strategy_yearly": pd.DataFrame(),
            "combined_strategy_best": pd.DataFrame(),
        }

    main = main_signals[main_signals["portfolio"].eq(main_portfolio)].copy()
    supp = supp_signals[supp_signals["portfolio"].eq(supp_portfolio)].copy()
    if main.empty or supp.empty:
        return {
            "combined_strategy_daily": pd.DataFrame(),
            "combined_strategy_report": pd.DataFrame(),
            "combined_strategy_yearly": pd.DataFrame(),
            "combined_strategy_best": pd.DataFrame(),
        }
    combo_rows = []
    for dt in sorted(set(main["trade_date"]).intersection(set(supp["trade_date"]))):
        gm = main[main["trade_date"].eq(dt)].copy()
        gs = supp[supp["trade_date"].eq(dt)].copy()
        if gm.empty or gs.empty:
            continue
        benchmark = float(
            pd.concat(
                [
                    gm[["trade_date", "gross_ret_3d"]].rename(columns={"gross_ret_3d": "ret"}),
                    gs[["trade_date", "gross_ret_3d"]].rename(columns={"gross_ret_3d": "ret"}),
                ]
            )["ret"].mean()
        )
        for main_share in main_share_grid:
            supp_share = 1.0 - main_share
            for target_m in target_capital_m:
                target_cny = target_m * 1e6
                desired_main = target_cny * main_share
                desired_supp = target_cny * supp_share

                def _fill(g: pd.DataFrame, desired_cny: float, source: str) -> pd.DataFrame:
                    if g.empty or desired_cny <= 0:
                        return pd.DataFrame()
                    g = g.copy()
                    g["source"] = source
                    g = g.sort_values(["rank", "amount_cny_m"], ascending=[True, False]).drop_duplicates("stock_code", keep="first")
                    total_names = int(g["stock_code"].nunique())
                    if total_names <= 0:
                        return pd.DataFrame()
                    desired_per_name = desired_cny / total_names
                    cap_cny = g["amount_cny_m"].astype(float) * 1e6 * participation_rate
                    g["fill_cny"] = np.minimum(desired_per_name, cap_cny)
                    g = g[g["fill_cny"] > 0].copy()
                    return g

                fm = _fill(gm, desired_main, "main")
                fs = _fill(gs, desired_supp, "supp")
                if fm.empty and fs.empty:
                    continue
                combo = pd.concat([fm, fs], ignore_index=True)
                combo = combo.sort_values(["source", "rank"], ascending=[True, True]).drop_duplicates("stock_code", keep="first")
                if combo.empty:
                    continue
                filled = float(combo["fill_cny"].sum())
                pnl = float((combo["fill_cny"] * combo["net_ret_3d"].astype(float)).sum())
                alpha_pnl = float((combo["fill_cny"] * (combo["net_ret_3d"].astype(float) - benchmark)).sum())
                combo_rows.append(
                    {
                        "trade_date": dt,
                        "year": int(pd.Timestamp(dt).year),
                        "main_share": main_share,
                        "supp_share": supp_share,
                        "target_capital_m": target_m,
                        "participation_rate": participation_rate,
                        "n_names": int(combo["stock_code"].nunique()),
                        "filled_capital_m": filled / 1e6,
                        "fill_ratio": filled / target_cny,
                        "deployed_ret": pnl / filled if filled > 0 else None,
                        "deployed_excess": (pnl / filled - benchmark) if filled > 0 else None,
                        "target_ret": pnl / target_cny,
                        "target_excess": alpha_pnl / target_cny,
                        "benchmark": benchmark,
                        "main_names": int(fm["stock_code"].nunique()) if not fm.empty else 0,
                        "supp_names": int(fs["stock_code"].nunique()) if not fs.empty else 0,
                        "overlap_names": int(len(set(fm["stock_code"]).intersection(set(fs["stock_code"])))) if (not fm.empty and not fs.empty) else 0,
                    }
                )

    daily = pd.DataFrame(combo_rows)
    if daily.empty:
        return {
            "combined_strategy_daily": daily,
            "combined_strategy_report": pd.DataFrame(),
            "combined_strategy_yearly": pd.DataFrame(),
            "combined_strategy_best": pd.DataFrame(),
        }

    report_rows = []
    yearly_rows = []
    for key, g in daily.groupby(["main_share", "target_capital_m", "participation_rate"]):
        main_share, target_capital_m, participation_rate = key
        sub = g.copy().sort_values("trade_date")
        r = sub["target_excess"].fillna(0.0)
        nav = (1.0 + r).cumprod()
        dd = nav / nav.cummax() - 1.0
        deployed = sub["deployed_excess"].fillna(0.0)
        report_rows.append(
            {
                "main_share": main_share,
                "supp_share": 1.0 - main_share,
                "target_capital_m": target_capital_m,
                "participation_rate": participation_rate,
                "n_days": int(len(sub)),
                "avg_names": float(sub["n_names"].mean()),
                "mean_target_excess": float(sub["target_excess"].mean()),
                "min_target_excess": float(sub["target_excess"].min()),
                "mean_deployed_excess": float(sub["deployed_excess"].mean()),
                "min_deployed_excess": float(sub["deployed_excess"].min()),
                "mean_fill_ratio": float(sub["fill_ratio"].mean()),
                "p10_fill_ratio": float(sub["fill_ratio"].quantile(0.1)),
                "full_fill_day_rate": float((sub["fill_ratio"] >= 0.95).mean()),
                "overlap_rate": float((sub["overlap_names"] > 0).mean()),
                "sharpe_target_excess": float(r.mean() / r.std(ddof=0) * math.sqrt(252)) if r.std(ddof=0) else None,
                "max_drawdown": float(dd.min()) if len(dd) else None,
                "total_return": float(nav.iloc[-1] - 1.0) if len(nav) else None,
            }
        )
        for year, gy in sub.groupby("year"):
            ry = gy["target_excess"].fillna(0.0)
            navy = (1.0 + ry).cumprod()
            ddy = navy / navy.cummax() - 1.0
            yearly_rows.append(
                {
                    "main_share": main_share,
                    "supp_share": 1.0 - main_share,
                    "target_capital_m": target_capital_m,
                    "participation_rate": participation_rate,
                    "year": int(year),
                    "n_days": int(len(gy)),
                    "avg_names": float(gy["n_names"].mean()),
                    "mean_target_excess": float(gy["target_excess"].mean()),
                    "min_target_excess": float(gy["target_excess"].min()),
                    "mean_deployed_excess": float(gy["deployed_excess"].mean()),
                    "min_deployed_excess": float(gy["deployed_excess"].min()),
                    "sharpe_target_excess": float(ry.mean() / ry.std(ddof=0) * math.sqrt(252)) if ry.std(ddof=0) else None,
                    "max_drawdown": float(ddy.min()) if len(ddy) else None,
                }
            )

    report = pd.DataFrame(report_rows)
    yearly = pd.DataFrame(yearly_rows)
    if not report.empty:
        report["combo_score"] = report["min_target_excess"] + 0.50 * report["mean_target_excess"] + 0.002 * report["p10_fill_ratio"] - 0.003 * report["max_drawdown"].abs()
    best = report.sort_values(["target_capital_m", "participation_rate", "combo_score"], ascending=[True, True, False]).copy() if not report.empty else pd.DataFrame()
    return {
        "combined_strategy_daily": daily,
        "combined_strategy_report": report,
        "combined_strategy_yearly": yearly,
        "combined_strategy_best": best,
    }


def write_capacity_control_markdown(
    capacity: dict[str, pd.DataFrame],
    cfg: Config,
    filename: str = "focused_capacity_control.md",
    title: str = "Focused Capacity Control",
) -> None:
    def table(df: pd.DataFrame, cols: list[str] | None = None, head: int | None = None) -> str:
        if df.empty:
            return "No data."
        out = df.copy()
        if cols:
            out = out[[c for c in cols if c in out.columns]]
        if head:
            out = out.head(head)
        return out.to_markdown(index=False)

    best = capacity.get("focused_capacity_control_best", pd.DataFrame())
    decision = capacity.get("focused_capacity_decision", pd.DataFrame())
    report = capacity.get("focused_capacity_control_report", pd.DataFrame())
    yearly = capacity.get("focused_capacity_control_yearly", pd.DataFrame())
    if not yearly.empty and "config_id" not in yearly.columns and "portfolio" in yearly.columns:
        yearly = yearly.copy()
        yearly["config_id"] = yearly["portfolio"].map(_config_id_from_portfolio)
    key_cols = [
        "config_id",
        "compromise_type",
        "target_capital_m",
        "participation_rate",
        "avg_offset_target_excess",
        "min_offset_target_excess",
        "avg_offset_deployed_excess",
        "min_offset_deployed_excess",
        "min_offset_p10_fill_ratio",
        "min_full_fill_day_rate",
        "worst_target_mdd",
        "capacity_control_score",
        "drawback_tags",
    ]
    report_cols = [
        "config_id",
        "target_capital_m",
        "participation_rate",
        "offset",
        "target_mean_excess",
        "deployed_mean_excess",
        "mean_fill_ratio",
        "p10_fill_ratio",
        "full_fill_day_rate",
        "target_sharpe_excess",
        "target_max_drawdown",
        "total_alpha_pnl_cny",
    ]
    decision_cols = [
        "decision_type",
        "participation_rate",
        "fill_floor",
        "config_id",
        "compromise_type",
        "max_target_capital_m",
        "avg_offset_target_excess",
        "min_offset_target_excess",
        "avg_offset_deployed_excess",
        "min_offset_p10_fill_ratio",
        "worst_target_mdd",
        "drawback_tags",
        "note",
    ]
    lines = [
        f"# {title}",
        "",
        f"Pools: {', '.join(cfg.pools)} | Start: {cfg.start} | End: {cfg.end or 'latest'} | Cost: {cfg.cost:.4f} per side",
        "",
        "## Interpretation",
        "- `target_excess` treats unfilled capacity as cash and measures alpha contribution on the requested account size.",
        "- `deployed_excess` measures alpha purity only on actually filled capital.",
        "- `fill_ratio` is the filled capital divided by requested target capital for that signal day.",
        "",
        "## Capacity Decision",
        table(decision.sort_values(["participation_rate", "decision_type", "max_target_capital_m"], ascending=[True, True, False]) if not decision.empty and "max_target_capital_m" in decision.columns else decision, decision_cols, 120),
        "",
        "## Best Capacity-Controlled Configs",
        table(best, key_cols, 80),
        "",
        "## Offset Detail",
        table(report.sort_values(["target_capital_m", "participation_rate", "capacity_control_score"], ascending=[True, True, False]) if "capacity_control_score" in report.columns else report, report_cols, 160),
        "",
        "## Yearly Detail",
        table(yearly.sort_values(["config_id", "target_capital_m", "participation_rate", "offset", "year"]) if not yearly.empty else yearly, report_cols + ["year"], 200),
    ]
    (OUT / filename).write_text("\n".join(lines))


def factor_corr(panel: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    rows = []
    cols = [c for c in factors if c in panel.columns]
    for dt, g in panel[["trade_date", *cols]].dropna(thresh=3).groupby("trade_date"):
        corr = g[cols].corr(method="spearman")
        for a in cols:
            for b in cols:
                if a < b and np.isfinite(corr.loc[a, b]):
                    rows.append({"factor_a": a, "factor_b": b, "corr": corr.loc[a, b]})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby(["factor_a", "factor_b"])["corr"].mean().reset_index()


def build_decision_board(ic_board: pd.DataFrame, event_board: pd.DataFrame, cost_board: pd.DataFrame) -> pd.DataFrame:
    records = []
    for factor in sorted(ic_board["factor"].dropna().unique()):
        row3 = ic_board[(ic_board["factor"] == factor) & (ic_board["horizon"] == 3)]
        cost3 = cost_board[(cost_board["factor"] == factor) & (cost_board["horizon"] == 3) & (cost_board["cost"] == 0.0015)]
        ic = float(row3["test_2025_2026_ic"].iloc[0]) if not row3.empty and "test_2025_2026_ic" in row3 else np.nan
        sharpe = float(cost3["sharpe_excess"].iloc[0]) if not cost3.empty and pd.notna(cost3["sharpe_excess"].iloc[0]) else np.nan
        mdd = float(cost3["max_drawdown"].iloc[0]) if not cost3.empty and pd.notna(cost3["max_drawdown"].iloc[0]) else np.nan
        if np.isfinite(ic) and ic > 0.025 and (not np.isfinite(sharpe) or sharpe > 0):
            decision = "Promote"
        elif (np.isfinite(ic) and ic > 0.01) or (np.isfinite(sharpe) and sharpe > 0.3):
            decision = "Watch"
        else:
            decision = "Reject"
        records.append({"candidate": factor, "type": "factor", "d3_test_ic": ic, "d3_cost_sharpe": sharpe, "d3_cost_mdd": mdd, "decision": decision})
    for event in sorted(event_board["event"].dropna().unique()):
        row = event_board[(event_board["event"] == event) & (event_board["horizon"] == 3)]
        mean_excess = float(row["mean_excess"].iloc[0]) if not row.empty and pd.notna(row["mean_excess"].iloc[0]) else np.nan
        decision = "Promote" if np.isfinite(mean_excess) and mean_excess > 0.002 else "Watch" if np.isfinite(mean_excess) and mean_excess > 0 else "Reject"
        records.append({"candidate": event, "type": "event", "d3_mean_excess": mean_excess, "decision": decision})
    return pd.DataFrame(records)


def write_markdown(
    data_gap: pd.DataFrame,
    ic_board: pd.DataFrame,
    events: pd.DataFrame,
    events_yearly: pd.DataFrame,
    event_strategies: pd.DataFrame,
    event_strategies_yearly: pd.DataFrame,
    beta_alpha: pd.DataFrame,
    beta_alpha_yearly: pd.DataFrame,
    state_timing: pd.DataFrame,
    state_timing_yearly: pd.DataFrame,
    costs: pd.DataFrame,
    decisions: pd.DataFrame,
    corr: pd.DataFrame,
    cfg: Config,
) -> None:
    lines = [
        "# D1/D3 Short-Horizon Alpha PoC",
        "",
        f"Pools: {', '.join(cfg.pools)} | Start: {cfg.start} | End: {cfg.end or 'latest'} | TopN: {cfg.top_n}",
        "",
        "## Data Gap Report",
        data_gap.to_markdown(index=False),
        "",
        "## Candidate Factor Board",
        ic_board.sort_values(["horizon", "ic_mean"], ascending=[True, False]).to_markdown(index=False),
        "",
        "## Event Study",
        events.sort_values(["horizon", "mean_excess"], ascending=[True, False]).to_markdown(index=False),
        "",
        "## Event Study By Year (D3)",
        events_yearly.sort_values(["event", "year"]).to_markdown(index=False),
        "",
        "## Event Strategy Filters",
        event_strategies.sort_values(["horizon", "event_day_mean"], ascending=[True, False]).to_markdown(index=False),
        "",
        "## Event Strategy Filters By Year",
        event_strategies_yearly.sort_values(["strategy", "horizon", "year"]).to_markdown(index=False),
        "",
        "## Beta + Alpha Strategy",
        beta_alpha.sort_values(["horizon", "mean_excess"], ascending=[True, False]).to_markdown(index=False),
        "",
        "## Beta + Alpha By Year",
        beta_alpha_yearly.sort_values(["mode", "beta_signal", "alpha_factor", "horizon", "year"]).to_markdown(index=False),
        "",
        "## Factor State Timing",
        state_timing.sort_values(["horizon", "mean_excess"], ascending=[True, False]).to_markdown(index=False),
        "",
        "## Factor State Timing By Year",
        state_timing_yearly.sort_values(["strategy", "gate", "horizon", "year"]).to_markdown(index=False),
        "",
        "## Cost Sensitivity",
        costs.sort_values(["horizon", "cost", "sharpe_excess"], ascending=[True, True, False]).head(80).to_markdown(index=False),
        "",
        "## Factor Correlation",
        corr.sort_values("corr", key=lambda s: s.abs(), ascending=False).head(40).to_markdown(index=False) if not corr.empty else "No correlation data.",
        "",
        "## Decision Memo",
        decisions.sort_values(["decision", "candidate"]).to_markdown(index=False),
        "",
        "## Notes",
        "- Features use T-day close/after-close data; execution returns use T+1 open/VWAP/close labels.",
        "- LHB is treated as after-close event data.",
        "- Limit ecology uses stk_limit-derived close-to-limit flags when detailed limit_list_d history is incomplete.",
        "- D3 labels are derived from OHLCV because no cached fwd_ret_3d file was present.",
    ]
    (OUT / "decision_memo.md").write_text("\n".join(lines))


def run(cfg: Config) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool_codes = {pool: read_universe(pool) for pool in cfg.pools}
    codes = sorted(set().union(*pool_codes.values()))

    panel = load_stock_panel(codes, cfg.start, cfg.end)
    panel = add_labels(panel)
    industry = load_industry()
    panel = panel.merge(industry, on="stock_code", how="left")
    panel["industry"] = panel["industry"].fillna("UNKNOWN")
    panel, daily_basic = add_daily_basic(panel, codes)
    panel, moneyflow = add_moneyflow(panel, codes)
    panel, limits = add_limits(panel, codes)
    panel, lhb = add_lhb(panel)
    panel = build_factors(panel)
    base_mom_factors = ["f7_52w_high", "lowvol20", "rev3", "ind_rev", "neglect", "turnover_reverse", "vwap_ratio"]
    panel = add_factor_momentum_gate(panel, base_mom_factors)
    panel = add_beta_alpha_features(panel)

    panel["is_liquid"] = panel["amount"].fillna(0).ge(cfg.min_amount) & panel["open"].gt(0) & panel["vwap"].gt(0)
    panel["is_tradeable"] = (
        panel["is_liquid"]
        & ~panel["is_limit_up"].fillna(False)
        & ~panel["is_limit_down"].fillna(False)
    )
    research_panel = panel[panel["is_tradeable"]].copy()
    event_panel = panel[panel["is_liquid"]].copy()

    factors = [
        "mf_rev",
        "lhb_event_score",
        "limit_mom",
        "limit_reversal",
        "factor_mom",
        "f7_52w_high",
        "lowvol20",
        "rev3",
        "ind_rev",
        "neglect",
        "turnover_reverse",
        "vwap_ratio",
        "limit_turnover_event",
        "lhb_inst_neglect_event",
    ]
    factors = [f for f in factors if f in research_panel.columns]

    sources = [
        summarize_source("OHLCV/VWAP", DATA / "stocks", panel),
        summarize_source("daily_basic", DATA / "tushare" / "daily_basic", daily_basic),
        summarize_source("moneyflow", DATA / "tushare" / "moneyflow", moneyflow),
        summarize_source("stk_limit", DATA / "tushare" / "stk_limit", limits),
        summarize_source("LHB", DATA / "tushare" / "lhb_detail" / "lhb_detail_full.parquet", lhb),
        summarize_source("industry", DATA / "industry" / "industry_2026-06.parquet", industry),
    ]
    data_gap = pd.DataFrame(sources)
    data_gap["usable_for_d1d3"] = data_gap["rows"].fillna(0).gt(0)
    data_gap["notes"] = ""
    data_gap.loc[data_gap["source"].eq("moneyflow"), "notes"] = "Per-stock cache is used; coverage determines MF-REV validation window."
    data_gap.loc[data_gap["source"].eq("stk_limit"), "notes"] = "Used to infer limit-up/down tradability and ecology."

    ic_board = summarize_ic(research_panel, factors)
    events = event_study(event_panel)
    events_yearly = event_study_yearly(event_panel)
    event_strategies, event_strategies_yearly = event_strategy_report(event_panel, cfg.cost)
    beta_alpha, beta_alpha_yearly = beta_alpha_strategy_report(event_panel, cfg.cost, cfg.top_n)
    state_timing, state_timing_yearly = factor_state_timing_report(research_panel, event_panel, cfg.cost, cfg.top_n)
    focused = focused_factor_set_report(event_panel, cfg)
    focused_iteration = focused_iteration_report(event_panel, cfg)
    focused_capacity_control = focused_capacity_control_report(
        focused_iteration["focused_iteration_best_daily"],
        focused_iteration["focused_iteration_best_signals"],
        focused_iteration["focused_iteration_best_configs"],
    )
    expanded_alpha = expanded_alpha_report(event_panel, cfg)
    expanded_alpha_capacity_raw = focused_capacity_control_report(
        expanded_alpha["expanded_alpha_best_daily"],
        expanded_alpha["expanded_alpha_best_signals"],
        expanded_alpha["expanded_alpha_best_configs"],
    )
    expanded_alpha_capacity = {
        name.replace("focused_capacity", "expanded_alpha_capacity"): df
        for name, df in expanded_alpha_capacity_raw.items()
    }
    focused_best_configs = focused_iteration["focused_iteration_best_configs"]
    expanded_best_configs = expanded_alpha["expanded_alpha_best_configs"]
    combined_strategy = combined_strategy_report(
        focused_iteration["focused_iteration_best_signals"],
        expanded_alpha["expanded_alpha_best_signals"],
        focused_best_configs.sort_values("compromise_score", ascending=False).iloc[0]["portfolio"] if not focused_best_configs.empty else "",
        expanded_best_configs.sort_values("compromise_score", ascending=False).iloc[0]["portfolio"] if not expanded_best_configs.empty else "",
    )
    costs = cost_sensitivity(research_panel, factors, cfg.top_n)
    corr = factor_corr(research_panel, factors)
    decisions = build_decision_board(ic_board, events, costs)

    research_panel_sample_cols = [
        "trade_date",
        "stock_code",
        "industry",
        "close",
        "amount",
        "fwd_ret_1d",
        "fwd_ret_3d",
        "fwd_ret_5d",
        "exec_open_ret_1d",
        "exec_vwap_ret_1d",
        "exec_vwap_ret_3d",
        "ind_ret_3d",
        "ind_ret_5d",
        "ind_limit_breadth",
        "beta_mom3",
        "beta_mom5",
        "beta_limit",
        "beta_mom3_limit",
        "beta_reversal3",
        "beta_mf",
        *factors,
    ]
    research_panel[[c for c in research_panel_sample_cols if c in research_panel.columns]].to_parquet(OUT / "research_panel_sample.parquet", index=False)
    data_gap.to_csv(OUT / "data_gap_report.csv", index=False)
    ic_board.to_csv(OUT / "candidate_factor_board.csv", index=False)
    events.to_csv(OUT / "event_study_report.csv", index=False)
    events_yearly.to_csv(OUT / "event_study_yearly_report.csv", index=False)
    event_strategies.to_csv(OUT / "event_strategy_filter_report.csv", index=False)
    event_strategies_yearly.to_csv(OUT / "event_strategy_filter_yearly_report.csv", index=False)
    beta_alpha.to_csv(OUT / "beta_alpha_strategy_report.csv", index=False)
    beta_alpha_yearly.to_csv(OUT / "beta_alpha_yearly_report.csv", index=False)
    state_timing.to_csv(OUT / "factor_state_timing_report.csv", index=False)
    state_timing_yearly.to_csv(OUT / "factor_state_timing_yearly_report.csv", index=False)
    for name, df in focused.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    write_focused_markdown(focused, cfg)
    for name, df in focused_iteration.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    write_iteration_markdown(focused_iteration, cfg)
    for name, df in focused_capacity_control.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    write_capacity_control_markdown(focused_capacity_control, cfg)
    for name, df in expanded_alpha.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    write_expanded_alpha_markdown(expanded_alpha, cfg)
    for name, df in expanded_alpha_capacity.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    write_capacity_control_markdown(
        expanded_alpha_capacity_raw,
        cfg,
        filename="expanded_alpha_capacity_control.md",
        title="Expanded Alpha Capacity Control",
    )
    for name, df in combined_strategy.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    write_capacity_control_markdown(
        {
            "focused_capacity_control_report": combined_strategy.get("combined_strategy_report", pd.DataFrame()),
            "focused_capacity_control_best": combined_strategy.get("combined_strategy_best", pd.DataFrame()),
            "focused_capacity_control_yearly": combined_strategy.get("combined_strategy_yearly", pd.DataFrame()),
        },
        cfg,
        filename="combined_strategy.md",
        title="Combined Strategy",
    )
    costs.to_csv(OUT / "poc_strategy_report.csv", index=False)
    corr.to_csv(OUT / "factor_correlation.csv", index=False)
    decisions.to_csv(OUT / "decision_memo.csv", index=False)
    write_markdown(
        data_gap,
        ic_board,
        events,
        events_yearly,
        event_strategies,
        event_strategies_yearly,
        beta_alpha,
        beta_alpha_yearly,
        state_timing,
        state_timing_yearly,
        costs,
        decisions,
        corr,
        cfg,
    )

    summary = {
        "rows": int(len(research_panel)),
        "stocks": int(research_panel["stock_code"].nunique()),
        "dates": [str(research_panel["trade_date"].min().date()), str(research_panel["trade_date"].max().date())],
        "outputs": sorted(p.name for p in OUT.iterdir()),
        "promote": decisions[decisions["decision"].eq("Promote")].to_dict(orient="records"),
        "top_event_strategies_d3": event_strategies[event_strategies["horizon"].eq(3)]
        .sort_values("event_day_mean", ascending=False)
        .head(8)
        .to_dict(orient="records"),
        "top_beta_alpha_d3": beta_alpha[beta_alpha["horizon"].eq(3)]
        .sort_values("mean_excess", ascending=False)
        .head(10)
        .to_dict(orient="records"),
        "top_state_timing_d3": state_timing[state_timing["horizon"].eq(3)]
        .sort_values("mean_excess", ascending=False)
        .head(12)
        .to_dict(orient="records"),
        "focused_nonoverlap_d3": focused["focused_nonoverlap_d3_report"].to_dict(orient="records"),
        "focused_capacity": focused["focused_capacity_report"].to_dict(orient="records"),
        "focused_overlap": focused["focused_overlap_report"].to_dict(orient="records"),
        "focused_iteration_tradeoffs": focused_iteration["focused_iteration_tradeoff_summary"].to_dict(orient="records"),
        "focused_iteration_best": focused_iteration["focused_iteration_best_configs"]
        .sort_values(["compromise_type", "compromise_score"], ascending=[True, False])
        .head(30)
        .to_dict(orient="records"),
        "focused_capacity_control_best": focused_capacity_control["focused_capacity_control_best"]
        .sort_values(["target_capital_m", "participation_rate", "capacity_control_score"], ascending=[True, True, False])
        .head(40)
        .to_dict(orient="records"),
        "focused_capacity_decision": focused_capacity_control["focused_capacity_decision"].to_dict(orient="records"),
        "expanded_alpha_tradeoffs": expanded_alpha["expanded_alpha_tradeoff_summary"].to_dict(orient="records"),
        "expanded_alpha_best": expanded_alpha["expanded_alpha_best_configs"]
        .sort_values(["compromise_type", "compromise_score"], ascending=[True, False])
        .head(40)
        .to_dict(orient="records"),
        "expanded_alpha_capacity_decision": expanded_alpha_capacity["expanded_alpha_capacity_decision"].to_dict(orient="records"),
        "combined_strategy_best": combined_strategy["combined_strategy_best"].to_dict(orient="records"),
        "combined_strategy_report": combined_strategy["combined_strategy_report"].to_dict(orient="records"),
        "combined_strategy_yearly": combined_strategy["combined_strategy_yearly"].to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pools", default="csi1000,csi500", help="Comma-separated pools, e.g. csi1000,csi500")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--top-n", type=int, default=30)
    p.add_argument("--cost", type=float, default=0.0015)
    p.add_argument("--min-amount", type=float, default=2e4, help="Minimum daily amount in cached OHLCV units")
    args = p.parse_args()
    return Config(
        pools=tuple(x.strip() for x in args.pools.split(",") if x.strip()),
        start=args.start,
        end=args.end,
        top_n=args.top_n,
        cost=args.cost,
        min_amount=args.min_amount,
    )


if __name__ == "__main__":
    run(parse_args())
