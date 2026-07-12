#!/usr/bin/env python3
"""Unified review frame for short-cycle offensive alpha candidates.

This script is deliberately pragmatic. It reuses existing qsearch outputs
where they are already good enough, and only rebuilds lightweight proxy
signals when a strategy needs a common comparison surface.

Outputs are written to output/short_alpha_review/latest by default.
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
DEFAULT_OUT = ROOT / "output" / "short_alpha_review" / "latest"
ANALYSIS_V2 = ROOT.parent / "analysis_v2"
DEFAULT_FACTOR_DIR = ANALYSIS_V2 / "data_cache" / "factors"
DEFAULT_MARKET_DIR = ANALYSIS_V2 / "data_cache" / "market_data" / "daily" / "stock_daily"


@dataclass(frozen=True)
class ReviewConfig:
    start: str
    end: str | None
    cost: float
    out_dir: Path
    universe: str
    e5c_top_pct: float
    e5c_hold_days: int
    moneyflow_top_n: int
    moneyflow_hold_days: int
    min_amount_cny: float
    factor_dir: Path
    market_dir: Path


STRATEGY_META = {
    "e5c": {
        "name": "E5c",
        "role": "core",
        "default_weight": 0.45,
        "defect_tags": "2022/2023弱;长持弱期;proxy执行",
    },
    "industry_heat": {
        "name": "Industry Heat low_turn_strong",
        "role": "core_window",
        "default_weight": 0.30,
        "defect_tags": "退潮失效;持仓集中;回撤可能重叠",
    },
    "structure_repair": {
        "name": "structure_stable_value_turn",
        "role": "window",
        "default_weight": 0.20,
        "defect_tags": "信号少;容量中小;状态依赖;moneyflow只做加权不做主因子",
    },
    "lhb_overlay": {
        "name": "LHB inst/net buy overlay",
        "role": "overlay",
        "default_weight": 0.05,
        "defect_tags": "样本稀疏;容量小;事件尾部",
    },
}


def to_stock_code(code: str) -> str:
    if not isinstance(code, str):
        code = str(code)
    code = code.strip()
    if not code:
        return ""
    if "." in code:
        left, right = code.split(".", 1)
        right_u = right.upper()
        if right_u in {"SH", "SZ", "BJ"}:
            prefix = right.lower()
            return f"{prefix}.{left.zfill(6)}"
        if right_u in {"XSHG", "SHG", "SS"}:
            return f"sh.{left.zfill(6)}"
        if right_u in {"XSHE", "SHE"}:
            return f"sz.{left.zfill(6)}"
        if left.lower() in {"sh", "sz", "bj"}:
            return f"{left.lower()}.{right.zfill(6)}"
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
            return []
        path = candidates[-1]
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


def cross_z(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def amount_to_cny_m(amount: pd.Series) -> pd.Series:
    """Normalize local amount fields to CNY million.

    qsearch OHLCV caches usually store amount in thousand CNY, while some
    external panels store raw CNY. The median-scale heuristic keeps adapters
    usable across both without introducing a new data dependency.
    """
    x = pd.to_numeric(amount, errors="coerce")
    med = x.dropna().median()
    if not np.isfinite(med):
        return x
    if med < 1_000_000:
        return x / 1_000.0
    return x / 1_000_000.0


def max_drawdown(r: pd.Series) -> float:
    r = r.dropna().sort_index()
    if r.empty:
        return np.nan
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1
    return float(dd.min())


def calc_metrics(r: pd.Series, hold_days: int = 1, annualize_by_hold: bool = True) -> dict:
    r = pd.to_numeric(r, errors="coerce").dropna().sort_index()
    if r.empty:
        return {
            "n_days": 0,
            "mean": np.nan,
            "ann_return": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "win_rate": np.nan,
            "total_return": np.nan,
        }
    ann = 252 / max(1, hold_days) if annualize_by_hold else 252
    std = r.std(ddof=0)
    nav = (1 + r).cumprod()
    return {
        "n_days": int(r.count()),
        "mean": float(r.mean()),
        "ann_return": float(r.mean() * ann),
        "sharpe": float(r.mean() / std * math.sqrt(ann)) if std and np.isfinite(std) else np.nan,
        "max_drawdown": max_drawdown(r),
        "win_rate": float((r > 0).mean()),
        "total_return": float(nav.iloc[-1] - 1),
    }


def standard_daily(
    df: pd.DataFrame,
    strategy_id: str,
    hold_days: int,
    return_mode: str,
    source_quality: str,
    source_path: str,
) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce")
    out["strategy_id"] = strategy_id
    out["strategy_name"] = STRATEGY_META[strategy_id]["name"]
    out["role"] = STRATEGY_META[strategy_id]["role"]
    out["hold_days"] = hold_days
    out["return_mode"] = return_mode
    out["source_quality"] = source_quality
    out["source_path"] = source_path
    for col in [
        "gross_ret",
        "net_ret",
        "benchmark",
        "gross_excess",
        "net_excess",
        "n_names",
        "n_industries",
        "avg_amount_cny_m",
        "basket_capacity_2pct_cny_m",
    ]:
        if col not in out.columns:
            out[col] = np.nan
    return out[
        [
            "trade_date",
            "strategy_id",
            "strategy_name",
            "role",
            "hold_days",
            "return_mode",
            "gross_ret",
            "net_ret",
            "benchmark",
            "gross_excess",
            "net_excess",
            "n_names",
            "n_industries",
            "avg_amount_cny_m",
            "basket_capacity_2pct_cny_m",
            "source_quality",
            "source_path",
        ]
    ].dropna(subset=["trade_date"])


def empty_signal() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "trade_date",
            "stock_code",
            "strategy_id",
            "strategy_name",
            "signal_type",
            "score_raw",
            "score",
            "rank_pct",
            "side",
            "hold_days",
            "target_weight",
            "beta_tag",
            "alpha_tag",
            "capacity_tag",
            "defect_tags",
            "known_time",
            "amount_cny_m",
            "source_quality",
        ]
    )


def finalize_signal(df: pd.DataFrame, strategy_id: str, signal_type: str, hold_days: int, source_quality: str) -> pd.DataFrame:
    if df.empty:
        return empty_signal()
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce")
    out["stock_code"] = out["stock_code"].map(to_stock_code)
    out["strategy_id"] = strategy_id
    out["strategy_name"] = STRATEGY_META[strategy_id]["name"]
    out["signal_type"] = signal_type
    out["side"] = "long"
    out["hold_days"] = hold_days
    out["known_time"] = "T_close_or_after_close"
    out["source_quality"] = source_quality
    out["defect_tags"] = STRATEGY_META[strategy_id]["defect_tags"]
    for col, default in [
        ("score_raw", np.nan),
        ("score", np.nan),
        ("rank_pct", np.nan),
        ("target_weight", np.nan),
        ("beta_tag", ""),
        ("alpha_tag", ""),
        ("capacity_tag", ""),
        ("amount_cny_m", np.nan),
    ]:
        if col not in out.columns:
            out[col] = default
    if out["target_weight"].isna().all():
        counts = out.groupby("trade_date")["stock_code"].transform("count").replace(0, np.nan)
        out["target_weight"] = 1.0 / counts
    return out[empty_signal().columns].dropna(subset=["trade_date", "stock_code"])


def load_industry_heat(cfg: ReviewConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_path = ROOT / "output" / "d1d3_alpha_poc" / "focused_daily_signals.csv"
    signal_path = ROOT / "output" / "d1d3_alpha_poc" / "focused_stock_signals.csv"
    if not daily_path.exists() or not signal_path.exists():
        return pd.DataFrame(), empty_signal()
    daily_raw = pd.read_csv(daily_path)
    daily_raw = daily_raw.rename(columns={"ret": "net_ret", "excess": "net_excess"})
    if "gross_excess" not in daily_raw.columns:
        daily_raw["gross_excess"] = daily_raw["gross_ret"] - daily_raw["benchmark"]
    daily = standard_daily(
        daily_raw,
        "industry_heat",
        hold_days=3,
        return_mode="nonoverlap_d3_existing",
        source_quality="signal_and_daily_existing",
        source_path=str(daily_path.relative_to(ROOT)),
    )
    sig_raw = pd.read_csv(signal_path)
    sig = pd.DataFrame(
        {
            "trade_date": sig_raw["trade_date"],
            "stock_code": sig_raw["stock_code"],
            "score_raw": -pd.to_numeric(sig_raw.get("rank"), errors="coerce"),
            "score": -pd.to_numeric(sig_raw.get("rank"), errors="coerce"),
            "rank_pct": pd.to_numeric(sig_raw.get("rank"), errors="coerce"),
            "beta_tag": sig_raw.get("beta_signal", "beta_mom5"),
            "alpha_tag": sig_raw.get("alpha_mode", "low_turn_strong"),
            "amount_cny_m": pd.to_numeric(sig_raw.get("amount_cny_m"), errors="coerce"),
            "capacity_tag": "medium",
        }
    )
    sig = finalize_signal(sig, "industry_heat", "core_window", 3, "signal_existing")
    return daily, sig


def load_lhb_overlay(cfg: ReviewConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = [
        DATA / "tushare" / "lhb_detail" / "lhb_detail_full.parquet",
        DATA / "lhb_full.parquet",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return pd.DataFrame(), empty_signal()
    df = pd.read_parquet(path)
    date_col = "上榜日"
    if date_col not in df.columns:
        return pd.DataFrame(), empty_signal()
    df["trade_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df["stock_code"] = df["代码"].map(to_stock_code)
    df = df.dropna(subset=["trade_date"])
    start = pd.Timestamp(cfg.start)
    end = pd.Timestamp(cfg.end) if cfg.end else None
    df = df[df["trade_date"] >= start]
    if end is not None:
        df = df[df["trade_date"] <= end]
    readout = df.get("解读", pd.Series("", index=df.index)).astype(str)
    net_buy = pd.to_numeric(df.get("龙虎榜净买额"), errors="coerce")
    inst_buy = readout.str.contains("机构买入", na=False)
    net_buy_pos = net_buy > 0
    mask = inst_buy | net_buy_pos
    df = df[mask].copy()
    if df.empty:
        return pd.DataFrame(), empty_signal()
    ret_col = "上榜后5日" if "上榜后5日" in df.columns else "上榜后2日"
    hold_days = 5 if ret_col == "上榜后5日" else 2
    df["gross_ret"] = pd.to_numeric(df[ret_col], errors="coerce") / 100.0
    df["net_ret"] = df["gross_ret"] - 2 * cfg.cost
    df["benchmark"] = 0.0
    df["gross_excess"] = df["gross_ret"]
    df["net_excess"] = df["net_ret"]
    df["alpha_tag"] = np.where(inst_buy.loc[df.index], "inst_buy", "net_buy_pos")
    df["score_raw"] = net_buy.loc[df.index]
    denom = pd.to_numeric(df.get("流通市值"), errors="coerce").replace(0, np.nan)
    df["score"] = df["score_raw"] / denom
    daily_raw = df.groupby("trade_date").agg(
        gross_ret=("gross_ret", "mean"),
        net_ret=("net_ret", "mean"),
        benchmark=("benchmark", "mean"),
        gross_excess=("gross_excess", "mean"),
        net_excess=("net_excess", "mean"),
        n_names=("stock_code", "nunique"),
        n_industries=("stock_code", "nunique"),
    ).reset_index()
    daily = standard_daily(
        daily_raw,
        "lhb_overlay",
        hold_days=hold_days,
        return_mode=f"vendor_event_{hold_days}d_return",
        source_quality="vendor_event_signal",
        source_path=str(path.relative_to(ROOT)),
    )
    sig = finalize_signal(
        df[
            [
                "trade_date",
                "stock_code",
                "score_raw",
                "score",
                "alpha_tag",
            ]
        ].assign(beta_tag="event", capacity_tag="small"),
        "lhb_overlay",
        "overlay",
        hold_days,
        "vendor_event_signal",
    )
    return daily, sig


def load_factor_panel(factor_dir: Path, cols: list[str], start: str, end: str | None) -> pd.DataFrame:
    pieces = []
    for pq in sorted(factor_dir.rglob("factors.parquet")):
        try:
            df = pd.read_parquet(pq, columns=["date", "symbol", *cols])
        except Exception:
            continue
        keep = [c for c in cols if c in df.columns]
        if not keep:
            continue
        df = df[["date", "symbol", *keep]].copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"] >= pd.Timestamp(start)]
        if end:
            df = df[df["date"] <= pd.Timestamp(end)]
        if not df.empty:
            pieces.append(df)
    if not pieces:
        return pd.DataFrame()
    out = pd.concat(pieces, ignore_index=True)
    out["stock_code"] = out["symbol"].map(to_stock_code)
    return out.drop_duplicates(["date", "stock_code"], keep="last")


def load_analysis_close(market_dir: Path, start: str, end: str | None) -> pd.DataFrame:
    pieces = []
    for d in sorted(market_dir.glob("date=*")):
        ds = d.name.replace("date=", "")
        if ds < start:
            continue
        if end and ds > end:
            continue
        pq = d / "data.parquet"
        if not pq.exists():
            continue
        try:
            df = pd.read_parquet(pq, columns=["symbol", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(ds)
        df["stock_code"] = df["symbol"].map(to_stock_code)
        pieces.append(df[["trade_date", "stock_code", "close"]])
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True).drop_duplicates(["trade_date", "stock_code"], keep="last")


def load_e5c(cfg: ReviewConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol", "factor_basis_ic_sma20"]
    factors = load_factor_panel(cfg.factor_dir, cols, cfg.start, cfg.end)
    close = load_analysis_close(cfg.market_dir, cfg.start, cfg.end)
    if factors.empty or close.empty:
        return pd.DataFrame(), empty_signal()
    price = close.sort_values(["stock_code", "trade_date"]).copy()
    price["fwd_ret"] = price.groupby("stock_code")["close"].shift(-cfg.e5c_hold_days) / price["close"] - 1
    panel = factors.rename(columns={"date": "trade_date"}).merge(
        price[["trade_date", "stock_code", "fwd_ret"]],
        on=["trade_date", "stock_code"],
        how="inner",
    )
    panel = panel.dropna(subset=["fwd_ret", *cols])
    if panel.empty:
        return pd.DataFrame(), empty_signal()
    z = panel.groupby("trade_date", group_keys=False)[cols].transform(cross_z)
    panel["score"] = z["factor_basis_ic_sma20"] + z[["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"]].mean(axis=1)
    panel["rank_pct"] = panel.groupby("trade_date")["score"].rank(pct=True)
    panel["benchmark"] = panel.groupby("trade_date")["fwd_ret"].transform("mean")
    selected = panel[panel["rank_pct"] >= 1 - cfg.e5c_top_pct].copy()
    selected["target_weight"] = 1.0 / selected.groupby("trade_date")["stock_code"].transform("count")
    daily_raw = selected.groupby("trade_date").agg(
        gross_ret=("fwd_ret", "mean"),
        benchmark=("benchmark", "mean"),
        n_names=("stock_code", "nunique"),
    ).reset_index()
    daily_raw["net_ret"] = daily_raw["gross_ret"] - 2 * cfg.cost
    daily_raw["gross_excess"] = daily_raw["gross_ret"] - daily_raw["benchmark"]
    daily_raw["net_excess"] = daily_raw["gross_excess"] - 2 * cfg.cost
    daily = standard_daily(
        daily_raw,
        "e5c",
        hold_days=cfg.e5c_hold_days,
        return_mode=f"close_to_close_{cfg.e5c_hold_days}d_proxy",
        source_quality="generated_proxy_from_analysis_v2",
        source_path=str(cfg.factor_dir),
    )
    sig = finalize_signal(
        selected[
            [
                "trade_date",
                "stock_code",
                "score",
                "rank_pct",
                "target_weight",
            ]
        ].assign(
            score_raw=selected["score"],
            beta_tag="factor_basis_mom_ic+mtrend_lowvol",
            alpha_tag="factor_basis_ic_sma20",
            capacity_tag="medium_large",
        ),
        "e5c",
        "core",
        cfg.e5c_hold_days,
        "generated_proxy_from_analysis_v2",
    )
    return daily, sig


def load_stock_panel(codes: Iterable[str], start: str, end: str | None) -> pd.DataFrame:
    frames = []
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else None
    for code in sorted(set(codes)):
        path = DATA / "stocks" / f"{code.replace('.', '_')}.parquet"
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path)
        except Exception:
            continue
        if "trade_date" not in df.columns:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df = df[df["trade_date"] >= start_ts]
        if end_ts is not None:
            df = df[df["trade_date"] <= end_ts]
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    panel["stock_code"] = panel["stock_code"].map(to_stock_code)
    return panel.sort_values(["stock_code", "trade_date"])


def load_daily_basic(codes: list[str]) -> pd.DataFrame:
    path = DATA / "tushare" / "daily_basic" / "all_daily_basic.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        if "stock_code" not in df.columns and "ts_code" in df.columns:
            df["stock_code"] = df["ts_code"].map(to_stock_code)
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        return df[df["stock_code"].isin(codes)]
    pieces = []
    for code in codes:
        pq = DATA / "tushare" / "daily_basic" / f"{code.replace('.', '_')}.parquet"
        if pq.exists():
            df = pd.read_parquet(pq)
            df["stock_code"] = code
            df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
            pieces.append(df)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def load_moneyflow_raw(codes: list[str]) -> pd.DataFrame:
    pieces = []
    base = DATA / "tushare" / "moneyflow"
    for code in codes:
        pq = base / f"{code.replace('.', '_')}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        df["stock_code"] = code
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        pieces.append(df)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def load_structure_repair(cfg: ReviewConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    codes = read_universe(cfg.universe)
    if not codes:
        return pd.DataFrame(), empty_signal()
    panel = load_stock_panel(codes, cfg.start, cfg.end)
    if panel.empty:
        return pd.DataFrame(), empty_signal()
    g = panel.groupby("stock_code", group_keys=False)
    panel["ret_1d"] = g["close"].pct_change()
    panel["vol20"] = g["ret_1d"].transform(lambda s: s.rolling(20, min_periods=10).std())
    panel["pv_corr20"] = g.apply(lambda x: x["close"].rolling(20, min_periods=10).corr(x["volume"])).reset_index(level=0, drop=True)
    panel["fwd_ret"] = g["close"].shift(-cfg.moneyflow_hold_days) / panel["close"] - 1
    db = load_daily_basic(codes)
    if not db.empty:
        keep = [c for c in ["stock_code", "trade_date", "pb", "circ_mv", "turnover_rate_f", "turnover_rate"] if c in db.columns]
        panel = panel.merge(db[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    mf = load_moneyflow_raw(codes)
    if not mf.empty:
        keep = [c for c in ["stock_code", "trade_date", "net_mf_vol", "net_mf_amount"] if c in mf.columns]
        panel = panel.merge(mf[keep].drop_duplicates(["stock_code", "trade_date"]), on=["stock_code", "trade_date"], how="left")
    if "turnover_rate_f" not in panel.columns and "turnover_rate" in panel.columns:
        panel["turnover_rate_f"] = panel["turnover_rate"]
    if "net_mf_vol" not in panel.columns:
        panel["net_mf_vol"] = np.nan
    panel["amount_cny_m"] = amount_to_cny_m(panel.get("amount"))
    panel["net_mf_scaled"] = pd.to_numeric(panel["net_mf_vol"], errors="coerce")
    if panel["net_mf_scaled"].notna().sum() == 0 and "net_mf_amount" in panel.columns:
        panel["net_mf_scaled"] = pd.to_numeric(panel["net_mf_amount"], errors="coerce") / pd.to_numeric(panel.get("amount"), errors="coerce").replace(0, np.nan)
    required = ["fwd_ret", "net_mf_scaled", "pb", "pv_corr20", "vol20", "turnover_rate_f", "circ_mv"]
    avail = [c for c in required if c in panel.columns]
    panel = panel.dropna(subset=[c for c in avail if c != "fwd_ret"] + ["fwd_ret"])
    if panel.empty:
        return pd.DataFrame(), empty_signal()
    panel = panel[panel["amount_cny_m"].fillna(0) >= cfg.min_amount_cny / 1_000_000.0]
    zcols = {
        "z_flow": panel["net_mf_scaled"],
        "z_value": -pd.to_numeric(panel["pb"], errors="coerce"),
        "z_stable_pv": -pd.to_numeric(panel["pv_corr20"], errors="coerce"),
        "z_lowvol": -pd.to_numeric(panel["vol20"], errors="coerce"),
        "z_lowturn": -pd.to_numeric(panel["turnover_rate_f"], errors="coerce"),
        "z_small": -pd.to_numeric(panel["circ_mv"], errors="coerce"),
    }
    for name, values in zcols.items():
        panel[name] = values
        panel[name] = panel.groupby("trade_date")[name].transform(cross_z)
    panel["score"] = panel[list(zcols)].mean(axis=1)
    panel["rank"] = panel.groupby("trade_date")["score"].rank(ascending=False, method="first")
    panel["rank_pct"] = panel.groupby("trade_date")["score"].rank(pct=True)
    panel["benchmark"] = panel.groupby("trade_date")["fwd_ret"].transform("mean")
    selected = panel[panel["rank"] <= cfg.moneyflow_top_n].copy()
    if selected.empty:
        return pd.DataFrame(), empty_signal()
    selected["target_weight"] = 1.0 / selected.groupby("trade_date")["stock_code"].transform("count")
    daily_raw = selected.groupby("trade_date").agg(
        gross_ret=("fwd_ret", "mean"),
        benchmark=("benchmark", "mean"),
        n_names=("stock_code", "nunique"),
        avg_amount_cny_m=("amount_cny_m", "mean"),
        basket_capacity_2pct_cny_m=("amount_cny_m", lambda s: float((s * 0.02).sum())),
    ).reset_index()
    daily_raw["net_ret"] = daily_raw["gross_ret"] - 2 * cfg.cost
    daily_raw["gross_excess"] = daily_raw["gross_ret"] - daily_raw["benchmark"]
    daily_raw["net_excess"] = daily_raw["gross_excess"] - 2 * cfg.cost
    daily = standard_daily(
        daily_raw,
        "structure_repair",
        hold_days=cfg.moneyflow_hold_days,
        return_mode=f"close_to_close_{cfg.moneyflow_hold_days}d_proxy",
        source_quality="generated_from_qsearch_moneyflow",
        source_path="data/stocks + data/tushare/moneyflow + daily_basic",
    )
    sig = finalize_signal(
        selected[
            [
                "trade_date",
                "stock_code",
                "score",
                "rank_pct",
                "target_weight",
                "amount_cny_m",
            ]
        ].assign(
            score_raw=selected["score"],
            beta_tag="repair_window",
            alpha_tag="flow_stable_value_turn",
            capacity_tag="small_medium",
        ),
        "structure_repair",
        "window",
        cfg.moneyflow_hold_days,
        "generated_from_qsearch_moneyflow",
    )
    return daily, sig


def cost_sensitivity(daily: pd.DataFrame, costs: Iterable[float]) -> pd.DataFrame:
    records = []
    for sid, g in daily.groupby("strategy_id"):
        hold_days = int(g["hold_days"].dropna().mode().iloc[0]) if g["hold_days"].notna().any() else 1
        base = g.set_index("trade_date").sort_index()
        for cost in costs:
            gross = pd.to_numeric(base["gross_ret"], errors="coerce")
            gross_excess = pd.to_numeric(base["gross_excess"], errors="coerce")
            net_ret = gross - 2 * cost
            net_excess = gross_excess - 2 * cost
            m = calc_metrics(net_excess.fillna(net_ret), hold_days=hold_days)
            records.append(
                {
                    "strategy_id": sid,
                    "cost": cost,
                    "hold_days": hold_days,
                    "mean_net_excess": m["mean"],
                    "sharpe_net_excess": m["sharpe"],
                    "max_drawdown": m["max_drawdown"],
                    "win_rate": m["win_rate"],
                    "n_days": m["n_days"],
                }
            )
    return pd.DataFrame(records)


def yearly_board(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tmp = daily.copy()
    tmp["year"] = tmp["trade_date"].dt.year
    for (sid, year), g in tmp.groupby(["strategy_id", "year"]):
        hold_days = int(g["hold_days"].dropna().mode().iloc[0]) if g["hold_days"].notna().any() else 1
        series = g.set_index("trade_date")["net_excess"].fillna(g.set_index("trade_date")["net_ret"])
        rows.append({"strategy_id": sid, "year": int(year), **calc_metrics(series, hold_days=hold_days)})
    return pd.DataFrame(rows)


def single_strategy_board(daily: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in daily.groupby("strategy_id"):
        hold_days = int(g["hold_days"].dropna().mode().iloc[0]) if g["hold_days"].notna().any() else 1
        series = g.set_index("trade_date")["net_excess"].fillna(g.set_index("trade_date")["net_ret"])
        m = calc_metrics(series, hold_days=hold_days)
        sig = signals[signals["strategy_id"] == sid]
        rows.append(
            {
                "strategy_id": sid,
                "strategy_name": STRATEGY_META[sid]["name"],
                "role": STRATEGY_META[sid]["role"],
                "hold_days": hold_days,
                **m,
                "avg_names": float(g["n_names"].mean()) if "n_names" in g else np.nan,
                "median_names": float(g["n_names"].median()) if "n_names" in g else np.nan,
                "signal_days": int(sig["trade_date"].nunique()) if not sig.empty else 0,
                "signal_rows": int(len(sig)),
                "avg_amount_cny_m": float(g["avg_amount_cny_m"].mean()) if "avg_amount_cny_m" in g else np.nan,
                "avg_capacity_2pct_cny_m": float(g["basket_capacity_2pct_cny_m"].mean()) if "basket_capacity_2pct_cny_m" in g else np.nan,
                "source_quality": ";".join(sorted(g["source_quality"].dropna().unique())),
            }
        )
    return pd.DataFrame(rows)


def pivot_returns(daily: pd.DataFrame) -> pd.DataFrame:
    x = daily.copy()
    x["ret_for_review"] = x["net_excess"].fillna(x["net_ret"])
    return x.pivot_table(index="trade_date", columns="strategy_id", values="ret_for_review", aggfunc="mean").sort_index()


def drawdown_frame(ret: pd.DataFrame) -> pd.DataFrame:
    filled = ret.fillna(0.0)
    nav = (1 + filled).cumprod()
    return nav / nav.cummax() - 1


def crash_overlap(ret: pd.DataFrame, q: float = 0.05) -> pd.DataFrame:
    cols = list(ret.columns)
    out = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        aa = ret[a].dropna()
        aset = set(aa[aa <= aa.quantile(q)].index)
        for b in cols:
            bb = ret[b].dropna()
            bset = set(bb[bb <= bb.quantile(q)].index)
            denom = len(aset | bset)
            out.loc[a, b] = len(aset & bset) / denom if denom else np.nan
    return out


def expand_active_holdings(signals: pd.DataFrame, calendar: list[pd.Timestamp]) -> pd.DataFrame:
    if signals.empty or not calendar:
        return pd.DataFrame(columns=["active_date", "strategy_id", "stock_code", "weight"])
    cal = pd.Index(sorted(pd.to_datetime(calendar).unique()))
    rows = []
    sig = signals.copy()
    sig["trade_date"] = pd.to_datetime(sig["trade_date"])
    for dt, g in sig.groupby("trade_date"):
        if dt not in cal:
            continue
        idx = cal.get_loc(dt)
        hold = int(g["hold_days"].dropna().mode().iloc[0]) if g["hold_days"].notna().any() else 1
        for active_date in cal[idx : min(len(cal), idx + hold)]:
            for _, row in g.iterrows():
                rows.append(
                    {
                        "active_date": active_date,
                        "strategy_id": row["strategy_id"],
                        "stock_code": row["stock_code"],
                        "weight": row.get("target_weight", np.nan),
                    }
                )
    return pd.DataFrame(rows)


def holding_overlap(signals: pd.DataFrame, calendar: list[pd.Timestamp]) -> pd.DataFrame:
    active = expand_active_holdings(signals, calendar)
    strategies = sorted(signals["strategy_id"].dropna().unique())
    if active.empty:
        return pd.DataFrame(columns=["strategy_a", "strategy_b", "avg_active_jaccard", "avg_weight_overlap", "overlap_days"])
    grouped: dict[tuple[str, pd.Timestamp], tuple[set[str], pd.Series]] = {}
    for (sid, dt), g in active.groupby(["strategy_id", "active_date"], sort=False):
        weights = g.groupby("stock_code")["weight"].sum()
        total_abs = weights.abs().sum()
        if total_abs and np.isfinite(total_abs):
            weights = weights / total_abs
        grouped[(sid, dt)] = (set(weights.index), weights)
    dates_by_strategy = {
        sid: {dt for (s, dt) in grouped.keys() if s == sid}
        for sid in strategies
    }
    records = []
    for a in strategies:
        for b in strategies:
            jaccards = []
            weight_overlaps = []
            dates = sorted(dates_by_strategy.get(a, set()) & dates_by_strategy.get(b, set()))
            for dt in dates:
                sa, wa = grouped[(a, dt)]
                sb, wb = grouped[(b, dt)]
                if sa or sb:
                    jaccards.append(len(sa & sb) / max(1, len(sa | sb)))
                common = wa.index.intersection(wb.index)
                if len(common):
                    weight_overlaps.append(float(np.minimum(wa.loc[common], wb.loc[common]).sum()))
                else:
                    weight_overlaps.append(0.0)
            records.append(
                {
                    "strategy_a": a,
                    "strategy_b": b,
                    "avg_active_jaccard": float(np.nanmean(jaccards)) if jaccards else np.nan,
                    "avg_weight_overlap": float(np.nanmean(weight_overlaps)) if weight_overlaps else np.nan,
                    "overlap_days": len(dates),
                }
            )
    return pd.DataFrame(records)


def capacity_board(daily: pd.DataFrame, signals: pd.DataFrame, all_calendar: list[pd.Timestamp]) -> pd.DataFrame:
    rows = []
    cal_days = max(1, len(all_calendar))
    for sid in sorted(daily["strategy_id"].unique()):
        g = daily[daily["strategy_id"] == sid]
        sig = signals[signals["strategy_id"] == sid]
        rows.append(
            {
                "strategy_id": sid,
                "avg_names": float(g["n_names"].mean()),
                "median_names": float(g["n_names"].median()),
                "empty_day_ratio": 1 - g["trade_date"].nunique() / cal_days,
                "avg_amount_cny_m": float(g["avg_amount_cny_m"].mean()) if g["avg_amount_cny_m"].notna().any() else np.nan,
                "p10_amount_cny_m": float(sig["amount_cny_m"].quantile(0.1)) if not sig.empty and sig["amount_cny_m"].notna().any() else np.nan,
                "avg_capacity_2pct_cny_m": float(g["basket_capacity_2pct_cny_m"].mean()) if g["basket_capacity_2pct_cny_m"].notna().any() else np.nan,
                "capacity_tag": ";".join(sorted(sig["capacity_tag"].dropna().astype(str).unique())) if not sig.empty else "",
            }
        )
    return pd.DataFrame(rows)


def combo_board(ret: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    available = [s for s in ["e5c", "industry_heat", "structure_repair", "lhb_overlay"] if s in ret.columns]
    combo_rows = []
    marginal_rows = []
    current: list[str] = []
    prev_metrics = None
    for sid in available:
        current.append(sid)
        weights = pd.Series({s: STRATEGY_META[s]["default_weight"] for s in current}, dtype=float)
        weights = weights / weights.sum()
        series = ret[current].fillna(0.0).mul(weights, axis=1).sum(axis=1)
        metrics = calc_metrics(series, hold_days=1, annualize_by_hold=False)
        combo_rows.append({"combo": "+".join(current), "strategies": ",".join(current), **metrics})
        if prev_metrics is not None:
            marginal_rows.append(
                {
                    "added_strategy": sid,
                    "combo": "+".join(current),
                    "delta_sharpe": metrics["sharpe"] - prev_metrics["sharpe"],
                    "delta_mdd": metrics["max_drawdown"] - prev_metrics["max_drawdown"],
                    "delta_mean": metrics["mean"] - prev_metrics["mean"],
                }
            )
        else:
            marginal_rows.append({"added_strategy": sid, "combo": "+".join(current), "delta_sharpe": np.nan, "delta_mdd": np.nan, "delta_mean": np.nan})
        prev_metrics = metrics
    return pd.DataFrame(combo_rows), pd.DataFrame(marginal_rows)


def pair_combo_board(ret: pd.DataFrame, pair: tuple[str, str]) -> pd.DataFrame:
    a, b = pair
    if a not in ret.columns or b not in ret.columns:
        return pd.DataFrame()
    rows = []
    for wa in np.linspace(0.1, 0.9, 9):
        wb = 1.0 - wa
        series = ret[[a, b]].fillna(0.0).mul(pd.Series({a: wa, b: wb}), axis=1).sum(axis=1)
        metrics = calc_metrics(series, hold_days=1, annualize_by_hold=False)
        rows.append(
            {
                "left": a,
                "right": b,
                "weight_left": wa,
                "weight_right": wb,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def decision_table(single: pd.DataFrame, costs: pd.DataFrame, overlap: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cost15 = costs[np.isclose(costs["cost"], 0.0015)]
    cost0 = costs[np.isclose(costs["cost"], 0.0)]
    for _, row in single.iterrows():
        sid = row["strategy_id"]
        c = cost15[cost15["strategy_id"] == sid]
        c0 = cost0[cost0["strategy_id"] == sid]
        sharpe15 = float(c["sharpe_net_excess"].iloc[0]) if not c.empty else row["sharpe"]
        sharpe0 = float(c0["sharpe_net_excess"].iloc[0]) if not c0.empty else row["sharpe"]
        mdd = row["max_drawdown"]
        signal_rows = row["signal_rows"]
        role = row["role"]
        note = ""
        if sid == "e5c" and "generated_proxy" in str(row["source_quality"]):
            label = "Core"
            note = "proxy口径成本后偏弱；保留为主线但需要真实执行终审"
        elif sid == "lhb_overlay":
            label = "Overlay" if signal_rows > 0 and row["mean"] > 0 else "Watch"
            note = "事件聚合口径；需要T+1执行价事件表"
        elif role == "core" and sharpe15 > 0.5 and signal_rows > 0:
            label = "Core"
        elif sharpe15 > 0.3 and signal_rows > 0:
            label = "Window"
        elif sharpe0 > 0.5 and sharpe15 <= 0.3:
            label = "Watch"
            note = "毛收益存在，成本后变薄"
        elif row["mean"] > 0:
            label = "Watch"
        else:
            label = "Reject"
        rows.append(
            {
                "strategy_id": sid,
                "decision": label,
                "role": role,
                "sharpe_0bp": sharpe0,
                "sharpe_15bp": sharpe15,
                "max_drawdown": mdd,
                "signal_rows": signal_rows,
                "main_defects": STRATEGY_META[sid]["defect_tags"],
                "source_quality": row["source_quality"],
                "review_note": note,
            }
        )
    return pd.DataFrame(rows)


def write_memo(
    out: Path,
    single: pd.DataFrame,
    yearly: pd.DataFrame,
    pnl_corr: pd.DataFrame,
    dd_corr: pd.DataFrame,
    crash: pd.DataFrame,
    hold_overlap: pd.DataFrame,
    combo: pd.DataFrame,
    decision: pd.DataFrame,
) -> None:
    lines = [
        "# Short Alpha Review Decision Memo",
        "",
        "目标：把短周期进攻策略放进同一张终审表，看收益窗口、成本后表现、回撤共振和持仓重叠。",
        "",
        "## Strategy Decisions",
        "",
        decision.to_markdown(index=False),
        "",
        "## Single Strategy Board",
        "",
        single.to_markdown(index=False),
        "",
        "## Portfolio Combo Board",
        "",
        combo.to_markdown(index=False) if not combo.empty else "No combo rows.",
        "",
        "## Correlation Readout",
        "",
        "- PnL correlation uses net excess when available, otherwise net return.",
        "- Drawdown correlation and crash overlap are the main low-correlation checks.",
        "",
        "### PnL Correlation",
        "",
        pnl_corr.round(4).to_markdown() if not pnl_corr.empty else "No PnL correlation.",
        "",
        "### Drawdown Correlation",
        "",
        dd_corr.round(4).to_markdown() if not dd_corr.empty else "No drawdown correlation.",
        "",
        "### Crash-Day Overlap",
        "",
        crash.round(4).to_markdown() if not crash.empty else "No crash overlap.",
        "",
        "### Holding Overlap",
        "",
        hold_overlap.to_markdown(index=False) if not hold_overlap.empty else "No holding overlap.",
        "",
        "## Notes",
        "",
        "- E5c is generated as an analysis_v2 factor-cache proxy, not a production execution backtest.",
        "- Industry heat reuses the existing focused D3 signal files.",
        "- Structure repair is rebuilt from qsearch OHLCV, moneyflow, and daily_basic caches, but moneyflow is treated as a weighting input rather than the main leg.",
        "- LHB overlay uses local LHB event records and vendor post-event returns; treat it as event evidence until a stricter T+1 execution panel is exported.",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


def write_outputs(cfg: ReviewConfig, daily: pd.DataFrame, signals: pd.DataFrame) -> None:
    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    daily = daily.sort_values(["strategy_id", "trade_date"]).reset_index(drop=True)
    signals = signals.sort_values(["strategy_id", "trade_date", "stock_code"]).reset_index(drop=True)
    daily.to_parquet(out / "strategy_daily.parquet", index=False)
    signals.to_parquet(out / "signal_board.parquet", index=False)
    daily.to_csv(out / "strategy_daily.csv", index=False)
    signals.to_csv(out / "signal_board.csv", index=False)

    single = single_strategy_board(daily, signals)
    yearly = yearly_board(daily)
    costs = cost_sensitivity(daily, [0.0, 0.001, 0.0015, 0.003])
    ret = pivot_returns(daily)
    pnl_corr = ret.corr()
    dd_corr = drawdown_frame(ret).corr()
    crash = crash_overlap(ret)
    calendar = sorted(daily["trade_date"].dropna().unique())
    hold_overlap = holding_overlap(signals, calendar)
    capacity = capacity_board(daily, signals, calendar)
    combo, marginal = combo_board(ret)
    pair_combo = pair_combo_board(ret, ("e5c", "structure_repair"))
    decisions = decision_table(single, costs, hold_overlap)

    single.to_csv(out / "single_strategy_board.csv", index=False)
    yearly.to_csv(out / "yearly_board.csv", index=False)
    costs.to_csv(out / "cost_sensitivity.csv", index=False)
    pnl_corr.to_csv(out / "pnl_correlation_matrix.csv")
    dd_corr.to_csv(out / "drawdown_correlation_matrix.csv")
    crash.to_csv(out / "crash_day_overlap_matrix.csv")
    hold_overlap.to_csv(out / "holding_overlap_matrix.csv", index=False)
    capacity.to_csv(out / "capacity_board.csv", index=False)
    combo.to_csv(out / "combo_board.csv", index=False)
    pair_combo.to_csv(out / "pair_combo_board.csv", index=False)
    marginal.to_csv(out / "marginal_contribution.csv", index=False)
    decisions.to_csv(out / "decision_table.csv", index=False)

    manifest = {
        "generated_outputs": sorted(p.name for p in out.iterdir() if p.is_file()),
        "strategies": sorted(daily["strategy_id"].unique().tolist()),
        "n_daily_rows": int(len(daily)),
        "n_signal_rows": int(len(signals)),
        "start": cfg.start,
        "end": cfg.end,
        "cost": cfg.cost,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_memo(out / "decision_memo.md", single, yearly, pnl_corr, dd_corr, crash, hold_overlap, combo, decisions)


def run(cfg: ReviewConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    loaders = [
        ("e5c", load_e5c),
        ("industry_heat", load_industry_heat),
        ("structure_repair", load_structure_repair),
        ("lhb_overlay", load_lhb_overlay),
    ]
    daily_parts = []
    signal_parts = []
    for name, loader in loaders:
        print(f"[short_alpha_review] loading {name}...")
        daily, signals = loader(cfg)
        print(f"  daily_rows={len(daily)} signal_rows={len(signals)}")
        if not daily.empty:
            daily_parts.append(daily)
        if not signals.empty:
            signal_parts.append(signals)
    if not daily_parts:
        raise RuntimeError("No strategy daily rows loaded")
    daily_all = pd.concat(daily_parts, ignore_index=True)
    signal_all = pd.concat(signal_parts, ignore_index=True) if signal_parts else empty_signal()
    write_outputs(cfg, daily_all, signal_all)
    return daily_all, signal_all


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build unified short-cycle alpha review tables")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--cost", type=float, default=0.0015, help="One-way cost. Net returns subtract two-way cost.")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--universe", default="CSI1000")
    p.add_argument("--e5c-top-pct", type=float, default=0.30)
    p.add_argument("--e5c-hold-days", type=int, default=10)
    p.add_argument("--moneyflow-top-n", type=int, default=30)
    p.add_argument("--moneyflow-hold-days", type=int, default=5)
    p.add_argument("--min-amount-cny", type=float, default=20_000_000)
    p.add_argument("--factor-dir", default=str(DEFAULT_FACTOR_DIR))
    p.add_argument("--market-dir", default=str(DEFAULT_MARKET_DIR))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = ReviewConfig(
        start=args.start,
        end=args.end,
        cost=args.cost,
        out_dir=Path(args.out_dir),
        universe=args.universe,
        e5c_top_pct=args.e5c_top_pct,
        e5c_hold_days=args.e5c_hold_days,
        moneyflow_top_n=args.moneyflow_top_n,
        moneyflow_hold_days=args.moneyflow_hold_days,
        min_amount_cny=args.min_amount_cny,
        factor_dir=Path(args.factor_dir),
        market_dir=Path(args.market_dir),
    )
    daily, signals = run(cfg)
    print(f"[short_alpha_review] wrote {cfg.out_dir}")
    print(f"[short_alpha_review] strategies={sorted(daily['strategy_id'].unique().tolist())}")
    print(f"[short_alpha_review] daily_rows={len(daily)} signal_rows={len(signals)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
