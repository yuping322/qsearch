#!/usr/bin/env python3
"""
THS theme/index supplementation for the industry-heat beta+alpha line.

This script keeps the first-round scope narrow:

- Build a PIT-style THS theme membership panel from local cache
- Aggregate daily theme heat/breadth/flow proxies
- Compare theme heat vs SW2 industry heat on the same stock universe
- Produce a compact evidence pack under output/industry_heat_theme_research/

The intent is not to replace the existing industry gate, but to test whether
topic-level diffusion can sharpen the gate or expand the candidate universe.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "industry_heat_theme_research"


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


def cross_z(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def load_universe() -> list[str]:
    path = DATA / "universe" / "csi1000_2026-06.txt"
    if path.exists():
        return [x.strip() for x in path.read_text().splitlines() if x.strip()]
    candidates = sorted((DATA / "universe").glob("csi1000_*.txt"))
    if not candidates:
        raise FileNotFoundError("No universe file found for csi1000")
    return [x.strip() for x in candidates[-1].read_text().splitlines() if x.strip()]


def load_stock_panel(codes: list[str]) -> pd.DataFrame:
    frames = []
    for code in sorted(set(codes)):
        path = DATA / "stocks" / f"{code.replace('.', '_')}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["stock_code"] = df["stock_code"].astype(str)
        frames.append(df)
    if not frames:
        raise RuntimeError("No stock panel loaded")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["stock_code", "trade_date"])
    panel["ret_1d"] = panel.groupby("stock_code")["close"].pct_change()
    panel["ret_3d"] = panel.groupby("stock_code")["close"].pct_change(3)
    panel["ret_5d"] = panel.groupby("stock_code")["close"].pct_change(5)
    panel["fwd_ret_3d"] = panel.groupby("stock_code")["close"].shift(-3) / panel["close"] - 1
    panel["fwd_ret_5d"] = panel.groupby("stock_code")["close"].shift(-5) / panel["close"] - 1
    panel["fwd_exec_open_3d"] = panel.groupby("stock_code")["close"].shift(-3) / panel.groupby("stock_code")["open"].shift(-1) - 1
    panel["fwd_exec_vwap_3d"] = panel.groupby("stock_code")["close"].shift(-3) / panel.groupby("stock_code")["vwap"].shift(-1) - 1
    panel["vol20"] = panel.groupby("stock_code")["ret_1d"].transform(lambda s: s.rolling(20, min_periods=10).std())
    panel["high252"] = panel.groupby("stock_code")["high"].transform(lambda s: s.rolling(252, min_periods=60).max())
    return panel


def load_industry_map() -> pd.DataFrame:
    p = DATA / "industry" / "industry_2026-06.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["stock_code", "industry", "industry_l1", "industry_l2"])
    df = pd.read_parquet(p)
    cols = [c for c in ["stock_code", "industry", "industry_l1", "industry_l2"] if c in df.columns]
    return df[cols].copy()


def load_limits(codes: list[str]) -> pd.DataFrame:
    frames = []
    base = DATA / "tushare" / "stk_limit"
    for code in sorted(set(codes)):
        p = base / f"{code.replace('.', '_')}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str)
    return df[["stock_code", "trade_date", "up_limit", "down_limit"]].drop_duplicates()


def load_moneyflow(codes: list[str]) -> pd.DataFrame:
    frames = []
    base = DATA / "tushare" / "moneyflow"
    for code in sorted(set(codes)):
        p = base / f"{code.replace('.', '_')}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            keep = [c for c in ["stock_code", "trade_date", "net_mf_amount", "net_mf_vol", "buy_lg_amount", "sell_lg_amount"] if c in df.columns]
            df = df[keep]
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str)
    return df.drop_duplicates(["stock_code", "trade_date"])


def load_ths_theme() -> tuple[pd.DataFrame, pd.DataFrame]:
    theme_path = DATA / "tushare" / "ths_index" / "static.parquet"
    member_path = DATA / "tushare" / "ths_member" / "static.parquet"
    if not theme_path.exists() or not member_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    theme = pd.read_parquet(theme_path)
    member = pd.read_parquet(member_path)
    theme = theme.rename(columns={"index_code": "theme_code", "name": "theme_name"})
    member = member.rename(columns={"index_code": "theme_code"})
    member["stock_code"] = member["stock_code"].astype(str)
    if "in_date" in member.columns:
        member["in_date"] = pd.to_datetime(member["in_date"], errors="coerce")
    else:
        member["in_date"] = pd.NaT
    if "out_date" in member.columns:
        member["out_date"] = pd.to_datetime(member["out_date"], errors="coerce")
    else:
        member["out_date"] = pd.NaT
    # The local cache is static for THS members, so treat them as always active.
    member.loc[member["in_date"].isna(), "in_date"] = pd.Timestamp("1900-01-01")
    theme["theme_code"] = theme["theme_code"].astype(str)
    return theme, member


def daily_ic(df: pd.DataFrame, factor: str, ret_col: str) -> pd.Series:
    rows = []
    for dt, g in df[["trade_date", factor, ret_col]].dropna().groupby("trade_date"):
        if len(g) < 20 or g[factor].nunique() < 5:
            continue
        ic = g[factor].rank().corr(g[ret_col].rank())
        if np.isfinite(ic):
            rows.append((dt, ic))
    return pd.Series(dict(rows)).sort_index()


def summarize_source(df: pd.DataFrame, name: str, date_col: str = "trade_date") -> dict:
    if df.empty:
        return {"source": name, "rows": 0, "stocks": 0, "start": None, "end": None}
    d = pd.to_datetime(df[date_col], errors="coerce") if date_col in df.columns else pd.Series(dtype="datetime64[ns]")
    stock_col = "stock_code" if "stock_code" in df.columns else None
    return {
        "source": name,
        "rows": int(len(df)),
        "stocks": int(df[stock_col].nunique()) if stock_col else 0,
        "start": str(d.min().date()) if d.notna().any() else None,
        "end": str(d.max().date()) if d.notna().any() else None,
    }


def build_theme_panel(panel: pd.DataFrame, theme_member: pd.DataFrame, theme: pd.DataFrame) -> pd.DataFrame:
    if theme.empty or theme_member.empty:
        return pd.DataFrame()
    member = theme_member.dropna(subset=["stock_code", "theme_code", "in_date"]).copy()
    # PIT theme membership: active when in_date <= trade_date < out_date (or out_date missing)
    panel = panel[["trade_date", "stock_code", "close", "open", "vwap", "amount", "volume", "ret_1d", "ret_3d", "ret_5d", "fwd_ret_3d", "fwd_ret_5d", "vol20"]].copy()
    merged = panel.merge(member, on="stock_code", how="inner")
    merged = merged[merged["trade_date"] >= merged["in_date"]]
    merged = merged[(merged["out_date"].isna()) | (merged["trade_date"] < merged["out_date"])]
    merged = merged.merge(theme[["theme_code", "theme_name"]], on="theme_code", how="left")
    if merged.empty:
        return merged
    merged["active_member"] = True
    merged["is_up"] = merged["ret_1d"] > 0
    merged["is_strong"] = merged["ret_1d"] > 0.03
    merged["is_limit_like"] = merged["ret_1d"] > 0.095
    g = merged.groupby(["trade_date", "theme_code", "theme_name"])
    theme_panel = g.agg(
        member_count=("stock_code", "nunique"),
        active_count=("active_member", "sum"),
        up_ratio=("is_up", "mean"),
        strong_ratio=("is_strong", "mean"),
        limit_like_ratio=("is_limit_like", "mean"),
        mean_ret_1d=("ret_1d", "mean"),
        mean_ret_3d=("ret_3d", "mean"),
        mean_ret_5d=("ret_5d", "mean"),
        median_ret_1d=("ret_1d", "median"),
        amount=("amount", "sum"),
        vol_mean=("volume", "mean"),
        vol20_mean=("vol20", "mean"),
        fwd_ret_3d=("fwd_ret_3d", "mean"),
        fwd_ret_5d=("fwd_ret_5d", "mean"),
    ).reset_index()
    market = panel.groupby("trade_date").agg(mkt_ret_1d=("ret_1d", "mean"), mkt_ret_3d=("ret_3d", "mean"), mkt_amount=("amount", "sum"))
    theme_panel = theme_panel.merge(market.reset_index(), on="trade_date", how="left")
    theme_panel["excess_ret_3d"] = theme_panel["mean_ret_3d"] - theme_panel["mkt_ret_3d"]
    theme_panel["excess_ret_5d"] = theme_panel["mean_ret_5d"] - theme_panel["mkt_ret_1d"].rolling(5, min_periods=1).mean()
    theme_panel["amount_z20"] = theme_panel.groupby("theme_code")["amount"].transform(lambda s: (s - s.rolling(20, min_periods=10).mean()) / s.rolling(20, min_periods=10).std(ddof=0))
    theme_panel["heat_score"] = (
        theme_panel.groupby("theme_code")["excess_ret_3d"].transform(cross_z)
        + theme_panel.groupby("theme_code")["up_ratio"].transform(cross_z)
        + theme_panel.groupby("theme_code")["limit_like_ratio"].transform(cross_z)
        + theme_panel.groupby("theme_code")["amount_z20"].transform(cross_z)
        - theme_panel.groupby("theme_code")["mean_ret_1d"].transform(lambda s: cross_z(s.abs()))
    )
    return theme_panel


def summarize_state(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()
    df = panel.copy()
    df["score_p80"] = df.groupby("trade_date")["heat_score"].transform(lambda s: s.quantile(0.8))
    df["score_p40"] = df.groupby("trade_date")["heat_score"].transform(lambda s: s.quantile(0.4))
    df["state"] = np.select(
        [df["heat_score"] >= df["score_p80"], df["heat_score"] >= df["score_p40"]],
        ["diffusion", "ignition"],
        default="retreat",
    )
    # Use intra-day dispersion proxy from return volatility rather than an explicit field.
    df["dispersion"] = df.groupby("trade_date")["mean_ret_1d"].transform(lambda s: s.rank(pct=True))
    df.loc[(df["heat_score"] >= df["score_p80"]) & (df["dispersion"] >= 0.8), "state"] = "climax"
    return (
        df.groupby(["state", "theme_name"], dropna=False)
        .agg(
            days=("trade_date", "nunique"),
            mean_excess_ret_3d=("excess_ret_3d", "mean"),
            mean_excess_ret_5d=("excess_ret_5d", "mean"),
            mean_up_ratio=("up_ratio", "mean"),
            mean_limit_like=("limit_like_ratio", "mean"),
            mean_dispersion=("dispersion", "mean"),
            mean_heat_score=("heat_score", "mean"),
        )
        .reset_index()
        .sort_values(["state", "mean_excess_ret_3d"], ascending=[True, False])
    )


def theme_ic_board(theme_panel: pd.DataFrame) -> pd.DataFrame:
    if theme_panel.empty:
        return pd.DataFrame()
    records = []
    for factor in ["heat_score", "up_ratio", "strong_ratio", "limit_like_ratio", "amount_z20", "excess_ret_3d"]:
        for horizon, ret_col in [(3, "fwd_ret_3d"), (5, "fwd_ret_5d")]:
            ic = daily_ic(theme_panel.rename(columns={ret_col: f"target_{horizon}"}), factor, f"target_{horizon}")
            if ic.empty:
                continue
            records.append(
                {
                    "factor": factor,
                    "horizon": horizon,
                    "n_days": int(ic.count()),
                    "mean_rank_ic": float(ic.mean()),
                    "ic_std": float(ic.std(ddof=0)),
                    "ic_ir": float(ic.mean() / ic.std(ddof=0) * math.sqrt(252)) if ic.std(ddof=0) else None,
                    "pos_rate": float((ic > 0).mean()),
                }
            )
    return pd.DataFrame(records)


def year_breakdown(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()
    df = panel.copy()
    df["year"] = df["trade_date"].dt.year
    df["score_p80"] = df.groupby("trade_date")["heat_score"].transform(lambda s: s.quantile(0.8))
    df["score_p40"] = df.groupby("trade_date")["heat_score"].transform(lambda s: s.quantile(0.4))
    df["state"] = np.select(
        [df["heat_score"] >= df["score_p80"], df["heat_score"] >= df["score_p40"]],
        ["diffusion", "ignition"],
        default="retreat",
    )
    df["dispersion"] = df.groupby("trade_date")["mean_ret_1d"].transform(lambda s: s.rank(pct=True))
    df.loc[(df["heat_score"] >= df["score_p80"]) & (df["dispersion"] >= 0.8), "state"] = "climax"
    return (
        df.groupby(["year", "state"])
        .agg(
            days=("trade_date", "nunique"),
            mean_excess_ret_3d=("excess_ret_3d", "mean"),
            mean_excess_ret_5d=("excess_ret_5d", "mean"),
            mean_up_ratio=("up_ratio", "mean"),
            mean_limit_like=("limit_like_ratio", "mean"),
            mean_dispersion=("dispersion", "mean"),
        )
        .reset_index()
        .sort_values(["year", "state"])
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    universe = load_universe()
    stock = load_stock_panel(universe)
    industry = load_industry_map()
    limits = load_limits(universe)
    mf = load_moneyflow(universe)
    theme, member = load_ths_theme()

    stock = stock.merge(industry, on="stock_code", how="left")
    if not limits.empty:
        stock = stock.merge(limits, on=["stock_code", "trade_date"], how="left")
        stock["is_limit_up"] = stock["close"] >= stock["up_limit"] * 0.999
        stock["is_limit_down"] = stock["close"] <= stock["down_limit"] * 1.001
    else:
        stock["is_limit_up"] = False
        stock["is_limit_down"] = False
    if not mf.empty:
        stock = stock.merge(mf, on=["stock_code", "trade_date"], how="left")
        stock["mf_ratio"] = stock["net_mf_amount"] / stock["amount"].replace(0, np.nan)

    panel = build_theme_panel(stock, member, theme)
    if panel.empty:
        raise RuntimeError("THS theme panel is empty; check source coverage")

    state = summarize_state(panel)
    ic_board = theme_ic_board(panel)
    yearly = year_breakdown(panel)

    # compact top themes by mean heat score and positive excess
    top_theme = (
        panel.groupby("theme_name")
        .agg(
            days=("trade_date", "nunique"),
            mean_heat=("heat_score", "mean"),
            mean_excess_3d=("excess_ret_3d", "mean"),
            mean_excess_5d=("excess_ret_5d", "mean"),
            mean_up_ratio=("up_ratio", "mean"),
            mean_limit_like=("limit_like_ratio", "mean"),
            mean_amount=("amount", "mean"),
        )
        .reset_index()
        .sort_values(["mean_heat", "mean_excess_3d"], ascending=False)
    )

    source_report = pd.DataFrame(
        [
            summarize_source(stock, "stock_panel"),
            summarize_source(industry, "industry_map", date_col="stock_code"),
            summarize_source(limits, "stk_limit"),
            summarize_source(mf, "moneyflow"),
            summarize_source(theme, "ths_theme"),
            summarize_source(member, "ths_member", date_col="in_date"),
        ]
    )

    stock.to_csv(OUT / "stock_panel_snapshot.csv", index=False)
    panel.to_csv(OUT / "theme_panel_daily.csv", index=False)
    state.to_csv(OUT / "theme_state_report.csv", index=False)
    ic_board.to_csv(OUT / "theme_ic_board.csv", index=False)
    yearly.to_csv(OUT / "theme_year_report.csv", index=False)
    top_theme.head(80).to_csv(OUT / "top_theme_report.csv", index=False)
    source_report.to_csv(OUT / "data_source_report.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "stock_rows": int(len(stock)),
                "theme_rows": int(len(panel)),
                "theme_names": int(panel["theme_name"].nunique()),
                "state_rows": int(len(state)),
                "ic_rows": int(len(ic_board)),
                "top_theme_rows": int(len(top_theme)),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(source_report.to_string(index=False))
    print("\n=== Theme IC board ===")
    if not ic_board.empty:
        print(ic_board.sort_values(["horizon", "mean_rank_ic"], ascending=[True, False]).head(20).to_string(index=False))
    print("\n=== State report ===")
    print(state.head(20).to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
