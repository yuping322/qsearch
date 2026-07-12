#!/usr/bin/env python3
"""Validate assets needed for the industry heat + intra-industry alpha study.

This is a lightweight read-only audit:
- checks presence of the core caches
- measures date coverage and stock coverage
- verifies a few required columns
- writes a compact JSON + CSV gap report under output/industry_heat_assets/
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "industry_heat_assets"


@dataclass(frozen=True)
class AssetCheck:
    source: str
    path: str
    exists: bool
    rows: int
    stocks: int
    start: str | None
    end: str | None
    missing_rate: float | None
    required_cols_ok: bool
    notes: str


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _date_bounds(df: pd.DataFrame, col: str = "trade_date") -> tuple[str | None, str | None]:
    if col not in df.columns or df.empty:
        return None, None
    dates = pd.to_datetime(df[col], errors="coerce")
    if not dates.notna().any():
        return None, None
    return str(dates.min().date()), str(dates.max().date())


def _summarize_df(source: str, path: Path, df: pd.DataFrame, required_cols: list[str], notes: str) -> AssetCheck:
    exists = path.exists()
    if df.empty:
        return AssetCheck(
            source=source,
            path=str(path.relative_to(ROOT)),
            exists=exists,
            rows=0,
            stocks=0,
            start=None,
            end=None,
            missing_rate=None,
            required_cols_ok=False,
            notes=notes,
        )
    stock_col = "stock_code" if "stock_code" in df.columns else "ts_code" if "ts_code" in df.columns else None
    alias_cols = set(df.columns)
    if "turnover_rate" in alias_cols and "turnover_rate_f" not in alias_cols:
        alias_cols.add("turnover_rate_f")
    if stock_col == "ts_code":
        alias_cols.add("stock_code")
    start, end = _date_bounds(df)
    return AssetCheck(
        source=source,
        path=str(path.relative_to(ROOT)),
        exists=exists,
        rows=int(len(df)),
        stocks=int(df[stock_col].nunique()) if stock_col else 0,
        start=start,
        end=end,
        missing_rate=float(df.isna().mean().mean()),
        required_cols_ok=all(c in alias_cols for c in required_cols),
        notes=notes,
    )


def _standardize_lhb(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    rename_map = {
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
        "收盘价": "close",
        "涨跌幅": "pct_chg",
        "市场总成交额": "market_amount",
        "净买额占总成交比": "net_buy_ratio",
        "成交额占总成交比": "amount_ratio",
    }
    df = df.rename(columns=rename_map)
    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    if "raw_code" in df.columns:
        df["stock_code"] = df["raw_code"].astype(str)
    return df


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    industry_path = DATA / "industry" / "industry_2026-06.parquet"
    stocks_dir = DATA / "stocks"
    daily_basic_dir = DATA / "tushare" / "daily_basic"
    moneyflow_dir = DATA / "tushare" / "moneyflow"
    stk_limit_dir = DATA / "tushare" / "stk_limit"
    lhb_path = DATA / "tushare" / "lhb_detail" / "lhb_detail_full.parquet"
    hsgt_top10_dir = DATA / "tushare" / "hsgt_top10"

    # Industry map
    industry = _read_parquet(industry_path)
    if not industry.empty and "industry" not in industry.columns and "industry_l2" in industry.columns:
        industry = industry.rename(columns={"industry_l2": "industry"})
    industry_check = _summarize_df(
        "industry_map",
        industry_path,
        industry,
        ["stock_code", "industry"],
        "Current cache is a static month-level snapshot; PIT industry history is still preferred.",
    )

    # Stocks sample
    stock_files = sorted(stocks_dir.glob("*.parquet"))
    stock_sample = _read_parquet(stock_files[0]) if stock_files else pd.DataFrame()
    if not stock_sample.empty:
        stock_sample["trade_date"] = pd.to_datetime(stock_sample["trade_date"], errors="coerce")
    stock_check = _summarize_df(
        "stocks_sample",
        stock_files[0] if stock_files else stocks_dir,
        stock_sample,
        ["trade_date", "stock_code", "open", "close", "high", "low", "vwap", "amount", "volume"],
        "OHLCV base exists; full coverage should be checked by pool/universe in the next run.",
    )

    # Daily basic sample
    daily_basic_files = sorted(daily_basic_dir.glob("*.parquet"))
    daily_basic_sample = _read_parquet(daily_basic_files[0]) if daily_basic_files else pd.DataFrame()
    if not daily_basic_sample.empty and "trade_date" in daily_basic_sample.columns:
        daily_basic_sample["trade_date"] = pd.to_datetime(daily_basic_sample["trade_date"], errors="coerce")
    daily_basic_check = _summarize_df(
        "daily_basic_sample",
        daily_basic_files[0] if daily_basic_files else daily_basic_dir,
        daily_basic_sample,
        ["trade_date", "stock_code", "total_mv", "circ_mv", "turnover_rate_f", "volume_ratio"],
        "Needed for float_mv/capacity/tradability ranking. Amount/volume live in the price panel.",
    )

    # Moneyflow sample
    moneyflow_files = sorted(moneyflow_dir.glob("*.parquet"))
    moneyflow_sample = _read_parquet(moneyflow_files[0]) if moneyflow_files else pd.DataFrame()
    if not moneyflow_sample.empty and "trade_date" in moneyflow_sample.columns:
        moneyflow_sample["trade_date"] = pd.to_datetime(moneyflow_sample["trade_date"], errors="coerce")
    moneyflow_check = _summarize_df(
        "moneyflow_sample",
        moneyflow_files[0] if moneyflow_files else moneyflow_dir,
        moneyflow_sample,
        ["trade_date", "stock_code", "net_mf_amount", "buy_lg_amount", "sell_lg_amount"],
        "Needed for beta/alpha flow confirmation and divergence repair variants.",
    )

    # Limit sample
    limit_files = sorted(stk_limit_dir.glob("*.parquet"))
    limit_sample = _read_parquet(limit_files[0]) if limit_files else pd.DataFrame()
    if not limit_sample.empty and "trade_date" in limit_sample.columns:
        limit_sample["trade_date"] = pd.to_datetime(limit_sample["trade_date"], errors="coerce")
    limit_check = _summarize_df(
        "stk_limit_sample",
        limit_files[0] if limit_files else stk_limit_dir,
        limit_sample,
        ["trade_date", "stock_code", "up_limit", "down_limit"],
        "Needed for limit ecology and tradability gating.",
    )

    # LHB and HSGT
    lhb = _standardize_lhb(_read_parquet(lhb_path))
    lhb_check = _summarize_df(
        "lhb_detail",
        lhb_path,
        lhb,
        ["trade_date", "stock_code", "lhb_net_buy", "lhb_amount", "lhb_turnover"],
        "Useful for event overlays, not blocking first-round industry heat validation.",
    )

    hsgt_files = sorted(hsgt_top10_dir.glob("*.parquet"))
    hsgt_sample = _read_parquet(hsgt_files[0]) if hsgt_files else pd.DataFrame()
    if not hsgt_sample.empty and "trade_date" in hsgt_sample.columns:
        hsgt_sample["trade_date"] = pd.to_datetime(hsgt_sample["trade_date"], errors="coerce")
    hsgt_check = _summarize_df(
        "hsgt_top10_sample",
        hsgt_files[0] if hsgt_files else hsgt_top10_dir,
        hsgt_sample,
        ["trade_date"],
        "Optional enhancement for northbound confirmation.",
    )

    checks = [
        industry_check,
        stock_check,
        daily_basic_check,
        moneyflow_check,
        limit_check,
        lhb_check,
        hsgt_check,
    ]
    report = pd.DataFrame(asdict(c) for c in checks)
    report.to_csv(OUT / "industry_heat_data_gap_report.csv", index=False)
    (OUT / "industry_heat_data_gap_report.json").write_text(json.dumps([asdict(c) for c in checks], ensure_ascii=False, indent=2), encoding="utf-8")

    print("Industry heat asset validation complete.")
    print(f"output_dir: {OUT.relative_to(ROOT)}")
    print(report[["source", "exists", "rows", "stocks", "start", "end", "required_cols_ok"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
