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
    pit_industry_path = DATA / "industry_pit" / "sw2021_membership_daily.parquet"
    stocks_dir = DATA / "stocks"
    daily_basic_dir = DATA / "tushare" / "daily_basic"
    moneyflow_dir = DATA / "tushare" / "moneyflow"
    stk_limit_dir = DATA / "tushare" / "stk_limit"
    lhb_path = DATA / "tushare" / "lhb_detail" / "lhb_detail_full.parquet"
    hsgt_top10_dir = DATA / "tushare" / "hsgt_top10"
    ths_index_dir = DATA / "tushare" / "ths_index"
    ths_member_dir = DATA / "tushare" / "ths_member"
    margin_detail_dir = DATA / "tushare" / "margin_detail"
    forecast_dir = DATA / "tushare" / "forecast"
    express_dir = DATA / "tushare" / "express"
    fina_indicator_dir = DATA / "tushare" / "fina_indicator"
    block_trade_dir = DATA / "tushare" / "block_trade"
    keyword_dir = DATA / "tushare" / "keyword"
    top10_holders_dir = DATA / "tushare" / "top10_holders"
    top10_floatholders_dir = DATA / "tushare" / "top10_floatholders"
    holdernumber_dir = DATA / "tushare" / "stk_holdernumber"
    repurchase_dir = DATA / "tushare" / "repurchase"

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

    pit_industry = _read_parquet(pit_industry_path)
    if not pit_industry.empty and "trade_date" in pit_industry.columns:
        pit_industry["trade_date"] = pd.to_datetime(pit_industry["trade_date"], errors="coerce")
    pit_industry_check = _summarize_df(
        "pit_industry_map",
        pit_industry_path,
        pit_industry,
        ["trade_date", "stock_code", "industry"],
        "Primary source for time-aware industry diffusion and intra-industry selection.",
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

    ths_index_files = sorted(ths_index_dir.glob("*.parquet"))
    ths_index_sample = _read_parquet(ths_index_files[0]) if ths_index_files else pd.DataFrame()
    ths_index_check = _summarize_df(
        "ths_index_sample",
        ths_index_files[0] if ths_index_files else ths_index_dir,
        ths_index_sample,
        ["index_code", "name", "count", "list_date"],
        "Topic-level breadth and candidate-universe supplement.",
    )

    ths_member_files = sorted(ths_member_dir.glob("*.parquet"))
    ths_member_sample = _read_parquet(ths_member_files[0]) if ths_member_files else pd.DataFrame()
    ths_member_check = _summarize_df(
        "ths_member_sample",
        ths_member_files[0] if ths_member_files else ths_member_dir,
        ths_member_sample,
        ["index_code", "stock_code", "in_date", "out_date"],
        "Theme membership / tradable basket layer.",
    )

    margin_files = sorted(margin_detail_dir.glob("*.parquet"))
    margin_sample = _read_parquet(margin_files[0]) if margin_files else pd.DataFrame()
    margin_check = _summarize_df(
        "margin_detail_sample",
        margin_files[0] if margin_files else margin_detail_dir,
        margin_sample,
        ["trade_date", "stock_code", "rzye", "rzmre"],
        "Leverage participation / crowdedness confirmation.",
    )

    forecast_files = sorted(forecast_dir.glob("*.parquet"))
    forecast_sample = _read_parquet(forecast_files[0]) if forecast_files else pd.DataFrame()
    forecast_check = _summarize_df(
        "forecast_sample",
        forecast_files[0] if forecast_files else forecast_dir,
        forecast_sample,
        ["end_date", "ann_date", "net_profit_min", "net_profit_max"],
        "Pre-announcement earnings confirmation.",
    )

    express_files = sorted(express_dir.glob("*.parquet"))
    express_sample = _read_parquet(express_files[0]) if express_files else pd.DataFrame()
    express_check = _summarize_df(
        "express_sample",
        express_files[0] if express_files else express_dir,
        express_sample,
        ["end_date", "ann_date", "revenue", "total_assets"],
        "Fast earnings follow-through confirmation.",
    )

    fina_files = sorted(fina_indicator_dir.glob("*.parquet"))
    fina_sample = _read_parquet(fina_files[0]) if fina_files else pd.DataFrame()
    fina_check = _summarize_df(
        "fina_indicator_sample",
        fina_files[0] if fina_files else fina_indicator_dir,
        fina_sample,
        ["pub_date", "stat_date", "roe", "debt_to_assets"],
        "Quality and leverage filter for hot sectors.",
    )

    block_files = sorted(block_trade_dir.glob("*.parquet"))
    block_sample = _read_parquet(block_files[0]) if block_files else pd.DataFrame()
    block_check = _summarize_df(
        "block_trade_sample",
        block_files[0] if block_files else block_trade_dir,
        block_sample,
        ["trade_date", "stock_code", "price", "amount"],
        "Institutional exchange hint / low-frequency confirmation.",
    )

    keyword_files = sorted(keyword_dir.glob("*.parquet"))
    keyword_sample = _read_parquet(keyword_files[0]) if keyword_files else pd.DataFrame()
    keyword_check = _summarize_df(
        "keyword_sample",
        keyword_files[0] if keyword_files else keyword_dir,
        keyword_sample,
        ["发布时间", "stock_code", "新闻标题"],
        "Sparse sentiment overlay.",
    )

    top10_files = sorted(top10_holders_dir.glob("*.parquet"))
    top10_sample = _read_parquet(top10_files[0]) if top10_files else pd.DataFrame()
    if not top10_sample.empty and "end_date" in top10_sample.columns:
        top10_sample["end_date"] = pd.to_datetime(top10_sample["end_date"], errors="coerce")
    top10_check = _summarize_df(
        "top10_holders_sample",
        top10_files[0] if top10_files else top10_holders_dir,
        top10_sample,
        ["stock_code", "end_date", "holder_name", "hold_ratio"],
        "Quarterly ownership concentration / crowding confirmation.",
    )

    top10_float_files = sorted(top10_floatholders_dir.glob("*.parquet"))
    top10_float_sample = _read_parquet(top10_float_files[0]) if top10_float_files else pd.DataFrame()
    if not top10_float_sample.empty and "end_date" in top10_float_sample.columns:
        top10_float_sample["end_date"] = pd.to_datetime(top10_float_sample["end_date"], errors="coerce")
    top10_float_check = _summarize_df(
        "top10_floatholders_sample",
        top10_float_files[0] if top10_float_files else top10_floatholders_dir,
        top10_float_sample,
        ["stock_code", "end_date", "holder_name", "hold_ratio"],
        "Float-holder concentration / tradable crowding confirmation.",
    )

    holdernumber_files = sorted(holdernumber_dir.glob("*.parquet"))
    holdernumber_sample = _read_parquet(holdernumber_files[0]) if holdernumber_files else pd.DataFrame()
    if not holdernumber_sample.empty and "trade_date" in holdernumber_sample.columns:
        holdernumber_sample["trade_date"] = pd.to_datetime(holdernumber_sample["trade_date"], errors="coerce")
    holdernumber_check = _summarize_df(
        "stk_holdernumber_sample",
        holdernumber_files[0] if holdernumber_files else holdernumber_dir,
        holdernumber_sample,
        ["stock_code", "trade_date"],
        "Holder count trend can act as slow confirmation / warning signal.",
    )

    repurchase_files = sorted(repurchase_dir.glob("*.parquet"))
    repurchase_sample = _read_parquet(repurchase_files[0]) if repurchase_files else pd.DataFrame()
    repurchase_check = _summarize_df(
        "repurchase_sample",
        repurchase_files[0] if repurchase_files else repurchase_dir,
        repurchase_sample,
        ["stock_code"],
        "Static buyback universe flag; better as a prior than a timing signal.",
    )

    checks = [
        industry_check,
        pit_industry_check,
        stock_check,
        daily_basic_check,
        moneyflow_check,
        limit_check,
        lhb_check,
        hsgt_check,
        ths_index_check,
        ths_member_check,
        margin_check,
        forecast_check,
        express_check,
        fina_check,
        block_check,
        keyword_check,
        top10_check,
        top10_float_check,
        holdernumber_check,
        repurchase_check,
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
