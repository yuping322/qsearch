"""Audit supplementary data sources for the industry-heat beta+alpha line.

This script does not build the strategy. It inventories the most useful
supplementary sources already present in the repo, and writes a compact
report under output/industry_heat_assets/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "industry_heat_assets"


@dataclass
class SourceSummary:
    source: str
    status: str
    files: int
    rows: int | None
    min_date: str | None
    max_date: str | None
    notes: str


def _date_bounds(df: pd.DataFrame, col: str) -> tuple[str | None, str | None]:
    if col not in df.columns or df.empty:
        return None, None
    s = pd.to_datetime(df[col], errors="coerce")
    s = s.dropna()
    if s.empty:
        return None, None
    return s.min().strftime("%Y-%m-%d"), s.max().strftime("%Y-%m-%d")


def summarize_ths_theme() -> SourceSummary:
    theme_dir = ROOT / "data" / "tushare" / "ths_index"
    member_dir = ROOT / "data" / "tushare" / "ths_member"
    theme_files = list(theme_dir.glob("*.parquet")) if theme_dir.exists() else []
    member_files = list(member_dir.glob("*.parquet")) if member_dir.exists() else []
    rows = 0
    min_date = max_date = None
    notes = []
    for p in theme_files:
        df = pd.read_parquet(p)
        rows += len(df)
        if {"list_date"}.issubset(df.columns):
            d0, d1 = _date_bounds(df, "list_date")
            min_date = d0 if min_date is None else min(min_date, d0)
            max_date = d1 if max_date is None else max(max_date, d1)
    if member_files:
        df = pd.read_parquet(member_files[0])
        if {"in_date", "out_date"}.issubset(df.columns):
            d0, d1 = _date_bounds(df, "in_date")
            notes.append(f"member sample rows={len(df)}")
            if d0:
                min_date = d0 if min_date is None else min(min_date, d0)
            if d1:
                max_date = d1 if max_date is None else max(max_date, d1)
    return SourceSummary(
        source="THS theme/index + member",
        status="good",
        files=len(theme_files) + len(member_files),
        rows=rows if rows else None,
        min_date=min_date,
        max_date=max_date,
        notes="; ".join(notes) if notes else "Use as theme diffusion / sector breadth supplement.",
    )


def summarize_ths_member() -> SourceSummary:
    member_dir = ROOT / "data" / "tushare" / "ths_member"
    files = sorted(member_dir.glob("*.parquet")) if member_dir.exists() else []
    if not files:
        return SourceSummary("THS theme members", "missing", 0, None, None, None, "No THS member files found")
    sample = pd.read_parquet(files[0])
    d0, d1 = _date_bounds(sample, "in_date")
    return SourceSummary(
        source="THS theme members",
        status="good",
        files=len(files),
        rows=None,
        min_date=d0,
        max_date=d1,
        notes="Use as tradable basket membership for theme diffusion.",
    )


def summarize_keyword_news() -> SourceSummary:
    kw_dir = ROOT / "data" / "tushare" / "keyword"
    files = sorted(kw_dir.glob("*.parquet")) if kw_dir.exists() else []
    rows = 0
    min_date = max_date = None
    for p in files:
        df = pd.read_parquet(p)
        rows += len(df)
        d0, d1 = _date_bounds(df, "发布时间")
        if d0:
            min_date = d0 if min_date is None else min(min_date, d0)
        if d1:
            max_date = d1 if max_date is None else max(max_date, d1)
    status = "good" if files else "missing"
    return SourceSummary(
        source="Keyword/news feed",
        status=status,
        files=len(files),
        rows=rows if rows else None,
        min_date=min_date,
        max_date=max_date,
        notes="Use as event/sentiment filter; coverage looks sparse and stock-specific.",
    )


def summarize_hsgt_total() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "hsgt" / "all.parquet"
    if not p.exists():
        return SourceSummary("HSGT north/south", "missing", 0, None, None, None, "No hsgt file found")
    df = pd.read_parquet(p)
    d0, d1 = _date_bounds(df, "trade_date")
    return SourceSummary(
        source="HSGT north/south",
        status="good",
        files=1,
        rows=len(df),
        min_date=d0,
        max_date=d1,
        notes="Good market-level regime gate; north_money can complement industry heat.",
    )


def summarize_hsgt() -> SourceSummary:
    return summarize_hsgt_total()


def summarize_hsgt_top10() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "hsgt_top10" / "all.parquet"
    if not p.exists():
        return SourceSummary("HSGT top10", "missing", 0, None, None, None, "No top10 file found")
    df = pd.read_parquet(p)
    d0, d1 = _date_bounds(df, "trade_date")
    notes = []
    if "net_amount" in df.columns:
        na = int(df["net_amount"].isna().sum())
        notes.append(f"net_amount missing={na}")
    return SourceSummary(
        source="HSGT top10 stock flow",
        status="partial",
        files=1,
        rows=len(df),
        min_date=d0,
        max_date=d1,
        notes="Good for confirming leading names inside a hot sector; values look incomplete (net_amount missing). "
        + "; ".join(notes),
    )


def summarize_lhb_detail() -> SourceSummary:
    lhb_dir = ROOT / "data" / "tushare" / "lhb_detail"
    files = sorted(lhb_dir.glob("*.parquet")) if lhb_dir.exists() else []
    if not files:
        return SourceSummary("LHB detail", "missing", 0, None, None, None, "No LHB detail files found")
    rows = 0
    min_date = max_date = None
    for p in files:
        df = pd.read_parquet(p)
        rows += len(df)
        d0, d1 = _date_bounds(df, "上榜日")
        if d0:
            min_date = d0 if min_date is None else min(min_date, d0)
        if d1:
            max_date = d1 if max_date is None else max(max_date, d1)
    return SourceSummary(
        source="LHB detail",
        status="good",
        files=len(files),
        rows=rows,
        min_date=min_date,
        max_date=max_date,
        notes="Useful as event filter / short-window catalyst overlay.",
    )


def summarize_moneyflow() -> SourceSummary:
    mf_dir = ROOT / "data" / "tushare" / "moneyflow"
    files = sorted(mf_dir.glob("*.parquet")) if mf_dir.exists() else []
    if not files:
        return SourceSummary("Moneyflow", "missing", 0, None, None, None, "No moneyflow files found")
    # inspect a small sample and infer date span from all files cheaply via filenames + one sample
    sample = pd.read_parquet(files[0])
    d0, d1 = _date_bounds(sample, "trade_date")
    notes = [f"sample rows={len(sample)} cols={len(sample.columns)}"]
    return SourceSummary(
        source="Stock moneyflow",
        status="good",
        files=len(files),
        rows=None,
        min_date=d0,
        max_date=d1,
        notes="Best supplementary source for sector-level accumulation / absorption; can be rebuilt into panel.",
    )


def summarize_margin_detail() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "margin_detail"
    files = sorted(p.glob("*.parquet")) if p.exists() else []
    if not files:
        return SourceSummary("Margin detail", "missing", 0, None, None, None, "No margin detail files found")
    sample = pd.read_parquet(files[0])
    d0, d1 = _date_bounds(sample, "trade_date")
    return SourceSummary(
        source="Margin detail",
        status="good",
        files=len(files),
        rows=None,
        min_date=d0,
        max_date=d1,
        notes="Useful for leverage participation and crowdedness confirmation in hot sectors.",
    )


def summarize_block_trade() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "block_trade"
    files = sorted(p.glob("*.parquet")) if p.exists() else []
    if not files:
        return SourceSummary("Block trade", "missing", 0, None, None, None, "No block trade files found")
    df = pd.read_parquet(files[0])
    d0, d1 = _date_bounds(df, "trade_date")
    return SourceSummary(
        source="Block trade",
        status="partial" if len(df) < 100 else "good",
        files=len(files),
        rows=len(df),
        min_date=d0,
        max_date=d1,
        notes="Low-frequency confirmation; can help with institutional exchange checks.",
    )


def summarize_forecast() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "forecast"
    files = sorted(p.glob("*.parquet")) if p.exists() else []
    if not files:
        return SourceSummary("Forecast", "missing", 0, None, None, None, "No forecast files found")
    sample = pd.read_parquet(files[0])
    d0, d1 = _date_bounds(sample, "ann_date")
    return SourceSummary(
        source="Earnings forecast",
        status="good",
        files=len(files),
        rows=None,
        min_date=d0,
        max_date=d1,
        notes="Strong middle-horizon confirmation: preannouncements often validate hot sectors.",
    )


def summarize_express() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "express"
    files = sorted(p.glob("*.parquet")) if p.exists() else []
    if not files:
        return SourceSummary("Express", "missing", 0, None, None, None, "No express files found")
    sample = pd.read_parquet(files[0])
    d0, d1 = _date_bounds(sample, "ann_date")
    return SourceSummary(
        source="Earnings express",
        status="good",
        files=len(files),
        rows=None,
        min_date=d0,
        max_date=d1,
        notes="Useful as follow-up confirmation to forecast and to exclude pure theme pumps.",
    )


def summarize_fina_indicator() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "fina_indicator"
    files = sorted(p.glob("*.parquet")) if p.exists() else []
    if not files:
        return SourceSummary("Fina indicator", "missing", 0, None, None, None, "No fina_indicator files found")
    sample = pd.read_parquet(files[0])
    d0, d1 = _date_bounds(sample, "pub_date")
    return SourceSummary(
        source="Financial indicators",
        status="good",
        files=len(files),
        rows=None,
        min_date=d0,
        max_date=d1,
        notes="Use as quality filter inside strong sectors; helps separate quality from pure momentum.",
    )


def summarize_index_classify() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "index_classify" / "static.parquet"
    if not p.exists():
        return SourceSummary("Index classify", "missing", 0, None, None, None, "No index classify file found")
    df = pd.read_parquet(p)
    return SourceSummary(
        source="Index classify",
        status="good",
        files=1,
        rows=len(df),
        min_date=None,
        max_date=None,
        notes="Structural mapping layer for SW index hierarchy.",
    )


def summarize_index_daily() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "index_daily" / "all.parquet"
    if not p.exists():
        return SourceSummary("Index daily", "missing", 0, None, None, None, "No index daily file found")
    df = pd.read_parquet(p)
    d0, d1 = _date_bounds(df, "trade_date")
    return SourceSummary(
        source="Index daily",
        status="good",
        files=1,
        rows=len(df),
        min_date=d0,
        max_date=d1,
        notes="Use to track sector/index strength at the basket level.",
    )


def summarize_pit_industry_history() -> SourceSummary:
    p = ROOT / "data" / "industry_pit" / "sw2021_membership_daily.parquet"
    if not p.exists():
        return SourceSummary(
            source="PIT SW2021 industry history",
            status="missing",
            files=0,
            rows=None,
            min_date=None,
            max_date=None,
            notes="Key missing source for time-aware industry gating; use download_pit_industry_history.py.",
        )
    df = pd.read_parquet(p)
    d0, d1 = _date_bounds(df, "trade_date")
    return SourceSummary(
        source="PIT SW2021 industry history",
        status="good",
        files=1,
        rows=len(df),
        min_date=d0,
        max_date=d1,
        notes="Preferred industry panel for diffusion and intra-industry alpha; replaces static month snapshot.",
    )


def summarize_index_weight() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "index_weight" / "all.parquet"
    if not p.exists():
        return SourceSummary("Index weight", "missing", 0, None, None, None, "No index weight file found")
    df = pd.read_parquet(p)
    d0, d1 = _date_bounds(df, "trade_date")
    return SourceSummary(
        source="Index weight",
        status="good",
        files=1,
        rows=len(df),
        min_date=d0,
        max_date=d1,
        notes="Use for breadth and leader-confirmation inside hot themes.",
    )


def summarize_holder_concentration() -> SourceSummary:
    dirs = [
        ROOT / "data" / "tushare" / "stk_holdernumber",
        ROOT / "data" / "tushare" / "top10_holders",
        ROOT / "data" / "tushare" / "top10_floatholders",
        ROOT / "data" / "tushare" / "stk_holdertrade",
    ]
    files = sum(len(list(d.glob("*.parquet"))) for d in dirs if d.exists())
    if files == 0:
        return SourceSummary("Holder concentration", "missing", 0, None, None, None, "No holder concentration files found")
    return SourceSummary(
        source="Holder concentration",
        status="good",
        files=files,
        rows=None,
        min_date=None,
        max_date=None,
        notes="Good filter for chips/float concentration inside hot sectors; pairs well with low_turn_strong.",
    )


def summarize_dividend_repurchase_pledge() -> SourceSummary:
    div = ROOT / "data" / "tushare" / "dividend"
    rep = ROOT / "data" / "tushare" / "repurchase"
    pledge = ROOT / "data" / "tushare" / "pledge_detail"
    files = 0
    rows = 0
    min_date = max_date = None
    notes = []
    for label, pth, dcol in [
        ("dividend", div, "ex_date"),
        ("repurchase", rep, None),
        ("pledge", pledge, "ann_date"),
    ]:
        if pth.exists():
            fs = list(pth.glob("*.parquet"))
            files += len(fs)
            if fs:
                df = pd.read_parquet(fs[0])
                rows += len(df)
                if dcol and dcol in df.columns:
                    d0, d1 = _date_bounds(df, dcol)
                    if d0:
                        min_date = d0 if min_date is None else min(min_date, d0)
                    if d1:
                        max_date = d1 if max_date is None else max(max_date, d1)
                notes.append(f"{label} sample_rows={len(df)}")
    if files == 0:
        return SourceSummary("Dividend/repurchase/pledge", "missing", 0, None, None, None, "No dividend/repurchase/pledge files found")
    return SourceSummary(
        source="Dividend / repurchase / pledge",
        status="good",
        files=files,
        rows=rows if rows else None,
        min_date=min_date,
        max_date=max_date,
        notes="Useful as medium-horizon quality / risk filters around hot sectors.",
    )


def summarize_income_cashflow_bs() -> list[SourceSummary]:
    out: list[SourceSummary] = []
    for label, folder, date_col in [
        ("Income statement", ROOT / "data" / "tushare" / "income", "ann_date"),
        ("Cashflow", ROOT / "data" / "tushare" / "cashflow", "ann_date"),
        ("Balance sheet", ROOT / "data" / "tushare" / "balancesheet", "ann_date"),
    ]:
        files = sorted(folder.glob("*.parquet")) if folder.exists() else []
        if not files:
            out.append(SourceSummary(label, "missing", 0, None, None, None, "No files found"))
            continue
        df = pd.read_parquet(files[0])
        d0, d1 = _date_bounds(df, date_col)
        out.append(
            SourceSummary(
                source=label,
                status="good",
                files=len(files),
                rows=None,
                min_date=d0,
                max_date=d1,
                notes="Best used as a medium-horizon quality filter for hot sectors.",
            )
        )
    return out


def summarize_esg_managers_newshare() -> list[SourceSummary]:
    out: list[SourceSummary] = []
    for label, folder, date_col in [
        ("ESG", ROOT / "data" / "tushare" / "esg", "日期"),
        ("Managers", ROOT / "data" / "tushare" / "stk_managers", "ann_date"),
        ("New share", ROOT / "data" / "tushare" / "new_share", "ipo_date"),
    ]:
        if label == "New share":
            p = folder / "all.parquet"
            if not p.exists():
                out.append(SourceSummary(label, "missing", 0, None, None, None, "No files found"))
                continue
            df = pd.read_parquet(p)
            d0, d1 = _date_bounds(df, date_col)
            out.append(SourceSummary(label, "good", 1, len(df), d0, d1, "Useful as IPO exclusion / long-horizon quality filter."))
            continue
        files = sorted(folder.glob("*.parquet")) if folder.exists() else []
        if not files:
            out.append(SourceSummary(label, "missing", 0, None, None, None, "No files found"))
            continue
        df = pd.read_parquet(files[0])
        d0, d1 = _date_bounds(df, date_col)
        out.append(
            SourceSummary(
                source=label,
                status="good",
                files=len(files),
                rows=None,
                min_date=d0,
                max_date=d1,
                notes="Useful as secondary quality/governance filter rather than a direct trading trigger.",
            )
        )
    return out


def summarize_etf_basic() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "etf_basic" / "static.parquet"
    if not p.exists():
        return SourceSummary("ETF basic", "missing", 0, None, None, None, "No ETF basic file found")
    df = pd.read_parquet(p)
    has_index = int(df["index_code"].notna().sum()) if "index_code" in df.columns else 0
    mgrs = int(df["mgr_name"].nunique()) if "mgr_name" in df.columns else 0
    return SourceSummary(
        source="ETF basic",
        status="good",
        files=1,
        rows=len(df),
        min_date=None,
        max_date=None,
        notes=f"Theme/sector ETF carrier layer; index-linked rows={has_index}, managers={mgrs}.",
    )


def summarize_fund_basic() -> SourceSummary:
    p = ROOT / "data" / "tushare" / "fund_basic" / "static.parquet"
    if not p.exists():
        return SourceSummary("Fund basic", "missing", 0, None, None, None, "No fund basic file found")
    df = pd.read_parquet(p)
    fund_types = int(df["fund_type"].nunique()) if "fund_type" in df.columns else 0
    managers = int(df["management"].nunique()) if "management" in df.columns else 0
    return SourceSummary(
        source="Fund basic",
        status="good",
        files=1,
        rows=len(df),
        min_date=None,
        max_date=None,
        notes=f"Research-only auxiliary layer for theme fund style; fund_types={fund_types}, managers={managers}.",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = [
        summarize_pit_industry_history(),
        summarize_etf_basic(),
        summarize_fund_basic(),
        summarize_index_classify(),
        summarize_index_daily(),
        summarize_index_weight(),
        summarize_holder_concentration(),
        summarize_dividend_repurchase_pledge(),
        *summarize_income_cashflow_bs(),
        *summarize_esg_managers_newshare(),
        summarize_margin_detail(),
        summarize_block_trade(),
        summarize_forecast(),
        summarize_express(),
        summarize_fina_indicator(),
        summarize_ths_theme(),
        summarize_ths_member(),
        summarize_keyword_news(),
        summarize_hsgt(),
        summarize_hsgt_top10(),
        summarize_lhb_detail(),
        summarize_moneyflow(),
    ]
    df = pd.DataFrame([asdict(s) for s in summaries])
    df.to_csv(OUT / "industry_heat_supplement_source_audit.csv", index=False)
    (OUT / "industry_heat_supplement_source_audit.json").write_text(
        json.dumps([asdict(s) for s in summaries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
