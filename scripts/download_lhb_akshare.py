#!/usr/bin/env python3
"""Download LHB (龙虎榜) daily detail data via AKShare.

AKShare's stock_lhb_detail_em(start_date, end_date) returns daily
LHB (龙虎榜) detail with columns:
  代码, 名称, 上榜日, 收盘价, 涨跌幅, 龙虎榜净买额, 龙虎榜买入额,
  龙虎榜卖出额, 龙虎榜成交额, 市场总成交额, 净买额占总成交比,
  成交额占总成交比, 换手率, 流通市值, 上榜原因, 上榜后1日/2日/5日/10日

Saves to:
  data/tushare/lhb_detail/lhb_detail_YYYY.parquet  (per year, append mode)
  data/tushare/lhb_detail/lhb_detail_full.parquet  (merged full dump)
"""

import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_lhb")

# Date range: 2016-01 to 2026-06
START_YEAR = 2016
END_YM = "2026-06"
DELAY = 0.5  # seconds between requests (be respectful to free API)


def download_lhb_monthly():
    """Download LHB detail data month by month."""
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "lhb_detail"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    total_rows = 0

    for y in range(START_YEAR, 2027):
        for m in range(1, 13):
            ym = f"{y}{m:02d}"
            if ym > END_YM.replace("-", ""):
                break

            # Month start/end
            start = f"{y}{m:02d}01"
            if m == 12:
                end = f"{y+1}0101"
            else:
                end_d = datetime(y, m + 1, 1) - timedelta(days=1)
                end = end_d.strftime("%Y%m%d")

            # Check yearly cache first
            year_path = cache_dir / f"lhb_detail_{y}.parquet"
            if year_path.exists():
                existing = pd.read_parquet(year_path)
                # Check if this month is already covered
                if not existing.empty:
                    existing_dates = pd.to_datetime(existing["上榜日"])
                    month_str = f"{y}-{m:02d}"
                    month_exists = (existing_dates.dt.strftime("%Y-%m") == month_str).any()
                    if month_exists:
                        logger.info(f"LHB {ym}: already cached ({len(existing[existing_dates.dt.strftime('%Y-%m') == month_str])} rows)")
                        continue

            try:
                import akshare as ak
                df = ak.stock_lhb_detail_em(start_date=start, end_date=end)
                if df is not None and not df.empty:
                    df["下载批次月"] = ym
                    all_dfs.append(df)
                    total_rows += len(df)
                    logger.info(f"LHB {ym}: {len(df)} rows")
                else:
                    logger.info(f"LHB {ym}: empty")
                time.sleep(DELAY)
            except Exception as e:
                logger.warning(f"LHB {ym} error: {e}")
                time.sleep(2)

    if not all_dfs:
        logger.warning("No new LHB data downloaded.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["上榜日"] = pd.to_datetime(combined["上榜日"])

    # Append to yearly parquets
    for y in combined["上榜日"].dt.year.unique():
        year_mask = combined["上榜日"].dt.year == y
        year_df = combined[year_mask].copy()
        year_path = cache_dir / f"lhb_detail_{y}.parquet"

        if year_path.exists():
            existing = pd.read_parquet(year_path)
            merged = pd.concat([existing, year_df], ignore_index=True).drop_duplicates(
                subset=["代码", "上榜日"], keep="last"
            ).sort_values("上榜日")
            merged.to_parquet(year_path, index=False)
            logger.info(f"Appended to {year_path.name}: {len(merged)} rows")
        else:
            year_df = year_df.sort_values("上榜日")
            year_df.to_parquet(year_path, index=False)
            logger.info(f"Created {year_path.name}: {len(year_df)} rows")

    # Update full dump
    logger.info("Rebuilding full dump...")
    full_dfs = []
    for y in range(START_YEAR, 2027):
        year_path = cache_dir / f"lhb_detail_{y}.parquet"
        if year_path.exists():
            full_dfs.append(pd.read_parquet(year_path))
    if full_dfs:
        full = pd.concat(full_dfs, ignore_index=True).drop_duplicates(
            subset=["代码", "上榜日"], keep="last"
        ).sort_values("上榜日")
        full_path = cache_dir / "lhb_detail_full.parquet"
        full.to_parquet(full_path, index=False)
        logger.info(f"Full dump: {len(full)} rows -> {full_path}")


def download_lhb_statistics():
    """Download LHB aggregated statistics for 近一月/近三月/近六月/近一年."""
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "lhb_stat"
    cache_dir.mkdir(parents=True, exist_ok=True)

    import akshare as ak

    periods = {"近一月": "01", "近三月": "02", "近六月": "03", "近一年": "04"}
    for label, _ in periods.items():
        path = cache_dir / f"lhb_stat_{label}.parquet"
        if path.exists():
            logger.info(f"LHB stat {label}: already cached")
            continue
        try:
            df = ak.stock_lhb_stock_statistic_em(symbol=label)
            if df is not None and not df.empty:
                df.to_parquet(path, index=False)
                logger.info(f"LHB stat {label}: {len(df)} stocks -> {path}")
            time.sleep(DELAY)
        except Exception as e:
            logger.warning(f"LHB stat {label} error: {e}")


if __name__ == "__main__":
    logger.info("=" * 50)
    logger.info("Starting LHB daily detail download...")
    download_lhb_monthly()
    logger.info("Starting LHB statistics download...")
    download_lhb_statistics()
    logger.info("Done!")
    print(f"\nCache directories:")
    print(f"  {PROJECT_ROOT / 'data' / 'tushare' / 'lhb_detail' / 'lhb_detail_full.parquet'}")
    print(f"  {PROJECT_ROOT / 'data' / 'tushare' / 'lhb_stat' / 'lhb_stat_近一月.parquet'}")
