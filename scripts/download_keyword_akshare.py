#!/usr/bin/env python3
"""Download keyword/news data via AKShare.

Data sources:
  - stock_news_em(symbol)    — 东方财富个股新闻 (last N articles per stock)
  - news_cctv()              — CCTV新闻
  - news_economic_baidu()    — 百度经济新闻

Saves to:
  data/tushare/keyword/news_all.parquet
  data/tushare/keyword/news_cctv.parquet
  data/tushare/keyword/news_economic_baidu.parquet
"""

import logging
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_kw")

OUT_DIR = PROJECT_ROOT / "data" / "tushare" / "keyword"
DELAY = 0.2

# Core stock universe to fetch news for
TARGET_STOCKS = [
    "000001", "000002", "000333", "000651", "000858",
    "002415", "002475", "002714", "300059", "300124",
    "300274", "300308", "300750", "300760", "600000",
    "600036", "600276", "600309", "600406", "600436",
    "600519", "600585", "600690", "600809", "600887",
    "600900", "600941", "601012", "601088", "601127",
    "601166", "601288", "601318", "601328", "601398",
    "601628", "601728", "601857", "601899", "601919",
    "603259", "603288", "603501",
    # CSI500 common stocks
    "002001", "002008", "002049", "002056", "002129",
    "002152", "002179", "002230", "002236", "002241",
    "002271", "002340", "002352", "002371", "002410",
    "002459", "002460", "002463", "002466", "002493",
    "002555", "002601", "002607", "002647", "002709",
    "002714", "002738", "002756", "002812", "002821",
    "002850", "002916", "002920", "002925", "002938",
    "300003", "300014", "300015", "300033", "300037",
]


def download_stock_news():
    """Download news for each target stock."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import akshare as ak

    all_news = []
    failed = 0

    for i, code in enumerate(TARGET_STOCKS):
        path = OUT_DIR / f"news_{code}.parquet"
        if path.exists():
            existing = pd.read_parquet(path)
            logger.info(f"  [{i+1}/{len(TARGET_STOCKS)}] {code}: cached ({len(existing)} articles)")
            all_news.append(existing)
            continue

        try:
            df = ak.stock_news_em(symbol=code)
            if df is not None and not df.empty:
                df["stock_code"] = code
                df.to_parquet(path, index=False)
                all_news.append(df)
                logger.info(f"  [{i+1}/{len(TARGET_STOCKS)}] {code}: {len(df)} articles")
            else:
                logger.info(f"  [{i+1}/{len(TARGET_STOCKS)}] {code}: empty")
            time.sleep(DELAY)
        except Exception as e:
            logger.warning(f"  [{i+1}/{len(TARGET_STOCKS)}] {code}: error - {e}")
            failed += 1
            time.sleep(1)

    if not all_news:
        logger.warning("No news data downloaded.")
        return

    merged = pd.concat(all_news, ignore_index=True)
    merged_path = OUT_DIR / "news_all.parquet"
    merged.to_parquet(merged_path, index=False)
    logger.info(f"All news saved: {len(merged)} articles -> {merged_path}")
    if failed:
        logger.warning(f"{failed}/{len(TARGET_STOCKS)} stocks failed")


def download_aggregate_news():
    """Download aggregate news data (CCTV, Baidu)."""
    import akshare as ak

    # CCTV news
    cctv_path = OUT_DIR / "news_cctv.parquet"
    if not cctv_path.exists():
        try:
            df = ak.news_cctv()
            if df is not None and not df.empty:
                df.to_parquet(cctv_path, index=False)
                logger.info(f"CCTV news: {len(df)} articles")
            time.sleep(DELAY)
        except Exception as e:
            logger.warning(f"CCTV news error: {e}")

    # Baidu economic news
    baidu_path = OUT_DIR / "news_economic_baidu.parquet"
    if not baidu_path.exists():
        try:
            df = ak.news_economic_baidu()
            if df is not None and not df.empty:
                df.to_parquet(baidu_path, index=False)
                logger.info(f"Baidu econ news: {len(df)} articles")
            time.sleep(DELAY)
        except Exception as e:
            logger.warning(f"Baidu econ news error: {e}")


if __name__ == "__main__":
    logger.info("=" * 50)
    logger.info("Keyword/News Data Download")
    logger.info("=" * 50)

    logger.info("[1/2] Downloading stock-specific news...")
    download_stock_news()

    logger.info("[2/2] Downloading aggregate news...")
    download_aggregate_news()

    logger.info("Done!")
    for p in sorted(OUT_DIR.glob("*.parquet")):
        sz = p.stat().st_size / 1024
        logger.info(f"  {p.name} ({sz:.0f} KB)")
