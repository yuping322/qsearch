#!/usr/bin/env python3
"""Download HSGT (沪深港通) and Repurchase (回购) data via Tushare Pro.

Saves to:
  data/tushare/hsgt_top10/hsgt_top10.parquet
  data/tushare/repurchase/repurchase.parquet
"""

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_hsgt_rep")

TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537")
END_YM = "2026-06"


def download_hsgt(pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "hsgt_top10"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "hsgt_top10.parquet"

    all_dfs = []
    for y in range(2014, 2027):
        for m in range(1, 13):
            ym = f"{y}{m:02d}"
            if ym > END_YM.replace("-", ""):
                break
            start = f"{y}{m:02d}01"
            end_d = (datetime(y, m, 1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)
            end = end_d.strftime("%Y%m%d")
            try:
                df = pro.hsgt_top10(start_date=start, end_date=end, limit=500)
                if df is not None and not df.empty:
                    df["trade_date"] = pd.to_datetime(df["trade_date"])
                    all_dfs.append(df)
                    logger.info(f"HSGT {ym}: {len(df)} rows")
                else:
                    logger.info(f"HSGT {ym}: empty")
                time.sleep(0.35)
            except Exception as e:
                logger.warning(f"HSGT {ym}: {e}")
                time.sleep(1)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True).drop_duplicates()
        combined.to_parquet(cache_path, index=False)
        logger.info(f"HSGT saved: {len(combined)} rows -> {cache_path}")
    else:
        logger.warning("HSGT: no data downloaded")


def download_repurchase(pro):
    cache_dir = PROJECT_ROOT / "data" / "tushare" / "repurchase"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "repurchase.parquet"

    all_dfs = []
    for y in range(2010, 2027):
        for m in range(1, 13):
            ym = f"{y}{m:02d}"
            if ym > END_YM.replace("-", ""):
                break
            start = f"{y}{m:02d}01"
            end_d = (datetime(y, m, 1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)
            end = end_d.strftime("%Y%m%d")
            try:
                df = pro.repurchase(start_date=start, end_date=end, limit=2000)
                if df is not None and not df.empty:
                    df["ann_date"] = pd.to_datetime(df["ann_date"])
                    if "end_date" in df.columns:
                        df["end_date"] = pd.to_datetime(df["end_date"])
                    all_dfs.append(df)
                    logger.info(f"REPUR {ym}: {len(df)} rows")
                else:
                    logger.info(f"REPUR {ym}: empty")
                time.sleep(0.35)
            except Exception as e:
                logger.warning(f"REPUR {ym}: {e}")
                time.sleep(1)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True).drop_duplicates()
        combined.to_parquet(cache_path, index=False)
        logger.info(f"REPUR saved: {len(combined)} rows -> {cache_path}")
    else:
        logger.warning("REPUR: no data downloaded")


if __name__ == "__main__":
    import tushare as ts
    pro = ts.pro_api(token=TUSHARE_TOKEN)
    logger.info("Starting HSGT download...")
    download_hsgt(pro)
    logger.info("Starting Repurchase download...")
    download_repurchase(pro)
    logger.info("Done!")
    print(f"\nCache directories:")
    print(f"  {PROJECT_ROOT / 'data' / 'tushare' / 'hsgt_top10' / 'hsgt_top10.parquet'}")
    print(f"  {PROJECT_ROOT / 'data' / 'tushare' / 'repurchase' / 'repurchase.parquet'}")
