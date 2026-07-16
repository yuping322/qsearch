#!/usr/bin/env python3
"""
Download THS (同花顺) theme member data for all 1725+ themes.

Problem:
  data/tushare/ths_index/static.parquet has 1725 theme index records
  data/tushare/ths_member/static.parquet has only 2 broad-market indexes
  (同花顺全A) instead of 1725 individual theme memberships

Fix:
  Read all 1725 index codes from ths_index, call ths_member for each,
  aggregate into a per-theme parquet file.

Tushare API: ths_member
  Parameters: index_code, (optional) ts_code, (optional) date
  Frequency: ~200 req/min limit per endpoint

Strategy:
  Batch code walk: request 100-200 consecutive days of changes
  per call, so each theme takes ~2-3 calls.
  Rate limit: 0.35s between calls → ~170 req/min safe.

Output:
  data/tushare/ths_member/    per-theme PIT member parquets
  data/tushare/ths_member/static.parquet   (replaced — full membership)

Usage:
  screen -dmS ths_download .venv/bin/python scripts/download_ths_themes.py

Estimated time:
  1725 themes × 3 calls × 0.35s = ~30 minutes (serial)
  With threading: ~10-15 minutes
"""

import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import tushare as ts
pro = ts.pro_api()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Setup minimal logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("dl_ths")

DATA = PROJECT_ROOT / "data" / "tushare"
THS_INDEX_DIR = DATA / "ths_index"
THS_MEMBER_DIR = DATA / "ths_member"
THS_MEMBER_DIR.mkdir(parents=True, exist_ok=True)

RATE_LIMIT_S = 0.35  # seconds between calls (~171 req/min)
MAX_WORKERS = 1  # parallel threads

_lock = threading.Lock()
_stats = {"total": 0, "ok": 0, "skip": 0, "failed": 0, "rows": 0}


def api_call_delayed(api_func, *args, **kwargs):
    """Rate-limited Tushare API call."""
    time.sleep(RATE_LIMIT_S)
    return api_func(*args, **kwargs)


def download_theme(index_code: str, theme_name: str, existing_codes: set) -> int:
    """Download member data for one THS theme. Returns row count."""

    # Skip broad-market indexes (these are not real themes)
    if index_code.startswith("700"):
        with _lock:
            _stats["skip"] += 1
        return 0

    # Check if already downloaded
    member_file = THS_MEMBER_DIR / f"{index_code}.parquet"
    if member_file.exists() and index_code in existing_codes:
        with _lock:
            _stats["skip"] += 1
        return 0

    try:
        # ths_member: returns stock_code, in_date, out_date, index_code
        df = api_call_delayed(pro.ths_member, index_code=index_code)
        if df is None or df.empty:
            with _lock:
                _stats["skip"] += 1
            return 0

        rows = len(df)
        df["index_code"] = index_code
        df.to_parquet(member_file)
        
        with _lock:
            _stats["ok"] += 1
            _stats["rows"] += rows
            _stats["total"] += 1
        
        if _stats["total"] % 50 == 0:
            logger.info(f"Progress: {_stats['total']} themes, {_stats['rows']} rows, "
                       f"ok={_stats['ok']} skip={_stats['skip']} fail={_stats['failed']}")
        
        return rows
    except Exception as e:
        with _lock:
            _stats["failed"] += 1
            _stats["total"] += 1
        if _stats["failed"] <= 10:
            logger.warning(f"  {index_code} ({theme_name}): {e}")
        return 0


def main():
    logger.info("=" * 60)
    logger.info("THS Theme Member Download")
    logger.info("=" * 60)

    # 1. Load existing index codes
    index_file = THS_INDEX_DIR / "static.parquet"
    if not index_file.exists():
        logger.error(f"ths_index not found: {index_file}. Run ths_index download first.")
        sys.exit(1)

    indices = pd.read_parquet(index_file)
    logger.info(f"Loaded {len(indices)} theme indexes from {index_file}")

    # 2. Get existing member files
    existing_files = list(THS_MEMBER_DIR.glob("*.parquet"))
    existing_codes = set()
    for f in existing_files:
        if f.name != "static.parquet":
            df = pd.read_parquet(f)
            codes = df["index_code"].unique()
            existing_codes.update(codes)

    logger.info(f"Existing member data: {len(existing_codes)} theme codes "
                f"in {len(existing_files)} files")

    # 3. Collect theme codes to download
    to_download = []
    for _, row in indices.iterrows():
        index_code = row.get("index_code", "")
        name = row.get("name", "")
        to_download.append((index_code, name))

    logger.info(f"Need to download: {len(to_download)} themes "
                f"({len([c for c,_ in to_download if c in existing_codes])} already have data)")

    # 4. Download in parallel
    logger.info(f"Starting download with {MAX_WORKERS} workers...")
    start = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_theme, code, name, existing_codes): code
            for code, name in to_download
        }
        for future in as_completed(futures):
            code = futures[future]
            try:
                future.result()
            except Exception as e:
                logger.error(f"Fatal error for {code}: {e}")

    elapsed = time.time() - start
    logger.info(f"\nDownload complete in {elapsed:.0f}s")
    logger.info(f"Stats: total={_stats['total']} ok={_stats['ok']} "
                f"skip={_stats['skip']} failed={_stats['failed']} rows={_stats['rows']}")

    # 5. Build aggregated static.parquet
    logger.info("\nBuilding aggregated ths_member/static.parquet...")
    all_member = []
    for f in sorted(THS_MEMBER_DIR.glob("*.parquet")):
        if f.name == "static.parquet":
            continue
        try:
            df = pd.read_parquet(f)
            all_member.append(df)
        except Exception as e:
            logger.warning(f"  Error reading {f.name}: {e}")

    if all_member:
        static = pd.concat(all_member, ignore_index=True)
        static.to_parquet(THS_MEMBER_DIR / "static.parquet")
        logger.info(f"Written: {len(static)} rows, "
                    f"{static['index_code'].nunique()} unique themes, "
                    f"{static['stock_code'].nunique()} unique stocks")
    else:
        logger.warning("No member data to aggregate")

    logger.info("Done.")


if __name__ == "__main__":
    main()
