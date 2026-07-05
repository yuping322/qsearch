#!/usr/bin/env python3
"""
Concurrent ESG/MSCI data downloader via Sina Finance API.

Problem: Sina CDN has very slow TLS handshake (~23s per request) even with
keep-alive. Solution: parallel connections with ThreadPoolExecutor.

Downloads:
  - Overall ESG ratings (stock_esg_rate_sina, ~232 pages, 8 workers → ~11 min)
  - MSCI ESG ratings  (stock_esg_msci_sina,  ~53 pages, 8 workers →  ~3 min)
  - 华证 ESG ratings  (stock_esg_hz_sina,    ~63 pages, 8 workers →  ~4 min)

Saves to:
  data/tushare/esg/
"""

import concurrent.futures
import logging
import sys
import time
from math import ceil
from pathlib import Path

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_esg_concurrent")

OUT_DIR = PROJECT_ROOT / "data" / "tushare" / "esg"
MAX_WORKERS = 8  # Conservative concurrency to avoid rate limiting
TIMEOUT = 120


def _session():
    s = requests.Session()
    s.verify = False
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
        "Referer": "https://finance.sina.com.cn/",
    })
    return s


# ── 1. Overall ESG Rate (全部ESG评级) ─────────────────────────────

def _parse_rate_stock(stock: dict) -> dict:
    row = {"symbol": stock.get("symbol", ""), "market": stock.get("market", "")}
    row.update(stock.get("esg_info", {}))
    return row


def _fetch_rate_page(session, page: int, num: int) -> list[dict]:
    url = f"https://global.finance.sina.com.cn/api/openapi.php/EsgService.getEsgStocks?page={page}&num={num}"
    r = session.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    stocks = data["result"]["data"]["info"]["stocks"]
    return [_parse_rate_stock(s) for s in stocks]


def download_esg_rate():
    out_path = OUT_DIR / "esg_rate_sina.parquet"
    if out_path.exists():
        logger.info("ESG rate: already cached, skipping")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading ESG rate (overall)...")

    t0 = time.time()
    session = _session()
    # Get total pages
    first_page = _fetch_rate_page(session, 1, 200)
    num = 200
    total = int(first_page[0].get("_total", 0)) if first_page else 0
    # Actually, the total is in the info, not in stocks
    r = session.get(
        "https://global.finance.sina.com.cn/api/openapi.php/EsgService.getEsgStocks?page=1&num=200",
        timeout=TIMEOUT
    )
    total_stocks = int(r.json()["result"]["data"]["info"]["total"])
    total_pages = ceil(total_stocks / 200)
    logger.info(f"  Total: {total_stocks} stocks, {total_pages} pages ({total_pages * MAX_WORKERS ** -1:.0f} rounds with {MAX_WORKERS} workers)")

    # Download all pages concurrently
    all_rows = []
    seen_symbols = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for page in range(1, total_pages + 1):
            fut = executor.submit(_fetch_rate_page, _session(), page, 200)
            futures[fut] = page

        done = 0
        for fut in concurrent.futures.as_completed(futures):
            page = futures[fut]
            try:
                rows = fut.result()
                # Deduplicate by symbol
                new_rows = [r for r in rows if r.get("symbol") not in seen_symbols]
                for r in new_rows:
                    seen_symbols.add(r.get("symbol"))
                all_rows.extend(new_rows)
                done += 1
                pct = done / total_pages * 100
                elapsed = time.time() - t0
                logger.info(f"  ESG rate page {page}/{total_pages} [{pct:.0f}%] - {len(new_rows)} new stocks ({elapsed:.0f}s elapsed)")
            except Exception as e:
                logger.warning(f"  ESG rate page {page} failed: {e}")

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_parquet(out_path, index=False)
        elapsed = time.time() - t0
        logger.info(f"  ESG rate done: {len(df)} unique stocks -> {out_path} ({elapsed:.0f}s)")
    else:
        logger.warning("  ESG rate: no data downloaded")


# ── 2. MSCI ESG Rating ────────────────────────────────────────────

def _fetch_msci_page(session, page: int, num: int) -> list[dict]:
    url = f"https://global.finance.sina.com.cn/api/openapi.php/EsgService.getMsciEsgStocks?p={page}&num={num}"
    r = session.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["result"]["data"]["data"]


def download_esg_msci():
    out_path = OUT_DIR / "esg_msci_sina.parquet"
    if out_path.exists():
        logger.info("ESG MSCI: already cached, skipping")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading ESG MSCI ratings...")

    t0 = time.time()
    session = _session()
    r = session.get(
        "https://global.finance.sina.com.cn/api/openapi.php/EsgService.getMsciEsgStocks?p=1&num=100",
        timeout=TIMEOUT
    )
    total = int(r.json()["result"]["data"]["total"])
    total_pages = ceil(total / 100)
    logger.info(f"  Total: {total} stocks, {total_pages} pages")

    all_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for page in range(1, total_pages + 1):
            fut = executor.submit(_fetch_msci_page, _session(), page, 100)
            futures[fut] = page

        done = 0
        for fut in concurrent.futures.as_completed(futures):
            page = futures[fut]
            try:
                rows = fut.result()
                all_rows.extend(rows)
                done += 1
                elapsed = time.time() - t0
                logger.info(f"  MSCI page {page}/{total_pages} [{done/total_pages*100:.0f}%] - {len(rows)} rows ({elapsed:.0f}s)")
            except Exception as e:
                logger.warning(f"  MSCI page {page} failed: {e}")

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_parquet(out_path, index=False)
        elapsed = time.time() - t0
        logger.info(f"  MSCI done: {len(df)} rows -> {out_path} ({elapsed:.0f}s)")
    else:
        logger.warning("  MSCI: no data downloaded")


# ── 3. 华证 ESG Rating ────────────────────────────────────────────

def _fetch_hz_page(session, page: int, num: int) -> list[dict]:
    """AKShare's stock_esg_hz_sina uses a custom pagination with 6 requests per page."""
    url = f"https://finance.sina.com.cn/esg/api/EsgInfo.getHuazhengEsg?page={page}&num={num}&type=0&sortby=e_score&asc=0"
    r = session.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if data.get("code") == "200000" and "data" in data:
        return data["data"].get("list", [])
    return []


def download_esg_hz():
    out_path = OUT_DIR / "esg_hz_sina.parquet"
    if out_path.exists():
        logger.info("ESG HZ: already cached, skipping")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading 华证 ESG ratings...")

    t0 = time.time()

    # AKShare's hz_sina GET params differ from regular ESG
    # Use akshare directly for this one
    import akshare as ak

    # Patch requests globally for SSL
    _original_get = requests.get
    def _patched_get(url, **kwargs):
        kwargs["verify"] = False
        kwargs.setdefault("timeout", TIMEOUT)
        return _original_get(url, **kwargs)
    requests.get = _patched_get

    try:
        df = ak.stock_esg_hz_sina()
        if df is not None and not df.empty:
            df.to_parquet(out_path, index=False)
            logger.info(f"  华证 ESG: {len(df)} rows -> {out_path} ({time.time() - t0:.0f}s)")
        else:
            logger.warning("  华证 ESG: empty result")
    except Exception as e:
        logger.error(f"  华证 ESG failed: {e}")
    finally:
        requests.get = _original_get


# ── Main ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("ESG/MSCI Concurrent Downloader")
    logger.info("=" * 60)
    logger.info("")

    logger.info("[1/3] Overall ESG ratings...")
    download_esg_rate()

    logger.info("[2/3] MSCI ESG ratings...")
    download_esg_msci()

    logger.info("[3/3] 华证 ESG ratings (via AKShare patch)...")
    download_esg_hz()

    logger.info("")
    logger.info("All done!")
    for p in sorted(OUT_DIR.glob("*.parquet")):
        sz = p.stat().st_size / 1024
        logger.info(f"  {p.name} ({sz:.0f} KB)")
