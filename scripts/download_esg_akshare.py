#!/usr/bin/env python3
"""Download ESG/MSCI ratings data via AKShare (Sina Finance).

AKShare Sina ESG functions:
  - stock_esg_rate_sina()     — ESG评级 (all stocks, ~232 pages)
  - stock_esg_msci_sina()     — MSCI ESG评级 (~53 pages)
  - stock_esg_hz_sina()       — 华证ESG评级
  - stock_esg_zd_sina()       — 中财绿金ESG
  - stock_esg_rft_sina()      — 润灵环球ESG (returns HK/US mostly)

Note: Sina's SSL endpoint uses LibreSSL-incompatible cipher suites on
macOS. We patch requests to use verify=False to work around this.

Saves to:
  data/tushare/esg/esg_rate_sina.parquet
  data/tushare/esg/esg_msci_sina.parquet
  data/tushare/esg/esg_hz_sina.parquet
"""

import logging
import sys
import time
from pathlib import Path

import pandas as pd

# ── SSL workaround for Sina global.finance.sina.com.cn ────────────
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import requests as _requests
_original_get = _requests.get

def _patched_get(url, **kwargs):
    kwargs["verify"] = False
    kwargs.setdefault("timeout", 60)
    return _original_get(url, **kwargs)

_requests.get = _patched_get

# ──────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_esg")

DELAY = 0.3


def download_esg_rate():
    """Download overall ESG ratings (all stocks)."""
    out_dir = PROJECT_ROOT / "data" / "tushare" / "esg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "esg_rate_sina.parquet"

    if out_path.exists():
        logger.info(f"ESG rate: already cached -> {out_path}")
        return

    import akshare as ak
    try:
        df = ak.stock_esg_rate_sina()
        if df is not None and not df.empty:
            df.to_parquet(out_path, index=False)
            logger.info(f"ESG rate: {len(df)} rows -> {out_path}")
        else:
            logger.warning("ESG rate: empty")
    except Exception as e:
        logger.error(f"ESG rate error: {e}")


def download_esg_msci():
    """Download MSCI ESG ratings."""
    out_dir = PROJECT_ROOT / "data" / "tushare" / "esg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "esg_msci_sina.parquet"

    if out_path.exists():
        logger.info(f"ESG MSCI: already cached -> {out_path}")
        return

    import akshare as ak
    try:
        df = ak.stock_esg_msci_sina()
        if df is not None and not df.empty:
            df.to_parquet(out_path, index=False)
            logger.info(f"ESG MSCI: {len(df)} rows -> {out_path}")
        else:
            logger.warning("ESG MSCI: empty")
    except Exception as e:
        logger.error(f"ESG MSCI error: {e}")


def download_esg_hz():
    """Download 华证 ESG ratings."""
    out_dir = PROJECT_ROOT / "data" / "tushare" / "esg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "esg_hz_sina.parquet"

    if out_path.exists():
        logger.info(f"ESG HZ: already cached -> {out_path}")
        return

    import akshare as ak
    try:
        df = ak.stock_esg_hz_sina()
        if df is not None and not df.empty:
            df.to_parquet(out_path, index=False)
            logger.info(f"ESG HZ: {len(df)} rows -> {out_path}")
        else:
            logger.warning("ESG HZ: empty")
    except Exception as e:
        logger.error(f"ESG HZ error: {e}")


def download_esg_zd():
    """Download 中财绿金ESG ratings."""
    out_dir = PROJECT_ROOT / "data" / "tushare" / "esg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "esg_zd_sina.parquet"

    if out_path.exists():
        logger.info(f"ESG ZD: already cached -> {out_path}")
        return

    import akshare as ak
    try:
        df = ak.stock_esg_zd_sina()
        if df is not None and not df.empty:
            df.to_parquet(out_path, index=False)
            logger.info(f"ESG ZD: {len(df)} rows -> {out_path}")
        else:
            logger.warning("ESG ZD: empty")
    except Exception as e:
        logger.error(f"ESG ZD error: {e}")


if __name__ == "__main__":
    logger.info("=" * 50)
    logger.info("Starting ESG rating download...")
    logger.info("(This may take several minutes due to Sina API pagination)")
    logger.info("")

    logger.info("[1/4] Overall ESG rating (~232 pages)...")
    download_esg_rate()

    logger.info("[2/4] MSCI ESG rating (~53 pages)...")
    download_esg_msci()

    logger.info("[3/4] 华证 ESG rating (~63 pages)...")
    download_esg_hz()

    logger.info("[4/4] 中财绿金 ESG rating...")
    download_esg_zd()

    logger.info("Done!")
    print(f"\nCache directory: {PROJECT_ROOT / 'data' / 'tushare' / 'esg'}")
    for p in sorted((PROJECT_ROOT / 'data' / 'tushare' / 'esg').glob("*.parquet")):
        print(f"  {p.name}")
