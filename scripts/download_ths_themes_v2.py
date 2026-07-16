#!/usr/bin/env python3
"""
Download THS theme member data for all themes.
Fixed version: handles actual API columns (ts_code, con_code, con_name).
"""
import logging, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import tushare as ts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_ths")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tushare"
THS_MEMBER_DIR = DATA / "ths_member"
THS_MEMBER_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORKERS = 4
RATE_LIMIT_S = 0.35

pro = ts.pro_api()
_api_lock = threading.Lock()
_last_call = 0.0
_stats_lock = threading.Lock()
_stats = {"ok": 0, "skip": 0, "fail": 0, "rows": 0}

def api_call(func, *args, **kwargs):
    global _last_call
    with _api_lock:
        elapsed = time.time() - _last_call
        if elapsed < RATE_LIMIT_S:
            time.sleep(RATE_LIMIT_S - elapsed)
        result = func(*args, **kwargs)
        _last_call = time.time()
    return result

def to_stock_code(code: str) -> str:
    code = str(code).strip()
    if "." in code and code[-2:].upper() in {"SH", "SZ", "BJ"}:
        body, suffix = code.split(".", 1)
        return f"{suffix.lower()}.{body.zfill(6)}"
    return ""

def download_theme(index_code: str, theme_name: str):
    if index_code.startswith("700"):
        with _stats_lock: _stats["skip"] += 1
        return 0
    member_file = THS_MEMBER_DIR / f"{index_code}.parquet"
    if member_file.exists():
        with _stats_lock: _stats["skip"] += 1
        return 0
    try:
        df = api_call(pro.ths_member, ts_code=index_code)
        if df is None or df.empty:
            with _stats_lock: _stats["skip"] += 1
            return 0
        # Transform columns: con_code → stock_code, ts_code → index_code
        df = df.copy()
        df["index_code"] = index_code
        df["stock_code"] = df["con_code"].apply(to_stock_code)
        df["in_date"] = None
        df["out_date"] = None
        # Keep only needed columns
        out = df[["index_code", "stock_code"]].dropna(subset=["stock_code"])
        out.to_parquet(member_file)
        with _stats_lock:
            _stats["ok"] += 1
            _stats["rows"] += len(out)
        if (_stats["ok"] + _stats["skip"] + _stats["fail"]) % 100 == 0:
            total = _stats["ok"] + _stats["skip"] + _stats["fail"]
            logger.info(f"Progress: {total} themes, ok={_stats['ok']} skip={_stats['skip']} fail={_stats['fail']} rows={_stats['rows']}")
        return len(out)
    except Exception as e:
        with _stats_lock: _stats["fail"] += 1
        if _stats["fail"] <= 10:
            logger.warning(f"  {index_code} ({theme_name}): {e}")
        return 0

def main():
    logger.info("=" * 60)
    logger.info("THS Theme Member Download v2")
    logger.info("=" * 60)
    
    index_file = DATA / "ths_index" / "static.parquet"
    indices = pd.read_parquet(index_file)
    logger.info(f"Loaded {len(indices)} theme indexes")
    
    to_download = [(r["index_code"], r.get("name", "")) for _, r in indices.iterrows()]
    # Exclude already downloaded
    existing = set()
    for f in THS_MEMBER_DIR.glob("*.parquet"):
        if f.name != "static.parquet":
            existing.add(f.stem)
    to_download = [(c, n) for c, n in to_download if c not in existing]
    
    logger.info(f"Need to download: {len(to_download)} themes ({len(existing)} already have data)")
    logger.info(f"Starting with {MAX_WORKERS} workers...")
    
    start = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(download_theme, c, n): c for c, n in to_download}
        for f in as_completed(futures):
            try: f.result()
            except: pass
    
    elapsed = time.time() - start
    logger.info(f"\nDone in {elapsed:.0f}s")
    logger.info(f"ok={_stats['ok']} skip={_stats['skip']} fail={_stats['fail']} rows={_stats['rows']}")
    
    # Build aggregated static
    logger.info("Building aggregated ths_member/static.parquet...")
    all_members = []
    for f in sorted(THS_MEMBER_DIR.glob("*.parquet")):
        if f.name == "static.parquet": continue
        try: all_members.append(pd.read_parquet(f))
        except: pass
    if all_members:
        static = pd.concat(all_members, ignore_index=True)
        static.to_parquet(THS_MEMBER_DIR / "static.parquet")
        logger.info(f"Written: {len(static)} rows, {static['index_code'].nunique()} themes, {static['stock_code'].nunique()} stocks")
    logger.info("Done")

if __name__ == "__main__":
    main()
