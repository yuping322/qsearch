"""Simple sequential THS theme download - no threading."""
import logging, sys, time
from pathlib import Path
import pandas as pd
import tushare as ts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("ths_dl")

ROOT = Path(__file__).resolve().parent.parent
THS_DIR = ROOT / "data" / "tushare" / "ths_member"
THS_DIR.mkdir(parents=True, exist_ok=True)

pro = ts.pro_api()
_rate_limit = 0.35

def to_stock_code(code):
    code = str(code).strip()
    if "." in code and code[-2:].upper() in {"SH", "SZ", "BJ"}:
        body, suffix = code.split(".", 1)
        return f"{suffix.lower()}.{body.zfill(6)}"
    return ""

# Load index
indices = pd.read_parquet(THS_DIR.parent / "ths_index" / "static.parquet")
themes = [(r["index_code"], r.get("name","")) for _, r in indices.iterrows()]

# Skip broad-market
themes = [(c, n) for c, n in themes if not c.startswith("700")]

# Skip already downloaded
existing = set(f.stem for f in THS_DIR.glob("*.parquet") if f.name != "static.parquet")
themes = [(c, n) for c, n in themes if c not in existing]

logger.info(f"Downloading {len(themes)} themes sequentially...")

ok = skip = fail = rows = 0
start = time.time()
for i, (code, name) in enumerate(themes):
    try:
        time.sleep(_rate_limit)
        df = pro.ths_member(ts_code=code)
        if df is None or df.empty:
            skip += 1
            if i % 100 == 0 and i > 0:
                logger.info(f"[{i}/{len(themes)}] ok={ok} skip={skip} fail={fail} rows={rows}")
            continue
        df = df.copy()
        df["index_code"] = code
        df["stock_code"] = df["con_code"].apply(to_stock_code)
        out = df[["index_code", "stock_code"]].dropna(subset=["stock_code"])
        out.to_parquet(THS_DIR / f"{code}.parquet")
        ok += 1
        rows += len(out)
    except Exception as e:
        fail += 1
        if fail <= 5:
            logger.warning(f"  [{code}] {e}")
    if (i+1) % 100 == 0:
        logger.info(f"[{i+1}/{len(themes)}] ok={ok} skip={skip} fail={fail} rows={rows} elapsed={time.time()-start:.0f}s")

elapsed = time.time() - start
logger.info(f"\nDone in {elapsed:.0f}s: ok={ok} skip={skip} fail={fail} rows={rows}")

# Build aggregated static
logger.info("Building static.parquet...")
members = []
for f in sorted(THS_DIR.glob("*.parquet")):
    if f.name == "static.parquet": continue
    try: members.append(pd.read_parquet(f))
    except: pass
if members:
    static = pd.concat(members, ignore_index=True)
    static.to_parquet(THS_DIR / "static.parquet")
    logger.info(f"Written {len(static)} rows, {static['index_code'].nunique()} themes, {static['stock_code'].nunique()} stocks")
logger.info("Done")
