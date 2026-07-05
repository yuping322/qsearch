"""Utility functions for the Derivatives Low-Vol v11 strategy."""
import pandas as pd
import numpy as np
import os


def bs_to_ts(code: str) -> str:
    """Convert sh.600000 -> 600000.SH (Tushare API format)."""
    parts = code.split(".")
    if len(parts) != 2:
        return code.upper()
    return f"{parts[1]}.{parts[0].upper()}"


def ts_to_bs(ts_code: str) -> str:
    """Convert 600000.SH -> sh.600000."""
    parts = ts_code.split(".")
    if len(parts) != 2:
        return ts_code.lower()
    return f"{parts[1].lower()}.{parts[0]}"


def get_project_root() -> str:
    """Resolve project root (qsearch/)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "..", ".."))


def get_paths() -> dict:
    root = get_project_root()
    return {
        "root": root,
        "output": os.path.join(root, "output"),
        "data": os.path.join(root, "data"),
        "strategy": os.path.join(root, "strategies", "derivatives_lowvol_v11"),
        "results": os.path.join(root, "strategies", "derivatives_lowvol_v11", "results"),
    }


def get_weekly_dates(dates: pd.Series) -> pd.Series:
    """Last trading day of each ISO week from sorted dates.
    
    Uses zero-padded week number to ensure correct lexical sorting.
    """
    d = pd.Series(dates.sort_values())
    iso = d.dt.isocalendar()
    return d.groupby(iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)).max()


def load_stock_names(data_dir: str, force_refetch: bool = False) -> pd.DataFrame:
    """Load stock name mapping (cached or from Tushare)."""
    cache = os.path.join(data_dir, "stock_names.parquet")
    if not force_refetch and os.path.exists(cache):
        return pd.read_parquet(cache)
    try:
        import tushare as ts
        token = os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            print("  [WARN] TUSHARE_TOKEN not set, stock names unavailable")
            return pd.DataFrame({"stock_code": [], "name": []})
        pro = ts.pro_api(token)
        all_stocks = pro.stock_basic()
        sm = {row["ts_code"][:6]: row["name"] for _, row in all_stocks.iterrows()}
        name_map = {}
        for ex in ["sh", "sz"]:
            for code_num in sm:
                name_map[f"{ex}.{code_num}"] = sm[code_num]
        df = pd.Series(name_map, name="name").reset_index()
        df.columns = ["stock_code", "name"]
        df.to_parquet(cache)
        return df
    except Exception as e:
        print(f"  [WARN] Stock names unavailable: {e}")
        return pd.DataFrame({"stock_code": [], "name": []})


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Clip at quantiles to remove outliers."""
    return series.clip(series.quantile(lower), series.quantile(upper))
