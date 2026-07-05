# data_pipeline.py — Clean data loading with corrected forward returns
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, ALL_SIGNALS


class DataPipeline:
    def __init__(self):
        self.panel = None

    def load(self):
        path = DATA["panel_path"]
        if not path.exists():
            raise FileNotFoundError(f"Panel not found: {path}")
        df = pd.read_parquet(path)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
        assert DATA["fwd_ret_col"] in df.columns, f"Missing {DATA['fwd_ret_col']}"
        self.panel = df
        return self

    def get_signal_data(self, min_date=None, max_date=None):
        df = self.panel.copy()
        if min_date:
            df = df[df["trade_date"] >= min_date]
        if max_date:
            df = df[df["trade_date"] <= max_date]
        return df.reset_index(drop=True)

    def compute_daily_rank_ic(self, df, signal_col, ret_col=None):
        if ret_col is None:
            ret_col = DATA["fwd_ret_col"]
        daily_ics = []
        for date, grp in df.groupby("trade_date"):
            valid = grp.dropna(subset=[signal_col, ret_col])
            if len(valid) < 20:
                continue
            ic = valid[signal_col].rank().corr(valid[ret_col].rank())
            if not np.isnan(ic):
                daily_ics.append({"date": date, "ic": ic})
        return pd.DataFrame(daily_ics)

    def compute_rolling_ic(self, df, signal_col, window=60, ret_col=None):
        if ret_col is None:
            ret_col = DATA["fwd_ret_col"]
        daily = self.compute_daily_rank_ic(df, signal_col, ret_col)
        if len(daily) == 0:
            return pd.DataFrame()
        daily["rolling_mean_ic"] = daily["ic"].rolling(window, min_periods=20).mean()
        daily["rolling_std_ic"] = daily["ic"].rolling(window, min_periods=20).std()
        daily["rolling_ir"] = daily["rolling_mean_ic"] / (daily["rolling_std_ic"] + 1e-8)
        daily["rolling_pos_ratio"] = daily["ic"].rolling(window, min_periods=20).apply(
            lambda x: (x > 0).sum() / len(x) * 100
        )
        return daily

    def get_all_signal_ics(self, df, window=60):
        results = {}
        for sig in ALL_SIGNALS:
            if sig not in df.columns:
                continue
            ic_data = self.compute_rolling_ic(df, sig, window)
            if len(ic_data) > 0:
                results[sig] = ic_data
        return results

    def get_latest_signals(self, date=None):
        if date is None:
            date = self.panel["trade_date"].max()
        df = self.panel[self.panel["trade_date"] <= pd.Timestamp(date)]
        latest = df[df["trade_date"] == df["trade_date"].max()].copy()
        return latest

    def get_universe_stats(self):
        df = self.panel
        n_total = len(df)
        n_stocks = df["stock_code"].nunique()
        n_dates = df["trade_date"].nunique()
        coverage = {}
        for sig in ALL_SIGNALS:
            if sig in df.columns:
                missing = df[sig].isna().sum() / n_total * 100
                coverage[sig] = {"missing_pct": round(missing, 2)}
        return {
            "n_rows": n_total, "n_stocks": n_stocks, "n_dates": n_dates,
            "date_range": [str(df["trade_date"].min())[:10], str(df["trade_date"].max())[:10]],
            "signal_coverage": coverage,
        }


if __name__ == "__main__":
    dp = DataPipeline().load()
    stats = dp.get_universe_stats()
    print(f"Data: {stats['n_rows']:,} rows, {stats['n_stocks']} stocks, {stats['n_dates']} days")
