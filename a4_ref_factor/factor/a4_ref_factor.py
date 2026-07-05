#!/usr/bin/env python3
"""A4_ref Factor — 纯因子模块.

核心逻辑:
  A4_ref = rank(negate(ts_mean(rzmre,5) / (ts_mean(rzye,5)+1)))
  即：融资买入比率低（散户恐慌）→ 做多信号；融资买入比率高 → 做空信号

可选辅助:
  - 行业中性化去除行业暴露
  - 波动率缩放仓位

用法:
  from strategies.a4_ref_factor import A4RefFactor
  factor = A4RefFactor()
  picks = factor.get_picks("2026-06-22", top_n=10)
"""
import sys, os, json, warnings, time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Dict, Tuple
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MARGIN_DIR = os.path.join(DATA_DIR, "tushare", "margin_detail")
RETURNS_PATH = os.path.join(DATA_DIR, "returns_panel.parquet")
NAMES_PATH = os.path.join(DATA_DIR, "stock_names.parquet")
IND_PATH = os.path.join(DATA_DIR, "industry_map_v9.json")


class A4RefFactor:
    """A4_ref 逆向融资情绪因子.

    Parameters
    ----------
    margin_window : int
        融资指标 MA 窗口 (默认 5)
    industry_neutral : bool
        是否做行业中性化 (默认 False)
    vol_scale : bool
        是否波动率缩放仓位 (默认 True)
    vol_lookback : int
        波动率回溯天数 (默认 20)
    """

    def __init__(self,
                 margin_window: int = 5,
                 industry_neutral: bool = False,
                 vol_scale: bool = True,
                 vol_lookback: int = 20):
        self.margin_window = margin_window
        self.industry_neutral = industry_neutral
        self.vol_scale = vol_scale
        self.vol_lookback = vol_lookback
        self._signal_df: Optional[pd.DataFrame] = None
        self._returns_df: Optional[pd.DataFrame] = None
        self._industry_map: Optional[Dict] = None
        self._name_map: Optional[Dict] = None
        self._loaded = False

    # ── Data Loading ──────────────────────────────────────────

    def load_data(self, force_reload: bool = False):
        """Load all required data."""
        if self._loaded and not force_reload:
            return
        t0 = time.time()
        print("[A4Ref] Loading data...")

        # Margin detail
        raw = self._load_margin_parallel()
        self._margin_raw = raw
        print(f"  Margin: {len(raw):,} rows, {raw['stock_code'].nunique()} stocks")

        # Compute signal
        self._signal_df = self._compute_signal(raw)
        print(f"  Signal: {self._signal_df['signal'].notna().sum():,} non-null, "
              f"dates {self._signal_df['trade_date'].min().date()}~{self._signal_df['trade_date'].max().date()}")

        # Returns
        self._returns_df = pd.read_parquet(RETURNS_PATH,
                                            columns=["trade_date", "stock_code", "pct_change"])
        self._returns_df["trade_date"] = pd.to_datetime(self._returns_df["trade_date"])
        print(f"  Returns: {len(self._returns_df):,} rows, "
              f"{self._returns_df['stock_code'].nunique()} stocks")

        # Name & industry maps
        if os.path.exists(NAMES_PATH):
            nm = pd.read_parquet(NAMES_PATH)
            self._name_map = dict(zip(nm["stock_code"], nm["name"]))
        if os.path.exists(IND_PATH):
            with open(IND_PATH) as f:
                self._industry_map = json.load(f)

        self._loaded = True
        print(f"  Done in {time.time()-t0:.0f}s")

    def _load_margin_parallel(self, n_workers: int = 8):
        """Load all margin_detail parquet files in parallel."""
        files = [f for f in os.listdir(MARGIN_DIR) if f.endswith(".parquet")]

        def load(fn):
            code = fn.replace(".parquet", "")
            sc = code[:2] + "." + code[3:]
            df = pd.read_parquet(os.path.join(MARGIN_DIR, fn),
                                 columns=["trade_date", "rzye", "rzmre"])
            df["stock_code"] = sc
            if not pd.api.types.is_datetime64_any_dtype(df["trade_date"]):
                df["trade_date"] = pd.to_datetime(df["trade_date"])
            return df

        frames = []
        with ThreadPoolExecutor(n_workers) as exe:
            fut = {exe.submit(load, f): f for f in files}
            for i, f in enumerate(as_completed(fut)):
                frames.append(f.result())
        data = pd.concat(frames, ignore_index=True)
        data["trade_date"] = pd.to_datetime(data["trade_date"])
        data = data.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        return data

    # ── Signal Computation ────────────────────────────────────

    def _compute_signal(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute A4_ref core signal.

        A4_ref = 1 - rank(margin_buy_ratio_5ma)
        Higher signal = lower margin borrowing = stronger buy signal
        """
        df = data.copy()
        # Margin buy ratio
        df["mr"] = df["rzmre"] / (df["rzye"] + 1)
        # Rolling mean
        ts = lambda x: x.rolling(self.margin_window, min_periods=max(3, self.margin_window // 2)).mean()
        df["mr_ma"] = df.groupby("stock_code", observed=True)["mr"].transform(ts)
        # Cross-sectional rank -> signal (negate so low margin = high signal)
        df["signal"] = df.groupby("trade_date", observed=True)["mr_ma"].transform(
            lambda x: 1.0 - x.rank(pct=True)
        )
        return df[["trade_date", "stock_code", "mr", "mr_ma", "signal"]]

    # ── Industry Neutralization ───────────────────────────────

    def apply_industry_neutral(self, df: pd.DataFrame) -> pd.DataFrame:
        """Subtract industry-median signal within each date."""
        if self._industry_map is None:
            print("[A4Ref] WARNING: no industry map loaded, skipping neutralization")
            return df
        df = df.copy()
        # Map code -> industry
        df["industry"] = df["stock_code"].map(
            lambda c: self._industry_map.get(c, {}).get("industry", "Unknown")
            if isinstance(self._industry_map.get(c), dict)
            else (self._industry_map.get(c, "Unknown")
                  if isinstance(self._industry_map.get(c), str)
                  else "Unknown")
        )
        # Subtract industry median within each date
        ind_med = df.groupby(["trade_date", "industry"], observed=True)["signal"].transform("median")
        df["signal_raw"] = df["signal"]
        df["signal"] = df["signal"] - ind_med
        # Re-rank to [0, 1]
        df["signal"] = df.groupby("trade_date", observed=True)["signal"].transform(
            lambda x: x.rank(pct=True)
        )
        return df

    # ── Retail Overlay ────────────────────────────────────────

    # ── Position Sizing ───────────────────────────────────────

    def compute_position_weights(self, df: pd.DataFrame,
                                  target_vol: float = 0.15) -> pd.DataFrame:
        """Compute position weights from signal with optional volatility scaling.

        Parameters
        ----------
        df : DataFrame with 'signal' column
        target_vol : float
            Target annualized volatility (default 15%)

        Returns
        -------
        df with 'weight' column added
        """
        df = df.copy()

        if self.vol_scale and self._returns_df is not None:
            # Get recent return history for vol estimation
            codes = df["stock_code"].tolist()
            max_date = df["trade_date"].max()
            start_date = max_date - timedelta(days=self.vol_lookback * 2)

            hist = self._returns_df[
                (self._returns_df["stock_code"].isin(codes)) &
                (self._returns_df["trade_date"] >= start_date) &
                (self._returns_df["trade_date"] < max_date)
            ].copy()
            hist = hist.sort_values(["stock_code", "trade_date"])
            # Daily vol per stock
            stock_vol = hist.groupby("stock_code", observed=True)["pct_change"].std()
            df["daily_vol"] = df["stock_code"].map(stock_vol).fillna(stock_vol.median())
            # Position weight = signal * (target_daily_vol / stock_daily_vol)
            # target_daily_vol = target_ann_vol / sqrt(242)
            target_daily = target_vol / np.sqrt(242)
            raw_weight = df["signal"] * (target_daily / df["daily_vol"].clip(lower=0.005))
            df["weight"] = raw_weight
        else:
            # Simple signal-based weighting
            df["weight"] = df["signal"]

        # Normalize to sum=1
        total_weight = df["weight"].sum()
        if total_weight > 0:
            df["weight"] = df["weight"] / total_weight

        return df

    # ── Picks Generation ──────────────────────────────────────

    def get_picks(self,
                  date: Optional[str] = None,
                  top_n: int = 20,
                  min_stocks: int = 100,
                  include_names: bool = True,
                  include_industry: bool = True,
                  position_sizing: bool = True) -> Dict:
        """Generate factor picks for a given date.

        Parameters
        ----------
        date : str or None
            Target date (YYYY-MM-DD). If None, use latest available.
        top_n : int
            Number of buy/sell positions
        min_stocks : int
            Minimum stocks needed for valid signal
        include_names : bool
            Add stock names to output
        include_industry : bool
            Add industry to output
        position_sizing : bool
            Compute position weights

        Returns
        -------
        dict with keys: date, n_stocks, signal_quality, buy (list), sell (list),
                        buy_detail, sell_detail, risk_metrics
        """
        self.load_data()

        # Get signal for target date
        sig = self._signal_df.copy()
        if date is None:
            avail_dates = sorted(sig["trade_date"].unique())
            target_date = avail_dates[-1]
        else:
            target_date = pd.Timestamp(date)
            if target_date not in sig["trade_date"].values:
                avail = sorted(sig["trade_date"].unique())
                # Find nearest date <= target
                valid = [d for d in avail if d <= target_date]
                if not valid:
                    return {"date": str(target_date.date()), "error": "No data available",
                            "n_stocks": 0, "buy": [], "sell": []}
                target_date = valid[-1]
                print(f"[A4Ref] Date {date} not in data, using nearest: {target_date.date()}")

        # Get day data
        day = sig[sig["trade_date"] == target_date].dropna(subset=["signal"]).copy()
        if len(day) < min_stocks:
            return {"date": str(target_date.date()),
                    "error": f"Only {len(day)} stocks (< {min_stocks})",
                    "n_stocks": len(day), "buy": [], "sell": []}

        # Optional: industry neutralization
        if self.industry_neutral:
            day = self.apply_industry_neutral(day)

        # Sort by signal (descending: high signal = buy)
        day = day.sort_values("signal", ascending=False)
        dt_str = str(target_date.date())

        # Get top/bottom picks
        buy_codes = day.head(top_n)["stock_code"].tolist()
        sell_codes = day.tail(top_n)["stock_code"].tolist()

        # Position sizing
        if position_sizing:
            day = self.compute_position_weights(day)
            buy_w = day.head(top_n)[["stock_code", "weight"]].copy()
            sell_w = day.tail(top_n)[["stock_code", "weight"]].copy()
        else:
            buy_w = pd.DataFrame({"stock_code": buy_codes, "weight": 1.0 / top_n})
            sell_w = pd.DataFrame({"stock_code": sell_codes, "weight": 1.0 / top_n})

        # Enrich with names & industry
        def enrich(row):
            c = row["stock_code"]
            info = {"code": c}
            if include_names and self._name_map:
                info["name"] = self._name_map.get(c, "")
            if include_industry and self._industry_map:
                ind_info = self._industry_map.get(c, {})
                if isinstance(ind_info, dict):
                    info["name"] = ind_info.get("name", info.get("name", ""))
                    info["industry"] = ind_info.get("industry", "")
                elif isinstance(ind_info, str):
                    info["industry"] = ind_info
            info["weight"] = row["weight"]
            return info

        buy_detail = [enrich(row) for _, row in buy_w.iterrows()]
        sell_detail = [enrich(row) for _, row in sell_w.iterrows()]

        # Predictive IC: signal_t vs forward 5-trading-day return
        ic_val = None
        avail_dates = sorted(self._returns_df["trade_date"].unique())
        if target_date in avail_dates:
            idx = avail_dates.index(target_date)
            upper = avail_dates[min(idx + 5, len(avail_dates) - 1)]
            fwd = self._returns_df[
                (self._returns_df["trade_date"] > target_date) &
                (self._returns_df["trade_date"] <= upper)
            ]
            if len(fwd) > 0:
                fwd_ret = fwd.groupby("stock_code")["pct_change"].apply(
                    lambda x: (1 + x / 100.0).prod() - 1
                )
                merged = day.set_index("stock_code")["signal"].align(fwd_ret, join="inner")
                if len(merged[0]) > 50:
                    ic_val, _ = spearmanr(*merged)

        # Risk metrics
        risk = {
            "n_stocks": len(day),
            "signal_mean": float(day["signal"].mean()),
            "signal_std": float(day["signal"].std()),
            "top10_mean_signal": float(day["signal"].head(10).mean()),
            "bot10_mean_signal": float(day["signal"].tail(10).mean()),
            "signal_spread": float(day["signal"].head(10).mean() - day["signal"].tail(10).mean()),
        }
        if position_sizing and "weight" in day.columns:
            risk["top_weight_sum"] = float(day["weight"].head(top_n).sum())
            risk["bot_weight_sum"] = float(day["weight"].tail(top_n).sum())
            risk["herfindahl"] = float((day["weight"] ** 2).sum())

        result = {
            "date": dt_str,
            "n_stocks": len(day),
            "ic": ic_val,
            "signal_quality": risk,
            "buy": buy_detail,
            "sell": sell_detail,
            "config": {
                "margin_window": self.margin_window,
                "industry_neutral": self.industry_neutral,
                "vol_scale": self.vol_scale,
            }
        }
        return result

    # ── Backtest Validation ───────────────────────────────────

    def forward_backtest(self,
                         start_date: str = "2024-01-01",
                         end_date: Optional[str] = None,
                         top_n: int = 10,
                         freq_days: int = 5) -> Dict:
        """Simple forward backtest.

        Rebalances every freq_days, takes top_n long and bottom_n short.
        Reports cumulative returns and metrics.
        """
        self.load_data()
        sig = self._signal_df.copy()

        if end_date is None:
            end_date = str(sig["trade_date"].max().date())

        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)

        avail_dates = sorted(sig["trade_date"].unique())
        dates = [d for d in avail_dates if start <= d <= end]
        rebal_dates = dates[::freq_days]

        trades = []
        for rd in rebal_dates:
            day = sig[sig["trade_date"] == rd].dropna(subset=["signal"]).copy()
            if len(day) < 100:
                continue
            day = day.sort_values("signal", ascending=False)
            buys = day.head(top_n)["stock_code"].tolist()
            sells = day.tail(top_n)["stock_code"].tolist()

            # Forward returns over freq_days (trading days, not calendar)
            avail_dates = sorted(self._returns_df["trade_date"].unique())
            if rd in avail_dates:
                rd_idx = avail_dates.index(rd)
                upper = avail_dates[min(rd_idx + freq_days, len(avail_dates) - 1)]
            else:
                continue
            for label, codes in [("long", buys), ("short", sells)]:
                for c in codes:
                    rets = self._returns_df[
                        (self._returns_df["stock_code"] == c) &
                        (self._returns_df["trade_date"] > rd) &
                        (self._returns_df["trade_date"] <= upper)
                    ]["pct_change"]
                    if len(rets) >= 3:
                        fwd_ret = float((1 + rets / 100.0).prod() - 1)
                        trades.append({
                            "date": str(rd.date()), "stock": c, "side": label,
                            "fwd_ret": fwd_ret
                        })

        if not trades:
            return {"error": "No trades", "n_trades": 0}

        df = pd.DataFrame(trades)
        long = df[df["side"] == "long"]["fwd_ret"]
        short = df[df["side"] == "short"]["fwd_ret"]
        ls = df.groupby("date").apply(
            lambda g: g[g["side"] == "long"]["fwd_ret"].mean()
                      - g[g["side"] == "short"]["fwd_ret"].mean()
        )

        return {
            "n_trades": len(df),
            "long_avg": float(long.mean()),
            "long_std": float(long.std()),
            "long_win_rate": float((long > 0).mean()),
            "short_avg": float(short.mean()),
            "short_std": float(short.std()),
            "short_win_rate": float((short > 0).mean()),
            "ls_avg": float(ls.mean()),
            "ls_std": float(ls.std()),
            "ls_win_rate": float((ls > 0).mean()),
            "ls_sharpe": float(ls.mean() / ls.std() * np.sqrt(242 / freq_days)) if ls.std() > 0 else 0,
            "period": {"start": start_date, "end": end_date, "rebalances": len(rebal_dates)},
            "_meta": {"generated_by": "strategies.a4_ref_factor.A4RefFactor.forward_backtest",
                      "ts": str(datetime.now())},
        }

    # ── Utility ───────────────────────────────────────────────

    def available_dates(self) -> List[str]:
        """Get all dates with valid signals."""
        self.load_data()
        return sorted([str(d.date()) for d in self._signal_df["trade_date"].unique()
                       if self._signal_df[self._signal_df["trade_date"] == d]["signal"].notna().sum() > 100])

    def signal_summary(self, date: str) -> Dict:
        """Quick signal distribution stats for a date."""
        self.load_data()
        dt = pd.Timestamp(date)
        day = self._signal_df[self._signal_df["trade_date"] == dt].dropna(subset=["signal"])
        if len(day) == 0:
            return {"error": "No data", "n_stocks": 0}
        return {
            "date": date, "n_stocks": len(day),
            "mean": float(day["signal"].mean()),
            "std": float(day["signal"].std()),
            "q10": float(day["signal"].quantile(0.1)),
            "q90": float(day["signal"].quantile(0.9)),
            "top10_mean": float(day["signal"].nlargest(10).mean()),
            "bot10_mean": float(day["signal"].nsmallest(10).mean()),
            "skew": float(day["signal"].skew()),
        }


# ── CLI entry point ─────────────────────────────────────────

def main():
    """Demo / test run."""
    import argparse
    parser = argparse.ArgumentParser(description="A4_ref Factor")
    parser.add_argument("--date", type=str, help="Target date (YYYY-MM-DD)")
    parser.add_argument("--top-n", type=int, default=20, help="Number of picks")
    parser.add_argument("--industry-neutral", action="store_true", help="Apply industry neutralization")
    parser.add_argument("--no-vol-scale", action="store_true", help="Disable volatility scaling")
    parser.add_argument("--backtest", action="store_true", help="Run forward backtest")
    parser.add_argument("--summary", action="store_true", help="Show signal summary")
    args = parser.parse_args()

    factor = A4RefFactor(
        industry_neutral=args.industry_neutral,
        vol_scale=not args.no_vol_scale,
    )

    if args.backtest:
        print("Running forward backtest...")
        bt = factor.forward_backtest(top_n=args.top_n)
        print(f"  Long avg: {bt.get('long_avg',0):+.4f}  win: {bt.get('long_win_rate',0):.1%}")
        print(f"  Short avg: {bt.get('short_avg',0):+.4f}  win: {bt.get('short_win_rate',0):.1%}")
        print(f"  LS avg: {bt.get('ls_avg',0):+.4f}  Sharpe: {bt.get('ls_sharpe',0):.2f}")
        print(f"  Trades: {bt.get('n_trades',0)}  Rebalances: {bt.get('period',{}).get('rebalances',0)}")
        json.dump(bt, open(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "output", "a4_ref_analysis", "forward_bt.json"), "w"), indent=2, default=str)
        return

    if args.summary:
        date = args.date or str(factor.available_dates()[-1])
        sm = factor.signal_summary(date)
        print(f"Signal summary for {date}:")
        for k, v in sm.items():
            print(f"  {k}: {v}")
        return

    # Default: generate picks
    picks = factor.get_picks(date=args.date, top_n=args.top_n)
    
    print(f"\nA4_ref Factor Picks — {picks.get('date','?')}")
    print(f"  Stocks: {picks.get('n_stocks',0)}")
    ic = picks.get('ic')
    print(f"  IC: {ic:+.4f}" if ic is not None else "  IC: N/A")
    if 'signal_quality' in picks:
        sq = picks['signal_quality']
        print(f"  Signal spread: {sq.get('signal_spread',0):.4f}")
        if 'herfindahl' in sq:
            print(f"  Concentration (HHI): {sq['herfindahl']:.4f}")
        if 'top_weight_sum' in sq:
            print(f"  Top weight sum: {sq['top_weight_sum']:.2%}")
    print(f"\n  BUY (top {args.top_n}):")
    for item in picks.get("buy", []):
        name = item.get("name", "")
        ind = item.get("industry", "")
        w = item.get("weight", 0)
        print(f"    {item['code']}  {name:10s}  {ind:10s}  w={w:.4f}")
    print(f"\n  SELL (bottom {args.top_n}):")
    for item in picks.get("sell", []):
        name = item.get("name", "")
        ind = item.get("industry", "")
        w = item.get("weight", 0)
        print(f"    {item['code']}  {name:10s}  {ind:10s}  w={w:.4f}")

    # Save
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"picks_{picks['date']}.json")
    json.dump(picks, open(p, "w"),
              indent=2, ensure_ascii=False, default=str)
    print(f"\n  Saved to {p}")


def daily_run():
    """Cron-ready daily runner for paper trading."""
    import argparse, csv
    parser = argparse.ArgumentParser(description="A4_ref Daily Run")
    parser.add_argument("--daily", action="store_true", help="Daily paper-trade run")
    parser.add_argument("--date", type=str, default=None, help="Override date")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-weight", type=float, default=0.05,
                        help="Max single-stock weight (default 0.05)")
    args = parser.parse_args()
    if not args.daily:
        return

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.expanduser(args.output_dir) if args.output_dir else os.path.join(base, "results")
    paper_dir = os.path.join(out_dir, "paper_trade")
    os.makedirs(paper_dir, exist_ok=True)

    if args.date:
        target_date = args.date
    else:
        today = datetime.now()
        weekday = today.weekday()
        if weekday >= 5:
            target_date = (today - timedelta(days=weekday - 4)).strftime("%Y-%m-%d")
        else:
            target_date = today.strftime("%Y-%m-%d")

    print(f"[A4Ref Daily] Target: {target_date} | Top-{args.top_n}")

    factor = A4RefFactor(industry_neutral=False, vol_scale=True)
    picks = factor.get_picks(date=target_date, top_n=args.top_n)

    if picks.get("error"):
        print(f"[A4Ref Daily] ERROR: {picks['error']}")
        return

    dt = picks["date"]
    ic_val = picks.get('ic')
    print(f"[A4Ref Daily] {dt}: {picks['n_stocks']} stocks, IC={ic_val if ic_val is not None else 'N/A'}")

    for side in ["buy", "sell"]:
        for item in picks.get(side, []):
            w = item.get("weight", 0)
            if w > args.max_weight:
                item["weight"] = args.max_weight

    json_path = os.path.join(paper_dir, f"picks_{dt}.json")
    json.dump(picks, open(json_path, "w"), indent=2, ensure_ascii=False, default=str)

    csv_path = os.path.join(paper_dir, "daily_picks.csv")
    is_new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["date", "code", "name", "industry", "side", "weight"])
        for side, items in [("buy", picks.get("buy", [])), ("sell", picks.get("sell", []))]:
            for item in items:
                w.writerow([dt, item["code"], item.get("name",""),
                            item.get("industry",""), side,
                            f"{item.get('weight',0):.6f}"])

    nav_path = os.path.join(paper_dir, "paper_nav.csv")
    nav_new = not os.path.exists(nav_path)
    with open(nav_path, "a", newline="") as f:
        w = csv.writer(f)
        if nav_new:
            w.writerow(["date", "n_stocks", "ic", "signal_spread", "top_weight", "bot_weight"])
        sq = picks.get("signal_quality", {})
        w.writerow([dt, picks["n_stocks"], ic_val if ic_val is not None else "",
                    sq.get("signal_spread",""), sq.get("top_weight_sum",""),
                    sq.get("bot_weight_sum","")])

    print(f"[A4Ref Daily] Saved to {paper_dir}/")
    print("[A4Ref Daily] Done")


if __name__ == "__main__":
    import sys
    if "--daily" in sys.argv:
        daily_run()
    else:
        main()
