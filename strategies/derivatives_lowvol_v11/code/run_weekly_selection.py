#!/usr/bin/env python3
"""
run_weekly_selection.py — Main entry point for weekly stock selection.

Usage:
    python run_weekly_selection.py                         # Latest week
    python run_weekly_selection.py --full-backtest          # Full backtest
    python run_weekly_selection.py --full-backtest-v2       # Backtest with costs + risk controls
    python run_weekly_selection.py --date 2026-06-18        # Specific week
    python run_weekly_selection.py --live                   # Live (fetch latest prices)
"""
import pandas as pd
import numpy as np
import os, sys, warnings, json
from datetime import datetime

warnings.filterwarnings("ignore")

# Default risk-control parameters (from config/strategy.yaml)
_DEFAULT_RISK = {
    "cost_bps": 15.0,
    "stop_loss_pct": -4.0,
    "csi500_ramp_threshold": 3.0,
    "max_consecutive_losses": 3,
    "portfolio_stop_pct": -5.0,
    "max_sector_exposure_pct": 30.0,
}

from .factor_pipeline import FactorPipeline
from .portfolio_construction import PortfolioConstruction
from .performance_engine import PerformanceEngine
from . import utils

PATHS = utils.get_paths()
os.makedirs(PATHS["results"], exist_ok=True)


def run_weekly_selection(date_str: str = None, top_n: int = 15,
                         ranking_col: str = "v11_ens_all",
                         show_details: bool = True) -> pd.DataFrame:
    """Run weekly stock selection for a given date (default: latest available)."""
    pipe = FactorPipeline()
    names = utils.load_stock_names(PATHS["data"])

    if date_str:
        weeks = [date_str]
    else:
        # Find latest week
        weeks = pipe.get_weekly_dates()
        date_str = weeks[-1]

    pipe = FactorPipeline()
    pipe.load(dates=[date_str], columns=[ranking_col, "trade_date", "stock_code"])
    selected = pipe.rank_stocks(date_str, ranking_col=ranking_col, top_n=top_n)

    if len(selected) == 0:
        print(f"  [ERROR] No stocks selected for {date_str}")
        return pd.DataFrame()

    # Add names
    selected = selected.merge(names, on="stock_code", how="left")
    selected["name"] = selected["name"].fillna(selected["stock_code"])

    if show_details:
        print(f"\n{'='*60}")
        print(f"  Weekly Selection \u2014 {date_str}")
        print(f"  Top {top_n} by {ranking_col}")
        print(f"{'='*60}")
        print(f"  {'#':>3s} {'Code':>12s} {'Name':>12s} {'Score':>10s}")
        print(f"  {'-'*3} {'-'*12} {'-'*12} {'-'*10}")
        for i, (_, r) in enumerate(selected.iterrows()):
            print(f"  {i+1:3d} {r['stock_code']:>12s} {r['name']:>12s} {r[ranking_col]:>10.4f}")

    # Save
    out_path = os.path.join(PATHS["results"], f"weekly_picks_{date_str}.csv")
    selected.to_csv(out_path, index=False)
    print(f"\n  Saved to {out_path}")

    return selected


def run_backtest(min_date: str = "2026-01-01",
                 top_n: int = 15,
                 ranking_col: str = "v11_ens_all",
                 cost_bps: float = _DEFAULT_RISK["cost_bps"],
                 stop_loss_pct: float = _DEFAULT_RISK["stop_loss_pct"],
                 csi500_ramp_threshold: float = _DEFAULT_RISK["csi500_ramp_threshold"],
                 max_consecutive_losses: int = _DEFAULT_RISK["max_consecutive_losses"],
                 portfolio_stop_pct: float = _DEFAULT_RISK["portfolio_stop_pct"],
                 max_sector_exposure_pct: float = _DEFAULT_RISK["max_sector_exposure_pct"]) -> dict:
    """Run full backtest with configurable risk controls.

    Default parameter values come from config/strategy.yaml.
    Pass None to disable a specific risk control.
    """
    print(f"\n{'='*66}")
    print(f"  Derivatives Low-Vol v11 \u2014 Full Backtest (Original)")
    print(f"  Period: >= {min_date}, Top {top_n} by {ranking_col}")
    print(f"{'='*66}")

    # Load data
    pipe = FactorPipeline()
    weeks = pipe.get_weekly_dates(min_date=min_date)
    print(f"  Weekly dates: {len(weeks)}")

    pipe.load(dates=weeks)  # Load ALL factor columns
    print(f"  Factors loaded: {len(pipe.factors)} rows")

    # Load returns
    eng = PerformanceEngine()
    returns_df = eng.load_returns()
    print(f"  Returns loaded: {len(returns_df):,} rows")

    csi500 = eng.load_csi500()
    print(f"  CSI500 data: {len(csi500)} rows")

    # Compute weekly performance
    results = eng.compute_weekly_returns(
        pipe.factors, returns_df, csi500,
        top_n=top_n, ranking_col=ranking_col,
        cost_bps=cost_bps,
        stop_loss_pct=stop_loss_pct,
        csi500_ramp_threshold=csi500_ramp_threshold,
        max_consecutive_losses=max_consecutive_losses,
        portfolio_stop_pct=portfolio_stop_pct,
        max_sector_exposure_pct=max_sector_exposure_pct,
    )

    # Stats
    stats = eng.compute_summary_stats(results)

    # Export
    files = eng.export_results(results, stats)

    # Print report
    print()
    print(eng.format_report(stats))

    print(f"\n  Files exported:")
    for k, v in files.items():
        print(f"    {k}: {v}")

    return {"results": results, "stats": stats, "files": files}


def run_backtest_v2(min_date: str = "2026-01-01",
                    top_n: int = 15,
                    ranking_col: str = "v11_ens_all",
                    cost_bps: float = 15.0,
                    stop_loss_pct: float = -4.0,
                    csi500_ramp_threshold: float = 3.0,
                    max_consecutive_losses: int = 3,
                    portfolio_stop_pct: float = -5.0,
                    max_sector_exposure_pct: float = 30.0) -> dict:
    """Run full backtest v2 with transaction costs and risk controls."""
    print(f"\n{'='*66}")
    print(f"  Derivatives Low-Vol v11 \u2014 Full Backtest v2")
    print(f"  Period: >= {min_date}, Top {top_n} by {ranking_col}")
    print(f"  Cost: {cost_bps}bps/way, Stop-loss: {stop_loss_pct}%")
    print(f"  CSI500 Ramp Threshold: {csi500_ramp_threshold}%")
    print(f"  Max Consecutive Losses: {max_consecutive_losses}")
    print(f"  Portfolio Stop-Loss: {portfolio_stop_pct}%")
    print(f"  Max Sector Exposure: {max_sector_exposure_pct}%")
    print(f"{'='*66}")

    pipe = FactorPipeline()
    weeks = pipe.get_weekly_dates(min_date=min_date)
    print(f"  Weekly dates: {len(weeks)}")

    pipe.load(dates=weeks)
    print(f"  Factors loaded: {len(pipe.factors)} rows")

    eng = PerformanceEngine()
    returns_df = eng.load_returns()
    print(f"  Returns loaded: {len(returns_df):,} rows")

    csi500 = eng.load_csi500()
    print(f"  CSI500 data: {len(csi500)} rows")

    # Pre-cost results (baseline)
    results_pre = eng.compute_weekly_returns(
        pipe.factors, returns_df, csi500,
        top_n=top_n, ranking_col=ranking_col
    )
    stats_pre = eng.compute_summary_stats(results_pre)

    # Post-cost results with risk controls
    results_post = eng.compute_weekly_returns(
        pipe.factors, returns_df, csi500,
        top_n=top_n, ranking_col=ranking_col,
        cost_bps=cost_bps,
        stop_loss_pct=stop_loss_pct,
        csi500_ramp_threshold=csi500_ramp_threshold,
        max_consecutive_losses=max_consecutive_losses,
        portfolio_stop_pct=portfolio_stop_pct,
        max_sector_exposure_pct=max_sector_exposure_pct,
    )
    stats_post = eng.compute_summary_stats(results_post, use_post_cost=True)

    # Combine into one dict
    combined_stats = {
        "pre_cost": stats_pre,
        "post_cost_risk": stats_post,
        "configuration": {
            "cost_bps": cost_bps,
            "stop_loss_pct": stop_loss_pct,
            "csi500_ramp_threshold": csi500_ramp_threshold,
            "max_consecutive_losses": max_consecutive_losses,
            "portfolio_stop_pct": portfolio_stop_pct,
            "max_sector_exposure_pct": max_sector_exposure_pct,
        }
    }

    # Export
    eng.export_results(results_post, stats_post, prefix="v11_strategy_v2")

    # Print reports
    print()
    print(eng.format_report(stats_pre, label="Pre-Cost"))
    print()
    print(eng.format_report(stats_post, label=f"Post-Cost ({cost_bps}bps) + Risk Ctrl"))

    # Print comparison table
    print(f"\n{'='*66}")
    print(f"  Pre-Cost vs Post-Cost+Risk Comparison")
    print(f"{'='*66}")
    metrics = ["mean_weekly_return_pct", "cumulative_return_pct", "sharpe_ratio_annual",
               "excess_sharpe_annual", "win_rate_weekly", "max_drawdown_pct"]
    print(f"  {'Metric':<30s} {'Pre-Cost':>12s} {'Post-Cost':>12s}")
    print(f"  {'-'*30} {'-'*12} {'-'*12}")
    for m in metrics:
        pre = stats_pre.get(m, "?")
        post = stats_post.get(m, "?")
        if isinstance(pre, float):
            print(f"  {m:<30s} {pre:>+12.4f} {post:>+12.4f}")
        else:
            print(f"  {m:<30s} {str(pre):>12s} {str(post):>12s}")

    return {"results_pre": results_pre, "results_post": results_post,
            "stats": combined_stats}


def run_live(date_str: str = None, top_n: int = 15) -> pd.DataFrame:
    """Run live stock selection with latest available prices."""
    print(f"\n{'='*66}")
    print(f"  LIVE Selection \u2014 {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*66}")

    # Default to latest weekly date
    pipe = FactorPipeline()
    if date_str is None:
        pipe.load(columns=["trade_date"])
        weeks = pipe.get_weekly_dates()
        date_str = weeks[-1]

    print(f"  Selection date: {date_str}")
    selected = run_weekly_selection(date_str, top_n=top_n, show_details=False)

    if len(selected) == 0:
        return selected

    # Try to fetch latest prices via Tushare
    try:
        import tushare as ts
        token = os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            print("  [WARN] TUSHARE_TOKEN not set, skipping live price check")
            return selected
        pro = ts.pro_api(token)
        prices = []
        for _, row in selected.iterrows():
            code = row["stock_code"]
            ts_code = utils.bs_to_ts(code)
            daily = pro.daily(ts_code=ts_code,
                              start_date=date_str.replace("-", ""),
                              end_date=datetime.now().strftime("%Y%m%d"))
            if daily is not None and len(daily) > 0:
                daily = daily.sort_values("trade_date")
                entry = daily[daily["trade_date"] == date_str.replace("-", "")]
                if len(entry) > 0:
                    entry_px = entry.iloc[0]["close"]
                    latest = daily.iloc[-1]
                    ret = (latest["close"] / entry_px - 1) * 100
                    prices.append({"stock_code": code, "live_return": round(ret, 2),
                                   "latest_close": latest["close"],
                                   "latest_date": latest["trade_date"]})
                else:
                    prices.append({"stock_code": code, "live_return": np.nan,
                                   "latest_close": np.nan, "latest_date": None})
            else:
                prices.append({"stock_code": code, "live_return": np.nan,
                               "latest_close": np.nan, "latest_date": None})
        live_df = pd.DataFrame(prices)
        selected = selected.merge(live_df, on="stock_code", how="left")

        print(f"\n  {'Live P&L':-^60}")
        print(f"  {'#':>3s} {'Name':>12s} {'Live Return':>12s} {'Latest Close':>12s} {'Date':>10s}")
        for i, (_, r) in enumerate(selected.iterrows()):
            r_str = f"{r['live_return']:+.2f}%" if not pd.isna(r.get('live_return', np.nan)) else " N/A"
            lc = f"{r.get('latest_close', np.nan):.2f}" if not pd.isna(r.get('latest_close', np.nan)) else "N/A"
            ld = str(r.get('latest_date', ''))[:10] if r.get('latest_date', None) else ""
            print(f"  {i+1:3d} {r['name']:>12s} {r_str:>12s} {lc:>12s} {ld:>10s}")

        # Compute avg
        valid = selected["live_return"].dropna()
        if len(valid) > 0:
            print(f"\n  {'':->60}")
            print(f"  {'Avg Live Return':>30s}: {valid.mean():+.2f}%")
            print(f"  {'Hit Rate':>30s}: {(valid > 0).mean()*100:.0f}%")

        out = os.path.join(PATHS["results"], f"live_picks_{date_str}.csv")
        selected.to_csv(out, index=False)
        print(f"  Saved to {out}")

    except Exception as e:
        print(f"  [WARN] Could not fetch live prices: {e}")

    return selected


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Derivatives Low-Vol v11 Strategy")
    parser.add_argument("--full-backtest", action="store_true", help="Run full backtest (original)")
    parser.add_argument("--full-backtest-v2", action="store_true", help="Run full backtest v2 with costs + risk controls")
    parser.add_argument("--date", type=str, default=None, help="Specific date (YYYY-MM-DD)")
    parser.add_argument("--live", action="store_true", help="Run live with price check")
    parser.add_argument("--top-n", type=int, default=15, help="Top N stocks to select")

    args = parser.parse_args()

    if args.full_backtest:
        run_backtest(min_date="2026-01-01", top_n=args.top_n)
    elif args.full_backtest_v2:
        run_backtest_v2(min_date="2026-01-01", top_n=args.top_n)
    elif args.live:
        run_live(date_str=args.date, top_n=args.top_n)
    else:
        run_weekly_selection(date_str=args.date, top_n=args.top_n)
