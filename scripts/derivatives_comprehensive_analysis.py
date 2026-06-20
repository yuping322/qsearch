#!/usr/bin/env python3
"""
Derivatives Factor Comprehensive Analysis
==========================================
Combines best derivative factors for stock selection and analyzes recent performance.

Usage:
    python scripts/derivatives_comprehensive_analysis.py --pool csi500
    python scripts/derivatives_comprehensive_analysis.py --pool hs300
"""
import argparse, json, logging, sys, time, traceback
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("derivatives_analysis")
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "output"

from qsearch.lib.expression import compute_factor_values

# ─── Best Factor Selection (from eval_derivatives_factors.py CSI500 results) ───
# Using factors with IC>0.01 and IR>0.10, consistent history (>1500 days)
BEST_FACTORS_CSI500 = [
    ("(-1)*if_basis_csi500 * rank(amount)", "basis_vol_ic"),
    ("(-1)*qvix_300 * rank(-ts_std(returns,20))", "iv_lowvol_300"),
    ("(-1)*qvix_50 * rank(-ts_std(returns,20))", "iv_lowvol_50"),
    ("(-1)*pcr_50etf * rank(-ts_std(returns,20))", "pcr_lowvol_50"),
    ("(-1)*pcr_300etf * rank(-ts_std(returns,20))", "pcr_lowvol_300"),
    ("(-1)*(if_basis_csi500+qvix_50)*rank(-ts_std(returns,20))", "basis_iv_lowvol"),
    ("(-1)*if_basis_csi500 * rank(ts_mean(returns,20))", "basis_mom_rk_ic"),
    ("(-1)*hv_iv_spread * rank(amount)", "hv_iv_volume"),
    ("(-1)*if_basis * rank(amount)", "basis_vol_if"),
    ("(-1)*(if_basis_csi500+qvix_300+pcr_50etf)/3*rank(-ts_std(returns,20))", "composite_risk_lowvol"),
]

BEST_FACTORS_HS300 = [
    ("(-1)*if_basis_csi500 * rank(amount)", "basis_vol_ic"),
    ("(-1)*pcr_300etf * rank(-ts_std(returns,20))", "pcr_lowvol_300"),
    ("(-1)*qvix_300 * rank(-ts_std(returns,20))", "iv_lowvol_300"),
    ("(-1)*(if_basis_csi500+qvix_300+pcr_50etf)/3*rank(-ts_std(returns,20))", "composite_risk_lowvol"),
    ("(-1)*pcr_50etf * rank(-ts_std(returns,20))", "pcr_lowvol_50"),
    ("(-1)*qvix_50 * rank(-ts_std(returns,20))", "iv_lowvol_50"),
    ("(-1)*(if_basis_csi500+qvix_50)*rank(-ts_std(returns,20))", "basis_iv_lowvol"),
    ("(-1)*hv_iv_spread * rank(amount)", "hv_iv_volume"),
    ("(-1)*if_basis_csi500 * rank(ts_mean(returns,20))", "basis_mom_rk_ic"),
]


def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    df = dp.load_price_data(pool, start_date, end_date)
    if len(df) == 0:
        logger.error("No data loaded")
        return pd.DataFrame()
    ca_cols = [c for c in df.columns if c in {
        "if_basis","if_basis_csi500","if_basis_csi1000","ih_basis",
        "qvix_300","qvix_500","qvix_50","hv_iv_spread",
        "pcr_50etf","pcr_300etf","pcr_500etf"}]
    logger.info("Loaded %d stocks, %d dates, cross-asset cols: %s",
                df["stock_code"].nunique(), df["trade_date"].nunique(), ca_cols)
    for col in ca_cols:
        valid = df[col].notna().sum()
        logger.info("  %s: %d valid days", col, valid)
    return df


def compute_combined_signal(df: pd.DataFrame, factors: list, top_k: int = 8) -> pd.DataFrame:
    """Compute equal-weighted rank signal from top-K best factors."""
    all_ranks = []
    for expr, name in factors[:top_k]:
        try:
            fv = compute_factor_values(expr, df)
            if fv is None or not isinstance(fv, pd.Series):
                continue
            rank_df = pd.DataFrame({
                "trade_date": df["trade_date"],
                "stock_code": df["stock_code"],
                f"{name}_rank": fv.groupby(df["trade_date"]).rank(pct=True),
            })
            all_ranks.append(rank_df.set_index(["trade_date", "stock_code"])[f"{name}_rank"])
            logger.info("  + %s: OK", name)
        except Exception as e:
            logger.warning("  - %s: %s", name, e)
            continue

    if not all_ranks:
        return pd.DataFrame()

    combined = pd.concat(all_ranks, axis=1)
    combined["combined_signal"] = combined.mean(axis=1)
    combined["n_factors"] = combined.notna().sum(axis=1)
    return combined.reset_index()


def select_stocks(signal_df: pd.DataFrame, long_pct: float = 0.1, short_pct: float = 0.1) -> dict:
    """Select long/short stocks per date."""
    selection = {}
    for date in sorted(signal_df["trade_date"].unique()):
        day = signal_df[signal_df["trade_date"] == date].copy()
        # Must have at least 3 factors active
        day = day[day["n_factors"] >= 3].copy()
        if len(day) < 20:
            continue
        n_long = max(int(len(day) * long_pct), 5)
        n_short = max(int(len(day) * short_pct), 5)

        day = day.sort_values("combined_signal", ascending=False)
        top = day.head(n_long)
        bot = day.tail(n_short)

        selection[date] = {
            "top": top[["stock_code", "combined_signal", "n_factors"]].values.tolist(),
            "bottom": bot[["stock_code", "combined_signal", "n_factors"]].values.tolist(),
            "n_total": len(day),
        }
    return selection


def analyze_performance(selection: dict, df: pd.DataFrame, horizon: int = 5, lookback_weeks: int = 8) -> dict:
    """Analyze recent weeks performance of selected stocks."""
    # Compute forward returns
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    fwd_col = f"ret_{horizon}d"
    if fwd_col not in df.columns:
        df[fwd_col] = df.groupby("stock_code")["close"].pct_change(periods=-horizon).shift(-horizon)

    # Returns lookup
    ret_map = df.set_index(["trade_date", "stock_code"])[fwd_col].to_dict()
    close_map = df.set_index(["trade_date", "stock_code"])["close"].to_dict()

    perf = {}
    sorted_dates = sorted(selection.keys())
    recent = [d for d in sorted_dates if d >= pd.Timestamp.now() - pd.Timedelta(days=lookback_weeks * 7)]

    for date in recent:
        day = selection[date]
        top_returns = []
        top_closes = []
        for code, sig, nf in day["top"]:
            ret = ret_map.get((date, code), np.nan)
            close = close_map.get((date, code), np.nan)
            top_returns.append((code, ret, sig, close))

        bottom_returns = []
        for code, sig, nf in day["bottom"]:
            ret = ret_map.get((date, code), np.nan)
            close = close_map.get((date, code), np.nan)
            bottom_returns.append((code, ret, sig, close))

        valid_top = [r for r in top_returns if not np.isnan(r[1])]
        valid_bot = [r for r in bottom_returns if not np.isnan(r[1])]

        if valid_top and valid_bot:
            perf[date] = {
                "n_top": len(valid_top),
                "n_bottom": len(valid_bot),
                "top_mean_ret": np.mean([r[1] for r in valid_top]),
                "bottom_mean_ret": np.mean([r[1] for r in valid_bot]),
                "spread": np.mean([r[1] for r in valid_top]) - np.mean([r[1] for r in valid_bot]),
                "top_stocks": [(r[0], round(r[1]*100, 2), round(r[3], 2)) for r in valid_top[:10]],
                "bottom_stocks": [(r[0], round(r[1]*100, 2), round(r[3], 2)) for r in valid_bot[:5]],
            }

    # Overall stats
    spreads = [v["spread"] for v in perf.values()]
    top_rets = [v["top_mean_ret"] for v in perf.values()]
    bot_rets = [v["bottom_mean_ret"] for v in perf.values()]

    stats = {
        "n_trading_days": len(perf),
        "avg_spread": np.mean(spreads) if spreads else 0,
        "std_spread": np.std(spreads) if spreads else 0,
        "avg_top_return": np.mean(top_rets) if top_rets else 0,
        "avg_bottom_return": np.mean(bot_rets) if bot_rets else 0,
        "win_rate": np.mean([s > 0 for s in spreads]) if spreads else 0,
        "cumulative_spread": np.cumsum(spreads).tolist() if spreads else [],
        "best_day": {"date": str(max(perf, key=lambda d: perf[d]["spread"])) if perf else "", "spread": max(spreads) if spreads else 0},
        "worst_day": {"date": str(min(perf, key=lambda d: perf[d]["spread"])) if perf else "", "spread": min(spreads) if spreads else 0},
    }
    return {"perf": perf, "stats": stats, "dates": [str(d.date()) for d in recent]}


def generate_report(pool: str, selection: dict, perf_analysis: dict, factors_used: list):
    """Generate comprehensive markdown report."""
    lines = []
    lines.append(f"# 衍生品因子综合选股报告 — {pool.upper()}")
    lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"")
    lines.append(f"## 使用的因子")
    lines.append(f"")
    lines.append(f"| 因子 | 表达式 |")
    lines.append(f"|------|----------|")
    for expr, name in factors_used:
        lines.append(f"| {name} | `{expr[:60]}...` |")
    lines.append(f"")

    # Performance stats
    stats = perf_analysis["stats"]
    lines.append(f"## 近期表现 ({len(perf_analysis['dates'])}个交易日)")
    lines.append(f"")
    lines.append(f"| 统计量 | 多头 | 空头 | 多空差 |")
    lines.append(f"|--------|------|------|--------|")
    lines.append(f"| 平均5日收益 | {stats['avg_top_return']*100:+.2f}% | {stats['avg_bottom_return']*100:+.2f}% | {stats['avg_spread']*100:+.2f}% |")
    lines.append(f"| 胜率(多空差>0) | | | {stats['win_rate']*100:.0f}% |")
    lines.append(f"| 最佳日多空差 | | | {stats['best_day']['spread']*100:+.2f}% ({stats['best_day']['date']}) |")
    lines.append(f"| 最差日多空差 | | | {stats['worst_day']['spread']*100:+.2f}% ({stats['worst_day']['date']}) |")
    lines.append(f"")
    lines.append(f"### 日度表现")
    lines.append(f"")
    lines.append(f"| 日期 | 多头收益 | 空头收益 | 多空差 | Top Stocks |")
    lines.append(f"|------|----------|----------|--------|------------|")

    sorted_dates = sorted(perf_analysis["perf"].keys())
    for date in sorted_dates[-20:]:
        d = perf_analysis["perf"][date]
        top_str = ", ".join([s[0] for s in d["top_stocks"][:5]])
        lines.append(f"| {date.strftime('%Y-%m-%d')} | {d['top_mean_ret']*100:+.2f}% | {d['bottom_mean_ret']*100:+.2f}% | {d['spread']*100:+.2f}% | {top_str} |")
    lines.append(f"")

    # Latest stock picks
    latest = max(perf_analysis["perf"].keys()) if perf_analysis["perf"] else None
    if latest:
        ld = perf_analysis["perf"][latest]
        lines.append(f"## 最新选股 ({latest.strftime('%Y-%m-%d')})")
        lines.append(f"")
        lines.append(f"### Top 15 多头")
        lines.append(f"")
        lines.append(f"| 排名 | 代码 | 信号值 | 买入价 |")
        lines.append(f"|------|------|--------|--------|")
        for i, (code, ret_str, close) in enumerate(ld["top_stocks"][:15], 1):
            lines.append(f"| {i} | {code} | {ret_str} | {close} |")
        lines.append(f"")
        lines.append(f"### Bottom 5 空头")
        lines.append(f"")
        lines.append(f"| 排名 | 代码 | 信号值 | 买入价 |")
        lines.append(f"|------|------|--------|--------|")
        for i, (code, ret_str, close) in enumerate(ld["bottom_stocks"][:5], 1):
            lines.append(f"| {i} | {code} | {ret_str} | {close} |")
        lines.append(f"")

        # Full top picks for latest date
        lines.append(f"### 最新全量 Top 20")
        lines.append(f"")
        latest_sel = selection[latest]
        for i, (code, sig, nf) in enumerate(latest_sel["top"][:20], 1):
            lines.append(f"{i}. **{code}** (signal={sig:.4f}, {int(nf)} factors)")
        lines.append(f"")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500", choices=["hs300", "csi500"])
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--end-date", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--top-k", type=int, default=8, help="Number of factors to combine")
    parser.add_argument("--lookback-weeks", type=int, default=12, help="Recent weeks for perf analysis")
    args = parser.parse_args()

    pool = args.pool
    factors = BEST_FACTORS_CSI500 if pool == "csi500" else BEST_FACTORS_HS300

    logger.info("=" * 60)
    logger.info("Derivatives Factor Comprehensive Analysis")
    logger.info(f"  Pool: {pool}")
    logger.info(f"  Period: {args.start_date} ~ {args.end_date}")
    logger.info(f"  Top-K factors: {args.top_k}")
    logger.info("=" * 60)

    # Load data
    df = load_data(pool, args.start_date, args.end_date)
    if len(df) == 0:
        return

    # Compute combined signal
    logger.info("Computing combined signal from %d factors...", min(args.top_k, len(factors)))
    t0 = time.time()
    signal_df = compute_combined_signal(df, factors, top_k=args.top_k)
    logger.info("Signal computed: %d rows (%.1fs)", len(signal_df), time.time() - t0)

    if len(signal_df) == 0:
        logger.error("Failed to compute combined signal")
        return

    # Select stocks
    logger.info("Selecting stocks...")
    selection = select_stocks(signal_df, long_pct=0.1, short_pct=0.1)
    logger.info("Selection: %d trading days", len(selection))

    # Analyze recent performance
    logger.info("Analyzing recent performance...")
    perf_analysis = analyze_performance(selection, df, horizon=5, lookback_weeks=args.lookback_weeks)
    stats = perf_analysis["stats"]

    # Print summary
    print(f"\n{'='*70}")
    print(f"  衍生品因子综合选股 — {pool.upper()}")
    print(f"{'='*70}")
    print(f"  统计期间: {args.start_date} ~ {args.end_date}")
    print(f"  因子数量: {min(args.top_k, len(factors))}")
    print(f"")
    print(f"  近期表现 ({len(perf_analysis['dates'])}个交易日):")
    print(f"    多空平均收益差: {stats['avg_spread']*100:+6.2f}%")
    print(f"    多空胜率: {stats['win_rate']*100:.0f}%")
    print(f"    平均多头收益: {stats['avg_top_return']*100:+6.2f}%")
    print(f"    最佳日: {stats['best_day']['date']} ({stats['best_day']['spread']*100:+6.2f}%)")
    print(f"    最差日: {stats['worst_day']['date']} ({stats['worst_day']['spread']*100:+6.2f}%)")
    print(f"")

    # Latest picks
    sorted_dates = sorted(selection.keys())
    for date in sorted_dates[-5:]:
        day = selection[date]
        day_ret = perf_analysis["perf"].get(date, {})
        spread_display = f"多空差={day_ret['spread']*100:+6.2f}%" if "spread" in day_ret else ""
        print(f"  {date.strftime('%Y-%m-%d')} ({day['n_total']} stocks eligible) {spread_display}")
        top_codes = [s[0] for s in day["top"][:10]]
        print(f"    Top: {' '.join(top_codes)}")
        bot_codes = [s[0] for s in day["bottom"][:5]]
        print(f"    Bot: {' '.join(bot_codes)}")
        print()

    # Generate report
    report = generate_report(pool, selection, perf_analysis, factors[:args.top_k])
    report_path = OUTPUT / f"derivatives_comprehensive_{pool}.md"
    with open(report_path, "w") as f:
        f.write(report)
    logger.info("Report saved to %s", report_path)

    # Save raw data
    sel_out = OUTPUT / f"derivatives_selection_{pool}_v2.csv"
    signal_df.to_csv(sel_out, index=False)
    logger.info("Selection data saved to %s", sel_out)

    # Also save JSON summary
    summary = {
        "pool": pool,
        "analysis_date": args.end_date,
        "n_factors": min(args.top_k, len(factors)),
        "n_trading_days": stats.get("n_trading_days", 0),
        "avg_spread_pct": round(stats["avg_spread"]*100, 2),
        "win_rate_pct": round(stats["win_rate"]*100, 0),
        "avg_top_return_pct": round(stats["avg_top_return"]*100, 2),
        "best_day": stats["best_day"],
        "worst_day": stats["worst_day"],
        "latest_picks": {},
    }
    if sorted_dates:
        latest = sorted_dates[-1]
        summary["latest_date"] = str(latest.date())
        summary["latest_picks"]["top"] = selection[latest]["top"][:20]
        summary["latest_picks"]["bottom"] = selection[latest]["bottom"][:5]
    json_path = OUTPUT / f"derivatives_comprehensive_{pool}.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("JSON summary saved to %s", json_path)


if __name__ == "__main__":
    main()
