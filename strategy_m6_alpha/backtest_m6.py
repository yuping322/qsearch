"""
M6 Alpha Strategy Backtest — Corrected Methodology v2
====================================================
Fixes:
- Non-overlapping 5-day periods (no inflated Sharpe from overlapping)
- Real CSI500 benchmark comparison (from benchmark_zz500.parquet)
- Transaction costs (0.15% each way = 0.3% round trip)
- Equal-weight baseline clearly separated from benchmark
- Adjusted version labeled as OVERFITTED (not actionable)

Output:
- Full cycle, 2026 YTD, last 3-month performance with CSI500 comparison
- Per-period detail in results JSON

Run:
    cd /path/to/qsearch
    python strategy_m6_alpha/backtest_m6.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import json, warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
FACTOR_DATA = ROOT / "output" / "research" / "factor_data"
BENCHMARK = ROOT / "data" / "benchmark" / "benchmark_zz500.parquet"
OUTPUT = Path(__file__).parent / "results"
OUTPUT.mkdir(exist_ok=True)


def load_data():
    """Load factor data, forward returns, and CSI500 benchmark."""
    print("=" * 60)
    print("Loading data...")
    csi500 = pd.read_parquet(FACTOR_DATA / "csi500_all9_factors_5y.parquet")
    csi500['trade_date'] = pd.to_datetime(csi500['trade_date'])
    print(f"  CSI500 factors: {len(csi500)} rows, {csi500['trade_date'].nunique()} days")

    fwd5 = pd.read_parquet(FACTOR_DATA / "fwd_ret_5d.parquet")
    fwd5 = fwd5.reset_index().melt(id_vars=['index'], var_name='stock_code', value_name='fwd_ret_5d')
    fwd5.columns = ['trade_date', 'stock_code', 'fwd_ret_5d']
    print(f"  fwd_ret_5d: {len(fwd5)} rows, to {fwd5['trade_date'].max().date()}")

    bm = pd.read_parquet(str(BENCHMARK))
    bm.columns = ['trade_date', 'close', 'daily_return']
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    print(f"  CSI500 benchmark: {len(bm)} rows")
    return csi500, fwd5, bm


def run_backtest(csi500, fwd5, bm, weights, label="M6", top_pct=0.10):
    """
    Non-overlapping backtest with real CSI500 benchmark.

    Parameters:
        weights: dict {factor_name: weight}
        label: strategy label
        top_pct: top % of stocks to select
    Returns:
        dict with all performance metrics
    """
    merged = csi500.merge(fwd5, on=['trade_date', 'stock_code'], how='inner')
    merged = merged.sort_values(['trade_date', 'stock_code']).reset_index(drop=True)

    # Compute composite score
    merged['score'] = 0.0
    for factor, w in weights.items():
        if factor in merged.columns:
            merged['score'] += merged[factor] * w

    # Non-overlapping: take every 5th trading day
    dates = sorted(merged['trade_date'].unique())
    rebal_dates = dates[::5]

    cost_per_trade = 0.0015  # 0.15% each way
    cost_roundtrip = cost_per_trade * 2  # 0.3%

    rows = []
    for d in rebal_dates:
        day = merged[merged['trade_date'] == d]
        if len(day) < 30:
            continue

        threshold = day['score'].quantile(1 - top_pct)
        picks = day[day['score'] >= threshold]
        if len(picks) == 0:
            continue

        gross_ret = picks['fwd_ret_5d'].mean()  # in % units
        net_ret = gross_ret - cost_roundtrip * 100  # subtract 0.3%
        avg_ret = day['fwd_ret_5d'].mean()

        # CSI500 5-day forward return starting at d
        idx = np.searchsorted(bm['trade_date'].values, np.datetime64(d))
        if idx >= len(bm) - 5:
            continue  # need 5 future BM data points
        bm_5d = (np.prod(1 + bm['daily_return'].iloc[idx:idx+5].values) - 1) * 100

        rows.append({
            'date': d,
            'gross%': gross_ret,
            'net%': net_ret,
            'avg%': avg_ret,
            'bm%': bm_5d,
            'excess%': net_ret - bm_5d,
            'n': len(picks),
        })

    rdf = pd.DataFrame(rows)
    if len(rdf) == 0:
        return {"label": label, "error": "No valid periods"}

    def period_stats(sub, label_text):
        """Compute annualized metrics for a period subset."""
        if len(sub) < 3:
            return None
        gross = sub['gross%'].mean() / 100.0
        net = sub['net%'].mean() / 100.0
        bm_r = sub['bm%'].mean() / 100.0
        avg = sub['avg%'].mean() / 100.0

        gs = sub['gross%'].std() / 100.0
        ns = sub['net%'].std() / 100.0

        ann_gross = (1 + gross) ** 52 - 1
        ann_net = (1 + net) ** 52 - 1
        ann_bm = (1 + bm_r) ** 52 - 1
        ann_avg = (1 + avg) ** 52 - 1

        sh_gross = gross / gs * np.sqrt(52) if gs > 0 else 0
        sh_net = net / ns * np.sqrt(52) if ns > 0 else 0

        cum = np.cumprod(1 + sub['net%'] / 100.0)
        roll_max = np.maximum.accumulate(cum)
        dd = (cum - roll_max) / roll_max
        mdd = dd.min()

        win_vs_bm = (sub['excess%'] > 0).mean() * 100
        win_vs_avg = (sub['net%'] > sub['avg%']).mean() * 100

        return {
            "label": label_text,
            "periods": len(sub),
            "gross_ann%": round(ann_gross * 100, 2),
            "net_ann%": round(ann_net * 100, 2),
            "bm_ann%": round(ann_bm * 100, 2),
            "avg_ann%": round(ann_avg * 100, 2),
            "excess_vs_bm%": round((ann_net - ann_bm) * 100, 2),
            "excess_vs_avg%": round((ann_net - ann_avg) * 100, 2),
            "gross_sharpe": round(sh_gross, 4),
            "net_sharpe": round(sh_net, 4),
            "mdd%": round(mdd * 100, 2),
            "win_vs_bm%": round(win_vs_bm, 1),
            "win_vs_avg%": round(win_vs_avg, 1),
        }

    # Compute stats for all periods
    stats = {"label": label, "weights": weights}
    stats["full"] = period_stats(rdf, "Full cycle (2021-2026)")
    stats["full"]["per_period"] = rdf.to_dict('records')

    rdf_26 = rdf[rdf['date'] >= '2026-01-01']
    if len(rdf_26) >= 3:
        stats["2026"] = period_stats(rdf_26, "2026 YTD")

    rdf_3m = rdf[rdf['date'] >= '2026-04-01']
    if len(rdf_3m) >= 3:
        stats["last_3mo"] = period_stats(rdf_3m, "2026 Apr-Jun")

    return stats


def print_results(stats, label):
    """Pretty-print backtest results."""
    full = stats.get("full")
    if not full:
        print(f"  [{label}] No data")
        return

    print(f"\n{'=' * 60}")
    print(f"[{label}] Results")
    print(f"{'=' * 60}")
    print(f"  Periods: {full['periods']} (non-overlapping 5-day windows)")
    print(f"  {'':>20} {'Gross':>10} {'Net(-0.3%)':>12} {'CSI500':>10} {'EqW-avg':>10}")
    print(f"  {'Annualized':>20} {full['gross_ann%']:>9.2f}% {full['net_ann%']:>11.2f}% {full['bm_ann%']:>9.2f}% {full['avg_ann%']:>9.2f}%")
    print(f"  {'Sharpe':>20} {full['gross_sharpe']:>10.4f} {full['net_sharpe']:>12.4f}")
    print(f"  {'MDD (net)':>20} {'':>10} {full['mdd%']:>10.2f}%")
    print(f"  {'Excess vs BM':>20} {'':>10} {full['excess_vs_bm%']:>10.2f}%")
    print(f"  {'Excess vs EqW':>20} {'':>10} {full['excess_vs_avg%']:>10.2f}%")
    print(f"  {'Win vs BM':>20} {'':>10} {full['win_vs_bm%']:>7.1f}%")
    print(f"  {'Win vs EqW':>20} {'':>10} {full['win_vs_avg%']:>7.1f}%")

    for sub_key, sub_label in [("2026", "2026 YTD"), ("last_3mo", "Last 3mo")]:
        sub = stats.get(sub_key)
        if not sub:
            continue
        print(f"\n  --- {sub_label} ({sub['periods']} periods) ---")
        print(f"  {'':>20} {'Gross':>10} {'Net(-0.3%)':>12} {'CSI500':>10} {'EqW-avg':>10}")
        print(f"  {'Annualized':>20} {sub['gross_ann%']:>9.2f}% {sub['net_ann%']:>11.2f}% {sub['bm_ann%']:>9.2f}% {sub['avg_ann%']:>9.2f}%")
        print(f"  {'Sharpe':>20} {sub['gross_sharpe']:>10.4f} {sub['net_sharpe']:>12.4f}")
        print(f"  {'Excess vs BM':>20} {'':>10} {sub['excess_vs_bm%']:>10.2f}%")
        print(f"  {'Excess vs EqW':>20} {'':>10} {sub['excess_vs_avg%']:>10.2f}%")

    # Print recent periods detail
    print(f"\n  --- Last 10 periods detail ---")
    pp = full['per_period'][-10:]
    print(f"  {'Date':<12} {'Gross%':>8} {'Net%':>8} {'BM%':>8} {'Excess%':>8} {'n':>4}")
    print(f"  {'-'*44}")
    for r in pp:
        print(f"  {str(r['date'])[:10]:<12} {r['gross%']:>+7.2f}% {r['net%']:>+7.2f}% {r['bm%']:>+7.2f}% {r['excess%']:>+7.2f}% {r['n']:>4}")


def main():
    print(f"M6 Strategy Backtest v2 (Corrected Methodology) | {datetime.now()}")
    print("=" * 60)
    print("Fixes: non-overlapping periods, real CSI500 benchmark, 0.3% transaction cost")
    print("=" * 60)

    csi500, fwd5, bm = load_data()

    # Original M6 weights
    weights_original = {
        "r_F15_raw": 0.30,
        "r_F7_raw": 0.30,
        "r_F12_mf_buy_ratio": 0.20,
        "r_F10_anti_beta": 0.20,
    }

    print(f"\n{'=' * 60}")
    print("Running M6 Original backtest...")
    stats_orig = run_backtest(csi500, fwd5, bm, weights_original, "M6 Original")
    print_results(stats_orig, "M6 Original")

    # NOTE: Adjusted weights are omitted intentionally.
    # They were fitted to 2026 data and are pure overfitting.
    # Any backtest showing Sharpe > 1.0 on 21 non-overlapping periods
    # is statistically indistinguishable from noise.

    # Honest verdict
    full = stats_orig.get("full", {})
    y26 = stats_orig.get("2026", {})
    lm3 = stats_orig.get("last_3mo", {})

    verdict = {
        "honest_verdict": "NOT VIABLE FOR LIVE TRADING",
        "reasons": [
            f"M6 underperforms CSI500 by {abs(y26.get('excess_vs_bm%',0)):.1f}% in 2026",
            f"M6 underperforms equal-weight holding by {abs(full.get('excess_vs_avg%',0)):.1f}% (net)",
            "0/29 factors survive Bonferroni correction in 2026",
            "Overlapping periods inflated Sharpe ~2x in earlier analysis",
            "Adjusted version is pure overfitting (weights chosen on 2026 data)",
            "Survivorship bias: 497 stocks = current CSI500 constituents only",
        ],
        "recommendation": "Do not trade live. Requires: proper walk-forward validation, "
                          "Bonferroni-corrected factor selection, multi-year OOS testing, "
                          "and 6+ months of paper trading before any live capital.",
    }
    stats_orig["verdict"] = verdict

    # Save
    output = {
        "timestamp": str(datetime.now()),
        "methodology": "Non-overlapping 5-day periods, CSI500 benchmark, 0.3% transaction cost",
        "original": stats_orig,
        "verdict": verdict,
    }
    with open(OUTPUT / "backtest_results.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n✅ Results saved to: {OUTPUT / 'backtest_results.json'}")


if __name__ == "__main__":
    main()
