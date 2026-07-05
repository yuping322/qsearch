"""A4_ref clean long-only baseline — SSOT engine with period options."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from strategies.a4_ref_factor import A4RefFactor
from qsearch.engine._long_only_backtest import long_only_backtest, LongOnlyConfig

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "output", "a4_ref_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

PERIODS = {
    "full": ("2010-04-02", "2026-06-22"),
    "2024plus": ("2024-01-01", "2026-06-22"),
}

f = A4RefFactor(margin_window=5, industry_neutral=False)
f.load_data()

sig = f._signal_df[["trade_date", "stock_code", "signal"]].copy()
factor_wide = sig.pivot_table(index="trade_date", columns="stock_code", values="signal")

ret = f._returns_df.copy()
ret_wide = ret.pivot_table(index="trade_date", columns="stock_code", values="pct_change") / 100.0

results = {}
for pname, (pstart, pend) in PERIODS.items():
    s, e = pd.Timestamp(pstart), pd.Timestamp(pend)
    dates = factor_wide.index.intersection(ret_wide.index)
    dates = [d for d in dates if s <= d <= e]
    if len(dates) < 60:
        results[pname] = {"error": f"insufficient dates ({len(dates)})"}
        continue

    cfg = LongOnlyConfig(rebalance_freq=5, top_k=20, cost_rate=0.003, min_stocks=10)
    result = long_only_backtest(factor_wide.loc[dates], ret_wide.loc[dates], cfg)

    out = {
        "generated_by": "scripts/a4_phase0_baseline.py",
        "period": {"start": str(dates[0].date()), "end": str(dates[-1].date()),
                   "n_days": len(dates)},
        "annual_return": round(result.annual_return, 4),
        "annual_sharpe": round(result.annual_sharpe, 4),
        "max_drawdown": round(result.max_drawdown, 4),
        "avg_turnover": round(result.avg_turnover, 4),
        "win_rate": round(result.win_rate, 4),
        "total_return": round(result.total_return, 4),
        "n_rebalances": result.n_rebalances,
    }
    results[pname] = out

    # Save NAV
    result.nav.to_csv(os.path.join(OUT_DIR, f"baseline_{pname}_nav.csv"), header=True)
    result.benchmark_nav.to_csv(os.path.join(OUT_DIR, f"baseline_{pname}_bm.csv"), header=True)

path = os.path.join(OUT_DIR, "baseline_long_only_clean.json")
with open(path, "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))

# Compare with existing production bt (2024-2026)
ref_path = os.path.join(OUT_DIR, "long_only_production_bt.json")
if os.path.exists(ref_path) and "2024plus" in results:
    ref = json.load(open(ref_path))
    r = results["2024plus"]
    ref_ret = ref["performance"]["annual_return"]
    ref_sharpe = ref["performance"]["sharpe"]
    ref_mdd = ref["performance"]["max_drawdown"]
    print(f"\n  === Comparison with long_only_production_bt (2024+) ===")
    print(f"    Annual Ret : {r['annual_return']:.2%}  vs  {ref_ret:.2%}")
    print(f"    Sharpe     : {r['annual_sharpe']:.2f}  vs  {ref_sharpe:.2f}")
    print(f"    MaxDD      : {r['max_drawdown']:.2%}  vs  {ref_mdd:.2%}")
    diff_ret = abs(r['annual_return'] - ref_ret) / max(abs(ref_ret), 0.001)
    diff_sharpe = abs(r['annual_sharpe'] - ref_sharpe) / max(abs(ref_sharpe), 0.001)
    print(f"    Rel diff (ret/sharpe): {diff_ret:.1%} / {diff_sharpe:.1%}")
    if diff_ret < 0.5 and diff_sharpe < 0.5:
        print("  => CONSISTENT (diff < 50%). Proceed to Phase 1.")
    else:
        print("  => DIVERGENCE > 50%. Audit needed.")
