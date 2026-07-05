"""A4_ref v2 生产版: SSOT 引擎 + 行业中性化 + ST/涨跌停过滤."""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from strategies.a4_ref_factor import A4RefFactor
from qsearch.engine._long_only_backtest import long_only_backtest, LongOnlyConfig
from qsearch.lib._neutralize_core import industry_neutralize

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "output", "a4_ref_analysis")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print("[Phase 3] A4_ref Production v2 baseline")

    factor = A4RefFactor(margin_window=5, industry_neutral=True, vol_scale=True)
    factor.load_data()

    sig = factor._signal_df[["trade_date", "stock_code", "signal", "mr_ma"]].copy()
    print(f"  Raw signal: {len(sig):,} rows, {sig['trade_date'].nunique()} dates")

    if factor._industry_map:
        sig["industry"] = sig["stock_code"].map(
            lambda c: factor._industry_map.get(c, {}).get("industry", "Unknown")
        )
        sig["signal_neu"] = industry_neutralize(
            sig.set_index(["trade_date", "stock_code"])["signal"],
            sig.set_index(["trade_date", "stock_code"])["industry"],
            method="demean", min_group_size=3, fallback="zero",
        ).values
    else:
        sig["signal_neu"] = sig["signal"]

    try:
        nm = pd.read_parquet(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                           "data", "stock_names.parquet"))
        st_codes = set(nm[nm["name"].str.contains("ST", na=False)]["stock_code"])
        print(f"  Filtered {len(st_codes)} ST stocks")
        sig = sig[~sig["stock_code"].isin(st_codes)]
    except Exception as e:
        print(f"  Warning: ST filter skipped ({e})")

    for label, col in [("raw", "signal"), ("neu", "signal_neu")]:
        wide = sig.pivot_table(index="trade_date", columns="stock_code", values=col)
        print(f"  Factor wide ({label}): {wide.shape}")

        ret = factor._returns_df.copy()
        ret_wide = ret.pivot_table(index="trade_date", columns="stock_code", values="pct_change") / 100.0
        common = wide.index.intersection(ret_wide.index)
        print(f"  Common dates: {len(common)}")

        cfg = LongOnlyConfig(rebalance_freq=5, top_k=20, cost_rate=0.003, min_stocks=10)
        result = long_only_backtest(wide.loc[common], ret_wide.loc[common], cfg)
        s = result.summary_dict()
        s["_meta"] = {"generated_by": "strategies/a4_ref_production_v2.py", "signal": label}
        result.nav.to_csv(os.path.join(OUT_DIR, f"v2_{label}_nav.csv"), header=True)
        result.benchmark_nav.to_csv(os.path.join(OUT_DIR, f"v2_{label}_bm.csv"), header=True)

        print(f"    {label}: AnnRet={s['annual_return_pct']:.2f}%, Sharpe={s['annual_sharpe']:.3f}, "
              f"MaxDD={s['max_drawdown_pct']:.2f}%, Turnover={s['avg_turnover']:.2%}")

        with open(os.path.join(OUT_DIR, f"v2_{label}.json"), "w") as fh:
            json.dump(s, fh, indent=2)

    ref_path = os.path.join(OUT_DIR, "long_only_production_bt.json")
    if os.path.exists(ref_path):
        ref = json.load(open(ref_path))
        print(f"\n  === Gated production BT (a4_long_only_production) ===")
        print(f"    AnnRet={ref['performance']['annual_return']:.2%}, "
              f"Sharpe={ref['performance']['sharpe']:.2f}, "
              f"MaxDD={ref['performance']['max_drawdown']:.2%}")
        for label in ["raw", "neu"]:
            p = json.load(open(os.path.join(OUT_DIR, f"v2_{label}.json")))
            print(f"  v2 {label}: AnnRet={p['annual_return_pct']:.2f}%, "
                  f"Sharpe={p['annual_sharpe']:.3f}, MaxDD={p['max_drawdown_pct']:.2f}%")
        print("  Note: production BT includes 4 gates + vol targeting (not in v2).")
    else:
        print("\n  [Info] long_only_production_bt.json not found")


if __name__ == "__main__":
    main()
