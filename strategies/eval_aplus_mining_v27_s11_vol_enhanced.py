#!/usr/bin/env python3
"""A+ Factor Mining v27 — Volatility-enhanced"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [('v27_hl_std_5', 'rank(ts_std(div(sub(high, low), close), 5))'), ('v27_hl_std_10', 'rank(ts_std(div(sub(high, low), close), 10))'), ('v27_hl_std_20', 'rank(ts_std(div(sub(high, low), close), 20))'), ('v27_range_vol_corr_10', 'rank(ts_corr(div(sub(high, low), close), volume, 10))'), ('v27_range_vol_corr_20', 'rank(ts_corr(div(sub(high, low), close), volume, 20))'), ('v27_range_ret_corr_10', 'rank(ts_corr(div(sub(high, low), close), returns, 10))'), ('v27_ret_vol_corr_10', 'rank(ts_corr(returns, ts_std(returns, 10), 10))'), ('v27_vol_skew_20', 'rank(ts_skew(returns, 20))'), ('v27_vol_cv_10', 'rank(div(ts_std(returns, 10), ts_mean(abs(returns), 10)))'), ('v27_vol_cv_20', 'rank(div(ts_std(returns, 20), ts_mean(abs(returns), 20)))'), ('v27_max_drawdown_20', 'rank(negate(ts_min(returns, 20)))'), ('v27_max_drawdown_60', 'rank(negate(ts_min(returns, 60)))'), ('v27_vol_up_ratio_10', 'rank(div(ts_mean(ts_delta(close, 1), 10), ts_std(returns, 10)))'), ('v27_vol_down_ratio_10', 'rank(div(negate(ts_mean(negate(ts_delta(close, 1)), 10)), ts_std(returns, 10)))'), ('v27_vol_asymmetry_10', 'rank(ts_corr(returns, abs(returns), 10))'), ('v27_vol_regime_5', 'rank(zscore(ts_std(returns, 5)) + zscore(negate(ts_mean(returns, 5))))'), ('v27_vol_regime_10', 'rank(zscore(ts_std(returns, 10)) + zscore(negate(ts_mean(returns, 10))))'), ('v27_vol_low_ret_mul', 'rank(mul(negate(ts_std(returns, 10)), ts_mean(returns, 10)))'), ('v27_vol_high_ret_mul', 'rank(mul(ts_std(returns, 10), ts_mean(returns, 10)))'), ('v27_hv_spread', 'rank(div(ts_std(returns, 20), ts_std(returns, 5)))'), ('v27_rv_mapped', 'rank(mul(ts_std(returns, 20), rv_300_20d))'), ('v27_iv_mapped', 'rank(mul(ts_std(returns, 20), iv_300))'), ('v27_vol_range_20', 'rank(ts_mean(div(sub(high, low), close), 20))'), ('v27_vol_range_accel', 'rank(ts_delta(ts_std(div(sub(high, low), close), 10), 5))'), ('v27_vol_ratio_std', 'rank(ts_std(div(volume, adv20), 10))'), ('v27_vol_ratio_std_20', 'rank(ts_std(div(volume, adv20), 20))'), ('v27_vol_composite', 'rank(zscore(ts_std(returns, 10)) + zscore(ts_std(div(sub(high, low), close), 10)) + zscore(ts_std(div(volume, adv20), 10)))')]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"Evaluating {len(EXPRESSIONS)} v27 on {args.pool} h={args.horizon}")
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, start_date=args.start, end_date=args.end, horizon=args.horizon, use_mock_fallback=True)
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({"name": names[i], "expression": formulas[i], "rank_ic": m.get("rank_ic",0) or 0, "ic_ir": m.get("ic_ir",0) or 0, "sharpe": m.get("sharpe",0) or 0, "turnover": m.get("turnover",1.0) or 1.0, "metric_path": m.get("metric_path","mock")})
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v27_s11_vol_enhanced_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "config": vars(args), "n_factors": len(output_results), "results": output_results}, f, indent=2, ensure_ascii=False)
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print(f"\n  Results: pool={args.pool} h={args.horizon}")
    for d in output_results:
        print(f"  {d['name'][:35]:<36s} IC={d['rank_ic']:>+7.4f} IR={d['ic_ir']:>+7.4f} S={d['sharpe']:>+7.4f} {d['metric_path']:<8s}")
    l0_pass = sum(1 for d in output_results if d['metric_path']=="full" and abs(d["rank_ic"])>=0.02)
    print(f"  L0 passed: {l0_pass}/{len(output_results)}  Saved: {out_path}")
if __name__ == "__main__":
    main()
