#!/usr/bin/env python3
"""A+ Factor Mining v33 — K-line shape + momentum combos"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ── Range + lowvol momentum ──
    ("v33_range_lowvol_mom", "rank(mul(negate(ts_mean(div(sub(high, low), close), 10)), mul(negate(ts_std(returns, 10)), ts_mean(returns, 10))))"),

    # ── Vol-cov + lowvol (cov lowvol mul) ──
    ("v33_volcov_lowvol", "rank(mul(negate(ts_corr(volume, close, 10)), negate(ts_std(returns, 10))))"),

    # ── VWAP + range composite ──
    ("v33_vwap_range_mom", "rank(zscore(negate(ts_mean(div(sub(high, low), close), 10))) * 0.40 + zscore(negate(ts_corr(close, vwap, 10))) * 0.30 + zscore(ts_mean(returns, 10)) * 0.30)"),

    # ── Consensus lowvol + range ──
    ("v33_consensus_lowvol_range", "rank(zscore(negate(ts_std(returns, 10))) * 0.40 + zscore(negate(ts_corr(volume, close, 10))) * 0.30 + zscore(negate(ts_mean(div(sub(high, low), close), 10))) * 0.30)"),

    # ── Shadow composite (upper + lower) × lowvol ──
    ("v33_shadow_composite", "rank(zscore(div(sub(close, low), sub(high, low))) * 0.40 + zscore(negate(ts_std(returns, 10))) * 0.30 + zscore(negate(ts_mean(div(sub(high, low), close), 10))) * 0.30)"),

    # ── Range + turn + PB (K-line defense) ──
    ("v33_range_turn_pb", "rank(zscore(negate(ts_mean(div(sub(high, low), close), 10))) * 0.30 + zscore(negate(turnover_rate_f)) * 0.35 + zscore(negate(pb)) * 0.35)"),

    # ── Lower shadow × lowvol ├─
    ("v33_lower_shadow_lowvol", "rank(mul(div(sub(close, low), sub(high, low)), negate(ts_std(returns, 10))))"),

    # ── Upper shadow + momentum ──
    ("v33_upper_shadow_mom", "rank(zscore(div(sub(high, close), sub(high, low))) * 0.50 + zscore(ts_mean(returns, 10)) * 0.50)"),

    # ── Intraday range std + lowvol ──
    ("v33_range_std_lowvol", "rank(mul(negate(ts_std(div(sub(high, low), close), 10)), negate(ts_std(returns, 10))))"),

    # ── Volume covariance + momentum composite ──
    ("v33_volcov_mom", "rank(zscore(negate(ts_corr(volume, close, 10))) * 0.40 + zscore(ts_mean(returns, 10)) * 0.30 + zscore(negate(ts_std(returns, 10))) * 0.30)"),

    # ── VWAP deviation (price below vwap) ──
    ("v33_vwap_dev", "rank(negate(ts_mean(div(sub(close, vwap), vwap), 10)))"),

    # ── VWAP deviation + lowvol ──
    ("v33_vwap_dev_lowvol", "rank(mul(negate(ts_mean(div(sub(close, vwap), vwap), 10)), negate(ts_std(returns, 10))))"),

    # ── HL std + returns consensus ──
    ("v33_hl_ret_consensus", "rank(mul(negate(ts_std(div(sub(high, low), close), 10)), negate(ts_mean(returns, 10))))"),

    # ── Accelerating decline + volume confirmation ──
    ("v33_decline_volconf", "rank(mul(negate(ts_mean(returns, 5)), ts_corr(volume, close, 10)))"),

    # ── Range expansion + lowvol ──
    ("v33_range_expand_lowvol", "rank(mul(ts_delta(ts_mean(div(sub(high, low), close), 10), 5), negate(ts_std(returns, 10))))"),

    # ── K-line body + momentum ──
    ("v33_body_mom", "rank(zscore(abs(div(sub(close, open), sub(high, low)))) * 0.40 + zscore(ts_mean(returns, 10)) * 0.30 + zscore(negate(ts_std(returns, 10))) * 0.30)"),

    # ── Close location (near high) + momentum ──
    ("v33_close_high_mom", "rank(zscore(div(sub(close, low), sub(high, low))) * 0.40 + zscore(ts_mean(returns, 10)) * 0.30 + zscore(negate(ts_std(returns, 10))) * 0.30)"),

    # ── Gap + volume momentum ──
    ("v33_gap_vol_mom", "rank(mul(div(sub(open, pre_close), pre_close), zscore(negate(ts_corr(volume, close, 10)))))"),

    # ── Three K-line pattern (consecutive low shadows) ──
    ("v33_lower_shadow_3d", "rank(ts_mean(div(sub(close, low), sub(high, low)), 3))"),

    # ── VWAP + volume covariance ──
    ("v33_vwap_volcov", "rank(mul(negate(ts_corr(close, vwap, 10)), negate(ts_corr(volume, close, 10))))"),
]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"Evaluating {len(EXPRESSIONS)} v33 on {args.pool} h={args.horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v33_s17_candle_momentum_{args.pool}_h{args.horizon}.json")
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
