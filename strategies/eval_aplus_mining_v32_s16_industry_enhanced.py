#!/usr/bin/env python3
"""A+ Factor Mining v32 — Industry-enhanced factors"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ── Industry-neutral lowvol × lowturn ──
    ("v32_ind_lowvol_lowturn", "rank(group_zscore(zscore(negate(ts_std(returns, 10))) * 0.50 + zscore(negate(turnover_rate_f)) * 0.50, industry))"),

    # ── Industry-neutral value composite ──
    ("v32_ind_val", "rank(group_zscore(zscore(negate(pb)) * 0.40 + zscore(negate(pe)) * 0.30 + zscore(negate(ps_ttm)) * 0.30, industry))"),

    # ── Industry-neutral reversal ──
    ("v32_ind_rev", "rank(group_zscore(zscore(negate(ts_mean(returns, 5))) + zscore(negate(buy_lg_amount)), industry))"),

    # ── Industry-neutral momentum ──
    ("v32_ind_mom", "rank(group_zscore(zscore(ts_mean(returns, 10)) + zscore(negate(ts_std(returns, 10))) + zscore(negate(turnover_rate_f)), industry))"),

    # ── Industry dispersion × lowvol ──
    ("v32_disp_lowvol", "rank(mul(negate(ts_std(returns, 10)), ts_std(group_zscore(returns, industry), 10)))"),

    # ── Industry crowding reversal (industry rank mean reversion) ──
    ("v32_ind_crowd_rev", "rank(negate(group_zscore(ts_mean(returns, 10), industry)))"),

    # ── Industry buy-large reversal ──
    ("v32_ind_buylg", "rank(group_zscore(zscore(negate(buy_lg_amount)) + zscore(negate(ts_mean(returns, 5))), industry))"),

    # ── Industry momentum decay ──
    ("v32_ind_mom_decay", "rank(group_zscore(decay_linear(ts_mean(returns, 10), 5) + zscore(negate(turnover_rate_f)), industry))"),

    # ── Industry value momentum ──
    ("v32_ind_val_mom", "rank(group_zscore(zscore(negate(pb)) * 0.50 + zscore(ts_mean(returns, 10)) * 0.50, industry))"),

    # ── Industry lowvol + value momentum ──
    ("v32_ind_lowvol_val", "rank(group_zscore(zscore(negate(ts_std(returns, 10))) * 0.50 + zscore(negate(pb)) * 0.50, industry))"),

    # ── Industry turnover decay + vol ──
    ("v32_ind_turn_vol", "rank(group_zscore(zscore(negate(turnover_rate_f)) * 0.50 + zscore(negate(ts_std(returns, 10))) * 0.50, industry))"),

    # ── Industry composite: lowvol + val + rev ──
    ("v32_ind_composite", "rank(group_zscore(zscore(negate(ts_std(returns, 10))) * 0.30 + zscore(negate(pb)) * 0.30 + zscore(negate(turnover_rate_f)) * 0.20 + zscore(negate(ts_mean(returns, 5))) * 0.20, industry))"),

    # ── Industry-neutral dispersion (high disp => sell) ──
    ("v32_ind_disp_neg", "rank(negate(ts_std(group_zscore(returns, industry), 10)))"),

    # ── Industry zscore of lowvol_value ──
    ("v32_ind_z_lowvol_val", "rank(industry_zscore(mul(negate(ts_std(returns, 10)), negate(pb))))"),

    # ── Industry rotation signal ──
    ("v32_ind_rotation", "rank(ts_delta(group_zscore(ts_mean(returns, 10), industry), 5))"),

    # ── Industry-neutral defense ──
    ("v32_ind_defense", "rank(group_zscore(zscore(negate(ts_std(returns, 10))) * 0.40 + zscore(negate(turnover_rate_f)) * 0.30 + zscore(negate(ts_corr(volume, close, 10))) * 0.30, industry))"),

    # ── Industry intra-value (PB/PE within industry) ──
    ("v32_ind_intra_value", "rank(group_zscore(zscore(negate(pb)) + zscore(negate(pe)), industry))"),

    # ── Industry lowvol × dispersion ──
    ("v32_ind_lowvol_disp", "rank(mul(negate(ts_std(returns, 10)), negate(ts_std(group_zscore(returns, industry), 10))))"),

    # ── Industry quality lowvol ──
    ("v32_ind_quality", "rank(group_zscore(zscore(negate(ts_std(returns, 10))) * 0.35 + zscore(negate(turnover_rate_f)) * 0.25 + zscore(negate(buy_lg_amount)) * 0.20 + zscore(negate(pe)) * 0.20, industry))"),

    # ── Industry CS momentum (simple group mean rank) ──
    ("v32_ind_cs_mom_enh", "rank(group_zscore(ts_mean(returns, 10), industry) + zscore(negate(ts_std(returns, 10))) * 0.30)"),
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
    print(f"Evaluating {len(EXPRESSIONS)} v32 on {args.pool} h={args.horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v32_s16_industry_enhanced_{args.pool}_h{args.horizon}.json")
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
