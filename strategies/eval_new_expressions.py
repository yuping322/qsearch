#!/usr/bin/env python3
"""Evaluate new, optimized expressions beyond the original seed hints.

Based on seed-hint results, we design better variants targeting:
1. Best raw fields (gdhs_change_pct, yjbb_roe, repurchase_amount, cxg_year_flag)
2. Cross-field combinations that showed promise
3. New operator patterns (ts_rank, group_zscore, sigmoid, tanh)
4. Multi-field composites
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# New expressions designed from seed-hint learnings
NEW_EXPRESSIONS = [
    # === 股东户数筹码集中度 (gdhs) - enhanced ===
    ("gdhs_lowvol_smallcap", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(ts_std(returns, 20))), rank(negate(market_cap)))))"),
    ("gdhs_indneutral", "indneutralize(rank(negate(gdhs_change_pct)), industry)"),
    ("gdhs_volume_quiet", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(volume_ratio))))"),
    ("gdhs_momentum_filter", "rank(mul(rank(negate(gdhs_change_pct)), rank(ts_mean(returns, 5))))"),
    ("gdhs_acceleration", "rank(negate(ts_delta(gdhs_change_pct, 5)))"),
    ("gdhs_north", "rank(mul(rank(negate(gdhs_change_pct)), rank(north_net_inflow)))"),
    ("gdhs_zscore_composite", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),

    # === 业绩超预期 (yjbb/yjyg) - enhanced ===
    ("roe_gross_margin", "rank(zscore(yjbb_roe) + zscore(yjbb_gross_margin))"),
    ("roe_lowvol_indneutral", "indneutralize(rank(mul(rank(yjbb_roe), rank(negate(ts_std(returns, 20))))), industry)"),
    ("revenue_profit_growth", "rank(mul(rank(yjbb_revenue_yoy), rank(yjbb_profit_yoy)))"),
    ("roe_stability", "rank(mul(rank(yjbb_roe), rank(negate(ts_std(yjbb_roe, 4)))))"),
    ("earnings_surprise_roe", "rank(mul(rank(yjyg_change_pct), rank(yjbb_roe)))"),
    ("roe_momentum", "rank(mul(rank(yjbb_roe), rank(ts_mean(returns, 20))))"),
    ("revenue_growth_lowvol", "rank(mul(rank(yjbb_revenue_yoy), rank(negate(ts_std(returns, 20)))))"),

    # === 创新高与回购 (cxg + repurchase) - enhanced ===
    ("repurchase_ratio", "rank(repurchase_amount / market_cap)"),
    ("repurchase_cxg", "rank(mul(rank(repurchase_amount), rank(cxg_year_flag)))"),
    ("cxg_lowvol", "rank(mul(rank(cxg_year_flag), rank(negate(ts_std(returns, 20)))))"),
    ("cxg_volume_surge", "rank(mul(rank(cxg_year_flag), rank(volume / ts_mean(volume, 20))))"),
    ("repurchase_momentum", "rank(mul(rank(repurchase_amount), rank(ts_mean(returns, 20))))"),
    ("cxg_north", "rank(mul(rank(cxg_year_flag), rank(north_net_inflow)))"),
    ("cxg_alltime", "rank(cxg_all_time_flag)"),
    ("repurchase_indneutral", "indneutralize(rank(repurchase_amount), industry)"),

    # === 限售解禁 (restricted) - enhanced ===
    ("restricted_momentum_reversal", "rank(mul(rank(negate(restricted_circ_pct)), rank(negate(ts_mean(returns, 20)))))"),
    ("restricted_events", "rank(mul(rank(negate(restricted_circ_pct)), rank(event_count)))"),
    ("restricted_value_mcap", "rank(mul(rank(negate(restricted_value)), rank(negate(market_cap))))"),
    ("restricted_lowvol", "rank(mul(rank(negate(restricted_circ_pct)), rank(negate(ts_std(returns, 20)))))"),
    ("restricted_indneutral", "indneutralize(rank(negate(restricted_circ_pct)), industry)"),

    # === 龙虎榜 (lhb) - enhanced ===
    ("lhb_inst_lowvol", "rank(mul(rank(lhb_inst_net), rank(negate(ts_std(returns, 20)))))"),
    ("lhb_inst_spread", "rank(lhb_inst_buy - lhb_inst_sell)"),
    ("lhb_momentum", "rank(mul(rank(lhb_inst_net), rank(ts_mean(returns, 5))))"),
    ("lhb_appear_net", "rank(mul(rank(lhb_stat_appear_times), rank(lhb_inst_net)))"),
    ("lhb_indneutral", "indneutralize(rank(lhb_inst_net), industry)"),

    # === 涨停封板 (zt) - enhanced ===
    ("zt_sealing_lowvol", "rank(mul(rank(zt_sealing_funds), rank(negate(ts_std(returns, 10)))))"),
    ("zt_bomb_momentum", "rank(mul(rank(negate(zt_bomb_times)), rank(ts_mean(returns, 5))))"),
    ("zt_consecutive_sealing", "rank(mul(rank(zt_consecutive), rank(zt_sealing_funds)))"),
    ("strong_low_turnover", "rank(negate(strong_turnover))"),
    ("strong_low_volratio", "rank(negate(strong_vol_ratio))"),
    ("zt_flag_bomb", "rank(mul(rank(zt_flag), rank(negate(zt_bomb_times))))"),

    # === 大宗交易 (dzjy) - enhanced ===
    ("dzjy_lowvol", "rank(mul(rank(dzjy_flag), rank(negate(ts_std(returns, 10)))))"),
    ("dzjy_amount_lhb", "rank(mul(rank(dzjy_amount), rank(lhb_inst_net)))"),
    ("dzjy_volume_ratio", "rank(mul(rank(dzjy_volume), rank(negate(volume_ratio))))"),

    # === 多维度波动率结构 (volatility) - enhanced ===
    ("vol_ratio_5_20", "rank(negate(ts_std(returns, 5) / ts_std(returns, 20)))"),
    ("vol_ratio_moneyflow", "rank(mul(rank(negate(ts_std(returns, 5) / ts_std(returns, 20))), rank(net_mf_vol)))"),
    ("vol_term_indneutral", "indneutralize(rank(negate(ts_av_diff(ts_std(returns, 5), ts_std(returns, 20)))), industry)"),
    ("vol_of_vol", "rank(negate(ts_std(ts_std(returns, 5), 20)))"),
    ("close_vol_term", "rank(negate(ts_std(close, 5) / ts_std(close, 20)))"),

    # === Cross-theme composites ===
    ("gdhs_repurchase", "rank(mul(rank(negate(gdhs_change_pct)), rank(repurchase_amount)))"),
    ("roe_repurchase", "rank(mul(rank(yjbb_roe), rank(repurchase_amount)))"),
    ("gdhs_roe", "rank(mul(rank(negate(gdhs_change_pct)), rank(yjbb_roe)))"),
    ("cxg_roe", "rank(mul(rank(cxg_year_flag), rank(yjbb_roe)))"),
    ("restricted_repurchase", "rank(mul(rank(negate(restricted_circ_pct)), rank(repurchase_amount)))"),
    ("lhb_zt", "rank(mul(rank(lhb_inst_net), rank(zt_sealing_funds)))"),
    ("gdhs_lhb", "rank(mul(rank(negate(gdhs_change_pct)), rank(lhb_inst_net)))"),

    # === New operator patterns ===
    ("tsrank_returns_5", "rank(ts_rank(returns, 5))"),
    ("tsrank_returns_20", "rank(ts_rank(returns, 20))"),
    ("sigmoid_gdhs", "rank(sigmoid(ts_zscore(gdhs_change_pct, 20)))"),
    ("sigmoid_roe", "rank(sigmoid(ts_zscore(yjbb_roe, 20)))"),
    ("tanh_gdhs", "rank(tanh(ts_zscore(gdhs_change_pct, 20)))"),
    ("group_zscore_gdhs", "rank(group_zscore(negate(gdhs_change_pct), industry))"),
    ("group_zscore_roe", "rank(group_zscore(yjbb_roe, industry))"),
    ("corr_gdhs_returns", "rank(negate(ts_corr(gdhs_change_pct, returns, 20)))"),
    ("corr_roe_returns", "rank(ts_corr(yjbb_roe, returns, 20))"),

    # === Multi-field zscore composites ===
    ("quality_composite", "rank(zscore(yjbb_roe) + zscore(yjbb_gross_margin) + zscore(yjbb_revenue_yoy))"),
    ("smart_money_composite", "rank(zscore(negate(gdhs_change_pct)) + zscore(repurchase_amount) + zscore(north_net_inflow))"),
    ("lowvol_quality_composite", "rank(zscore(negate(ts_std(returns, 20))) + zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print(f"Evaluating {len(NEW_EXPRESSIONS)} new expressions on {args.pool} h={args.horizon}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in NEW_EXPRESSIONS]
    names = [e[0] for e in NEW_EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, 'metrics') else {}
        d = {
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"new_expressions_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    # Print summary
    print(f"\n{'='*80}")
    print(f"  New Expressions Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")

    output_results.sort(key=lambda r: -abs(r['rank_ic']))

    for d in output_results:
        print(f"  {d['name'][:35]:<36s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    l0_pass = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed: {l0_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
