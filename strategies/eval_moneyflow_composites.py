#!/usr/bin/env python3
"""Evaluate money flow composites — the biggest unexplored opportunity.
All buy/sell volume fields have full data paths with consistent negative IC.
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Money Flow Composites ===
# All fields have full data path in csi1000_h5
# Core signal: low activity + concentrated ownership = future positive returns
EXPRESSIONS = [
    # === Pure money flow signals ===
    ("neg_buy_lg_vol", "rank(negate(buy_lg_vol))"),
    ("neg_sell_lg_vol", "rank(negate(sell_lg_vol))"),
    ("neg_buy_elg_vol", "rank(negate(buy_elg_vol))"),
    ("neg_sell_elg_vol", "rank(negate(sell_elg_vol))"),
    ("neg_buy_md_vol", "rank(negate(buy_md_vol))"),
    ("neg_sell_md_vol", "rank(negate(sell_md_vol))"),
    ("neg_buy_sm_vol", "rank(negate(buy_sm_vol))"),
    ("neg_sell_sm_vol", "rank(negate(sell_sm_vol))"),
    ("neg_trade_count", "rank(negate(trade_count))"),
    ("neg_rzmre", "rank(negate(rzmre))"),
    ("neg_volume_ratio", "rank(negate(volume_ratio))"),
    ("neg_turnover_rate_f", "rank(negate(turnover_rate_f))"),

    # === Net flow signals ===
    ("net_buy_lg", "rank(buy_lg_vol - sell_lg_vol)"),
    ("net_buy_elg", "rank(buy_elg_vol - sell_elg_vol)"),
    ("net_buy_md", "rank(buy_md_vol - sell_md_vol)"),
    ("net_buy_sm", "rank(buy_sm_vol - sell_sm_vol)"),
    ("net_mf_vol_signal", "rank(net_mf_vol)"),

    # === Zscore composites of money flow ===
    ("mf_zscore_composite", "rank(zscore(negate(buy_lg_vol)) + zscore(negate(sell_lg_vol)) + zscore(negate(trade_count)) + zscore(negate(rzmre)))"),
    ("mf_quiet_composite", "rank(zscore(negate(buy_md_vol)) + zscore(negate(sell_md_vol)) + zscore(negate(trade_count)))"),
    ("mf_bigplayer_quiet", "rank(zscore(negate(buy_lg_vol)) + zscore(negate(sell_lg_vol)) + zscore(negate(buy_elg_vol)) + zscore(negate(sell_elg_vol)))"),

    # === gdhs + money flow composites (筹码集中 + 低交易活动) ===
    ("gdhs_mf_quiet", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(trade_count))))"),
    ("gdhs_mf_bigplayer", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(buy_lg_vol + sell_lg_vol))))"),
    ("gdhs_mf_rzmre", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(rzmre))))"),
    ("gdhs_mf_volume_ratio", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(volume_ratio))))"),
    ("gdhs_mf_turnover", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(turnover_rate_f))))"),

    # === gdhs + money flow zscore composites ===
    ("gdhs_mf_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(volume_ratio)))"),
    ("gdhs_mf_quiet_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(buy_md_vol)) + zscore(negate(sell_md_vol)) + zscore(negate(trade_count)))"),
    ("gdhs_mf_bigplayer_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(buy_lg_vol)) + zscore(negate(sell_lg_vol)) + zscore(negate(rzmre)))"),

    # === rzmre + gdhs composites (融资买入 + 筹码集中) ===
    ("rzmre_gdhs", "rank(mul(rank(negate(rzmre)), rank(negate(gdhs_change_pct))))"),
    ("rzmre_gdhs_lowvol", "rank(mul(rank(negate(rzmre)), mul(rank(negate(gdhs_change_pct)), rank(negate(ts_std(returns, 20))))))"),
    ("rzmre_gdhs_smallcap", "rank(mul(rank(negate(rzmre)), mul(rank(negate(gdhs_change_pct)), rank(negate(market_cap)))))"),

    # === Volume + money flow composites ===
    ("volume_mf_quiet", "rank(mul(rank(negate(volume_ratio)), rank(negate(trade_count))))"),
    ("volume_mf_rzmre", "rank(mul(rank(negate(volume_ratio)), rank(negate(rzmre))))"),
    ("turnover_mf_quiet", "rank(mul(rank(negate(turnover_rate_f)), rank(negate(trade_count))))"),

    # === Enhanced gdhs composites with money flow ===
    ("gdhs_mf_lowvol", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), rank(negate(ts_std(returns, 20))))))"),
    ("gdhs_mf_smallcap", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), rank(negate(market_cap)))))"),
    ("gdhs_mf_rzmre_lowvol", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(rzmre)), rank(negate(ts_std(returns, 20))))))"),

    # === Total quiet accumulation composite ===
    ("quiet_accumulation", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(volume_ratio)) + zscore(negate(ts_std(returns, 20))))"),
    ("quiet_accumulation_smallcap", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(volume_ratio)) + zscore(negate(market_cap)))"),

    # === Money flow + lowvol ===
    ("mf_lowvol", "rank(mul(rank(negate(trade_count)), rank(negate(ts_std(returns, 20)))))"),
    ("mf_rzmre_lowvol", "rank(mul(rank(negate(rzmre)), rank(negate(ts_std(returns, 20)))))"),
    ("mf_bigplayer_lowvol", "rank(mul(rank(negate(buy_lg_vol + sell_lg_vol)), rank(negate(ts_std(returns, 20)))))"),

    # === Buy/Sell ratio signals ===
    ("buy_sell_ratio_lg", "rank(buy_lg_vol / (sell_lg_vol + 0.001))"),
    ("buy_sell_ratio_elg", "rank(buy_elg_vol / (sell_elg_vol + 0.001))"),
    ("buy_sell_ratio_md", "rank(buy_md_vol / (sell_md_vol + 0.001))"),
    ("buy_sell_ratio_sm", "rank(buy_sm_vol / (sell_sm_vol + 0.001))"),

    # === Cross-field zscore composites ===
    ("gdhs_rzmre_vol_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(rzmre)) + zscore(negate(volume_ratio)))"),
    ("gdhs_tradecount_mcap_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # === rzmre enhanced ===
    ("rzmre_lowvol_smallcap", "rank(mul(rank(negate(rzmre)), mul(rank(negate(ts_std(returns, 20))), rank(negate(market_cap)))))"),
    ("rzmre_volume_quiet", "rank(mul(rank(negate(rzmre)), rank(negate(volume_ratio))))"),
    ("rzmre_turnover_quiet", "rank(mul(rank(negate(rzmre)), rank(negate(turnover_rate_f))))"),

    # === trade_count enhanced ===
    ("tradecount_lowvol_smallcap", "rank(mul(rank(negate(trade_count)), mul(rank(negate(ts_std(returns, 20))), rank(negate(market_cap)))))"),
    ("tradecount_volume_quiet", "rank(mul(rank(negate(trade_count)), rank(negate(volume_ratio))))"),

    # === Money flow + gdhs + lowvol triple composite ===
    ("mf_gdhs_lowvol_triple", "rank(mul(rank(negate(trade_count)), mul(rank(negate(gdhs_change_pct)), rank(negate(ts_std(returns, 20))))))"),
    ("rzmre_gdhs_lowvol_triple", "rank(mul(rank(negate(rzmre)), mul(rank(negate(gdhs_change_pct)), rank(negate(ts_std(returns, 20))))))"),

    # === gdhs_count_current enhanced ===
    ("gdhs_count_lowvol", "rank(mul(rank(gdhs_count_current), rank(negate(ts_std(returns, 20)))))"),
    ("gdhs_count_mf", "rank(mul(rank(gdhs_count_current), rank(negate(trade_count))))"),
    ("gdhs_count_smallcap", "rank(mul(rank(gdhs_count_current), rank(negate(market_cap))))"),
    ("gdhs_count_composite", "rank(zscore(gdhs_count_current) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} money flow composites on {args.pool} h={args.horizon}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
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

    out_path = os.path.join(OUTPUT_DIR, f"moneyflow_composites_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*80}")
    print(f"  Money Flow Composites: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<40s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))

    for d in output_results:
        print(f"  {d['name'][:39]:<40s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.02)
    print(f"\n  Full pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
