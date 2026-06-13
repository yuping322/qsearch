#!/usr/bin/env python3
"""Gen3 cross-domain composites — only confirmed full-path fields.

Fields with full data path on csi1000:
- Money flow: trade_count, buy_lg/sell_lg, buy_elg/sell_elg, buy_md/sell_md, buy_sm/sell_sm
- Margin: rzye, rzmre, margin_balance
- GDHS: gdhs_change_pct, gdhs_count_current
- LHB stat: lhb_stat_inst_net, lhb_stat_inst_sell
- Repurchase: repurchase_amount, repurchase_shares
- Fundamentals: yjbb_roe, yjbb_gross_margin, yjbb_revenue_yoy, yjbb_cfps, yjbb_bvps, yjbb_eps
- Volatility: ts_std(returns, N), ts_av_diff
- Price: close, returns, volume, amount, vwap, market_cap, turnover_rate_f, volume_ratio
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # === Cross-pool zscore composites of best gen2 signals ===
    ("gdhs_mf_margin_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(market_cap)) + zscore(negate(ts_std(returns, 20))))"),
    ("gdhs_mf_margin_lowvol", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), mul(rank(negate(rzmre)), rank(negate(ts_std(returns, 20)))))))"),
    ("gdhs_mf_margin_smallcap", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), mul(rank(negate(rzmre)), rank(negate(market_cap))))))"),

    # === Enhanced gdhs composites with fundamentals ===
    ("gdhs_mf_roe", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), rank(yjbb_roe))))"),
    ("gdhs_mf_roe_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(yjbb_roe) + zscore(negate(ts_std(returns, 20))))"),
    ("gdhs_mf_repurchase", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), rank(repurchase_amount))))"),

    # === Turnover/volume structure signals ===
    ("turnover_structure", "rank(negate(ts_av_diff(turnover_rate_f, ts_mean(turnover_rate_f, 20))))"),
    ("volume_structure", "rank(negate(ts_av_diff(volume_ratio, ts_mean(volume_ratio, 20))))"),
    ("turnover_mf_structure", "rank(mul(rank(negate(ts_av_diff(turnover_rate_f, ts_mean(turnover_rate_f, 20)))), rank(negate(trade_count))))"),
    ("volume_mf_structure", "rank(mul(rank(negate(ts_av_diff(volume_ratio, ts_mean(volume_ratio, 20)))), rank(negate(trade_count))))"),
    ("turnover_gdhs_structure", "rank(mul(rank(negate(ts_av_diff(turnover_rate_f, ts_mean(turnover_rate_f, 20)))), rank(negate(gdhs_change_pct))))"),
    ("volume_gdhs_structure", "rank(mul(rank(negate(ts_av_diff(volume_ratio, ts_mean(volume_ratio, 20)))), rank(negate(gdhs_change_pct))))"),

    # === Industry-neutralized money flow ===
    ("mf_indneutral", "indneutralize(rank(negate(trade_count)), industry)"),
    ("rzmre_indneutral", "indneutralize(rank(negate(rzmre)), industry)"),
    ("gdhs_mf_indneutral", "indneutralize(rank(mul(rank(negate(gdhs_change_pct)), rank(negate(trade_count)))), industry)"),
    ("gdhs_rzmre_indneutral", "indneutralize(rank(mul(rank(negate(gdhs_change_pct)), rank(negate(rzmre)))), industry)"),

    # === Money flow + ts_mean/ts_delta ===
    ("mf_tsmean_5", "rank(negate(ts_mean(trade_count, 5)))"),
    ("mf_tsmean_10", "rank(negate(ts_mean(trade_count, 10)))"),
    ("mf_tsdelta_5", "rank(negate(ts_delta(trade_count, 5)))"),
    ("rzmre_tsmean_5", "rank(negate(ts_mean(rzmre, 5)))"),
    ("rzmre_tsdelta_5", "rank(negate(ts_delta(rzmre, 5)))"),
    ("gdhs_mf_tsmean", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(ts_mean(trade_count, 5)))))"),
    ("gdhs_rzmre_tsmean", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(ts_mean(rzmre, 5)))))"),

    # === Money flow + volatility term structure ===
    ("mf_volterm", "rank(mul(rank(negate(trade_count)), rank(negate(ts_av_diff(ts_std(returns, 5), ts_std(returns, 20))))))"),
    ("rzmre_volterm", "rank(mul(rank(negate(rzmre)), rank(negate(ts_av_diff(ts_std(returns, 5), ts_std(returns, 20))))))"),
    ("gdhs_mf_volterm", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), rank(negate(ts_av_diff(ts_std(returns, 5), ts_std(returns, 20)))))))"),
    ("gdhs_rzmre_volterm", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(rzmre)), rank(negate(ts_av_diff(ts_std(returns, 5), ts_std(returns, 20)))))))"),

    # === Buy/Sell imbalance + gdhs ===
    ("bs_imbalance_lg", "rank(mul(rank(buy_lg_vol - sell_lg_vol), rank(negate(gdhs_change_pct))))"),
    ("bs_imbalance_elg", "rank(mul(rank(buy_elg_vol - sell_elg_vol), rank(negate(gdhs_change_pct))))"),
    ("bs_imbalance_md", "rank(mul(rank(buy_md_vol - sell_md_vol), rank(negate(gdhs_change_pct))))"),
    ("bs_imbalance_sm", "rank(mul(rank(buy_sm_vol - sell_sm_vol), rank(negate(gdhs_change_pct))))"),
    ("bs_imbalance_lg_lowvol", "rank(mul(rank(buy_lg_vol - sell_lg_vol), mul(rank(negate(gdhs_change_pct)), rank(negate(ts_std(returns, 20))))))"),
    ("bs_imbalance_elg_lowvol", "rank(mul(rank(buy_elg_vol - sell_elg_vol), mul(rank(negate(gdhs_change_pct)), rank(negate(ts_std(returns, 20))))))"),

    # === ts_corr of money flow with returns ===
    ("corr_tradecount_returns", "rank(negate(ts_corr(trade_count, returns, 10)))"),
    ("corr_rzmre_returns", "rank(negate(ts_corr(rzmre, returns, 10)))"),
    ("corr_tradecount_returns_20", "rank(negate(ts_corr(trade_count, returns, 20)))"),
    ("corr_rzmre_returns_20", "rank(negate(ts_corr(rzmre, returns, 20)))"),
    ("gdhs_corr_tradecount", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(ts_corr(trade_count, returns, 10)))))"),
    ("gdhs_corr_rzmre", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(ts_corr(rzmre, returns, 10)))))"),

    # === Money flow + LHB stat composites ===
    ("mf_lhb_stat", "rank(mul(rank(negate(trade_count)), rank(lhb_stat_inst_net)))"),
    ("gdhs_mf_lhb_stat", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(trade_count)), rank(lhb_stat_inst_net))))"),
    ("mf_lhb_stat_zscore", "rank(zscore(negate(trade_count)) + zscore(lhb_stat_inst_net) + zscore(negate(gdhs_change_pct)))"),

    # === Money flow + margin balance composites ===
    ("mf_margin_balance", "rank(mul(rank(negate(trade_count)), rank(negate(margin_balance))))"),
    ("mf_margin_balance_gdhs", "rank(mul(rank(negate(trade_count)), mul(rank(negate(margin_balance)), rank(negate(gdhs_change_pct)))))"),
    ("mf_margin_balance_lowvol", "rank(mul(rank(negate(trade_count)), mul(rank(negate(margin_balance)), rank(negate(ts_std(returns, 20))))))"),
    ("mf_margin_balance_zscore", "rank(zscore(negate(trade_count)) + zscore(negate(margin_balance)) + zscore(negate(rzmre)) + zscore(negate(gdhs_change_pct)))"),

    # === Enhanced quiet accumulation variants ===
    ("quiet_accumulation_v2", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(volume_ratio)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("quiet_accumulation_margin", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(margin_balance)) + zscore(negate(ts_std(returns, 20))))"),
    ("quiet_accumulation_lhb", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(lhb_stat_inst_net) + zscore(negate(ts_std(returns, 20))))"),

    # === Enhanced gdhs composites with repurchase ===
    ("gdhs_repurchase_lowvol", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(repurchase_amount), rank(negate(ts_std(returns, 20))))))"),
    ("gdhs_repurchase_smallcap", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(repurchase_amount), rank(negate(market_cap)))))"),
    ("gdhs_repurchase_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(repurchase_amount) + zscore(negate(ts_std(returns, 20))))"),

    # === gdhs_count_current enhanced ===
    ("gdhs_count_mf", "rank(mul(rank(gdhs_count_current), rank(negate(trade_count)))"),
    ("gdhs_count_rzmre", "rank(mul(rank(gdhs_count_current), rank(negate(rzmre)))"),
    ("gdhs_count_margin", "rank(mul(rank(gdhs_count_current), rank(negate(margin_balance)))"),
    ("gdhs_count_lhb", "rank(mul(rank(gdhs_count_current), rank(lhb_stat_inst_net)))"),

    # === Money flow + gdhs_count_current ===
    ("gdhs_count_mf_zscore", "rank(zscore(gdhs_count_current) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(market_cap)))"),
    ("gdhs_count_mf_roe", "rank(mul(rank(gdhs_count_current), mul(rank(negate(trade_count)), rank(yjbb_roe))))"),

    # === Enhanced margin composites ===
    ("margin_mf_composite", "rank(zscore(negate(rzmre)) + zscore(negate(trade_count)) + zscore(negate(market_cap)) + zscore(negate(ts_std(returns, 20))))"),
    ("margin_mf_lowvol", "rank(mul(rank(negate(rzmre)), mul(rank(negate(trade_count)), rank(negate(ts_std(returns, 20))))))"),
    ("margin_mf_smallcap", "rank(mul(rank(negate(rzmre)), mul(rank(negate(trade_count)), rank(negate(market_cap)))))"),

    # === Enhanced LHB stat composites ===
    ("lhb_stat_mf_roe", "rank(mul(rank(lhb_stat_inst_net), mul(rank(negate(trade_count)), rank(yjbb_roe))))"),
    ("lhb_stat_mf_lowvol", "rank(mul(rank(lhb_stat_inst_net), mul(rank(negate(trade_count)), rank(negate(ts_std(returns, 20))))))"),
    ("lhb_stat_mf_smallcap", "rank(mul(rank(lhb_stat_inst_net), mul(rank(negate(trade_count)), rank(negate(market_cap)))))"),
    ("lhb_stat_mf_zscore", "rank(zscore(lhb_stat_inst_net) + zscore(negate(trade_count)) + zscore(negate(gdhs_change_pct)) + zscore(negate(rzmre)))"),

    # === Enhanced repurchase composites ===
    ("repurchase_mf_lowvol", "rank(mul(rank(repurchase_amount), mul(rank(negate(trade_count)), rank(negate(ts_std(returns, 20))))))"),
    ("repurchase_mf_smallcap", "rank(mul(rank(repurchase_amount), mul(rank(negate(trade_count)), rank(negate(market_cap)))))"),
    ("repurchase_mf_zscore", "rank(zscore(repurchase_amount) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(market_cap)))"),

    # === Money flow + ROE enhanced ===
    ("roe_mf_lowvol", "rank(mul(rank(yjbb_roe), mul(rank(negate(trade_count)), rank(negate(ts_std(returns, 20))))))"),
    ("roe_mf_smallcap", "rank(mul(rank(yjbb_roe), mul(rank(negate(trade_count)), rank(negate(market_cap)))))"),
    ("roe_mf_zscore", "rank(zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(ts_std(returns, 20))))"),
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

    print(f"Evaluating {len(EXPRESSIONS)} gen3 cross-domain expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"gen3_cross_domain_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    sep = "=" * 80
    print(f"\n{sep}")
    print(f"  Gen3 Cross-Domain: pool={args.pool} h={args.horizon}")
    print(f"{sep}")
    print(f"\n  {'Factor':<40s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'-' * 80}")

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))

    for d in output_results:
        print(f"  {d['name'][:39]:<40s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.02)
    print(f"\n  Full pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
