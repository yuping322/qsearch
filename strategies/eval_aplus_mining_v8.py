#!/usr/bin/env python3
"""A+ Factor Mining v8 — Volume-Return Covariance, Corr, GDHS Count Dynamics,
   Log/Sqrt Transforms, LHB+MF, Group Rank, ESG+Quality, and meta ensembles.

Design:
- V8 targets GENUINELY UNTESTED territory from V1-V7 probes
- Proved pattern: rank(zscore(A) + zscore(B) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
- 13 families, 38 expressions — all operators/fields verified full-path in probes
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- helper builders ----
def G(sig):
    """4-signal: A + gdhs + trade_count + market_cap"""
    return f"rank(zscore({sig}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

def H(sig_a, sig_b, extra=None):
    """5/6-signal: A + B + (optional extra) + gdhs + trade_count + market_cap"""
    if extra:
        return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({extra}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

EXPRESSIONS = [

    # =============================================================
    # Family 1: cov_vol_ret — Volume-Return Covariance (量-收益协方差)
    # ts_cov(volume, returns, N) — pure volume-price relationship
    # V1-V7 tested cov(returns,amount), cov(returns,turnover), cov(close,volume) but NEVER cov(volume,returns)
    # Probe: IC=0.17-0.24 on CSI1000! Theory: cov(v,r) < 0 = volume surges on price drops = distribution
    # =============================================================

    ("cov_vr_5_gdhs",
     G("negate(ts_cov(volume, returns, 5))")),
    ("cov_vr_10_gdhs",
     G("negate(ts_cov(volume, returns, 10))")),
    ("cov_vr_20_gdhs",
     G("negate(ts_cov(volume, returns, 20))")),
    ("cov_vr_5_vwap_gdhs",
     H("negate(ts_cov(volume, returns, 5))", "div(vwap, close)")),
    ("cov_vr_5_esg_gdhs",
     H("negate(ts_cov(volume, returns, 5))", "esg_hz_score")),
    ("cov_vr_10_vwap_gdhs",
     H("negate(ts_cov(volume, returns, 10))", "div(vwap, close)")),

    # =============================================================
    # Family 2: corr_ret_vol — Return-Volume Correlation (收益-量相关系数)
    # ts_corr(returns, volume, N) — correlation between returns and volume
    # V1-V7 tested corr(returns,amount) and corr(returns,turnover) but NEVER corr(returns,volume)
    # Probe: IC=0.14-0.19 on CSI1000
    # =============================================================

    ("corr_rv_5_gdhs",
     G("negate(ts_corr(returns, volume, 5))")),
    ("corr_rv_10_gdhs",
     G("negate(ts_corr(returns, volume, 10))")),
    ("corr_rv_5_vwap_gdhs",
     H("negate(ts_corr(returns, volume, 5))", "div(vwap, close)")),
    ("corr_rv_5_esg_gdhs",
     H("negate(ts_corr(returns, volume, 5))", "esg_hz_score")),

    # =============================================================
    # Family 3: gdhs_cnt — GDHS Count Dynamics (股东户数变化)
    # ts_delta/ts_av_diff of gdhs_count_current
    # V6 used gdhs_count_current as STATIC value only; never ts_delta/ts_av_diff
    # Probe: IC=0.175 for delta_5
    # =============================================================

    ("gdhs_cnt_delta_5",
     G("negate(ts_delta(gdhs_count_current, 5))")),
    ("gdhs_cnt_delta_10",
     G("negate(ts_delta(gdhs_count_current, 10))")),
    ("gdhs_cnt_avdiff_10",
     G("negate(ts_av_diff(gdhs_count_current, 10))")),
    ("gdhs_cnt_delta_5_vwap",
     H("negate(ts_delta(gdhs_count_current, 5))", "div(vwap, close)")),

    # =============================================================
    # Family 4: transform — Log/Sqrt Volume Transforms (对数/开方变换)
    # log(volume), sqrt(amount), log(turnover) — variance-stabilizing
    # NEVER tested in V1-V7 winning pattern. Probe: IC=0.16 for log(vol)
    # =============================================================

    ("log_vol_gdhs",
     G("negate(log(volume))")),
    ("sqrt_amt_gdhs",
     G("negate(sqrt(amount))")),
    ("log_turn_gdhs",
     G("negate(log(turnover_rate_f))")),

    # =============================================================
    # Family 5: lhb_mf — Dragon-Tiger + Money Flow (龙虎榜+资金流)
    # lhb_stat_inst_net + net_mf_vol composite
    # V6 tested lhb+keyword, lhb+goodwill, lhb+gdhs_count but NEVER lhb+net_mf_vol
    # =============================================================

    ("lhb_netmf_gdhs",
     H("lhb_stat_inst_net", "net_mf_vol")),
    ("lhb_appear_netmf_gdhs",
     H("lhb_stat_appear_times", "net_mf_vol")),
    ("lhb_netmf_esg_gdhs",
     H("lhb_stat_inst_net", "net_mf_vol", extra="esg_hz_score")),
    ("lhb_netmf_vwap_gdhs",
     H("lhb_stat_inst_net", "net_mf_vol", extra="div(vwap, close)")),

    # =============================================================
    # Family 6: grp_rank — Group Rank Relative Value (行业分组排序)
    # group_rank(X, industry) — NEVER used in V1-V7. Probe: IC=0.13 for vwap
    # =============================================================

    ("grp_vwap_close_gdhs",
     G("negate(group_rank(div(vwap, close), industry))")),
    ("grp_netmf_gdhs",
     G("negate(group_rank(net_mf_vol, industry))")),
    ("grp_vwap_netmf_gdhs",
     H("negate(group_rank(div(vwap, close), industry))", "industry_zscore(net_mf_vol)")),

    # =============================================================
    # Family 7: esg_quality — ESG + Fundamental Quality (ESG+基本面)
    # esg_hz_score + yjbb_* fundamentals — V6 tested esg with lhb/gdhs_count/yjkb but NEVER yjbb
    # Probe: IC=0.13 for esg_roe
    # =============================================================

    ("esg_roe_gdhs",
     H("esg_hz_score", "yjbb_roe")),
    ("esg_profit_gdhs",
     H("esg_hz_score", "yjbb_profit_yoy")),
    ("esg_margin_gdhs",
     H("esg_hz_score", "yjbb_gross_margin")),

    # =============================================================
    # Family 8: cov_vol_vwap — Volume-VWAP/close Covariance (量-VWAP协方差)
    # V6 tested cov(amount, vwap) but NEVER cov(volume, vwap/close)
    # Probe: IC=0.13
    # =============================================================

    ("vol_vwap_cov_5_gdhs",
     G("negate(ts_cov(volume, div(vwap, close), 5))")),
    ("vol_vwap_cov_10_gdhs",
     G("negate(ts_cov(volume, div(vwap, close), 10))")),

    # =============================================================
    # Family 9: cov_vr_alt — Volume-Return + Alt Signal Extensions
    # Adding forecast to cov_vr (with gdhs base)
    # =============================================================

    ("cov_vr_5_fc_gdhs",
     H("negate(ts_cov(volume, returns, 5))", "forecast_positive_ratio")),
    ("cov_vr_10_fc_gdhs",
     H("negate(ts_cov(volume, returns, 10))", "forecast_positive_ratio")),

    # =============================================================
    # Family 10: ind_mf — Industry-Relative Money Flow (行业相对资金流)
    # industry_zscore(net_mf_vol) + alt — V6 tested industry_zscore of cov signals but NEVER net_mf_vol
    # =============================================================

    ("ind_netmf_vwap_gdhs",
     H("industry_zscore(net_mf_vol)", "div(vwap, close)")),
    ("ind_netmf_rzye_gdhs",
     H("industry_zscore(net_mf_vol)", "negate(rzye)")),

    # =============================================================
    # Family 11: kw_lhb — Keyword Heat + LHB Cross (关键词+龙虎榜)
    # =============================================================

    ("kw_lhb_netmf_gdhs",
     H("negate(keyword_total_heat)", "lhb_stat_inst_net", extra="net_mf_vol")),
    ("kw_delta_lhb_gdhs",
     H("negate(ts_delta(keyword_total_heat, 5))", "lhb_stat_inst_net")),

    # =============================================================
    # Family 12: fc_hsgt — Forecast + HSGT Cross (预测+北向)
    # =============================================================

    ("fc_hsgt_vwap_gdhs",
     H("forecast_positive_ratio", "hsgt_hold_pct", extra="div(vwap, close)")),
    ("fc_hsgt_netmf_gdhs",
     H("forecast_positive_ratio", "hsgt_hold_pct", extra="net_mf_vol")),

    # =============================================================
    # Family 13: meta_ensemble — Cross-Family Ensemble (元集成)
    # Combine top V8 signals from different families
    # =============================================================

    ("ensemble_vr5_corr5_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(ts_corr(returns, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ensemble_vr5_cnt5_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(ts_delta(gdhs_count_current, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ensemble_vr5_logvol_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(log(volume))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v8 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v8_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v8 Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        path_mark = "✓" if d['metric_path'] == 'full' else "~"
        print(f"  {path_mark} {d['name'][:36]:<37s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d['metric_path'] in ('full',) and abs(d['rank_ic']) >= 0.02)
    ic_pass = sum(1 for d in output_results if d['metric_path'] == 'ic_approx' and abs(d['rank_ic']) >= 0.02)
    tier1 = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.15)
    tier2 = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.10)
    print(f"\n  Full path passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx passed (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Tier 1 full (IC>=0.15): {tier1}")
    print(f"  Tier 2 full (IC>=0.10): {tier2}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
