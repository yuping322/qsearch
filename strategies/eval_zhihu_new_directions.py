#!/usr/bin/env python3
"""Evaluate NEW Zhihu-derived factor directions not tested in v5.8 / zhihu_themes.

Covers four main directions:
  A. 暴跌抗跌性 (Crash Resilience) — Rule #1 — QVIX correlation as proxy
  B. 跨资产因子+质量滤波 (Cross-asset x Quality) — QVIX/PCR x quality filter
  C. 量价趋势确认增强 (Enhanced Volume-Price Confirmation) — Rule #6
  D. 龙头动量+质量筛选 (Leader Momentum x Quality) — Rule #9 revisited
  R. References (known best baselines)

Usage:
  python strategies/eval_zhihu_new_directions.py --pool csi2000 --horizon 20
  python strategies/eval_zhihu_new_directions.py --pool csi1000 --horizon 10
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Direction A: 暴跌抗跌性 (Crash Resilience) — Rule #1
# Uses negate(ts_corr(returns, qvix_500, W)) as proxy:
# stocks negatively correlated with market fear (QVIX) hold up during crashes.
def gen_crash_resilience():
    return [
        ("nc_a1_low_qvix_corr", "rank(negate(ts_corr(returns, qvix_500, 20)))"),
        ("nc_a2_qvixcorr_ret5", "rank(mul(negate(ts_corr(returns, qvix_500, 20)), div(close, delay(close, 5))))"),
        ("nc_a3_qvixcorr_ret10", "rank(mul(negate(ts_corr(returns, qvix_500, 20)), ts_mean(returns, 10)))"),
        ("nc_a4_qvixcorr_lowvol", "rank(add(zscore(negate(ts_corr(returns, qvix_500, 20))), zscore(negate(ts_std(returns, 20)))))"),
        ("nc_a5_qvixcorr_ma", "rank(mul(negate(ts_corr(returns, qvix_500, 20)), div(close, ts_mean(close, 20))))"),
        ("nc_a6_qvixcorr_narrow", "rank(mul(negate(ts_corr(returns, qvix_500, 20)), negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"),
        ("nc_a7_qvixcorr_lowvol_ret", "rank(mul(negate(ts_corr(returns, qvix_500, 20)), add(zscore(negate(ts_std(returns, 20))), zscore(ts_mean(returns, 10)))))"),
        ("nc_a8_lowvol", "rank(negate(ts_std(returns, 20)))"),
        ("nc_a9_lowvol_ret", "rank(mul(negate(ts_std(returns, 20)), ts_mean(returns, 10)))"),
        ("nc_a10_lowvol_narrow", "rank(mul(negate(ts_std(returns, 20)), negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"),
        ("nc_a11_lowvol_lowto", "rank(add(zscore(negate(ts_std(returns, 20))), zscore(negate(turnover_rate_f))))"),
        ("nc_a12_qvix300_corr", "rank(negate(ts_corr(returns, qvix_300, 20)))"),
        ("nc_a13_if_corr", "rank(ts_corr(returns, if_basis, 20))"),
        ("nc_a14_ifcorr_ret", "rank(mul(ts_corr(returns, if_basis, 20), ts_mean(returns, 10)))"),
    ]


# Direction B: 跨资产+质量滤波 (Cross-asset x Quality)
def gen_crossasset_quality():
    return [
        ("nc_b1_qvix500_ret_lowvol", "rank(mul(mul(negate(qvix_500), ts_delta(close, 10)), negate(ts_std(returns, 10))))"),
        ("nc_b2_qvix500_lowvol_ret", "rank(mul(negate(qvix_500), mul(negate(ts_std(returns, 10)), div(close, delay(close, 10)))))"),
        ("nc_b3_qvix500_ret_add_lowvol", "rank(mul(negate(qvix_500), add(zscore(div(close, delay(close, 10))), zscore(negate(ts_std(returns, 10))))))"),
        ("nc_b4_qvix500_mul_ret_add_vol", "rank(add(zscore(mul(negate(qvix_500), ts_delta(close, 10))), zscore(negate(ts_std(returns, 10)))))"),
        ("nc_b5_pcr300_lowvol_ret", "rank(mul(mul(negate(pcr_300etf), div(close, delay(close, 5))), negate(ts_std(returns, 5))))"),
        ("nc_b6_pcr300_ret_add_lowvol", "rank(mul(negate(pcr_300etf), add(zscore(div(close, delay(close, 5))), zscore(negate(ts_std(returns, 5))))))"),
        ("nc_b7_qvix500_narrow", "rank(mul(negate(qvix_500), negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"),
        ("nc_b8_xa_composite_ret", "rank(mul(add(zscore(negate(qvix_500)), zscore(negate(pcr_300etf))), ts_delta(close, 10)))"),
        ("nc_b9_qvix500_ret_boll", "rank(mul(mul(negate(qvix_500), ts_delta(close, 10)), negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15)))))"),
        ("nc_b10_if_ret_lowvol", "rank(mul(mul(negate(if_basis), div(close, delay(close, 10))), negate(ts_std(returns, 10))))"),
    ]


# Direction C: 量价趋势确认增强 (Enhanced Volume-Price)
def gen_volume_price_enhanced():
    return [
        ("nc_c1_vp_sign", "rank(mul(sign(ts_delta(close, 20)), negate(div(volume, ts_mean(volume, 20)))))"),
        ("nc_c2_vp_sign_lowvol", "rank(mul(mul(sign(ts_delta(close, 20)), negate(div(volume, ts_mean(volume, 20)))), negate(ts_std(returns, 20))))"),
        ("nc_c3_vp_ma_vol", "rank(mul(div(close, ts_mean(close, 20)), negate(div(volume, ts_mean(volume, 5)))))"),
        ("nc_c4_vp_ret_lowvol", "rank(mul(ts_mean(returns, 10), negate(div(volume, ts_mean(volume, 10)))))"),
        ("nc_c5_vp_ret_lowvol_volatility", "rank(mul(mul(ts_mean(returns, 10), negate(div(volume, ts_mean(volume, 10)))), negate(ts_std(returns, 10))))"),
        ("nc_c6_vp_ret5_vol20", "rank(mul(div(close, delay(close, 5)), negate(div(volume, ts_mean(volume, 20)))))"),
        ("nc_c7_vp_multi", "rank(add(zscore(div(close, delay(close, 5))), add(zscore(negate(div(volume, ts_mean(volume, 10)))), zscore(negate(ts_std(returns, 20))))))"),
        ("nc_c8_vp_div_turnover", "rank(mul(mul(sign(ts_delta(close, 20)), negate(div(volume, ts_mean(volume, 20)))), negate(turnover_rate_f)))"),
    ]


# Direction D: 龙头动量+质量筛选 (Leader x Quality)
def gen_leader_quality():
    return [
        ("nc_d1_mom_rank_lowvol", "rank(mul(ts_rank(ts_mean(returns, 10), 10), zscore(negate(ts_std(returns, 10)))))"),
        ("nc_d2_mom_add_lowvol", "rank(add(zscore(ts_mean(returns, 10)), zscore(negate(ts_std(returns, 10)))))"),
        ("nc_d3_consensus_mom_lowvol", "rank(mul(add(zscore(ts_mean(returns, 5)), add(zscore(ts_mean(returns, 10)), zscore(ts_mean(returns, 20)))), zscore(negate(ts_std(returns, 10)))))"),
        ("nc_d4_mom_narrow", "rank(mul(ts_mean(returns, 10), negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"),
        ("nc_d5_amount_mom_lowvol", "rank(mul(ts_rank(amount, 10), mul(ts_rank(div(close, delay(close, 10)), 10), zscore(negate(ts_std(returns, 10))))))"),
        ("nc_d6_qvixcorr_mom_lowvol", "rank(add(zscore(negate(ts_corr(returns, qvix_500, 20))), add(zscore(ts_mean(returns, 10)), zscore(negate(ts_std(returns, 10))))))"),
        ("nc_d7_ret_ma_lowvol", "rank(mul(div(close, ts_mean(close, 20)), mul(ts_mean(returns, 10), negate(ts_std(returns, 10)))))"),
        ("nc_d8_amount_ret_narrow", "rank(mul(mul(ts_rank(amount, 10), ts_rank(div(close, delay(close, 10)), 10)), negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"),
        ("nc_d9_ret_strength_lowto", "rank(mul(ts_mean(returns, 5), mul(negate(turnover_rate_f), negate(ts_std(returns, 10)))))"),
    ]


# Direction R: Reference baselines
def gen_reference():
    bw = "negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15)))"
    e = "negate(div(volume, ts_mean(volume, 5))) * zscore(div(close, ts_mean(close, 60)))"
    lt = "negate(ts_mean(turnover_rate_f, 5))"
    return [
        ("nc_r1_v57_best", f"rank(0.2*zscore({bw}) + 0.5*zscore({e}) + 0.3*zscore({lt}))"),
        ("nc_r2_xa_best", "rank(mul(negate(qvix_500), ts_delta(close, 10)))"),
    ]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi2000")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"  Zhihu New Directions: pool={args.pool} h={args.horizon}")
    print(f"{'='*70}")

    all_variants = []
    all_variants.extend(gen_crash_resilience())
    all_variants.extend(gen_crossasset_quality())
    all_variants.extend(gen_volume_price_enhanced())
    all_variants.extend(gen_leader_quality())
    all_variants.extend(gen_reference())

    names = [n for n, e in all_variants]
    formulas = [e for n, e in all_variants]
    n_a = len(gen_crash_resilience())
    n_b = len(gen_crossasset_quality())
    n_c = len(gen_volume_price_enhanced())
    n_d = len(gen_leader_quality())
    n_r = len(gen_reference())
    print(f"  Expressions: {len(formulas)} total (A:{n_a} B:{n_b} C:{n_c} D:{n_d} R:{n_r})")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(
        data_provider=dp, universe=args.pool,
        start_date=args.start, end_date=args.end,
        horizon=args.horizon, use_mock_fallback=True,
    )
    print(f"  Init: {time.time()-t0:.1f}s")

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"  Eval {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.2f}s avg)")

    output_results = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output_results.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock") or "mock",
        })

    out_path = os.path.join(OUTPUT_DIR, f"zhihu_new_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": args.pool, "horizon": args.horizon,
                       "start": args.start, "end": args.end},
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda x: -abs(x['rank_ic']))
    print(f"\n  {'Name':<30s} {'IC':>8s} {'IC_IR':>8s} {'Sharpe':>8s} {'TO':>8s} {'Path':<8s}")
    print(f"  {'─'*72}")
    for d in output_results:
        print(f"  {d['name']:<30s} {d['rank_ic']:>+8.5f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>+8.4f} {d['metric_path'][:8]:<8s}")

    l0_full = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.02)
    l0_any = sum(1 for d in output_results if abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed (full): {l0_full}/{len(output_results)}")
    print(f"  L0 passed (any):  {l0_any}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
