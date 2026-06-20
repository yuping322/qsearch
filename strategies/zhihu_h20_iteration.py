#!/usr/bin/env python3
"""Iteration 3: Test Zhihu factors at h=20 on csi500 and try new factor ideas.

New factor ideas from the Zhihu article not yet explored:
  1. Rule 8: Consecutive decline + drawdown -> oversold bounce
  2. Rule 5+6: Trend vol confirmation + extreme volume
  3. Rule 6: Volume surprise / distribution
  4. Bollinger position (oversold/overbought)
  5. Turnover acceleration/deceleration
  6. Low vol at Bollinger bottom
  7. Industry momentum spread (relative strength within industry)
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_formulas():
    formulas = []
    descriptions = []

    # === NEW FACTOR IDEAS ===

    # 1. Consecutive loss streak + drawdown (Rule 8: 连续跌8天+跌50%)
    signals = [
        ("consec_dd_1", "negate(ts_sum(sign(pct_change), 8)) + negate(div(close, ts_max(close, 60)) - 1)"),
        ("consec_dd_2", "negate(ts_sum(negate(sign(pct_change)), 8)) * negate(div(close, ts_max(close, 60)) - 1)"),
        ("consec_dd_3", "negate(ts_min(pct_change, 8)) + negate(div(close, ts_max(close, 60)) - 1)"),
        ("consec_dd_4", "negate(ts_sum(pct_change, 8)) + negate(div(close, ts_max(close, 60)) - 1)"),
    ]
    for name, expr in signals:
        formulas.append(f"rank(zscore({expr}))")
        descriptions.append(f"new_{name}")

    # 2. Trend vol confirmation (Rule 5: 缩量上涨)
    # Uptrend with stable volume = healthy
    formulas.append(f"rank(zscore(sign(ts_delta(close, 20)) * negate(ts_std(div(volume, ts_mean(volume,20)), 10))))")
    descriptions.append("new_trend_vol_confirm")

    # Uptrend with shrinking volume (ideal)
    formulas.append(f"rank(zscore(sign(ts_delta(close, 20)) * negate(ts_delta(ts_mean(turnover_rate_f, 5), 5))))")
    descriptions.append("new_trend_to_decline")

    # 3. Volume surprise (Rule 6: 巨量天量跑)
    # Extreme relative volume = exit signal
    formulas.append(f"rank(zscore(sign(ts_delta(close, 10)) * div(volume, ts_mean(volume, 20))))")
    descriptions.append("new_vol_surprise")

    # 4. Bollinger position
    formulas.append(f"rank(zscore(negate(div(close - ts_mean(close, 20), ts_std(close, 20)))))")
    descriptions.append("new_bb_pos")

    formulas.append(f"rank(zscore(negate(div(close - ts_mean(close, 60), ts_std(close, 60)))))")
    descriptions.append("new_bb_pos60")

    # Bollinger + low vol combo
    formulas.append(f"rank(zscore(negate(ts_std(returns, 10))) + zscore(negate(div(close - ts_mean(close, 20), ts_std(close, 20)))))")
    descriptions.append("new_bb_lowvol")

    # 5. Turnover acceleration
    formulas.append(f"rank(zscore(negate(ts_delta(ts_mean(turnover_rate_f, 5), 5))))")
    descriptions.append("new_to_decel5")

    formulas.append(f"rank(zscore(negate(ts_delta(ts_mean(turnover_rate_f, 10), 5))))")
    descriptions.append("new_to_decel10")

    # 6. Turnover × price consistency 
    formulas.append(f"rank(zscore(negate(ts_cov(returns, turnover_rate_f, 10))))")
    descriptions.append("new_cov_turn_ret10")

    # 7. Industry momentum spread
    # stock rank within industry minus industry rank within market
    formulas.append(f"rank(ts_mean(returns, 20)) - indneutralize(rank(ts_mean(returns, 20)), industry)")
    descriptions.append("new_ind_mom_spread20")

    formulas.append(f"rank(ts_mean(returns, 10)) - indneutralize(rank(ts_mean(returns, 10)), industry)")
    descriptions.append("new_ind_mom_spread10")

    # === BEST EXISTING ZHIHU FACTORS at h=20 ===
    # From the deep2 run: low TO + narrow range are the strongest at h=20
    
    # Re-test the absolute best on csi500 at h=20
    best_singles = [
        ("rz_narr5", "rank(zscore(negate(ts_mean(high-low, 5) / ts_mean(close, 5))))"),
        ("rz_narr10", "rank(zscore(negate(ts_mean(high-low, 10) / ts_mean(close, 10))))"),
        ("rz_lto5", "rank(zscore(negate(ts_mean(turnover_rate_f, 5))))"),
        ("rz_lvol8", "rank(zscore(negate(ts_std(returns, 8))))"),
    ]
    for name, expr in best_singles:
        formulas.append(expr)
        descriptions.append(f"h20_{name}")

    best_duals = [
        ("dual_lto5_narr5", f"rank(zscore({best_singles[2][1][14:-2]}) + zscore({best_singles[0][1][14:-2]}))"),
    ]
    # Actually let me use the raw expressions directly
    formulas.append("rank(zscore(negate(ts_mean(turnover_rate_f,5))) + zscore(negate(ts_mean(high-low,5)/ts_mean(close,5))))")
    descriptions.append("h20_dual_lto5_narr5")

    return formulas, descriptions


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pool", type=str, default="csi500")
    args = parser.parse_args()

    formulas, descriptions = build_formulas()
    print(f"Building new iteration formulas: {len(formulas)} total")
    for d, f in zip(descriptions, formulas):
        print(f"  {d:30s} | {f[:80]}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    all_results = {}

    # Test at h=20
    for horizon in [20]:
        t0 = time.time()
        ev = Evaluator(data_provider=dp, universe=args.pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=horizon, use_mock_fallback=True)
        print(f"\nEvaluator init ({args.pool} h={horizon}): {time.time()-t0:.1f}s")

        t0 = time.time()
        res = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=horizon, max_workers=args.workers)
        eval_time = time.time() - t0

        pool_res = []
        for i, r in enumerate(res):
            m = r.metrics if hasattr(r, "metrics") else {}
            pool_res.append({
                "ic": m.get("rank_ic", 0) or 0,
                "ir": m.get("ic_ir", 0) or 0,
                "sharpe": m.get("sharpe", 0) or 0,
                "to": m.get("turnover", 1.0) or 1.0,
                "mp": m.get("metric_path", "mock"),
            })

        all_results[f"h{horizon}"] = pool_res
        n_full = sum(1 for r in pool_res if r["mp"] == "full")
        print(f"  {args.pool} h={horizon}: {n_full}/{len(pool_res)} full evals in {eval_time:.1f}s")

    # Print results
    print(f"\n{'='*80}")
    print(f"  ITERATION 3: NEW IDEAS + H20 TEST ON {args.pool}")
    print(f"{'='*80}")
    print(f"  {'Desc':<30s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'TO':>6s}")
    print(f"  {'─'*65}")

    ranked_all = []
    for key in all_results:
        pool_res = all_results[key]
        for i, (desc, formula) in enumerate(zip(descriptions, formulas)):
            r = pool_res[i] if i < len(pool_res) else {}
            if r.get("mp") == "full":
                ranked_all.append((key, abs(r["ic"]), r["ic"], r["ir"], r["sharpe"], r["to"], desc, formula))

    ranked_all.sort(key=lambda x: -x[1])

    for key, _, ic, ir, sharpe, to, desc, formula in ranked_all:
        print(f"  [{key}] {desc:<24s} {ic:+8.4f} {ir:+8.4f} {sharpe:+8.4f} {to:6.3f}")
        print(f"  {'':>31s} {formula[:70]}")

    # Save
    output = {
        "generated_at": datetime.now().isoformat(),
        "pool": args.pool,
    }
    for key in all_results:
        pool_res = all_results[key]
        ranked = []
        for i, desc in enumerate(descriptions):
            r = pool_res[i] if i < len(pool_res) else {}
            if r.get("mp") == "full":
                ranked.append({
                    "desc": desc,
                    "formula": formulas[i],
                    "ic": r["ic"],
                    "ir": r["ir"],
                    "sharpe": r["sharpe"],
                    "to": r["to"],
                })
        ranked.sort(key=lambda x: -abs(x["ic"]))
        output[key] = ranked

    out_path = os.path.join(OUTPUT_DIR, "zhihu_h20_csi500.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")
    return output


if __name__ == "__main__":
    main()
