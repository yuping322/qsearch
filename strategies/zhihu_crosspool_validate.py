#!/usr/bin/env python3
"""Cross-pool validation of best variants + additional composites to push IC>0.10.

Usage:
    python strategies/zhihu_crosspool_validate.py
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_best_round1():
    """Load top expressions from round 1"""
    path = os.path.join(OUTPUT_DIR, "zhihu_mutate_csi1000_h5.json")
    data = json.load(open(path))
    full = [r for r in data['results'] if r['metric_path']=='full']
    # Return top ~80 by |IC|, but prefer low TO
    full.sort(key=lambda r: (-abs(r['rank_ic']), r['turnover']))
    best = []
    seen = set()
    for r in full:
        expr = r['expression']
        if expr not in seen and abs(r['rank_ic']) >= 0.05:
            seen.add(expr)
            best.append(r['expression'])
    return best[:40]

def make_composites():
    """Targeted composites aimed at breaking IC=0.10"""
    exprs = []
    # ===== Composite 1: oversold x volume x price decay =====
    # negate(ts_min) * negate(vol_ratio) + negate(price_decay)
    for W in [3, 5, 8]:
        for D in [20, 40]:
            e = f"negate(ts_min(returns, {W})) * negate(div(volume, ts_mean(volume, 20))) + negate(ts_delta(close, {D}) / ts_mean(close, {D}))"
            exprs.append(e)
    # ===== Composite 2: (oversold + price decay) * volume =====
    for W in [3, 5, 8]:
        for D in [20, 40]:
            e = f"mul(add(negate(ts_min(returns, {W})), negate(div(close, ts_mean(close, {D})) - 1)), negate(div(volume, ts_mean(volume, 20))))"
            exprs.append(e)
            e2 = f"mul(add(negate(ts_min(returns, {W})), negate(ts_delta(close, {D}) / ts_mean(close, {D}))), zscore(negate(div(volume, ts_mean(volume, 20)))))"
            exprs.append(e2)
    # ===== Composite 3: oversold x volume zscore =====
    for W in [5, 8]:
        for VW in [10, 20]:
            e = f"negate(ts_min(returns, {W})) * zscore(negate(div(volume, ts_mean(volume, {VW}))))"
            exprs.append(e)
    # ===== Composite 4: dragon accel + oversold (long-short) =====
    for W in [5, 10]:
        e = f"add(rank(ts_delta(ts_mean(close, {W}), 5)), rank(negate(ts_min(returns, {W}))))"
        exprs.append(e)
    # ===== Composite 5: trend_volume + oversold =====
    for PW in [10, 20]:
        for OW in [5, 8]:
            e = f"add(rank(sign(ts_delta(close, {PW})) * negate(div(volume, ts_mean(volume, 20)))), rank(negate(ts_min(returns, {OW}))))"
            exprs.append(e)
    # ===== Composite 6: 3-way combo =====
    for W in [5, 8]:
        e = f"add(add(rank(negate(ts_min(returns, {W}))), rank(negate(div(volume, ts_mean(volume, 20))))), rank(ts_delta(ts_mean(close, 20), 5)))"
        exprs.append(e)
    # ===== Composite 7: Two-stage (oversold recovery catching momentum) =====
    for OW in [3, 5]:
        for MW in [10, 20]:
            e = f"add(rank(negate(ts_min(returns, {OW}))), rank(ts_delta(ts_mean(close, {MW}), 5)))"
            exprs.append(e)
    # ===== Composite 8: volume divergence + trend =====
    for W in [5, 10, 20]:
        e = f"ts_corr(returns, div(volume, ts_mean(volume, {W})), {W})"
        exprs.append(e)
    # ===== Composite 9: multi-timeframe ratio =====
    for W1 in [5, 10]:
        for W2 in [20, 40, 60]:
            e = f"add(rank(negate(ts_min(returns, {W1}))), rank(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1))"
            exprs.append(e)
    # Dedup
    seen = set()
    deduped = []
    for e in exprs:
        if e not in seen:
            seen.add(e)
            deduped.append(e)
    return deduped


def evaluate_on_pool(formulas, pool, horizon=5, workers=8):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Evaluator init ({pool} h={horizon}): {time.time()-t0:.1f}s")
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0
    print(f"  Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s avg)")
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        if i < 3 or (i+1) % 20 == 0:
            print(f"    [{i+1}/{len(results)}] IC={m.get('rank_ic', 0):+.4f} TO={m.get('turnover', 0):.2f}")
    output = []
    for i, result_info in enumerate(results):
        m = result_info.metrics if hasattr(result_info, 'metrics') else {}
        d = {
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output.append(d)
    return output


def main():
    # 1. Get best from round 1
    best_r1 = load_best_round1()
    print(f"Loaded {len(best_r1)} expressions from round 1")

    # 2. Generate new composites
    composites = make_composites()
    print(f"Generated {len(composites)} new composite expressions")

    # 3. Combine
    all_exprs = best_r1 + composites
    seen = set()
    deduped = []
    for e in all_exprs:
        if e not in seen:
            seen.add(e)
            deduped.append(e)
    all_exprs = deduped
    print(f"Total unique: {len(all_exprs)}")

    # 4. Evaluate on csi2000 and hs300
    for pool in ["csi2000", "hs300"]:
        print(f"\n--- Evaluating on {pool} ---")
        results = evaluate_on_pool(all_exprs, pool, horizon=5, workers=8)
        
        # Save
        out_path = os.path.join(OUTPUT_DIR, f"zhihu_crosspool_{pool}_h5.json")
        with open(out_path, "w") as f:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "pool": pool,
                "horizon": 5,
                "n_expressions": len(results),
                "results": results,
            }, f, indent=2, ensure_ascii=False)
        
        # Report
        full = [r for r in results if r['metric_path']=='full']
        full.sort(key=lambda r: -abs(r['rank_ic']))
        l0 = sum(1 for r in full if abs(r['rank_ic'])>=0.02)
        print(f"  Full eval: {len(full)}/{len(results)}  L0 passes: {l0}")
        print(f"  Top 10:")
        for r in full[:10]:
            print(f"    IC={r['rank_ic']:+.4f} TO={r['turnover']:.2f} IR={r['ic_ir']:+.4f}  {r['expression'][:65]}")
        print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
