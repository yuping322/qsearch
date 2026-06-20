#!/usr/bin/env python3
"""Local search: generate parameter variants of top Zhihu seed expressions, evaluate via batch_evaluate.

Usage:
    python strategies/zhihu_search_mutate.py --pool csi1000 --horizon 5
    python strategies/zhihu_search_mutate.py --pool csi2000 --horizon 5
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================================
# Expression families: each family generates variants by sweeping parameters
# =========================================================================

def family_1_dragon_head_momentum():
    """龙头效应动量加速度 — 多周期动量加速共振"""
    exprs = []
    # base: add(rank(ts_delta(ts_mean(close, W1), D1)), rank(ts_delta(ts_mean(close, W2), D2)))
    for W1 in [3, 5, 8, 10, 15]:
        for D1 in [2, 3, 5]:
            for W2 in [10, 15, 20, 30, 40]:
                for D2 in [3, 5, 8, 10, 15]:
                    if W1 < W2 and D1 < D2:  # short-term + longer-term
                        e = f"add(rank(ts_delta(ts_mean(close, {W1}), {D1})), rank(ts_delta(ts_mean(close, {W2}), {D2})))"
                        exprs.append(e)
    # zscore variant
    for W1 in [5, 8, 10]:
        for D1 in [3, 5]:
            for W2 in [15, 20, 30]:
                for D2 in [5, 8, 10]:
                    if W1 < W2 and D1 < D2:
                        e = f"add(zscore(ts_delta(ts_mean(close, {W1}), {D1})), zscore(ts_delta(ts_mean(close, {W2}), {D2})))"
                        exprs.append(e)
    # Single delta version
    for W in [5, 8, 10, 15, 20]:
        for D in [3, 5, 8, 10]:
            e = f"rank(ts_delta(ts_mean(close, {W}), {D}))"
            exprs.append(e)
    # indneutralize versions
    for W1 in [5, 8]:
        for D1 in [3, 5]:
            for W2 in [15, 20, 30]:
                for D2 in [5, 8, 10]:
                    if W1 < W2 and D1 < D2:
                        e = f"add(indneutralize(rank(ts_delta(ts_mean(close, {W1}), {D1})), industry), indneutralize(rank(ts_delta(ts_mean(close, {W2}), {D2})), industry))"
                        exprs.append(e)
    print(f"  Family 1 (龙头效应): {len(exprs)} variants")
    return exprs


def family_2_ma_acceleration():
    """均线趋势加速度 — 多周期均线变化率"""
    exprs = []
    # base: rank(ts_delta(ts_mean(close, W1), D)) + rank(ts_delta(ts_mean(close, W2), D))
    for W1 in [3, 5, 8, 10]:
        for W2 in [10, 15, 20, 30]:
            for D in [3, 5, 8, 10]:
                if W1 < W2:
                    e = f"rank(ts_delta(ts_mean(close, {W1}), {D})) + rank(ts_delta(ts_mean(close, {W2}), {D}))"
                    exprs.append(e)
    # Normalized by std
    for W in [5, 8, 10, 15, 20]:
        for D in [3, 5, 8]:
            e = f"ts_delta(ts_mean(close, {W}), {D}) / ts_std(ts_delta(ts_mean(close, {W}), {W}))"
            exprs.append(e)
    # Delta of delta (acceleration of acceleration)
    for W in [5, 10, 15, 20]:
        for D in [3, 5]:
            e1 = f"rank(ts_delta(ts_delta(ts_mean(close, {W}), {D}), {D}))"
            e2 = f"zscore(ts_delta(ts_delta(ts_mean(close, {W}), {D}), {D}))"
            exprs.extend([e1, e2])
    print(f"  Family 2 (均线加速度): {len(exprs)} variants")
    return exprs


def family_3_oversold_bounce():
    """超跌反弹阈值触发 — 深度回撤 + 持续下跌"""
    exprs = []
    # base: negate(ts_min(returns, W)) + negate(ts_delta(close, D) / ts_mean(close, MD))
    for W in [3, 5, 8, 10, 15]:  # min returns window
        for D in [20, 30, 40, 60]:  # price decay window
            for MD in [20, 30, 40, 60]:  # mean comparison window
                if D >= MD:  # decay should be at least as long as mean
                    e1 = f"negate(ts_min(returns, {W})) + negate(ts_delta(close, {D}) / ts_mean(close, {MD}))"
                    e2 = f"negate(ts_min(returns, {W})) + negate(div(close, ts_mean(close, {D})) - 1)"
                    exprs.extend([e1, e2])
    # negate(ts_mean(returns, W)) + zscore(negate(ts_std(returns, W)))
    for W in [5, 10, 15, 20]:
        e1 = f"negate(ts_mean(returns, {W})) + zscore(negate(ts_std(returns, {W})))"
        e2 = f"negate(ts_mean(returns, {W})) * zscore(negate(ts_std(returns, {W})))"
        e3 = f"zscore(negate(ts_mean(returns, {W}))) + zscore(negate(div(close, ts_mean(close, {W*2}))))"
        exprs.extend([e1, e2, e3])
    # zscore(negate(ts_min(returns, W))) + zscore(negate(ts_delta(close, D) / ts_mean(close, MD)))
    for W in [5, 8, 10]:
        for D in [30, 40, 60]:
            for MD in [30, 40, 60]:
                e = f"zscore(negate(ts_min(returns, {W}))) + zscore(negate(ts_delta(close, {D}) / ts_mean(close, {MD})))"
                exprs.append(e)
    # Oversold + volume confirmation (combine with tianliang)
    for W in [5, 8, 10]:
        for D in [20, 40]:
            e = f"negate(ts_min(returns, {W})) * negate(div(volume, ts_mean(volume, 20))) + negate(ts_delta(close, {D}) / ts_mean(close, {D}))"
            exprs.append(e)
    print(f"  Family 3 (超跌反弹): {len(exprs)} variants")
    return exprs


def family_4_volume_exhaustion():
    """天量异常逃顶 — 放量异常 + 价格偏离"""
    exprs = []
    # negate(div(volume, ts_mean(volume, 20))) * various price measures
    for VW in [5, 10, 15, 20, 30]:
        for PW in [5, 10, 20]:
            # Price deviation from mean
            e1 = f"negate(div(volume, ts_mean(volume, {VW}))) * div(close, ts_mean(close, {PW}))"
            # Rank version for better stability
            e2 = f"negate(div(volume, ts_mean(volume, {VW}))) * rank(div(close, ts_mean(close, {PW})))"
            exprs.extend([e1, e2])
    # ts_max variant (lowest TO)
    for VW in [10, 15, 20, 30]:
        for MW in [5, 10, 15]:
            e = f"negate(ts_max(div(volume, ts_mean(volume, {VW})), {MW}))"
            exprs.append(e)
    # zscore variants
    for VW in [10, 20, 30]:
        e1 = f"negate(ts_zscore(log(volume), {VW})) + negate(ts_zscore(close, {VW}))"
        e2 = f"zscore(negate(div(volume, ts_mean(volume, {VW})))) + zscore(negate(div(close, ts_mean(close, {VW}))))"
        exprs.extend([e1, e2])
    # Sign-based trend filter
    for PW in [10, 20, 30]:
        for VW in [10, 20]:
            e1 = f"sign(ts_delta(close, {PW})) * negate(div(volume, ts_mean(volume, {VW})))"
            e2 = f"sign(ts_delta(close, {PW})) * zscore(negate(ts_std(div(volume, ts_mean(volume, {VW})), {VW})))"
            exprs.extend([e1, e2])
    print(f"  Family 4 (天量逃顶): {len(exprs)} variants")
    return exprs


def family_5_trend_volume():
    """量价趋势同向确认 — 趋势向上 + 缩量/平量"""
    exprs = []
    # sign(delta) * negate(volume_ratio)
    for PW in [5, 10, 15, 20, 30]:
        for VW in [5, 10, 20]:
            for SW in [5, 8]:
                e1 = f"sign(ts_delta(close, {PW})) * negate(ts_std(div(volume, ts_mean(volume, {VW})), {SW}))"
                e2 = f"sign(ts_delta(close, {PW})) * negate(div(volume, ts_mean(volume, {VW})))"
                exprs.extend([e1, e2])
    # rank(negate(volume_std)) * rank(ts_mean(returns))
    for PW in [10, 20]:
        for VW in [10, 20]:
            e = f"rank(ts_mean(returns, {PW})) * rank(negate(ts_std(div(volume, ts_mean(volume, {VW})), {VW})))"
            exprs.append(e)
    print(f"  Family 5 (量价趋势): {len(exprs)} variants")
    return exprs


def family_6_dragon_head_enhance():
    """龙头效应增强版 — 多周期强势比"""
    exprs = []
    for W1 in [3, 5, 8, 10, 15, 20]:
        for W2 in [20, 40, 60, 120]:
            if W1 < W2:
                e1 = f"rank(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1)"
                e2 = f"zscore(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1)"
                exprs.extend([e1, e2])
    # rank(ts_zscore(close, W1)) + rank(ts_zscore(close, W2))
    for W1 in [5, 10, 15]:
        for W2 in [20, 40, 60]:
            if W1 < W2:
                e = f"add(rank(ts_zscore(close, {W1})), rank(ts_zscore(close, {W2})))"
                exprs.append(e)
    # Momentum + acceleration
    for W1 in [5, 10, 20]:
        for D in [5, 10]:
            for W2 in [20, 40]:
                e = f"add(rank(ts_mean(returns, {W1})), rank(ts_delta(indneutralize(ts_zscore(close, {W1}), industry), {D})))"
                exprs.append(e)
    print(f"  Family 6 (龙头增强): {len(exprs)} variants")
    return exprs


def family_7_composites():
    """Composite expressions combining signals from different themes"""
    exprs = []
    # Oversold bounce + volume confirmation
    for W1 in [5, 8]:
        for D in [20, 40]:
            e = f"negate(ts_min(returns, {W1})) * negate(div(volume, ts_mean(volume, 20))) + negate(div(close, ts_mean(close, {D})) - 1)"
            exprs.append(e)
    # Dragon head trend + oversold (contradiction: strong trend + deep pullback = re-entry)
    for W in [5, 10]:
        e = f"add(rank(ts_mean(close, {W}) / ts_mean(close, 60) - 1), negate(ts_min(returns, {W})))"
        exprs.append(e)
    # MA acceleration + volume confirm
    for W1 in [5, 10]:
        for D in [3, 5]:
            e = f"add(rank(ts_delta(ts_mean(close, {W1}), {D})), rank(negate(div(volume, ts_mean(volume, 20))))) * sign(ts_delta(close, 20))"
            exprs.append(e)
    # Multi-signal composite using zscore add
    for W in [5, 10]:
        e = f"add(zscore(negate(ts_min(returns, {W}))), zscore(negate(div(volume, ts_mean(volume, 20)))), zscore(rank(ts_delta(ts_mean(close, 20), 5))))"
        exprs.append(e)
    # Pairs trading: long strong + short weak
    for W in [5, 10, 20]:
        e = f"sub(rank(ts_mean(returns, {W})), rank(ts_mean(div(volume, ts_mean(volume, 20)), {W})))"
        exprs.append(e)
    # Volume-price divergence
    for W1 in [5, 10, 20]:
        for W2 in [5, 10, 20]:
            if abs(W1 - W2) >= 5:
                e = f"ts_corr(returns, div(volume, ts_mean(volume, {W2})), {W1})"
                exprs.append(e)
    # Two-stage: oversold first, then trend confirmation
    for W in [3, 5, 8]:
        e = f"add(rank(negate(ts_min(returns, {W}))), rank(ts_delta(ts_mean(close, 5), {W})))"
        exprs.append(e)
    # 牛市多持股 — trend capture across multiple timescales
    for W1 in [5, 10]:
        for W2 in [20, 40]:
            for W3 in [60, 120]:
                e = f"add(rank(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1), rank(ts_mean(close, {W2}) / ts_mean(close, {W3}) - 1))"
                exprs.append(e)
    print(f"  Family 7 (Composites): {len(exprs)} variants")
    return exprs


def generate_all_variants() -> dict:
    """Generate all variant expressions, grouped by family."""
    families = {}
    families['dragon_momentum'] = family_1_dragon_head_momentum()
    families['ma_accel'] = family_2_ma_acceleration()
    families['oversold'] = family_3_oversold_bounce()
    families['volume_exhaust'] = family_4_volume_exhaustion()
    families['trend_volume'] = family_5_trend_volume()
    families['dragon_enhance'] = family_6_dragon_head_enhance()
    families['composites'] = family_7_composites()
    return families


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Zhihu seed mutation search")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-variants", type=int, default=500, help="Max variants to evaluate (0=all)")
    args = parser.parse_args()

    print("Generating variants...")
    families = generate_all_variants()
    all_variants = []
    for fname, fexprs in families.items():
        for e in fexprs:
            all_variants.append((fname, e))

    # Dedup
    seen = set()
    deduped = []
    for fname, e in all_variants:
        if e not in seen:
            seen.add(e)
            deduped.append((fname, e))
    all_variants = deduped

    print(f"\nTotal generated: {len(all_variants)} unique variants")
    for fname, count in sorted(
        [(f, len(families[f])) for f in families], key=lambda x: -x[1]
    ):
        print(f"  {fname}: {count}")

    if args.max_variants > 0 and len(all_variants) > args.max_variants:
        # Stratified: take top N from each family proportionally
        n_per_family = max(1, args.max_variants // len(families))
        selected = []
        for fname in families:
            fexprs = [(f, e) for f, e in all_variants if f == fname]
            selected.extend(fexprs[:n_per_family])
        # Add any remaining from largest families first
        remaining = args.max_variants - len(selected)
        if remaining > 0:
            extras = [(f, e) for f, e in all_variants if (f, e) not in selected]
            selected.extend(extras[:remaining])
        all_variants = selected[:args.max_variants]
        print(f"  Selected {len(all_variants)} for evaluation (max_variants={args.max_variants})")

    # Import evaluator
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"\nEvaluator init ({args.pool} h={args.horizon}): {time.time()-t0:.1f}s")

    formulas = [e for _, e in all_variants]
    names = all_variants  # (family, expr)
    families_ref = [f for f, _ in all_variants]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s avg)\n")

    # Build output
    output_results = []
    for i, (result_info) in enumerate(results):
        m = result_info.metrics if hasattr(result_info, 'metrics') else {}
        d = {
            "name": f"{families_ref[i]}_{i+1}",
            "family": families_ref[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    # Save
    out_path = os.path.join(OUTPUT_DIR, f"zhihu_mutate_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_variants": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)

    # Report top by abs(IC), full eval only
    full_results = [r for r in output_results if r['metric_path'] == 'full']
    full_results.sort(key=lambda r: -abs(r['rank_ic']))
    mock_results = [r for r in output_results if r['metric_path'] == 'mock']

    print(f"\n{'='*90}")
    print(f"  Zhihu Mutation Search Results: pool={args.pool} h={args.horizon}")
    print(f"  Full eval: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
    print(f"{'='*90}")
    print(f"\n  Top 30 by |IC| (full eval only):")
    print(f"  {'Family':<22s} {'IC':>+8s} {'IR':>+8s} {'Sharpe':>+8s} {'TO':>6s} {'Path':<6s}  {'Expression'}")
    print(f"  {'─'*90}")
    for d in full_results[:30]:
        print(f"  {d['family'][:20]:<22s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>5.2f} {d['metric_path'][:5]:<6s}  {d['expression'][:60]}")

    # Best per family
    print(f"\n  Best per family (full eval, |IC|>=0.02):")
    from collections import OrderedDict
    best_per_family = OrderedDict()
    for d in full_results:
        f = d['family']
        if f not in best_per_family and abs(d['rank_ic']) >= 0.02:
            best_per_family[f] = d
    for f, d in best_per_family.items():
        print(f"  {f[:20]:<22s} IC={d['rank_ic']:+.4f} TO={d['turnover']:.2f}  {d['expression'][:60]}")

    # Comparison: did any variants beat the original seeds?
    print(f"\n  L0 passed (full eval): {sum(1 for r in full_results if abs(r['rank_ic'])>=0.02)}/{len(full_results)}")
    improved = [r for r in full_results if abs(r['rank_ic']) >= 0.04 and r['turnover'] <= 0.15]
    print(f"  Strong (|IC|>=0.04, TO<=0.15): {len(improved)}")
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
