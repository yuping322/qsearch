#!/usr/bin/env python3
"""Zhihu article factor mining — round 3.

Comprehensive verification of novel factor ideas from the article:

  F1: crash_gdhs — 暴跌检验×GDHS (Crash Test × Shareholder Concentration)
      Rule 1 + GDHS: stocks that resist market crashes AND have
      concentrating shareholder base = institutional accumulation.

  F2: oversold_vol — 超卖量清洗增强 (Enhanced Oversold + Volume Wash)
      Extends best-performing oversold×volume pattern from rounds 1-2
      with new parameter combinations and turnover-based wash variants.

  F3: reversal_gdhs — 龙头反×GDHS (Dragon Reversal × GDHS Concentration)
      Rule 9 reversal signal (momentum leader → mean-reversion in small caps)
      × shareholder concentration for double confirmation.

  F4: sentiment — 资金博傻情绪 (Retail Sentiment / Euphoria Detection)
      Rule 4/6: retail buying frenzy at price highs = distribution risk.
      Trade count, small order flow, margin buying at price extremes.

  F5: novel_vp — 量价结构新组合 (Novel Volume-Price Structures)
      KAMA cross, MACD+volume, return/risk ratio — underexplored
      in prior rounds.

Usage:
    python strategies/eval_zhihu_insight_v3.py --pool csi500 --horizon 5
    python strategies/eval_zhihu_insight_v3.py --pool csi1000 --horizon 5
    python strategies/eval_zhihu_insight_v3.py --pool csi2000 --horizon 5
    python strategies/eval_zhihu_insight_v3.py --pool hs300 --horizon 5
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v3")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# F1: 暴跌检验×GDHS (Crash Test × Shareholder Concentration)
# Rule 1: 大盘暴跌，你的股票微跌，明显是机构抱团
# GDHS decreasing = 筹码集中 = institutional accumulation
# Sign: crash_resistance × GDHS_concentration
# =============================================================================
def family_1_crash_gdhs():
    exprs = []
    # Base: ts_min(returns, N) × ts_delta(gdhs_count_current, W)
    for N in [3, 5, 8, 10]:
        for W in [5, 10, 20]:
            e = f"negate(ts_min(returns, {N})) * negate(ts_delta(gdhs_count_current, {W}))"
            exprs.append(e)
    # Base: using gdhs_change_pct instead (cross-sectional change signal)
    for N in [5, 8]:
        e = f"negate(ts_min(returns, {N})) * negate(gdhs_change_pct)"
        exprs.append(e)
    # Industry-relative crash test × GDHS
    for N in [5, 8, 10]:
        e = f"negate(indneutralize(rank(ts_min(returns, {N})), industry)) * negate(ts_delta(gdhs_count_current, 20))"
        exprs.append(e)
    # Drawdown from 60d high × GDHS
    for H in [40, 60]:
        e = f"negate(div(close, ts_max(close, {H})) - 1) * negate(ts_delta(gdhs_count_current, 20))"
        exprs.append(e)
    # Composite: drawdown + crash resistance × GDHS
    e = "add(negate(ts_min(returns, 5)), negate(div(close, ts_max(close, 40)) - 1)) * negate(ts_delta(gdhs_count_current, 20))"
    exprs.append(e)
    # Triple: crash + volume wash + GDHS
    for N in [5, 8]:
        for VW in [10, 20]:
            e = f"negate(ts_min(returns, {N})) * negate(div(volume, ts_mean(volume, {VW}))) * negate(ts_delta(gdhs_count_current, 20))"
            exprs.append(e)
    # Hold_number based (quarterly holder count)
    for N in [5, 8]:
        e = f"negate(ts_min(returns, {N})) * negate(ts_delta(holder_number_1q, 1))"
        exprs.append(e)
    print(f"  F1 (暴跌检验×GDHS): {len(exprs)} variants")
    return exprs


# =============================================================================
# F2: 超卖量清洗增强 (Enhanced Oversold + Volume Wash)
# Extends best-performing pattern from rounds 1-2:
#   negate(ts_min(returns, N)) * negate(div(volume, ts_mean(volume, W)))
# with new windows, turnover variants, and multi-signal composites
# =============================================================================
def family_2_oversold_volume():
    exprs = []
    # New volume wash windows
    for N in [3, 5, 8, 10, 15]:
        for W in [3, 5, 10, 15, 20, 30]:
            e = f"negate(ts_min(returns, {N})) * negate(div(volume, ts_mean(volume, {W})))"
            exprs.append(e)
    # Using volume_ratio directly (existing field)
    for N in [3, 5, 8, 10]:
        e = f"negate(ts_min(returns, {N})) * negate(volume_ratio)"
        exprs.append(e)
    # Turnover-based wash (low turnover = washout)
    for N in [5, 8, 10]:
        e = f"negate(ts_min(returns, {N})) * negate(turnover_rate_f)"
        exprs.append(e)
        e = f"negate(ts_min(returns, {N})) * negate(ts_mean(turnover_rate_f, 5))"
        exprs.append(e)
        e = f"negate(ts_min(returns, {N})) * negate(ts_mean(turnover_rate_f, 10))"
        exprs.append(e)
    # Volume + price level composite oversold (drawdown from SMA)
    for N in [5, 8]:
        for L in [40, 60]:
            e = f"add(negate(ts_min(returns, {N})), negate(div(close, ts_mean(close, {L})) - 1)) * negate(div(volume, ts_mean(volume, 20)))"
            exprs.append(e)
    # Simple volume-level oversold (no min, just total drawdown × volume wash)
    for L in [20, 40, 60]:
        for VW in [10, 20]:
            e = f"negate(div(close, ts_mean(close, {L})) - 1) * negate(div(volume, ts_mean(volume, {VW})))"
            exprs.append(e)
    seen = set()
    deduped = []
    for e in exprs:
        if e not in seen:
            seen.add(e)
            deduped.append(e)
    print(f"  F2 (超卖量清洗增强): {len(deduped)} variants")
    return deduped


# =============================================================================
# F3: 龙头反×GDHS (Dragon Reversal × GDHS Concentration)
# Rule 9: 强者恒强 — but in small caps momentum = reversal (~0.11 negative IC)
# × GDHS concentration: momentum losers with concentrating shareholders = value
# =============================================================================
def family_3_reversal_gdhs():
    exprs = []
    # Industry-neutral reversal × GDHS
    for W in [10, 15, 20, 30]:
        e = f"negate(indneutralize(rank(ts_mean(returns, {W})), industry)) * negate(ts_delta(gdhs_count_current, 20))"
        exprs.append(e)
        e = f"negate(indneutralize(rank(ts_mean(returns, {W})), industry)) * negate(gdhs_change_pct)"
        exprs.append(e)
    # zscore version
    for W in [10, 20]:
        e = f"negate(indneutralize(zscore(ts_mean(returns, {W})), industry)) * negate(ts_delta(gdhs_count_current, 20))"
        exprs.append(e)
    # Multi-period reversal composite
    for W in [10, 20]:
        e = f"add(negate(indneutralize(rank(ts_mean(returns, 5)), industry)), negate(indneutralize(rank(ts_mean(returns, {W})), industry))) * negate(ts_delta(gdhs_count_current, 20))"
        exprs.append(e)
    # Reversal × volume wash × GDHS (triple confirmation)
    for W in [10, 20]:
        e = f"negate(indneutralize(rank(ts_mean(returns, {W})), industry)) * negate(div(volume, ts_mean(volume, 20))) * negate(ts_delta(gdhs_count_current, 20))"
        exprs.append(e)
    # Raw reversal (not industry-neutral) × GDHS
    for W in [10, 20]:
        e = f"negate(rank(ts_mean(returns, {W}))) * negate(ts_delta(gdhs_count_current, 20))"
        exprs.append(e)
    # Hold-number based
    for W in [10, 20]:
        e = f"negate(indneutralize(rank(ts_mean(returns, {W})), industry)) * negate(ts_delta(holder_number_1q, 1))"
        exprs.append(e)
    print(f"  F3 (龙头反×GDHS): {len(exprs)} variants")
    return exprs


# =============================================================================
# F4: 资金博傻情绪 (Retail Sentiment / Euphoria Detection)
# Rule 4: 行情转好韭菜回流…逻辑分析失效，资金博傻
# Rule 6: 买菜大妈谈论股票时要小心
# Stock-level signs of retail frenzy or institutional distribution
# =============================================================================
def family_4_sentiment():
    exprs = []
    # Trade count surge at price highs = emotional peak
    for W in [10, 20]:
        e = f"div(trade_count, ts_mean(trade_count, {W})) * zscore(div(close, ts_mean(close, 20)))"
        exprs.append(e)
    # Negated: low trade count at lows = safe
    for W in [10, 20]:
        e = f"negate(div(trade_count, ts_mean(trade_count, {W}))) * negate(zscore(div(close, ts_mean(close, 20))))"
        exprs.append(e)
    # Large order selling at highs = distribution
    for W in [10, 20]:
        e = f"div(sell_lg_amount, ts_mean(sell_lg_amount, {W})) * zscore(div(close, ts_mean(close, 20)))"
        exprs.append(e)
    # Margin buying surge at highs = leverage euphoria
    for W in [10, 20]:
        e = f"div(margin_buy_amount, ts_mean(margin_buy_amount, {W})) * zscore(div(close, ts_mean(close, 20)))"
        exprs.append(e)
    # Net large order flow (positive = smart money buying)
    e = "div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)"
    exprs.append(e)
    e = "div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount) * rank(negate(div(close, ts_mean(close, 20))))"
    exprs.append(e)
    # Small order surge at highs = retail buying into strength
    for W in [10, 20]:
        e = f"div(buy_sm_vol, ts_mean(buy_sm_vol, {W})) * zscore(div(close, ts_mean(close, 20)))"
        exprs.append(e)
    # Volume / turnover ratio at price extremes
    e = "ts_mean(turnover_rate_f, 5) * zscore(div(close, ts_mean(close, 20)))"
    exprs.append(e)
    e = "negate(ts_mean(turnover_rate_f, 5)) * negate(zscore(div(close, ts_mean(close, 20))))"
    exprs.append(e)
    # North-bound flow contrarian at extremes
    for W in [10, 20]:
        e = f"div(north_net_inflow, ts_mean(north_net_inflow, {W})) * negate(zscore(div(close, ts_mean(close, 20))))"
        exprs.append(e)
    print(f"  F4 (资金博傻情绪): {len(exprs)} variants")
    return exprs


# =============================================================================
# F5: 量价结构新组合 (Novel Volume-Price Structures)
# KAMA cross, MACD+volume, return/risk ratio — underexplored
# =============================================================================
def family_5_novel_vp():
    exprs = []
    # KAMA crossover
    exprs.append("rank(kama_10d - kama_20d)")
    exprs.append("zscore(kama_10d - kama_20d)")
    exprs.append("rank(kama_10d / kama_20d - 1)")
    # KAMA + GDHS
    exprs.append("rank(kama_10d - kama_20d) * negate(ts_delta(gdhs_count_current, 20))")
    # MACD + volume confirmation
    exprs.append("macd_bar_10d_20d * negate(div(volume, ts_mean(volume, 10)))")
    exprs.append("rank(macd_dif_10d_20d) * negate(div(volume, ts_mean(volume, 20)))")
    # Return per unit risk (risk-adjusted trend)
    for N in [5, 10, 20]:
        exprs.append(f"div(ts_mean(returns, {N}), ts_std(returns, {N}))")
    # Volume-weighted returns (volume confirms price move)
    for N in [5, 10, 20]:
        exprs.append(f"ts_corr(close, volume, {N}) * ts_mean(returns, {N})")
    # Beta-adjusted returns (low beta = safer)
    for N in [10, 20]:
        exprs.append(f"negate(beta_daily) * negate(ts_min(returns, {N}))")
    # Consecutive limit up detection (speculation)
    exprs.append("zt_consecutive * negate(div(close, ts_mean(close, 20)))")
    # LHB net × volume wash (institutional buying into washout)
    exprs.append("lhb_inst_net * negate(div(volume, ts_mean(volume, 20)))")
    print(f"  F5 (量价结构新组合): {len(exprs)} variants")
    return exprs


# =============================================================================
# Generator
# =============================================================================
def generate_all_variants() -> dict:
    families = {}
    families['crash_gdhs'] = family_1_crash_gdhs()
    families['oversold_vol'] = family_2_oversold_volume()
    families['reversal_gdhs'] = family_3_reversal_gdhs()
    families['sentiment'] = family_4_sentiment()
    families['novel_vp'] = family_5_novel_vp()
    return families


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Zhihu insight v3 factor mining")
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-variants", type=int, default=400)
    args = parser.parse_args()

    print("=" * 80)
    print(f"  Zhihu Insight v3 — pool={args.pool} h={args.horizon}")
    print(f"  Period: {args.start} ~ {args.end}")
    print("=" * 80)

    print("\nGenerating variants...")
    families = generate_all_variants()
    all_variants = []
    for fname, fexprs in families.items():
        for e in fexprs:
            all_variants.append((fname, e))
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
        n_per_family = max(1, args.max_variants // len(families))
        selected = []
        for fname in families:
            fexprs = [(f, e) for f, e in all_variants if f == fname]
            selected.extend(fexprs[:n_per_family])
        remaining = args.max_variants - len(selected)
        if remaining > 0:
            extras = [(f, e) for f, e in all_variants if (f, e) not in selected]
            selected.extend(extras[:remaining])
        all_variants = selected[:args.max_variants]
        print(f"  Selected {len(all_variants)} for evaluation")

    print("\nInitializing evaluator...")
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    print(f"  DataProvider init: {time.time()-t0:.1f}s")

    t0 = time.time()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"  Evaluator init ({args.pool} h={args.horizon}): {time.time()-t0:.1f}s")

    formulas = [e for _, e in all_variants]
    families_ref = [f for f, _ in all_variants]

    print(f"\nEvaluating {len(formulas)} formulas...")
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"  Complete: {elapsed:.1f}s ({elapsed/len(results):.1f}s avg)\n")

    output_results = []
    for i, result_info in enumerate(results):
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

    out_path = os.path.join(OUTPUT_DIR, f"zhihu_v3_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_variants": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)

    full_results = [r for r in output_results if r['metric_path'] == 'full']
    full_results.sort(key=lambda r: -abs(r['rank_ic']))
    mock_results = [r for r in output_results if r['metric_path'] == 'mock']

    print(f"{'='*90}")
    print(f"  RESULTS: pool={args.pool} h={args.horizon}")
    print(f"  Full eval: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
    print(f"{'='*90}")

    if full_results:
        print(f"\n  Top 30 by |IC|:")
        print(f"  {'Family':<20s} {'IC':>8s} {'ICIR':>8s} {'Sharpe':>8s} {'TO':>6s}  {'Expression'}")
        print(f"  {'─'*90}")
        for d in full_results[:30]:
            expr_short = d['expression'][:55]
            print(f"  {d['family'][:18]:<20s} {d['rank_ic']: 8.4f} {d['ic_ir']: 8.4f} {d['sharpe']: 8.4f} {d['turnover']:5.2f}  {expr_short}")

        print(f"\n  Best per family (|IC| >= 0.02):")
        seen_families = set()
        for d in full_results:
            if d['family'] not in seen_families and abs(d['rank_ic']) >= 0.02:
                print(f"  {d['family'][:18]:<20s} IC={d['rank_ic']:+.4f} IR={d['ic_ir']:+.4f} S={d['sharpe']:+.2f} TO={d['turnover']:.2f}")
                seen_families.add(d['family'])

        l0 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.02)
        l1 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.05)
        l2 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.08)
        strong = [r for r in full_results if abs(r['rank_ic']) >= 0.04 and r['turnover'] <= 0.20]
        print(f"\n  Quality:")
        print(f"    L0 pass (|IC|>=0.02): {l0}/{len(full_results)}")
        print(f"    L1 pass (|IC|>=0.05): {l1}/{len(full_results)}")
        print(f"    L2 pass (|IC|>=0.08): {l2}/{len(full_results)}")
        print(f"    Strong (|IC|>=0.04, TO<=0.20): {len(strong)}")
    else:
        print("\n  No full-evaluation results returned.")

    print(f"\n  Saved: {out_path}")

    print(f"{'='*90}")
    print(f"  COMPARISON vs FACTOR INVENTORY (csi500 top-tier thresholds)")
    print(f"  Iceberg 0.30+ | Excellent 0.20+ | Tier1 0.15+ | Effective 0.08+")
    print(f"{'='*90}")
    if l2 > 0:
        print(f"  This batch produced {l2} effective (|IC|>=0.08) factors.")
    else:
        print(f"  This batch: L2=0. New factor expressions may need iteration.")

    return output_results


if __name__ == "__main__":
    main()
