#!/usr/bin/env python3
"""Deep-dive factor mining from Zhihu article — round 2.

Focuses on underexplored Zhihu rules:
  F1: 主升浪缩量确认 (trend_volume_confirm)
  F2: 龙头效应行业中立 (dragon_industry)
  F3: 均线多头排列 (ma_bullish_alignment)
  F4: 连跌超跌深度 (consecutive_oversold)
  F5: 量价背离 (volume_price_divergence)
  F6: 三不涨止损 (stagnation)
  F7: 大市值趋势跟随 (hs300_trend)
  F8: MACD动量加速 (macd_momentum)
  F9: 波动率压缩爆发 (volatility_compression)
  F10: 合成因子增强 (enhanced_composites)

Usage:
    python strategies/eval_zhihu_deep2.py --pool csi2000 --horizon 5
    python strategies/eval_zhihu_deep2.py --pool hs300 --horizon 5
    python strategies/eval_zhihu_deep2.py --pool csi1000 --horizon 5
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# F1: 主升浪缩量确认 — Trend Volume Confirm
# Rule 5/6: 主升浪一旦形成且没有明显放量; 缩量/平量就持有
# Idea: When price trends up AND volume shrinks/stable = trend continuation
# =============================================================================
def family_1_trend_volume_confirm():
    exprs = []
    # sign(price_trend) * negate(volume_ratio) — trending up with low volume
    for PW in [5, 10, 15, 20, 30, 40]:
        for VW in [5, 10, 20, 30]:
            e = f"sign(ts_delta(close, {PW})) * negate(div(volume, ts_mean(volume, {VW})))"
            exprs.append(e)
    # sign(price_trend) * negate(volume_std) — trending up with stable volume
    for PW in [10, 20, 30]:
        for VW in [10, 20]:
            for SW in [5, 10]:
                e = f"sign(ts_delta(close, {PW})) * negate(ts_std(div(volume, ts_mean(volume, {VW})), {SW}))"
                exprs.append(e)
    # ts_corr(returns, volume_ratio, N) — neg corr = volume drops as price rises
    for W in [5, 10, 15, 20]:
        e1 = f"ts_corr(returns, div(volume, ts_mean(volume, 20)), {W})"
        e2 = f"ts_corr(returns, volume_ratio, {W})"
        exprs.extend([e1, e2])
    # rank(price_trend) * rank(negate(volume_change))
    for PW in [10, 20]:
        e = f"rank(ts_mean(returns, {PW})) * rank(negate(ts_std(div(volume, ts_mean(volume, 10)), 10)))"
        exprs.append(e)
    print(f"  F1 (主升浪缩量确认): {len(exprs)} variants")
    return exprs


# =============================================================================
# F2: 龙头效应行业中立 — Industry-Relative Strength
# Rule 9: 只干龙头，不干杂毛; 强者恒强
# Idea: Stocks leading their sectors outperform laggards
# =============================================================================
def family_2_dragon_industry():
    exprs = []
    # indneutralize(rank(returns/price_change), industry)
    for W in [3, 5, 8, 10, 15, 20]:
        e1 = f"indneutralize(rank(ts_mean(returns, {W})), industry)"
        e2 = f"indneutralize(zscore(ts_mean(returns, {W})), industry)"
        exprs.extend([e1, e2])
    # indneutralize(rank(price_trend), industry)
    for W in [5, 10, 20, 40]:
        for D in [5, 10, 20]:
            if D <= W:
                e = f"indneutralize(rank(ts_delta(ts_mean(close, {W}), {D})), industry)"
                exprs.append(e)
    # indneutralize(rank(MA ratio), industry)
    for W1 in [5, 10]:
        for W2 in [20, 40, 60]:
            e = f"indneutralize(rank(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1), industry)"
            exprs.append(e)
    # Multi-period rank sum within industry
    for W in [5, 10, 20]:
        e = f"add(indneutralize(rank(ts_mean(returns, {W})), industry), indneutralize(rank(ts_delta(close, {W*2})), industry))"
        exprs.append(e)
    print(f"  F2 (龙头效应行业中立): {len(exprs)} variants")
    return exprs


# =============================================================================
# F3: 均线多头排列 — Multi-MA Bullish Alignment
# Rule 3: 短线5日线上持股，破5日线就出，中线以20日线上持股
# Idea: Strong uptrend when short MA > mid MA > long MA
# =============================================================================
def family_3_ma_alignment():
    exprs = []
    # Multi-MA ratio hierarchy
    for W1, W2, W3 in [(5, 20, 60), (5, 10, 20), (5, 20, 120), (10, 20, 60), (3, 10, 30)]:
        e1 = f"add(rank(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1), rank(ts_mean(close, {W2}) / ts_mean(close, {W3}) - 1))"
        e2 = f"zscore(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1) + zscore(ts_mean(close, {W2}) / ts_mean(close, {W3}) - 1)"
        e3 = f"rank(ts_mean(close, {W1}) / ts_mean(close, {W2}) - 1) * rank(ts_mean(close, {W2}) / ts_mean(close, {W3}) - 1)"
        exprs.extend([e1, e2, e3])
    # Triple MA signal count (how many MAs price is above)
    for Ws in [(5, 10, 20), (5, 20, 60), (10, 20, 60)]:
        e = f"add(add(sign(close - ts_mean(close, {Ws[0]})), sign(close - ts_mean(close, {Ws[1]}))), sign(close - ts_mean(close, {Ws[2]})))"
        exprs.append(e)
    # Close relative to multiple MAs
    for W1, W2 in [(5, 20), (5, 60), (10, 60), (20, 60)]:
        e1 = f"rank(close / ts_mean(close, {W1})) + rank(close / ts_mean(close, {W2}))"
        e2 = f"zscore(close / ts_mean(close, {W1})) + zscore(close / ts_mean(close, {W2}))"
        exprs.extend([e1, e2])
    print(f"  F3 (均线多头排列): {len(exprs)} variants")
    return exprs


# =============================================================================
# F4: 连跌超跌深度 — Consecutive Drawdown Oversold
# Rule 8: 从高位下来跌了50%，而且连续跌了8天——超跌反抽一触即发
# Idea: Depth of drawdown × consecutive decline = extreme oversold bounce
# =============================================================================
def family_4_consecutive_oversold():
    exprs = []
    # Drawdown from high
    for W in [30, 40, 60, 90, 120]:
        e1 = f"negate(div(close, ts_max(close, {W})) - 1)"  # (max - close) / max = drawdown
        e2 = f"negate(ts_min(returns, 10)) + negate(div(close, ts_max(close, {W})) - 1)"
        e3 = f"negate(ts_min(returns, 5)) + negate(div(close, ts_max(close, {W})) - 1)"
        exprs.extend([e1, e2, e3])
    # Drawdown + cumulative decline
    for W in [30, 60]:
        for S in [3, 5, 8, 10]:
            e1 = f"negate(div(close, ts_max(close, {W})) - 1) + negate(ts_sum(returns, {S}))"
            e2 = f"negate(div(close, ts_max(close, {W})) - 1) * negate(ts_sum(returns, {S}))"
            exprs.extend([e1, e2])
    # Extreme: drawdown from 60d high + daily min combo
    for W in [3, 5, 8]:
        for H in [40, 60]:
            e = f"negate(ts_min(returns, {W})) + negate(div(close, ts_max(close, {H})) - 1)"
            exprs.append(e)
    # Pct_change based oversold
    for W in [5, 10]:
        for H in [40, 60]:
            e = f"negate(ts_min(pct_change, {W})) + negate(div(close, ts_max(close, {H})) - 1)"
            exprs.append(e)
    print(f"  F4 (连跌超跌深度): {len(exprs)} variants")
    return exprs


# =============================================================================
# F5: 量价背离 — Volume-Price Divergence
# Rule 5/6: 缩量平量持有，巨量天量跑; 量是水价是船
# Idea: Price-volume correlation reveals distribution vs accumulation
# =============================================================================
def family_5_volume_price_divergence():
    exprs = []
    # ts_corr(close, volume, N) — positive = healthy uptrend
    for W in [5, 10, 15, 20, 30]:
        e1 = f"ts_corr(close, volume, {W})"
        e2 = f"ts_corr(close, log(volume), {W})"
        e3 = f"ts_corr(returns, volume, {W})"
        exprs.extend([e1, e2, e3])
    # Volume × price zscore interaction
    for VW in [10, 20, 30]:
        for PW in [10, 20, 30]:
            e1 = f"zscore(div(volume, ts_mean(volume, {VW}))) * zscore(div(close, ts_mean(close, {PW})))"
            e2 = f"zscore(div(volume, ts_mean(volume, {VW}))) + zscore(div(close, ts_mean(close, {PW})))"
            exprs.extend([e1, e2])
    # Volume surge detection (distribution signal)
    for VW in [10, 20]:
        for PW in [10, 20]:
            e = f"sign(ts_delta(close, {PW})) * div(volume, ts_mean(volume, {VW}))"
            exprs.append(e)
    # Sign-based: trend direction * volume moderation
    for PW in [10, 20, 30]:
        for VW in [10, 20]:
            e = f"sign(ts_delta(close, {PW})) * negate(abs(ts_zscore(volume, {VW})))"
            exprs.append(e)
    print(f"  F5 (量价背离): {len(exprs)} variants")
    return exprs


# =============================================================================
# F6: 三不涨止损 — Stagnation / Stop-Loss
# Rule 7: 短线买入之后三天没波动能出就出，亏5%无条件止损
# Idea: Low volatility + no price movement = stagnation = bearish
# =============================================================================
def family_6_stagnation():
    exprs = []
    # Low volatility = stagnation
    for W in [3, 5, 8, 10]:
        e1 = f"negate(ts_std(returns, {W}))"
        e2 = f"negate(ts_delta(close, {W}))"
        e3 = f"negate(ts_std(returns, {W})) + negate(ts_delta(close, {W}))"
        exprs.extend([e1, e2, e3])
    # Stagnation + downward drift
    for W in [3, 5, 8]:
        e = f"negate(ts_mean(returns, {W})) + negate(ts_std(returns, {W}))"
        exprs.append(e)
    # Min returns + stagnation
    for W in [3, 5]:
        e = f"negate(ts_min(returns, {W})) + negate(ts_std(returns, {W}))"
        exprs.append(e)
    # Directional volatility: volume × stagnation
    for W in [5, 10]:
        for VW in [10, 20]:
            e = f"negate(ts_std(returns, {W})) * negate(div(volume, ts_mean(volume, {VW})))"
            exprs.append(e)
    print(f"  F6 (三不涨止损): {len(exprs)} variants")
    return exprs


# =============================================================================
# F7: 大市值趋势跟随 — Large-cap Trend (targeting hs300)
# Rule 1/3/10: 行情强资金量大→大盘股; 趋势为王
# Idea: Large caps need trend following, not mean reversion
# =============================================================================
def family_7_hs300_trend():
    exprs = []
    # Multi-timeframe trend strength
    for W in [5, 10, 15, 20]:
        for L in [20, 40, 60]:
            if W < L:
                e1 = f"rank(ts_mean(close, {W}) / ts_mean(close, {L}) - 1)"
                e2 = f"zscore(ts_mean(close, {W}) / ts_mean(close, {L}) - 1)"
                exprs.extend([e1, e2])
    # EMA crossover signals
    for S in [5, 10]:
        for L in [20, 40, 60]:
            e1 = f"rank(ema(close, {S}) / ema(close, {L}) - 1)"
            e2 = f"zscore(ema(close, {S}) / ema(close, {L}) - 1)"
            exprs.extend([e1, e2])
    # Dual momentum: short + long
    for S in [5, 10]:
        for L in [20, 40]:
            e = f"add(rank(ts_delta(close, {S})), rank(ts_delta(close, {L})))"
            exprs.append(e)
    # Trend + quality (low risk)
    for W in [5, 10, 20]:
        for L in [40, 60]:
            e = f"add(rank(ts_mean(close, {W}) / ts_mean(close, {L}) - 1), rank(negate(ts_std(returns, {W}))))"
            exprs.append(e)
    # Industry-neutral trend
    for W in [5, 10, 20]:
        for L in [40, 60]:
            e = f"indneutralize(rank(ts_mean(close, {W}) / ts_mean(close, {L}) - 1), industry)"
            exprs.append(e)
    print(f"  F7 (大市值趋势跟随): {len(exprs)} variants")
    return exprs


# =============================================================================
# F8: MACD动量加速 — MACD Momentum
# Available fields: macd_dif_10d_20d, macd_dea_10d_20d, macd_bar_10d_20d
# Idea: MACD level + acceleration = momentum strength
# =============================================================================
def family_8_momentum_multi():
    """Multi-timeframe momentum (replaces MACD since those fields aren't in loaded df)"""
    exprs = []
    # Available momentum fields: mom_1m, mom_3m, mom_6m
    for f in ["mom_1m", "mom_3m", "mom_6m"]:
        e1 = f"rank({f})"
        e2 = f"zscore({f})"
        e3 = f"negate({f})"
        exprs.extend([e1, e2, e3])
    # Momentum acceleration: short vs long momentum
    for W1 in [5, 10]:
        for W2 in [20, 40]:
            e = f"ts_delta(close, {W1}) - ts_delta(close, {W2})"
            exprs.append(e)
    # RSI-based momentum
    for W in [14, 20]:
        e1 = f"rank(rsi({W}))"
        e2 = f"zscore(rsi({W}))"
        exprs.extend([e1, e2])
    print(f"  F8 (多周期动量): {len(exprs)} variants")
    return exprs

# =============================================================================
# F9: 波动率压缩爆发 — Volatility Compression / Range Breakout
# Idea: Low vol precedes big moves; compression → expansion = explosive move
# =============================================================================
def family_9_vol_compression():
    exprs = []
    # Volatility ratio (short/long)
    for S in [3, 5, 8]:
        for L in [10, 15, 20, 30]:
            e1 = f"ts_std(returns, {S}) / ts_std(returns, {L})"  # compression = low ratio
            e2 = f"negate(ts_std(returns, {S})) + ts_std(returns, {L})"  # expanding = bullish
            exprs.extend([e1, e2])
    # Low vol + direction
    for W in [5, 10, 15]:
        e1 = f"negate(ts_std(returns, {W})) * sign(ts_delta(close, {W}))"
        e2 = f"negate(ts_std(returns, {W})) + sign(ts_delta(close, {W}))"
        exprs.extend([e1, e2])
    # Range-based volatility
    for W in [5, 10, 20]:
        e1 = f"ts_mean(high - low, {W}) / ts_mean(close, {W})"
        e2 = f"negate(ts_mean(high - low, {W}) / ts_mean(close, {W}))"
        exprs.extend([e1, e2])
    # Range expansion (current range vs average)
    for W in [5, 10, 20]:
        e = f"div(high - low, close) / ts_mean(div(high - low, close), {W})"
        exprs.append(e)
    # KAMA-based volatility (Kaufman Adaptive MA)
    for W in [10, 20]:
        e = f"rank(mom_1m) * negate(ts_std(returns, 10))"
        exprs.append(e)
    # Bollinger squeeze
    for W in [10, 20]:
        e = f"negate(ts_std(close, {W}) / ts_mean(close, {W}))"
        exprs.append(e)
    print(f"  F9 (波动率压缩爆发): {len(exprs)} variants")
    return exprs


# =============================================================================
# F10: 合成因子增强 — Enhanced Composites
# Combining best patterns from previous rounds with new ideas
# =============================================================================
def family_10_enhanced_composites():
    exprs = []
    # === csi2000/mid-cap enhanced ===
    # 1. Oversold bounce + drawdown + volume
    for W in [5, 8]:
        for H in [40, 60]:
            e = f"negate(ts_min(returns, {W})) * negate(volume_ratio) + negate(div(close, ts_max(close, {H})) - 1)"
            exprs.append(e)
    # 2. Consecutive down + volume wash
    for W in [5, 8]:
        for S in [5, 8]:
            e = f"negate(ts_sum(returns, {S})) * negate(volume_ratio) + negate(ts_delta(close, 20) / ts_mean(close, 20))"
            exprs.append(e)
    # 3. Low vol + oversold = bottom fishing
    for W in [5, 10]:
        e = f"negate(ts_min(returns, {W})) + negate(ts_std(returns, {W}))"
        exprs.append(e)
    # 4. Oversold × turnover_rate (shows inactivity = bottom)
    for W in [5, 8]:
        e = f"negate(ts_min(returns, {W})) * negate(ts_mean(turnover_rate_f, 5))"
        exprs.append(e)
    # 5. Volume-weighted oversold
    for W in [5, 8]:
        for VW in [5, 10, 20]:
            e = f"negate(ts_min(returns, {W})) * negate(div(volume, ts_mean(volume, {VW}))) + negate(ts_zscore(close, 40))"
            exprs.append(e)

    # === hs300/large-cap enhanced ===
    # 6. Multi-MA trend + quality (low risk)
    for L in [40, 60]:
        for QW in [10, 20]:
            e = f"add(rank(ts_mean(close, 10) / ts_mean(close, {L}) - 1), rank(negate(ts_std(returns, {QW}))))"
            exprs.append(e)
    # 7. EMA cross + volume confirm
    for S in [5, 10]:
        for L in [20, 40]:
            e = f"rank(ema(close, {S}) / ema(close, {L}) - 1) + rank(negate(div(volume, ts_mean(volume, 20))))"
            exprs.append(e)
    # 8. Industry-relative strength + trend
    for W in [5, 10, 20]:
        for L in [40, 60]:
            e = f"add(indneutralize(rank(ts_mean(returns, {W})), industry), rank(ts_mean(close, {W}) / ts_mean(close, {L}) - 1))"
            exprs.append(e)
    # 9. Momentum acceleration + MACD
    for W in [5, 10, 20]:
        for D in [3, 5]:
            e = f"add(rank(ts_delta(close, {W})), rank(ts_delta(ts_mean(close, {W}), {D})))"
            exprs.append(e)
    # 10. MACD + price trend combo
    for W in [5, 10, 20]:
        e = f"add(rank(macd_dif_10d_20d), rank(ts_delta(close, {W})))"
        exprs.append(e)

    # === Cross-pool ===
    # 11. Simple low-vol oversold (works across pools?)
    for W in [5, 8, 10]:
        e = f"negate(ts_mean(returns, {W})) + negate(ts_std(returns, {W}))"
        exprs.append(e)
    # 12. Volume ratio + price level (both reverse)
    for VW in [10, 20]:
        for PW in [10, 20, 40]:
            e = f"negate(div(volume, ts_mean(volume, {VW}))) + negate(div(close, ts_mean(close, {PW})) - 1)"
            exprs.append(e)
    # 13. Turnover-based oversold
    for W in [5, 10]:
        e = f"negate(ts_mean(turnover_rate_f, {W}))"
        exprs.append(e)
    # 14. Rank-based zscore combo
    for W in [5, 10]:
        e = f"rank(zscore(negate(ts_min(returns, {W}))) + zscore(negate(div(volume, ts_mean(volume, 20)))))"
        exprs.append(e)

    # Dedup
    seen = set()
    deduped = []
    for e in exprs:
        if e not in seen:
            seen.add(e)
            deduped.append(e)
    print(f"  F10 (合成因子增强): {len(deduped)} variants")
    return deduped


# =============================================================================
# Generator
# =============================================================================
def generate_all_variants() -> dict:
    families = {}
    families['trend_vol_confirm'] = family_1_trend_volume_confirm()
    families['dragon_industry'] = family_2_dragon_industry()
    families['ma_alignment'] = family_3_ma_alignment()
    families['consec_oversold'] = family_4_consecutive_oversold()
    families['vol_price_div'] = family_5_volume_price_divergence()
    families['stagnation'] = family_6_stagnation()
    families['hs300_trend'] = family_7_hs300_trend()
    families['momentum_multi'] = family_8_momentum_multi()
    families['vol_compress'] = family_9_vol_compression()
    families['enhanced_comp'] = family_10_enhanced_composites()
    return families


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Zhihu deep-dive factor mining round 2")
    parser.add_argument("--pool", default="csi2000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-variants", type=int, default=400)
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

    # Limit variants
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
    families_ref = [f for f, _ in all_variants]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s avg)\n")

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

    # Save
    out_path = os.path.join(OUTPUT_DIR, f"zhihu_deep2_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_variants": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)

    # Report
    full_results = [r for r in output_results if r['metric_path'] == 'full']
    full_results.sort(key=lambda r: -abs(r['rank_ic']))
    mock_results = [r for r in output_results if r['metric_path'] == 'mock']

    print(f"\n{'='*90}")
    print(f"  Zhihu Deep-Dive Results: pool={args.pool} h={args.horizon}")
    print(f"  Full eval: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
    print(f"{'='*90}")
    print(f"\n  Top 30 by |IC| (full eval only):")
    print(f"  {'Family':<22s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'TO':>6s}  {'Expression'}")
    print(f"  {'─'*90}")
    for d in full_results[:30]:
        print(f"  {d['family'][:20]:<22s} {d['rank_ic']: 8.4f} {d['ic_ir']: 8.4f} {d['sharpe']: 8.4f} {d['turnover']:5.2f}  {d['expression'][:60]}")

    print(f"\n  Best per family (full eval, |IC|>=0.02):")
    from collections import OrderedDict
    best_per_family = OrderedDict()
    for d in full_results:
        f = d['family']
        if f not in best_per_family and abs(d['rank_ic']) >= 0.02:
            best_per_family[f] = d
    for f, d in best_per_family.items():
        print(f"  {f[:20]:<22s} IC={d['rank_ic']:+.4f} TO={d['turnover']:.2f}  {d['expression'][:60]}")

    l0 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.02)
    strong = [r for r in full_results if abs(r['rank_ic']) >= 0.04 and r['turnover'] <= 0.15]
    print(f"\n  L0 passes: {l0}/{len(full_results)}")
    print(f"  Strong (|IC|>=0.04, TO<=0.15): {len(strong)}")
    print(f"\n  Saved: {out_path}")
    return output_results


if __name__ == "__main__":
    main()
