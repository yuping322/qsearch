#!/usr/bin/env python3
"""Zhihu article factor mining — round 5.

Explores gaps identified in v4 deep analysis:
  1. Weighted composites (non-equal weighting)
  2. Industry-neutralized versions of top signals
  3. EMA aggregation (exponential moving avg)
  4. Multiplicative interactions (zscore(A)*zscore(B))
  5. Orthogonal signal combinations (low-correlation pairs)
  6. Conditional / market regime factors (where())
  7. Alternative normalization (group_zscore, quantile, clip+tanh)
  8. Full long-horizon (h=20) scan

Usage:
  python strategies/eval_zhihu_insight_v5.py --pool csi500 --horizon 5 --workers 8
  python strategies/eval_zhihu_insight_v5.py --pool csi500 --horizon 20 --workers 8
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v5")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# F1: 加权复合因子 (Weighted Composites)
# 不等权组合核心信号: LowTO, Narrow, LowVol, Oversold
# =============================================================================
def family_1_weighted_composites():
    exprs = []
    # Dual: LowTO(W) + Narrow(W) with varying weights
    for tw in [5, 10]:
        for nw in [5, 10]:
            for w1 in [0.2, 0.3, 0.4]:
                w2 = round(1.0 - w1, 1)
                e = (f"rank({w1}*zscore(negate(ts_mean(turnover_rate_f, {tw}))) + "
                     f"{w2}*zscore(negate(div(ts_mean(high-low,{nw}), ts_mean(close,{nw})))))")
                exprs.append((f"v5w_lowto{tw}_narr{nw}_w{w1}v{w2}", e))
    # Dual: LowTO(W) + LowVol(W) with varying weights
    for tw in [5, 10]:
        for vw in [5, 8]:
            for w1 in [0.3, 0.5, 0.7]:
                w2 = round(1.0 - w1, 1)
                e = (f"rank({w1}*zscore(negate(ts_mean(turnover_rate_f, {tw}))) + "
                     f"{w2}*zscore(negate(ts_std(returns, {vw}))))")
                exprs.append((f"v5w_lowto{tw}_lowvol{vw}_w{w1}v{w2}", e))
    # Dual: Narrow(W) + Oversold(W) with varying weights
    for nw in [5, 10]:
        for ow in [8, 15]:
            for w1 in [0.3, 0.5, 0.7]:
                w2 = round(1.0 - w1, 1)
                e = (f"rank({w1}*zscore(negate(div(ts_mean(high-low,{nw}), ts_mean(close,{nw})))) + "
                     f"{w2}*zscore(negate(ts_min(returns, {ow}))))")
                exprs.append((f"v5w_narr{nw}_osold{ow}_w{w1}v{w2}", e))
    # Dual: LowTO(W) + Oversold(W) with varying weights
    for tw in [5, 10]:
        for ow in [8, 15]:
            for w1 in [0.3, 0.5, 0.7]:
                w2 = round(1.0 - w1, 1)
                e = (f"rank({w1}*zscore(negate(ts_mean(turnover_rate_f, {tw}))) + "
                     f"{w2}*zscore(negate(ts_min(returns, {ow}))))")
                exprs.append((f"v5w_lowto{tw}_osold{ow}_w{w1}v{w2}", e))
    # Triple: LowTO+Narrow+Oversold with varying weights (emphasis on oversold)
    weights = [(0.3, 0.3, 0.4), (0.25, 0.25, 0.5), (0.2, 0.3, 0.5)]
    for w1, w2, w3 in weights:
        e = (f"rank({w1}*zscore(negate(ts_mean(turnover_rate_f, 5))) + "
             f"{w2}*zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))) + "
             f"{w3}*zscore(negate(ts_min(returns, 8))))")
        exprs.append((f"v5w_triple_weighted_{int(w1*100)}to_{int(w2*100)}nar_{int(w3*100)}os", e))
    # Trend + LowTO weighted
    for w1 in [0.3, 0.5, 0.7]:
        w2 = round(1.0 - w1, 1)
        e = (f"rank({w1}*zscore(ts_delta(close, 10)) + "
             f"{w2}*zscore(negate(ts_mean(turnover_rate_f, 5))))")
        exprs.append((f"v5w_trend_to_w{w1}v{w2}", e))
    print(f"  F01 (加权复合): {len(exprs)} variants")
    return exprs


# =============================================================================
# F2: 行业中性化因子 (Industry-Neutralized)
# 将 v4 最佳单因子/复合因子做行业中性化
# =============================================================================
def family_2_industry_neutral():
    exprs = []
    # Top single factors from v4, industry-neutralized
    base_singles = [
        ("v5i_vol_narrow_5d", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"),
        ("v5i_vol_narrow_10d", "negate(div(ts_mean(high-low,10), ts_mean(close,10)))"),
        ("v5i_vol_narrow_20d", "negate(div(ts_mean(high-low,20), ts_mean(close,20)))"),
        ("v5i_vol_lowto_5d", "negate(ts_mean(turnover_rate_f, 5))"),
        ("v5i_vol_lowto_10d", "negate(ts_mean(turnover_rate_f, 10))"),
        ("v5i_vol_low_5d", "negate(ts_std(returns, 5))"),
        ("v5i_vol_low_10d", "negate(ts_std(returns, 10))"),
    ]
    for name, expr in base_singles:
        e = f"indneutralize(rank(zscore({expr})), industry)"
        exprs.append((name, e))
    
    # Top composites from v4, industry-neutralized
    base_compounds = [
        ("v5i_lowto5_narrow5",
         "zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5))))"),
        ("v5i_lowto5_narrow10",
         "zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10))))"),
        ("v5i_lowto10_narrow5",
         "zscore(negate(ts_mean(turnover_rate_f, 10))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5))))"),
        ("v5i_lowto5_lowvol5",
         "zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_std(returns, 5)))"),
        ("v5i_triple_to5_vol5_narr5",
         "zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_std(returns, 5))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5))))"),
        ("v5i_crash_lowto_15d_tw5",
         "negate(ts_min(returns, 15)) * negate(ts_mean(turnover_rate_f, 5))"),
    ]
    for name, expr in base_compounds:
        e = f"indneutralize(rank(zscore({expr})), industry)"
        exprs.append((name, e))
    
    # Group zscore versions (industry-grouped zscore)
    gz_singles = [
        ("v5g_narrow5", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"),
        ("v5g_narrow10", "negate(div(ts_mean(high-low,10), ts_mean(close,10)))"),
        ("v5g_lowto5", "negate(ts_mean(turnover_rate_f, 5))"),
    ]
    for name, expr in gz_singles:
        e = f"rank(group_zscore({expr}, industry))"
        exprs.append((f"v5gz_{name}", e))
    
    print(f"  F02 (行业中性化): {len(exprs)} variants")
    return exprs


# =============================================================================
# F3: EMA 聚合因子 (Exponential Moving Average)
# 用 ema 替代 ts_mean, 更敏感近期数据
# =============================================================================
def family_3_ema():
    exprs = []
    # EMA turnover
    for span in [5, 8, 10]:
        e = f"rank(zscore(negate(ema(turnover_rate_f, {span}))))"
        exprs.append((f"v5e_lowto_{span}d", e))
    # EMA narrow range (ema(high-low)/ema(close))
    for span in [5, 10, 15]:
        e = f"rank(zscore(negate(div(ema(high-low, {span}), ema(close, {span})))))"
        exprs.append((f"v5e_narrow_{span}d", e))
    # EMA low volatility
    for span in [5, 10]:
        e = f"rank(zscore(negate(ts_std(returns, {span}))))"
        exprs.append((f"v5e_lowvol_{span}d", e))  # same as v4 but included for completeness
    # EMA composites
    for span in [5, 10]:
        e = (f"rank(zscore(negate(ema(turnover_rate_f, {span}))) + "
             f"zscore(negate(div(ema(high-low,{span}), ema(close,{span})))))")
        exprs.append((f"v5e_lowto_narrow_{span}d", e))
    # EMA triple
    for s1, s2, s3 in [(5, 5, 5), (10, 8, 10)]:
        e = (f"rank(zscore(negate(ema(turnover_rate_f, {s1}))) + "
             f"zscore(negate(ts_std(returns, {s2}))) + "
             f"zscore(negate(div(ema(high-low,{s3}), ema(close,{s3})))))")
        exprs.append((f"v5e_triple_{s1}to_{s2}vol_{s3}nar", e))
    # Decay-weighted turnover (decay_linear = linear weighted moving avg)
    for span in [5, 10]:
        e = f"rank(zscore(negate(decay_linear(turnover_rate_f, {span}))))"
        exprs.append((f"v5d_lowto_{span}d", e))
    for span in [5, 10]:
        e = f"rank(zscore(negate(div(decay_linear(high-low,{span}), decay_linear(close,{span})))))"
        exprs.append((f"v5d_narrow_{span}d", e))
    print(f"  F03 (EMA聚合): {len(exprs)} variants")
    return exprs


# =============================================================================
# F4: 乘法交互因子 (Multiplicative Interactions)
# zscore(A) * zscore(B) 代替加法
# =============================================================================
def family_4_multiplicative():
    exprs = []
    # Two-signal multiplication pairs
    pairs = [
        ("to5_narr5", "negate(ts_mean(turnover_rate_f, 5))", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"),
        ("to5_narr10", "negate(ts_mean(turnover_rate_f, 5))", "negate(div(ts_mean(high-low,10), ts_mean(close,10)))"),
        ("to5_lowvol5", "negate(ts_mean(turnover_rate_f, 5))", "negate(ts_std(returns, 5))"),
        ("narr5_osold8", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))", "negate(ts_min(returns, 8))"),
        ("to5_osold8", "negate(ts_mean(turnover_rate_f, 5))", "negate(ts_min(returns, 8))"),
        ("narr5_lowvol5", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))", "negate(ts_std(returns, 5))"),
        ("osold15_lowvol5", "negate(ts_min(returns, 15))", "negate(ts_std(returns, 5))"),
    ]
    for name, a, b in pairs:
        e = f"rank(zscore({a}) * zscore({b}))"
        exprs.append((f"v5m_{name}", e))
    
    # Three-signal multiplication
    triples = [
        ("to5_narr5_lowvol5",
         "negate(ts_mean(turnover_rate_f, 5))",
         "negate(div(ts_mean(high-low,5), ts_mean(close,5)))",
         "negate(ts_std(returns, 5))"),
        ("to5_narr5_osold8",
         "negate(ts_mean(turnover_rate_f, 5))",
         "negate(div(ts_mean(high-low,5), ts_mean(close,5)))",
         "negate(ts_min(returns, 8))"),
    ]
    for name, a, b, c in triples:
        e = f"rank(zscore({a}) * zscore({b}) * zscore({c}))"
        exprs.append((f"v5m_triple_{name}", e))
    
    # Mixed: multiplicative within additive framework
    # rank(zscore(A)*zscore(B) + zscore(C))
    e = "rank(zscore(negate(ts_mean(turnover_rate_f, 5))) * zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))) + zscore(negate(ts_min(returns, 8))))"
    exprs.append(("v5m_mix_to_narr_osold", e))
    
    # crash-style multiplication but ranked (crash was already multiplicative in v4)
    # crash_lowto was: negate(ts_min(returns,N)) * negate(ts_mean(TO,W))
    # Try: rank(zscore(negate(ts_min(returns,N))) * zscore(negate(ts_mean(TO,W))))
    for N in [8, 15]:
        for tw in [5, 10]:
            e = f"rank(zscore(negate(ts_min(returns, {N}))) * zscore(negate(ts_mean(turnover_rate_f, {tw}))))"
            exprs.append((f"v5m_crash_rank_{N}d_tw{tw}", e))
    
    # Square root transform to reduce extreme values
    for src in ["negate(ts_mean(turnover_rate_f, 5))", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"]:
        e = f"rank(power(zscore({src}), 0.5))"
        exprs.append((f"v5m_sqrt_{src.split('(')[1].split(',')[0].strip()}", e))
    
    print(f"  F04 (乘法交互): {len(exprs)} variants")
    return exprs


# =============================================================================
# F5: 正交信号组合 (Orthogonal Pairs)
# 将最佳信号 (Narrow, LowTO) 与低相关信号组合
# 低相关信号源: HugeExit (r~0.19), Sentiment (r~-0.15), FlatVolume
# =============================================================================
def family_5_orthogonal():
    exprs = []
    # Core signal: vol_narrow_5d (best single)
    core_z5 = "zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5))))"
    core_z10 = "zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10))))"
    
    # Orthogonal signal 1: HugeExit (量价背离逃顶, r~0.19)
    orth_exit = "zscore(negate(div(volume, ts_mean(volume, 10))) * zscore(div(close, ts_mean(close, 40))))"
    
    # Orthogonal signal 2: Sentiment smart accumulation (r~-0.15)
    orth_smart = "zscore(ts_mean(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount), 5) * zscore(negate(ts_mean(turnover_rate_f, 5))))"
    
    # Orthogonal signal 3: Volume flat (平量)
    orth_flat = "zscore(negate(abs(div(volume, ts_mean(volume, 10)) - 1)))"
    
    # Orthogonal signal 4: Bollinger lower band touch (超卖)
    orth_boll = "zscore(negate(div(close - boll_lower(20, 2), ts_mean(close, 20))))"
    
    # Orthogonal signal 5: Net large order flow
    orth_net = "zscore(ts_mean(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount), 5))"
    
    # Narrow + HugeExit combinations (r=0.16-0.19)
    for w1 in [0.6, 0.7, 0.8]:
        w2 = round(1.0 - w1, 1)
        e = f"rank({w1}*{core_z5} + {w2}*{orth_exit})"
        exprs.append((f"v5o_narr5_exit_w{w1}v{w2}", e))
        e = f"rank({w1}*{core_z10} + {w2}*{orth_exit})"
        exprs.append((f"v5o_narr10_exit_w{w1}v{w2}", e))
    
    # Narrow + Smart accumulation (negative correlation ~ -0.15)
    for w1 in [0.7, 0.8, 0.9]:
        w2 = round(1.0 - w1, 1)
        e = f"rank({w1}*{core_z5} + {w2}*{orth_smart})"
        exprs.append((f"v5o_narr5_smart_w{w1}v{w2}", e))
    
    # Crash + Smart accumulation
    crash_z = "zscore(negate(ts_min(returns, 8)))"
    for w1 in [0.6, 0.7, 0.8]:
        w2 = round(1.0 - w1, 1)
        e = f"rank({w1}*{crash_z} + {w2}*{orth_smart})"
        exprs.append((f"v5o_crash_smart_w{w1}v{w2}", e))
    
    # Narrow + BB lower
    for w1 in [0.6, 0.7, 0.8]:
        w2 = round(1.0 - w1, 1)
        e = f"rank({w1}*{core_z5} + {w2}*{orth_boll})"
        exprs.append((f"v5o_narr5_boll_w{w1}v{w2}", e))
    
    # Narrow + Flat volume
    for w1 in [0.7, 0.8]:
        w2 = round(1.0 - w1, 1)
        e = f"rank({w1}*{core_z5} + {w2}*{orth_flat})"
        exprs.append((f"v5o_narr5_flat_w{w1}v{w2}", e))
    
    # Triple: Narrow + Exit + Smart
    e = f"rank(0.6*{core_z5} + 0.2*{orth_exit} + 0.2*{orth_smart})"
    exprs.append(("v5o_narr5_exit_smart", e))
    
    # Narrow + Net large order flow
    for w1 in [0.7, 0.8]:
        w2 = round(1.0 - w1, 1)
        e = f"rank({w1}*{core_z5} + {w2}*{orth_net})"
        exprs.append((f"v5o_narr5_net_w{w1}v{w2}", e))
    
    print(f"  F05 (正交组合): {len(exprs)} variants")
    return exprs


# =============================================================================
# F6: 条件/市场状态因子 (Conditional / Market Regime)
# 使用 where() 实现市场状态依赖
# =============================================================================
def family_6_conditional():
    exprs = []
    # Condition: high volatility market -> use reversal, else use momentum
    # Market state proxy: ts_std of equal-weight cross-sectional mean returns
    # Since we can't easily compute market-wide vol per stock, use stock-level vol as proxy
    # if stock vol > threshold -> oversold, else -> lowTO+narrow
    # where(high_vol, oversold_signal, calm_signal)
    
    # Condition 1: High individual vol -> use oversold; low vol -> use lowTO+narrow
    cond_high_vol = "ts_std(returns, 10) > ts_mean(ts_std(returns, 10), 60)"
    
    # where(vol > threshold, oversold, narrow)
    oversold_sig = "zscore(negate(ts_min(returns, 8)))"
    narrow_sig = "zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5))))"
    lowto_sig = "zscore(negate(ts_mean(turnover_rate_f, 5)))"
    lowvol_sig = "zscore(negate(ts_std(returns, 5)))"
    
    # where(high_vol, oversold, lowTO+narrow)
    e = f"rank(where({cond_high_vol}, {oversold_sig}, 0.5*{lowto_sig} + 0.5*{narrow_sig}))"
    exprs.append(("v5c_highvol_osold_lowtonarr", e))
    
    # where(high_vol, crash, narrow)
    crash_sig = "zscore(negate(ts_min(returns, 15))) * zscore(negate(ts_mean(turnover_rate_f, 5)))"
    e = f"rank(where({cond_high_vol}, {crash_sig}, {narrow_sig}))"
    exprs.append(("v5c_highvol_crash_narrow", e))
    
    # where(low_vol, trend, oversold)
    cond_low_vol = "ts_std(returns, 10) < ts_mean(ts_std(returns, 10), 60)"
    trend_sig = "zscore(ts_delta(close, 10))"
    e = f"rank(where({cond_low_vol}, {trend_sig} + {lowto_sig}, {oversold_sig} + {lowto_sig}))"
    exprs.append(("v5c_lowvol_trend_to_osold_to", e))
    
    # Absolute condition: returns < threshold -> oversold bounce
    # where(return < -5%, oversold, narrow)
    cond_crash = "returns < -0.05"
    e = f"rank(where({cond_crash}, {oversold_sig} * {lowvol_sig}, {narrow_sig} + {lowto_sig}))"
    exprs.append(("v5c_crash_osoldvol_narrowto", e))
    
    # where(crash, crash*lowTO, narrow+lowTO)
    crash_mult = f"{oversold_sig} * {lowto_sig}"
    calm_add = f"{narrow_sig} + {lowto_sig}"
    e = f"rank(where({cond_crash}, {crash_mult}, {calm_add}))"
    exprs.append(("v5c_crash_crashmult_narrowto", e))
    
    # Trend following in trend days, reversal in chop days
    cond_trend = "abs(ts_delta(close, 10)) > ts_std(close, 20) * 2"
    e = f"rank(where({cond_trend}, {trend_sig} + {lowto_sig}, {oversold_sig} + {narrow_sig} + {lowto_sig}))"
    exprs.append(("v5c_trend_reversal_switch", e))
    
    print(f"  F06 (条件因子): {len(exprs)} variants")
    return exprs


# =============================================================================
# F7: 替代归一化 (Alternative Normalization)
# ts_zscore, quantile, clip+tanh, sign_power
# =============================================================================
def family_7_alt_normalization():
    exprs = []
    # ts_zscore: rolling zscore detects recent anomalies
    for src_name, src_expr in [
        ("lowto5", "negate(ts_mean(turnover_rate_f, 5))"),
        ("narrow5", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"),
        ("narrow10", "negate(div(ts_mean(high-low,10), ts_mean(close,10)))"),
    ]:
        e = f"rank(ts_zscore({src_expr}, 20))"
        exprs.append((f"v5n_tsz_{src_name}", e))
    
    # quantile: rank within rolling window
    for src_name, src_expr in [
        ("lowto5", "negate(ts_mean(turnover_rate_f, 5))"),
        ("narrow5", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"),
    ]:
        e = f"rank(zscore(quantile({src_expr}, 20)))"
        exprs.append((f"v5n_quantile_{src_name}", e))
    
    # clip + tanh: winsorize then compress
    for src_name, src_expr in [
        ("raw", "returns"),
        ("ts_min8", "negate(ts_min(returns, 8))"),
    ]:
        e = f"rank(tanh(clip(zscore({src_expr}), -3, 3)))"
        exprs.append((f"v5n_clip_tanh_{src_name}", e))
    
    # sign_power: non-linear transformation
    for src_name, src_expr in [
        ("narrow5", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"),
        ("lowto5", "negate(ts_mean(turnover_rate_f, 5))"),
    ]:
        e = f"rank(tanh(clip(zscore({src_expr}), -3, 3)))"
        exprs.append((f"v5n_tanh_{src_name}", e))
        # power 0.5 (square root)
        sig = f"clip(zscore({src_expr}), -3, 3) + 3.1"
        e = f"rank(power({sig}, 0.5))"
        exprs.append((f"v5n_power_{src_name}", e))
    
    # normalize operator
    for src_name, src_expr in [
        ("narrow5", "negate(div(ts_mean(high-low,5), ts_mean(close,5)))"),
    ]:
        e = f"rank(normalize({src_expr}))"
        exprs.append((f"v5n_normalize_{src_name}", e))
    
    print(f"  F07 (替代归一化): {len(exprs)} variants")
    return exprs


# =============================================================================
# F8: 长周期优化 (Long-Horizon h=20 Specific)
# 在 h=20 时更有效的因子
# =============================================================================
def family_8_longhorizon():
    exprs = []
    # Long-window narrow range (slow signal for h=20)
    for W in [15, 30, 40]:
        e = f"rank(zscore(negate(div(ts_mean(high-low,{W}), ts_mean(close,{W})))))"
        exprs.append((f"v5l_narrow_{W}d", e))
    
    # Long-window crash resistance
    for N in [20, 30, 40]:
        for TW in [10, 20]:
            e = f"rank(zscore(negate(ts_min(returns, {N})) * negate(ts_mean(turnover_rate_f, {TW}))))"
            exprs.append((f"v5l_crash_{N}d_tw{TW}", e))
    
    # Long-window drawdown + low TO
    for H in [60, 120]:
        for TW in [10, 20]:
            e = f"rank(zscore(negate(div(close, ts_max(close, {H})) - 1) * negate(ts_mean(turnover_rate_f, {TW}))))"
            exprs.append((f"v5l_drawdown_{H}d_tw{TW}", e))
    
    # Multi-period trend + low vol
    for W in [10, 20, 30]:
        e = f"rank(zscore(ts_delta(close, {W})) + zscore(negate(ts_std(returns, {W}))))"
        exprs.append((f"v5l_trend_stable_{W}d", e))
    
    # Industry-neutralized reversal at long windows
    for W in [20, 60]:
        for TW in [10, 20]:
            e = f"rank(zscore(negate(indneutralize(zscore(ts_mean(returns, {W})), industry))) + zscore(negate(ts_mean(turnover_rate_f, {TW}))))"
            exprs.append((f"v5l_reversal_{W}d_lowto{TW}", e))
    
    # Price trend + turnover trend aligned
    for W in [10, 20]:
        e = f"rank(zscore(ts_corr(close, turnover_rate_f, {W}) * ts_mean(returns, {W})))"
        exprs.append((f"v5l_trend_corr_{W}d", e))
    
    print(f"  F08 (长周期): {len(exprs)} variants")
    return exprs


# =============================================================================
# F9: 跨池自适应因子 (Pool-Adaptive)
# 针对不同市值池的定制因子
# =============================================================================
def family_9_pool_adaptive():
    exprs = []
    # Small-cap optimized (for CSI2000): more reversal, less narrow
    # Narrow(5d) heavily weighted + Reversal(20d) + LowTO(5d)
    for w1, w2, w3 in [(0.3, 0.4, 0.3), (0.2, 0.5, 0.3), (0.4, 0.3, 0.3)]:
        e = (f"rank({w1}*zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))) + "
             f"{w2}*zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry))) + "
             f"{w3}*zscore(negate(ts_mean(turnover_rate_f, 5))))")
        exprs.append((f"v5p_smallcap_w{w1}nar{w2}rev{w3}to", e))
    
    # Large-cap optimized (for HS300): more narrow(20d), less reversal
    for w1, w2, w3 in [(0.5, 0.2, 0.3), (0.6, 0.1, 0.3), (0.4, 0.3, 0.3)]:
        e = (f"rank({w1}*zscore(negate(div(ts_mean(high-low,20), ts_mean(close,20)))) + "
             f"{w2}*zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry))) + "
             f"{w3}*zscore(negate(ts_mean(turnover_rate_f, 5))))")
        exprs.append((f"v5p_largecap_w{w1}nar{w2}rev{w3}to", e))
    
    # Mid-cap optimized (for CSI1000): balanced
    for w1, w2, w3 in [(0.4, 0.3, 0.3), (0.35, 0.35, 0.3)]:
        e = (f"rank({w1}*zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))) + "
             f"{w2}*zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry))) + "
             f"{w3}*zscore(negate(ts_mean(turnover_rate_f, 5))))")
        exprs.append((f"v5p_midcap_w{w1}nar{w2}rev{w3}to", e))
    
    # Pool-specific: Narrow(10d) + industry-neutralized for CSI500
    for w1, w2 in [(0.6, 0.4), (0.5, 0.5)]:
        e = (f"rank({w1}*zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))) + "
             f"{w2}*zscore(indneutralize(zscore(negate(ts_min(returns, 15)) * negate(ts_mean(turnover_rate_f, 5))), industry)))")
        exprs.append((f"v5p_csi500_narr_crash_w{w1}v{w2}", e))
    
    print(f"  F09 (池自适应): {len(exprs)} variants")
    return exprs


# =============================================================================
# F10: 改进版已有因子 (Refined v4 Factors)
# 基于 v4 结论的精炼版本
# =============================================================================
def family_10_refined():
    exprs = []
    # v4 best: comp_lowto5_narrow5 IC=0.093 (avg)
    # Try overlapping windows: 3d, 8d, 13d fibonacci-like
    for w in [(3, 5), (5, 8), (8, 13)]:
        tw, nw = w
        e = (f"rank(zscore(negate(ts_mean(turnover_rate_f, {tw}))) + "
             f"zscore(negate(div(ts_mean(high-low,{nw}), ts_mean(close,{nw})))))")
        exprs.append((f"v5r_lowto{tw}_narr{nw}", e))
    
    # v4 best narrow: vol_narrow_10d IC=0.088 (avg)
    # Try: 2-period composite of narrow (5d+10d)
    e = ("rank(zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))) + "
         "zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))))")
    exprs.append(("v5r_narrow_5d_10d", e))
    e = ("rank(zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))) + "
         "zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))) + "
         "zscore(negate(div(ts_mean(high-low,20), ts_mean(close,20)))))")
    exprs.append(("v5r_narrow_5d_10d_20d", e))
    
    # v4 crash best: crash_lowto_15d_tw5 IC=0.082
    # Try: ranked crash (zscore * zscore instead of raw multiplication)
    for N in [10, 15, 20]:
        for tw in [5, 10]:
            e = f"rank(zscore(negate(ts_min(returns, {N}))) * zscore(negate(ts_mean(turnover_rate_f, {tw}))))"
            exprs.append((f"v5r_crash_z_{N}d_tw{tw}", e))
    
    # v4 lead_reversal best: lead_reversal_20d_lowto10 IC=0.114 (CSI2000)
    # Try: pure reversal (no indneu) + various TO
    for W in [10, 20]:
        for tw in [5, 10]:
            e = f"rank(zscore(negate(ts_mean(returns, {W}))) + zscore(negate(ts_mean(turnover_rate_f, {tw}))))"
            exprs.append((f"v5r_reversal_{W}d_lowto{tw}", e))
    
    # v4 sentiment: smart accumulation (positive IC in small caps)
    # Enhance: indneu(smart_acc) + narrow
    e = ("rank(zscore(indneutralize(zscore(ts_mean(div(buy_lg_amount - sell_lg_amount, "
         "buy_lg_amount + sell_lg_amount), 5)), industry)) + "
         "zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))))")
    exprs.append(("v5r_smart_narrow", e))
    
    print(f"  F10 (改进版): {len(exprs)} variants")
    return exprs


# =============================================================================
# Generator
# =============================================================================
def generate_all_variants() -> dict:
    families = {}
    families['weighted'] = family_1_weighted_composites()
    families['industry_neutral'] = family_2_industry_neutral()
    families['ema'] = family_3_ema()
    families['multiplicative'] = family_4_multiplicative()
    families['orthogonal'] = family_5_orthogonal()
    families['conditional'] = family_6_conditional()
    families['alt_norm'] = family_7_alt_normalization()
    families['longhorizon'] = family_8_longhorizon()
    families['pool_adaptive'] = family_9_pool_adaptive()
    families['refined'] = family_10_refined()
    return families


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Zhihu insight v5 factor mining")
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-variants", type=int, default=500)
    parser.add_argument("--families", default="all",
                        help="Comma-separated family names or 'all'")
    args = parser.parse_args()

    print("=" * 80)
    print(f"  Zhihu Insight v5 — pool={args.pool} h={args.horizon}")
    print(f"  Period: {args.start} ~ {args.end}")
    print("=" * 80)

    print("\nGenerating variants...")
    families = generate_all_variants()

    # Filter families
    if args.families != "all":
        selected_families = set(args.families.split(","))
        families = {k: v for k, v in families.items() if k in selected_families}

    # Flatten with names
    all_variants = []
    for fname, fexprs in families.items():
        for name, expr in fexprs:
            all_variants.append((fname, name, expr))

    print(f"\nPer-family counts:")
    total = 0
    for fname, count in sorted(
        [(f, len(families[f])) for f in families], key=lambda x: -x[1]
    ):
        print(f"  {fname}: {count}")
        total += count
    print(f"\nTotal: {total} unique variants")

    if args.max_variants > 0 and len(all_variants) > args.max_variants:
        n_per_family = max(1, args.max_variants // len(families))
        selected = []
        for fname in families:
            fexprs = [(f, n, e) for f, n, e in all_variants if f == fname]
            selected.extend(fexprs[:n_per_family])
        remaining = args.max_variants - len(selected)
        if remaining > 0:
            extras = [(f, n, e) for f, n, e in all_variants if (f, n, e) not in selected]
            selected.extend(extras[:remaining])
        all_variants = selected[:args.max_variants]
        print(f"  Selected {len(all_variants)} for evaluation (limit: {args.max_variants})")

    names = [n for _, n, _ in all_variants]
    formulas = [e for _, _, e in all_variants]
    families_ref = [f for f, _, _ in all_variants]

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

    print(f"\nEvaluating {len(formulas)} formulas...")
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"  Complete: {elapsed:.1f}s ({elapsed/len(results):.1f}s avg)")

    output_results = []
    for i, result_info in enumerate(results):
        m = result_info.metrics if hasattr(result_info, 'metrics') else {}
        d = {
            "name": names[i] if i < len(names) else f"var_{i}",
            "family": families_ref[i] if i < len(families_ref) else "unknown",
            "expression": formulas[i] if i < len(formulas) else "",
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"zhihu_v5_{args.pool}_h{args.horizon}.json")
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

    # Comparison with v4 benchmarks
    v4_benchmarks = {
        'csi500': 0.0815, 'csi1000': 0.0976,
        'csi2000': 0.1146, 'hs300': 0.0924
    }
    v4_best = v4_benchmarks.get(args.pool, 0.08)

    print(f"\n{'='*90}")
    print(f"  RESULTS: pool={args.pool} h={args.horizon}")
    print(f"  Full eval: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
    print(f"  v4 baseline: {v4_best:.4f}")
    print(f"{'='*90}")

    if full_results:
        print(f"\n  Top 30 by |IC|:")
        print(f"  {'Name':<35s} {'Family':<15s} {'IC':>8s} {'ICIR':>8s} {'Sharpe':>8s} {'TO':>6s} {'Beat_v4?':>10s}")
        print(f"  {'─'*100}")
        for d in full_results[:30]:
            beat = "✓" if abs(d['rank_ic']) > v4_best else ""
            print(f"  {d['name'][:33]:<35s} {d['family'][:13]:<15s} {d['rank_ic']: 8.4f} {d['ic_ir']: 8.4f} {d['sharpe']: 8.4f} {d['turnover']:5.2f} {beat:>10s}")

        best_ic = full_results[0]['rank_ic'] if full_results else 0
        best_name = full_results[0]['name'] if full_results else ""

        # Quality stats
        l0 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.02)
        l1 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.05)
        l2 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.08)
        strong = [r for r in full_results if abs(r['rank_ic']) >= 0.04 and r['turnover'] <= 0.20]
        print(f"\n  Quality:")
        print(f"    L0 pass (|IC|>=0.02): {l0}/{len(full_results)}")
        print(f"    L1 pass (|IC|>=0.05): {l1}/{len(full_results)}")
        print(f"    L2 pass (|IC|>=0.08): {l2}/{len(full_results)}")
        print(f"    Strong (|IC|>=0.04, TO<=0.20): {len(strong)}")
        print(f"    Beat v4 baseline (IC>{v4_best:.4f}): {'✓' if best_ic > v4_best else '✗'} (best={best_ic:.4f}, name={best_name})")
        print(f"    Best vs v4: {best_ic:.4f} vs {v4_best:.4f} ({'+' if best_ic > v4_best else ''}{best_ic - v4_best:.4f})")

    else:
        print("\n  No full-evaluation results returned.")

    print(f"\n  Saved: {out_path}")
    return output_results


if __name__ == "__main__":
    main()
