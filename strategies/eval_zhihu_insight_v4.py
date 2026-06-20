#!/usr/bin/env python3
"""Zhihu article factor mining — round 4.

Comprehensive verification of ALL quantifiable rules from the zhihu article,
using ONLY available data fields (verified from v3 and theme_eval runs):
  volume, returns, close, turnover_rate_f, high, low, open,
  buy_lg_amount, sell_lg_amount, volume_ratio, industry

Covers rules 1-10 systematically with individual, dual, triple, and quadruple composites.
Uses rank(zscore()) normalization for fair cross-factor comparison.

Usage:
  python strategies/eval_zhihu_insight_v4.py --pool csi500 --horizon 5 --workers 8
  python strategies/eval_zhihu_insight_v4.py --pool csi500 --horizon 5 --workers 8 --max-variants 200 --families "crash,volume,volatility,composite"
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v4")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# F1: 暴跌抵抗 (Crash Resistance) — Rule 1
# 大盘暴跌时个股微跌=机构抱团
# Available: returns, volume, turnover_rate_f, buy_lg_amount, sell_lg_amount
# =============================================================================
def family_1_crash():
    exprs = []
    for N in [3, 5, 8, 10, 15]:
        base = f"negate(ts_min(returns, {N}))"
        # Pure crash resistance
        exprs.append((f"crash_pure_{N}d", base))
        # Crash × volume wash
        for VW in [5, 10, 20]:
            e = f"{base} * negate(div(volume, ts_mean(volume, {VW})))"
            exprs.append((f"crash_volwash_{N}d_vw{VW}", e))
        # Crash × low turnover
        for TW in [5, 10]:
            e = f"{base} * negate(ts_mean(turnover_rate_f, {TW}))"
            exprs.append((f"crash_lowto_{N}d_tw{TW}", e))
        # Crash × low vol
        for VW in [5, 8]:
            e = f"{base} * negate(ts_std(returns, {VW}))"
            exprs.append((f"crash_lowvol_{N}d_vw{VW}", e))
        # Crash × large net buy
        e = f"{base} * div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)"
        exprs.append((f"crash_largenet_{N}d", e))
    # Drawdown × large net buy
    for H in [40, 60]:
        base_dd = f"negate(div(close, ts_max(close, {H})) - 1)"
        e = f"{base_dd} * div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)"
        exprs.append((f"drawdown_largenet_{H}d", e))
        for TW in [5, 10]:
            e = f"{base_dd} * negate(ts_mean(turnover_rate_f, {TW}))"
            exprs.append((f"drawdown_lowto_{H}d_tw{TW}", e))
    # Crash + drawdown composite (multi-confirmation)
    for N in [5, 8]:
        base = f"negate(ts_min(returns, {N}))"
        for H in [40, 60]:
            e = f"{base} * {base_dd if H==60 else 'negate(div(close, ts_max(close, 40)) - 1)'}"
            exprs.append((f"crash_dd_{N}d_{H}d", e))
    print(f"  F1 (暴跌抵抗): {len(exprs)} variants")
    return exprs


# =============================================================================
# F2: 均线支撑 (MA Support / Reversal) — Rule 3
# 5日线持股/20日线中线, MA对齐反转
# Available: close, returns
# =============================================================================
def family_2_ma_support():
    exprs = []
    # Single MA distance
    for W in [5, 10, 20, 60]:
        e = f"rank(zscore(div(close, ts_mean(close, {W}))))"
        exprs.append((f"ma_{W}d", e))
    # MA composite (multi-timeframe)
    for W1, W2 in [(5, 20), (5, 60), (10, 60), (20, 60)]:
        e = f"rank(zscore(div(close, ts_mean(close, {W1}))) + zscore(div(close, ts_mean(close, {W2}))))"
        exprs.append((f"ma_{W1}d_{W2}d", e))
    # Triple MA composite
    e = "rank(zscore(div(close, ts_mean(close, 5))) + zscore(div(close, ts_mean(close, 20))) + zscore(div(close, ts_mean(close, 60))))"
    exprs.append(("ma_5d_20d_60d", e))
    # MA trend (delta of MA itself)
    for W in [5, 20]:
        e = f"rank(zscore(ts_delta(ts_mean(close, {W}), {W})))"
        exprs.append((f"ma_trend_{W}d", e))
    # MA distance + MA trend
    for W in [5, 20]:
        e = f"rank(zscore(div(close, ts_mean(close, {W}))) + zscore(ts_delta(ts_mean(close, {W}), {W})))"
        exprs.append((f"ma_dist_trend_{W}d", e))
    # Industry-neutral MA
    for W in [5, 60]:
        e = f"indneutralize(rank(zscore(div(close, ts_mean(close, {W})))), industry)"
        exprs.append((f"ma_indneu_{W}d", e))
    print(f"  F2 (均线支撑): {len(exprs)} variants")
    return exprs


# =============================================================================
# F3: 开盘形态 (Opening Pattern) — Rule 2
# 开盘30min/日内回收信号
# Available: open, high, low, close
# =============================================================================
def family_3_open_pattern():
    exprs = []
    # Basic intraday recovery
    e = "div(close - open, high - low)"
    exprs.append(("open_recovery_raw", e))
    # Standardized recovery
    e = "rank(zscore(div(close - open, high - low)))"
    exprs.append(("open_recovery_rank", e))
    # Low open + recovery
    e = "rank(zscore(negate(div(open, ts_mean(close, 20)))) + zscore(div(close, open)))"
    exprs.append(("open_low_recovery", e))
    # Opening position in range
    e = "rank(zscore(negate(div(open - low, high - low))) + zscore(div(close, open)))"
    exprs.append(("open_position_recovery", e))
    # Close above open (bullish day) × low relative position
    e = "rank(sign(close - open)) * rank(negate(div(close, ts_mean(close, 20))))"
    exprs.append(("open_bullish_low", e))
    # Consecutive lower opens + reversal
    for N in [3, 5]:
        e = f"negate(ts_min(div(open, close), {N})) * rank(div(close, open))"
        exprs.append((f"open_consec_low_{N}d", e))
    # Intraday volatility (high-low)/close
    e = "rank(zscore(negate(div(high - low, close))))"
    exprs.append(("open_narrow_range", e))
    print(f"  F3 (开盘形态): {len(exprs)} variants")
    return exprs


# =============================================================================
# F4: 成交量异常 (Volume Anomaly) — Rule 5/6
# 缩量确认/巨量逃顶/量价关系
# Available: volume, turnover_rate_f, volume_ratio, close, returns
# =============================================================================
def family_4_volume_anomaly():
   exprs = []
   # Low turnover (proven from rounds 1-3)
   for W in [5, 10, 20]:
       e = f"rank(zscore(negate(ts_mean(turnover_rate_f, {W}))))"
       exprs.append((f"vol_lowto_{W}d", e))
   # Huge volume exit (天量逃顶)
   for VW in [10, 20]:
       for PW in [10, 20, 40]:
           e = f"rank(zscore(negate(div(volume, ts_mean(volume, {VW}))) * zscore(div(close, ts_mean(close, {PW})))))"
           exprs.append((f"vol_hugeexit_vw{VW}_pw{PW}", e))
   # Volume anomaly at highs (distribution)
   for VW in [10, 20]:
       e = f"rank(zscore(div(volume, ts_mean(volume, {VW})) * zscore(div(close, ts_mean(close, 20)))))"
       exprs.append((f"vol_high_distrib_vw{VW}", e))
   # Volume stability (steady volume = healthy)
   for W in [10, 20]:
       e = f"rank(zscore(negate(ts_std(div(volume, ts_mean(volume, 20)), {W}))))"
       exprs.append((f"vol_stable_{W}d", e))
   # Volume trend concurrency (量价方向一致)
   for W in [10, 20]:
       e = f"rank(zscore(sign(ts_delta(close, {W})) * negate(ts_std(div(volume, ts_mean(volume, 30)), 10))))"
       exprs.append((f"vol_price_trend_{W}d", e))
   # Volume trend acceleration
   for W in [10, 20]:
       for VW in [20, 30]:
           e = f"rank(zscore(ts_delta(div(volume, ts_mean(volume, {VW})), {W}) * zscore(ts_delta(close, {W}))))"
           exprs.append((f"vol_trend_accel_{W}d_vw{VW}", e))
   # Flat volume (平量持有)
   for VW in [10, 20]:
       e = f"rank(zscore(negate(abs(div(volume, ts_mean(volume, {VW})) - 1))))"
       exprs.append((f"vol_flat_{VW}d", e))
   # Volume-price divergence (量价背离)
   for W in [5, 10]:
       e = f"rank(zscore(negate(abs(sign(ts_delta(close, {W})) - sign(ts_delta(div(volume, ts_mean(volume, 20)), {W})))) * abs(ts_delta(close, {W}))))"
       exprs.append((f"vol_diverg_{W}d", e))
   # Turnover acceleration (sudden surge)
   for W in [5, 10]:
       e = f"rank(zscore(ts_delta(turnover_rate_f, {W}) * zscore(div(close, ts_mean(close, 20)))))"
       exprs.append((f"vol_to_accel_{W}d", e))
   print(f"  F4 (成交量异常): {len(exprs)} variants")
   return exprs


# =============================================================================
# F5: 波动率与止损 (Volatility & Stop-loss) — Rule 7
# 三天没波动/亏5%止损/窄幅波动
# Available: returns, high, low, close
# =============================================================================
def family_5_volatility():
   exprs = []
   # Single-period low volatility
   for W in [3, 5, 8, 10, 15, 20]:
       e = f"rank(zscore(negate(ts_std(returns, {W}))))"
       exprs.append((f"vol_low_{W}d", e))
   # Range compression (ATR/close)
   for W in [5, 10, 20]:
       e = f"rank(zscore(negate(div(ts_mean(high - low, {W}), ts_mean(close, {W})))))"
       exprs.append((f"vol_narrow_{W}d", e))
   # Multi-period low vol composite
   e = "rank(zscore(negate(ts_std(returns, 5))) + zscore(negate(ts_std(returns, 15))))"
   exprs.append(("vol_low_5d_15d", e))
   e = "rank(zscore(negate(ts_std(returns, 5))) + zscore(negate(ts_std(returns, 20))))"
   exprs.append(("vol_low_5d_20d", e))
   # Range + vol composite
   for W in [5, 10]:
       e = f"rank(zscore(negate(ts_std(returns, {W}))) + zscore(negate(div(ts_mean(high-low,{W}), ts_mean(close,{W})))))"
       exprs.append((f"vol_range_comp_{W}d", e))
   # Volatility stability (consistent low vol)
   for W in [10, 20]:
       e = f"rank(zscore(negate(ts_std(ts_std(returns, 5), {W}))))"
       exprs.append((f"vol_stability_{W}d", e))
   # Industry-neutral low vol
   for W in [5, 10]:
       e = f"indneutralize(rank(zscore(negate(ts_std(returns, {W})))), industry)"
       exprs.append((f"vol_indneu_{W}d", e))
   print(f"  F5 (波动率与止损): {len(exprs)} variants")
   return exprs


# =============================================================================
# F6: 超跌反弹 (Oversold Bounce) — Rule 8
# 跌50%/连跌8天/超跌通道反弹
# Available: returns, close, volume, turnover_rate_f
# =============================================================================
def family_6_oversold():
   exprs = []
   # Pure oversold (multi-window)
   for N in [3, 5, 8, 10, 15]:
       e = f"rank(zscore(negate(ts_min(returns, {N}))))"
       exprs.append((f"osold_pure_{N}d", e))
   # Oversold + volume wash (best from v3)
   for N in [5, 8, 10, 15]:
       for VW in [5, 10, 20]:
           e = f"rank(zscore(negate(ts_min(returns, {N})) * negate(div(volume, ts_mean(volume, {VW})))))"
           exprs.append((f"osold_volwash_{N}d_vw{VW}", e))
       for TW in [5, 10]:
           e = f"rank(zscore(negate(ts_min(returns, {N})) * negate(ts_mean(turnover_rate_f, {TW}))))"
           exprs.append((f"osold_lowto_{N}d_tw{TW}", e))
   # Deep drawdown (from highs)
   for H in [40, 60, 120]:
       e = f"rank(zscore(negate(div(close, ts_max(close, {H})) - 1)))"
       exprs.append((f"osold_drawdown_{H}d", e))
   # Drawdown + volume wash
   for H in [40, 60]:
       for VW in [10, 20]:
           e = f"rank(zscore(negate(div(close, ts_max(close, {H})) - 1) * negate(div(volume, ts_mean(volume, {VW})))))"
           exprs.append((f"osold_dd_volwash_{H}d_vw{VW}", e))
   # Drawdown + low TO
   for H in [40, 60]:
       for TW in [5, 10]:
           e = f"rank(zscore(negate(div(close, ts_max(close, {H})) - 1) * negate(ts_mean(turnover_rate_f, {TW}))))"
           exprs.append((f"osold_dd_lowto_{H}d_tw{TW}", e))
   # Multi-period oversold composite (ts_min + drawdown)
   for N in [5, 8]:
       for H in [40, 60]:
           e = f"rank(zscore(negate(ts_min(returns, {N}))) + zscore(negate(div(close, ts_max(close, {H})) - 1)))"
           exprs.append((f"osold_comp_{N}d_{H}d", e))
   # Triple confirmation: oversold + drawdown + low TO
   for N in [5, 8]:
       for H in [40, 60]:
           for TW in [5, 10]:
               e = f"rank(zscore(negate(ts_min(returns, {N}))) + zscore(negate(div(close, ts_max(close, {H}))-1)) + zscore(negate(ts_mean(turnover_rate_f,{TW}))))"
               exprs.append((f"osold_triple_{N}d_{H}d_tw{TW}", e))
   print(f"  F6 (超跌反弹): {len(exprs)} variants")
   return exprs


# =============================================================================
# F7: 龙头效应 (Leadership) — Rule 9
# 强者恒强/龙头反转
# Available: returns, close, industry
# =============================================================================
def family_7_leadership():
   exprs = []
   # Pure momentum (cross-sectional strength)
   for W in [5, 10, 20, 60]:
       e = f"rank(zscore(ts_mean(returns, {W})))"
       exprs.append((f"lead_pure_{W}d", e))
   # Industry-neutral momentum (relative strength)
   for W in [5, 10, 20]:
       e = f"rank(zscore(indneutralize(zscore(ts_mean(returns, {W})), industry)))"
       exprs.append((f"lead_indneu_{W}d", e))
   # Industry-neutral negative (reversal)
   for W in [10, 20, 60]:
       e = f"rank(zscore(negate(indneutralize(zscore(ts_mean(returns, {W})), industry))))"
       exprs.append((f"lead_reversal_{W}d", e))
   # Multi-period leadership composite (past winners)
   e = "rank(zscore(ts_mean(returns, 5)) + zscore(ts_mean(returns, 20)) + zscore(ts_mean(returns, 60)))"
   exprs.append(("lead_composite_5d_20d_60d", e))
   # Leadership + low TO filter
   for W in [10, 20]:
       for TW in [5, 10]:
           e = f"rank(zscore(indneutralize(zscore(ts_mean(returns, {W})), industry)) + zscore(negate(ts_mean(turnover_rate_f, {TW}))))"
           exprs.append((f"lead_indneu_{W}d_lowto{TW}", e))
   # Leadership reversal + low TO (best for small caps)
   for W in [10, 20]:
       for TW in [5, 10]:
           e = f"rank(zscore(negate(indneutralize(zscore(ts_mean(returns, {W})), industry))) + zscore(negate(ts_mean(turnover_rate_f, {TW}))))"
           exprs.append((f"lead_reversal_{W}d_lowto{TW}", e))
   print(f"  F7 (龙头效应): {len(exprs)} variants")
   return exprs


# =============================================================================
# F8: 趋势 (Trend) — Rule 10
# 趋势为王/均线趋势/风险调整趋势
# Available: returns, close, volume
# =============================================================================
def family_8_trend():
   exprs = []
   # Trend acceleration (均线趋势加速度)
   for W1, W2 in [(5, 20), (5, 10), (10, 20)]:
       e = f"rank(zscore(ts_delta(ts_mean(close, {W1}), {W1})) + zscore(ts_delta(ts_mean(close, {W2}), {W2})))"
       exprs.append((f"trend_accel_{W1}d_{W2}d", e))
   # Risk-adjusted return
   for N in [5, 10, 20]:
       e = f"rank(zscore(div(ts_mean(returns, {N}), ts_std(returns, {N}))))"
       exprs.append((f"trend_riskadj_{N}d", e))
   # Trend consistency (low vol in trend direction)
   for W in [5, 10]:
       e = f"rank(zscore(negate(ts_std(returns, {W})) * zscore(ts_delta(close, {W}))))"
       exprs.append((f"trend_consistent_{W}d", e))
   # Volume-confirmed trend
   for W in [5, 10, 20]:
       e = f"rank(zscore(ts_corr(close, volume, {W}) * ts_mean(returns, {W})))"
       exprs.append((f"trend_volconf_{W}d", e))
   # Multi-period trend composite
   e = "rank(zscore(ts_delta(close, 5)) + zscore(ts_delta(close, 20)) + zscore(ts_delta(close, 60)))"
   exprs.append(("trend_multi_delta_5d_20d_60d", e))
   # MA crossover trend strength
   for S, L in [(5, 20), (5, 60), (10, 60)]:
       e = f"rank(zscore(div(ts_mean(close, {S}), ts_mean(close, {L}))))"
       exprs.append((f"trend_macross_{S}d_{L}d", e))
   # Trend × low vol (stable trend)
   for W in [5, 10]:
       e = f"rank(zscore(ts_delta(close, {W})) + zscore(negate(ts_std(returns, {W}))))"
       exprs.append((f"trend_stable_{W}d", e))
   print(f"  F8 (趋势): {len(exprs)} variants")
   return exprs


# =============================================================================
# F9: 情绪/资金流 (Sentiment / Money Flow) — Philosophy Rule 4/6
# 资金博傻情绪/大单资金流异常
# Available: buy_lg_amount, sell_lg_amount, volume, close
# =============================================================================
def family_9_sentiment():
   exprs = []
   # Large order net flow (positive = smart money buying)
   e = "rank(zscore(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)))"
   exprs.append(("sent_largenet_raw", e))
   for W in [5, 10]:
       e = f"rank(zscore(ts_mean(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount), {W})))"
       exprs.append((f"sent_largenet_{W}d", e))
   # Large net at lows (smart money buying dip)
   for W in [5, 10]:
       e = f"rank(zscore(ts_mean(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount), {W}) * zscore(negate(div(close, ts_mean(close, 20))))))"
       exprs.append((f"sent_largenet_low_{W}d", e))
   # Large net at highs (distribution risk)
   for W in [5, 10]:
       e = f"rank(zscore(ts_mean(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount), {W}) * zscore(div(close, ts_mean(close, 20)))))"
       exprs.append((f"sent_largenet_high_{W}d", e))
   # Large sell surge at highs (distribution)
   for W in [5, 10]:
       e = f"rank(zscore(div(sell_lg_amount, ts_mean(sell_lg_amount, {W})) * zscore(div(close, ts_mean(close, 20)))))"
       exprs.append((f"sent_sellsurge_high_{W}d", e))
   # Volume surge at highs (retail euphoria)
   for VW in [10, 20]:
       e = f"rank(zscore(div(volume, ts_mean(volume, {VW})) * zscore(div(close, ts_mean(close, 20)))))"
       exprs.append((f"sent_volsurge_high_vw{VW}", e))
   # Turnover surge at highs
   for TW in [5, 10]:
       e = f"rank(zscore(div(turnover_rate_f, ts_mean(turnover_rate_f, {TW})) * zscore(div(close, ts_mean(close, 20)))))"
       exprs.append((f"sent_tosurge_high_tw{TW}", e))
   # Large order ratio trend
   for W in [5, 10]:
       e = f"rank(zscore(ts_delta(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount), {W})))"
       exprs.append((f"sent_largenet_delta_{W}d", e))
   # Buy large / sell large ratio (buying pressure)
   for W in [5, 10]:
       e = f"rank(zscore(ts_mean(div(buy_lg_amount, sell_lg_amount + 1), {W})))"
       exprs.append((f"sent_buypressure_{W}d", e))
   # Smart money vs retail divergence
   # (Large buy - large sell) * low turnover = smart money quietly accumulating
   for W in [5, 10]:
       e = f"rank(zscore(ts_mean(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount), {W}) * zscore(negate(ts_mean(turnover_rate_f, {W})))))"
       exprs.append((f"sent_smart_accum_{W}d", e))
   print(f"  F9 (情绪/资金流): {len(exprs)} variants")
   return exprs


# =============================================================================
# F10: 复合因子 (Hybrid Composites)
# 将最佳信号组合成复合因子
# =============================================================================
def family_10_composites():
   exprs = []
   # Low TO + Low Vol (best dual)
   for TW in [5, 10]:
       for VW in [5, 8]:
           e = f"rank(zscore(negate(ts_mean(turnover_rate_f, {TW}))) + zscore(negate(ts_std(returns, {VW}))))"
           exprs.append((f"comp_lowto{TW}_lowvol{VW}", e))
   # Low TO + Narrow Range
   for TW in [5, 10]:
       for NW in [5, 10]:
           e = f"rank(zscore(negate(ts_mean(turnover_rate_f, {TW}))) + zscore(negate(div(ts_mean(high-low,{NW}), ts_mean(close,{NW})))))"
           exprs.append((f"comp_lowto{TW}_narrow{NW}", e))
   # Low TO + Oversold (v3 best pattern)
   for TW in [5, 10]:
       for OW in [5, 8]:
           e = f"rank(zscore(negate(ts_mean(turnover_rate_f, {TW}))) + zscore(negate(ts_min(returns, {OW}))))"
           exprs.append((f"comp_lowto{TW}_osold{OW}", e))
   # Low Vol + Oversold
   for VW in [5, 8]:
       for OW in [5, 8]:
           e = f"rank(zscore(negate(ts_std(returns, {VW}))) + zscore(negate(ts_min(returns, {OW}))))"
           exprs.append((f"comp_lowvol{VW}_osold{OW}", e))
   # Triple: Low TO + Low Vol + Narrow
   e = "rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_std(returns, 5))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))))"
   exprs.append(("comp_triple_to5_vol5_narr5", e))
   e = "rank(zscore(negate(ts_mean(turnover_rate_f, 10))) + zscore(negate(ts_std(returns, 8))) + zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10)))))"
   exprs.append(("comp_triple_to10_vol8_narr10", e))
   # Triple: Low TO + Low Vol + Oversold
   e = "rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_std(returns, 5))) + zscore(negate(ts_min(returns, 8))))"
   exprs.append(("comp_triple_to5_vol5_osold8", e))
   e = "rank(zscore(negate(ts_mean(turnover_rate_f, 10))) + zscore(negate(ts_std(returns, 8))) + zscore(negate(ts_min(returns, 5))))"
   exprs.append(("comp_triple_to10_vol8_osold5", e))
   # Triple: Low TO + Narrow + Oversold
   e = "rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))) + zscore(negate(ts_min(returns, 8))))"
   exprs.append(("comp_triple_to5_narr5_osold8", e))
   # Quadruple: all 4 core signals
   e = "rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_std(returns, 5))) + zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5)))) + zscore(negate(ts_min(returns, 8))))"
   exprs.append(("comp_quad_to5_vol5_narr5_osold8", e))
   # Industry-neutral composites
   e = "indneutralize(rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_std(returns, 5)))), industry)"
   exprs.append(("comp_indneu_to5_vol5", e))
   e = "indneutralize(rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_min(returns, 8)))), industry)"
   exprs.append(("comp_indneu_to5_osold8", e))
   # Existing building blocks from FACTOR_INVENTORY: crash + sentiment hybrid
   e = "rank(zscore(negate(ts_min(returns, 8))) + zscore(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)))"
   exprs.append(("comp_crash_largenet", e))
   e = "rank(zscore(negate(ts_min(returns, 8))) + zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)))"
   exprs.append(("comp_crash_lowto_largenet", e))
   # Trend + Low TO (high quality trend)
   for W in [5, 10]:
       for TW in [5, 10]:
           e = f"rank(zscore(ts_delta(close, {W})) + zscore(negate(ts_mean(turnover_rate_f, {TW})))))"
           exprs.append((f"comp_trend_lowto_{W}d_tw{TW}", e))
   print(f"  F10 (复合因子): {len(exprs)} variants")
   return exprs


# =============================================================================
# Generator
# =============================================================================
def generate_all_variants() -> dict:
   families = {}
   families['crash'] = family_1_crash()
   families['ma_support'] = family_2_ma_support()
   families['open_pattern'] = family_3_open_pattern()
   families['volume_anomaly'] = family_4_volume_anomaly()
   families['volatility'] = family_5_volatility()
   families['oversold'] = family_6_oversold()
   families['leadership'] = family_7_leadership()
   families['trend'] = family_8_trend()
   families['sentiment'] = family_9_sentiment()
   families['composites'] = family_10_composites()
   return families


def main():
   import argparse
   parser = argparse.ArgumentParser(description="Zhihu insight v4 factor mining")
   parser.add_argument("--pool", default="csi500")
   parser.add_argument("--horizon", type=int, default=5)
   parser.add_argument("--start", default="2024-01-01")
   parser.add_argument("--end", default="2025-06-01")
   parser.add_argument("--workers", type=int, default=4)
   parser.add_argument("--max-variants", type=int, default=500)
   parser.add_argument("--families", default="all",
                       help="Comma-separated family names or 'all'")
   args = parser.parse_args()

   print("=" * 80)
   print(f"  Zhihu Insight v4 — pool={args.pool} h={args.horizon}")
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
   for fname, count in sorted(
       [(f, len(families[f])) for f in families], key=lambda x: -x[1]
   ):
       print(f"  {fname}: {count}")
   print(f"\nTotal: {len(all_variants)} unique variants")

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

   out_path = os.path.join(OUTPUT_DIR, f"zhihu_v4_{args.pool}_h{args.horizon}.json")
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

   print(f"\n{'='*90}")
   print(f"  RESULTS: pool={args.pool} h={args.horizon}")
   print(f"  Full eval: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
   print(f"{'='*90}")

   if full_results:
       print(f"\n  Top 30 by |IC|:")
       print(f"  {'Name':<30s} {'Family':<15s} {'IC':>8s} {'ICIR':>8s} {'Sharpe':>8s} {'TO':>6s}")
       print(f"  {'─'*90}")
       for d in full_results[:30]:
           print(f"  {d['name'][:28]:<30s} {d['family'][:13]:<15s} {d['rank_ic']: 8.4f} {d['ic_ir']: 8.4f} {d['sharpe']: 8.4f} {d['turnover']:5.2f}")

       print(f"\n  Best per family (|IC| >= 0.02):")
       best_per_family = {}
       for d in full_results:
           if d['family'] not in best_per_family or abs(d['rank_ic']) > abs(best_per_family[d['family']]['rank_ic']):
               if abs(d['rank_ic']) >= 0.02:
                   best_per_family[d['family']] = d
       for fname, d in sorted(best_per_family.items(), key=lambda x: -abs(x[1]['rank_ic'])):
           print(f"  {d['name'][:24]:<25s} | {fname:<15s} | IC={d['rank_ic']:+.4f} | IR={d['ic_ir']:+.4f} | S={d['sharpe']:+.2f} | TO={d['turnover']:.2f}")

       l0 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.02)
       l1 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.05)
       l2 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.08)
       strong = [r for r in full_results if abs(r['rank_ic']) >= 0.04 and r['turnover'] <= 0.20]
       print(f"\n  Quality:")
       print(f"    L0 pass (|IC|>=0.02): {l0}/{len(full_results)}")
       print(f"    L1 pass (|IC|>=0.05): {l1}/{len(full_results)}")
       print(f"    L2 pass (|IC|>=0.08): {l2}/{len(full_results)}")
       print(f"    Strong (|IC|>=0.04, TO<=0.20): {len(strong)}")

       # Comparison with FACTOR_INVENTORY
       print(f"\n{'='*90}")
       print(f"  COMPARISON vs FACTOR INVENTORY (csi500 tier thresholds)")
       print(f"  Iceberg 0.30+ | Excellent 0.20+ | Tier1 0.15+ | Effective 0.08+")
       print(f"{'='*90}")
       if l2 > 0:
           print(f"  This batch produced {l2} effective (|IC|>=0.08) factors.")
           print(f"  Top effective: {', '.join(d['name'] for d in full_results if abs(d['rank_ic'])>=0.08)[:80]}...")
       else:
           print(f"  This batch: L2=0. Top IC: {full_results[0]['rank_ic']:.4f} ({full_results[0]['name']})")

   else:
       print("\n  No full-evaluation results returned.")

   print(f"\n  Saved: {out_path}")
   return output_results


if __name__ == "__main__":
   main()
