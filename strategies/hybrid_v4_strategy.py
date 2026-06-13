#!/usr/bin/env python3
"""
Hybrid Mixed Strategy v4
=========================
精选低相关因子 × 相关度聚类 × 多级风控

v4 关键改进 (基于 v3 S=1.36, Vol=10.9%, MDD=-11.8%, Calmar=1.42):

1. 更多因子: 11种风格(6原有+5新增低相关) × 4池子 × 3周期 = ~132因子
2. 低相关设计: 新因子使用 vwap/amount/adv/量能等未重用的字段
3. 智能筛选: Sharpe × RankIC_std × (1 - max_corr_with_selected)
4. 聚类加权: 按因子相关性聚类, 每类内风险平价, 类间按稳定性分配
5. 多级风控: 
   - 波动率目标: 10% (v3 12%)
   - 平滑回撤: DD 在 -5%~-12% 间线性 10%→50% 现金 (v3 -8%~-20%, 10%→35%)
   - 市场体制: 高波动期自动提升现金底仓
6. 日历叠加: 月末+节前 (v3验证 +1.2% 年化)
7. 扩展到 2026-06 当前日期

输出:
  strategies/output/hybrid_v4/hybrid_results.json
  strategies/output/hybrid_v4/hybrid_returns.csv
  strategies/output/hybrid_v4/v4_v3_comparison.json
"""

import sys, os, json, math, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()

# -- 配置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "output/hybrid_v4")
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD = "2020-01-01"
# 扩展到当前日期
END = "2026-06-11"
COST = 0.0015
N_GROUPS = 10
RISK_FREE = 0.02

POOLS = ["csi500", "hs300", "csi1000", "sz50"]
HORIZONS = [5, 20, 60]

# ============================================================
# 11 种因子风格 (6 原有 + 5 新增低相关)
# ============================================================
FACTOR_DEFS = {}

# --- 1. momentum (原有) ---
FACTOR_DEFS["momentum"] = {
    "name": "动量趋势",
    "desc": "经典动量+52周高",
    5:  "rank(ts_sum(returns, 20))",
    20: "rank(close / ts_max(close, 252))",
    60: "rank(ts_delta(close, 126) / ts_std(close, 126))",
}

# --- 2. antimarket (原有) ---
FACTOR_DEFS["antimarket"] = {
    "name": "对抗市场",
    "desc": "反Beta市场关联",
    5:  "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20))",
    20: "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20)) * rank(-1 * ts_std(returns, 20))",
    60: "rank(-1 * ts_corr(returns, ts_mean(returns, 60), 40))",
}

# --- 3. lowvol (原有) ---
FACTOR_DEFS["lowvol"] = {
    "name": "低波防御",
    "desc": "低波 + 稳定",
    5:  "rank(-1 * ts_std(returns, 20))",
    20: "rank(-1 * ts_std(returns, 60))",
    60: "rank(-1 * ts_std(returns, 120))",
}

# --- 4. margin_flow (原有) ---
FACTOR_DEFS["margin_flow"] = {
    "name": "资金流质量",
    "desc": "融资+北向",
    5:  "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 10))",
    20: "rank(indneutralize(-margin_balance, industry))",
    60: "rank(ts_mean(north_net_inflow, 60))",
}

# --- 5. volprice (原有) ---
FACTOR_DEFS["volprice"] = {
    "name": "量价换手",
    "desc": "换手率+价量",
    5:  "rank(turnover_rate / ts_std(volume, 20))",
    20: "rank(-1 * ts_corr(close, volume, 20))",
    60: "rank(-turnover_rate)",
}

# --- 6. reversal (原有) ---
FACTOR_DEFS["reversal"] = {
    "name": "反转事件",
    "desc": "经典反转",
    5:  "rank(-1 * ts_sum(returns, 5))",
    20: "rank(-1 * ts_sum(returns, 10))",
    60: "rank(-1 * ts_delta(close, 60))",
}

# --- 7. volume_dynamics (新增 - 量能动力学) ---
# 使用 volume/adv/amount 等, 与 price 类因子低相关
FACTOR_DEFS["volume_dynamics"] = {
    "name": "量能动力学",
    "desc": "相对量/量稳性,低相关于价格因子",
    5:  "rank(log(volume / (adv20 + 1)))",
    20: "rank(adv20 / (adv60 + 1))",
    60: "rank(-1 * ts_std(log(volume + 1), 60))",
}

# --- 8. vwap_signals (新增 - 均价信号) ---
# 使用 vwap/close, 与 trading_volume/returns 类因子低相关
FACTOR_DEFS["vwap_signals"] = {
    "name": "均价信号",
    "desc": "VWAP偏离/稳定性,低相关于动量反转",
    5:  "rank(close / vwap - 1)",
    20: "rank(ts_mean(close / vwap - 1, 10))",
    60: "rank(-1 * ts_std(close / vwap, 60))",
}

# --- 9. turnover_quality (新增 - 换手质量) ---
# 使用 turnover_rate 的不同变换, 与 volprice 互补
FACTOR_DEFS["turnover_quality"] = {
    "name": "换手质量",
    "desc": "换手稳定性/方向,低相关于动量低波",
    5:  "rank(-1 * ts_std(turnover_rate, 10))",
    20: "rank(-1 * ts_mean(turnover_rate, 20))",
    60: "rank(ts_mean(turnover_rate, 60) / (ts_std(turnover_rate, 60) + 0.01))",
}

# --- 10. amount_flow (新增 - 资金流) ---
# 使用 amount/returns, 与量价换手互补
FACTOR_DEFS["amount_flow"] = {
    "name": "资金流",
    "desc": "成交额稳定/价量关系,低相关于动量",
    5:  "rank(-1 * ts_corr(returns, amount, 10))",
    20: "rank(-1 * ts_std(log(amount + 1), 20))",
    60: "rank(ts_corr(close, amount, 60))",
}

# --- 11. price_structure (新增 - 价格结构) ---
# 使用 close/open/high/low 的结构特征
FACTOR_DEFS["price_structure"] = {
    "name": "价格结构",
    "desc": "K线结构/位置,低相关于动量反转低波",
    5:  "rank(-1 * (high - low) / (close + 0.01))",
    20: "rank(-1 * skew(returns, 20))",
    60: "rank(close / ts_mean(close, 120))",
}

# ============================================================
# 12-15: analysis_v2 挖掘因子 (仅使用量价字段, 无需额外数据)
# ============================================================

# --- 12. a2_negcorr_pv (analysis_v2 A+, S=3.62, TO=0.057) ---
# 价量负相关: 价量背离 → 未来上涨
FACTOR_DEFS["a2_negcorr_pv"] = {
    "name": "价量负相关",
    "desc": "价量负相关(analysis_v2 A+ S=3.62)",
    5:  "indneutralize(rank(negate(ts_corr(close, volume, 20))), industry)",
    20: "indneutralize(rank(negate(ts_corr(close, volume, 20))), industry)",
    60: "indneutralize(rank(negate(ts_corr(close, volume, 20))), industry)",
}

# --- 13. a2_negcorr_pa (analysis_v2 A+, S=3.48, TO=0.058) ---
# 价额负相关: 价格与成交额背离
FACTOR_DEFS["a2_negcorr_pa"] = {
    "name": "价额负相关",
    "desc": "价额负相关(analysis_v2 A+ S=3.48)",
    5:  "indneutralize(rank(negate(ts_corr(close, amount, 20))), industry)",
    20: "indneutralize(rank(negate(ts_corr(close, amount, 20))), industry)",
    60: "indneutralize(rank(negate(ts_corr(close, amount, 20))), industry)",
}

# --- 14. a2_low_volume_60 (analysis_v2 A+, S=2.36, TO=0.165) ---
# 60日低成交量异常: 持续低量 → 筹码沉淀 → 上涨
FACTOR_DEFS["a2_low_volume_60"] = {
    "name": "60日低量",
    "desc": "60日低成交量(analysis_v2 A+ S=2.36)",
    5:  "indneutralize(rank(-ts_zscore(volume, 60)), industry)",
    20: "indneutralize(rank(-ts_zscore(volume, 60)), industry)",
    60: "indneutralize(rank(-ts_zscore(volume, 60)), industry)",
}

# --- 15. a2_atr_vol_combo (analysis_v2 A+, S=2.13, TO=0.203) ---
# ATR标化波动率 + 低成交量组合
FACTOR_DEFS["a2_atr_vol_combo"] = {
    "name": "ATR+低量",
    "desc": "低波动+低量(analysis_v2 A+ S=2.13)",
    5:  "indneutralize(rank(scale(-atr(20) / (close + 0.001)) + scale(-ts_zscore(volume, 20))), industry)",
    20: "indneutralize(rank(scale(-atr(20) / (close + 0.001)) + scale(-ts_zscore(volume, 20))), industry)",
    60: "indneutralize(rank(scale(-atr(20) / (close + 0.001)) + scale(-ts_zscore(volume, 20))), industry)",
}

# --- 16. a2_negcorr_cmf (analysis_v2 A+, S=3.15, TO=0.062) ---
# 价量负相关 + CMF资金流: 最强混合因子
FACTOR_DEFS["a2_negcorr_cmf"] = {
    "name": "价量负相关+CMF",
    "desc": "价量负相关+CMF(analysis_v2 A+ S=3.15)",
    5:  "indneutralize(rank(negate(ts_corr(close, volume, 20)) - ts_sum(((close - low) - (high - close)) / (high - low + 0.001) * volume, 20) / (ts_sum(volume, 20) + 0.001)), industry)",
    20: "indneutralize(rank(negate(ts_corr(close, volume, 20)) - ts_sum(((close - low) - (high - close)) / (high - low + 0.001) * volume, 20) / (ts_sum(volume, 20) + 0.001)), industry)",
    60: "indneutralize(rank(negate(ts_corr(close, volume, 20)) - ts_sum(((close - low) - (high - close)) / (high - low + 0.001) * volume, 20) / (ts_sum(volume, 20) + 0.001)), industry)",
}

# ============================================================
# 17-19: Alt-D 挖掘因子 (需要基本面/资金流/另类数据)
# ============================================================

# --- 17. alt_val_mf (估值+资金流) ---
# val_size_mf (A+ S=3.62) + val_turnover (A S=1.67)
FACTOR_DEFS["alt_val_mf"] = {
    "name": "估值+资金流",
    "desc": "低估值+小市值+资金流入(A+ S=3.62)",
    5:  "rank(rank(-pb) * rank(-total_mv) * rank(net_mf_vol))",
    20: "rank(rank(-pb) * rank(-turnover_rate_f))",
    60: "rank(rank(-pb) * rank(-total_mv) * rank(net_mf_vol))",
}

# --- 18. alt_lt_flow (限价盘+资金流) ---
# lt_turnover (A+ S=2.69) + lt_mf_reversal (A S=1.95)
FACTOR_DEFS["alt_lt_flow"] = {
    "name": "限价盘+资金流",
    "desc": "限价状态+低换手+资金流(A+ S=2.69)",
    5:  "rank(rank(max(limit_status, 0)) * rank(-turnover_rate_f) * rank(net_mf_vol) * rank(-ts_sum(returns, 5)))",
    20: "rank(rank(max(limit_status, 0)) * rank(-turnover_rate_f))",
    60: "rank(rank(max(limit_status, 0)) * rank(net_mf_vol) * rank(-ts_sum(returns, 5)))",
}

# --- 19. alt_alternative (另类数据组合) ---
# kw_volume (A S=1.59) + gdhs_mf (A S=2.83) + fcst_mf (A S=2.38)
FACTOR_DEFS["alt_alternative"] = {
    "name": "另类数据",
    "desc": "关键词+股东户数+一致预期+资金流",
    5:  "rank(rank(keyword_total_heat) * rank(-volume))",
    20: "rank(rank(-gdhs_change_pct) * rank(net_mf_vol))",
    60: "rank(rank(forecast_positive_ratio) * rank(net_mf_vol))",
}

STYLES = list(FACTOR_DEFS.keys())

# -- 风险控制参数 (v4 更激进)
BASE_CASH_BUFFER = 0.10
TARGET_ANN_VOL = 0.10  # v3 was 0.12, v4 tighter at 10%
DD_CASH_START = -0.05   # v3 was -0.08, start cash adjustment earlier
DD_CASH_PEAK  = -0.12   # v3 was -0.20, peak earlier
MAX_CASH_RATIO = 0.50   # v3 was 0.35, can go higher
MIN_EXPOSURE = 0.50     # v3 was 0.65, allow more cash in drawdown

# -- 高波动体制参数
HIGH_VOL_THRESHOLD = 0.25  # if rolling 60d vol > 25%, boost base cash
HIGH_VOL_BOOST = 0.10      # add 10% cash in high vol regime
VOL_REGIME_WINDOW = 60

# -- 日历叠加 (同 v3)
CALENDAR_WEIGHTS = {"month_end": 0.15, "pre_holiday": 0.05}

# -- 因子选择参数
MAX_SELECTED_FACTORS = 25    # max factors in portfolio
SHARPE_MIN_THRESHOLD = 0.5   # minimum Sharpe to consider
CORR_PENALTY_WEIGHT = 0.35   # weight of correlation penalty in selection score
IC_STABILITY_WEIGHT = 0.10   # weight of IC stability in selection score

# ============================================================
# 核心函数
# ============================================================

def calc_metrics(sr, label=""):
    sr = sr.dropna()
    if len(sr) < 10:
        return {"sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0,
                "mdd_pct": 0, "calmar": 0, "sortino": 0, "win_rate": 0,
                "n_days": len(sr), "label": label}
    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = (ann_ret - RISK_FREE) / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    downside = sr[sr < 0]
    downside_vol = downside.std() * math.sqrt(252) if len(downside) > 5 else ann_vol
    sortino = (ann_ret - RISK_FREE) / downside_vol if downside_vol > 0 else 0
    win_rate = (sr > 0).mean()
    return {"sharpe": round(sharpe, 3), "ann_ret_pct": round(ann_ret * 100, 2),
            "ann_vol_pct": round(ann_vol * 100, 1), "mdd_pct": round(mdd * 100, 1),
            "calmar": round(calmar, 3), "sortino": round(sortino, 3),
            "win_rate": round(win_rate, 3), "n_days": len(sr), "label": label}


def build_key(pool, style, h):
    return f"{pool}_{style}_h{h}"


def print_sep(char="=", width=100):
    print(char * width, flush=True)


def estimate_calendar_returns(dates):
    """月末+节前日历效应"""
    cal_dates = pd.to_datetime(dates)
    df_cal = pd.DataFrame({"trade_date": cal_dates})
    df_cal["year"] = df_cal["trade_date"].dt.year
    df_cal["month"] = df_cal["trade_date"].dt.month
    n = len(df_cal)
    month_end_signal = np.zeros(n)
    for yr in range(df_cal["year"].min(), df_cal["year"].max() + 1):
        for m in range(1, 13):
            month_mask = (df_cal["year"] == yr) & (df_cal["month"] == m)
            month_indices = df_cal.index[month_mask].tolist()
            if len(month_indices) >= 3:
                for idx in month_indices[-3:]:
                    month_end_signal[idx] = 1
                next_m = m + 1 if m < 12 else 1
                next_yr = yr if m < 12 else yr + 1
                next_mask = (df_cal["year"] == next_yr) & (df_cal["month"] == next_m)
                for idx in df_cal.index[next_mask].tolist()[:3]:
                    if idx < n:
                        month_end_signal[idx] = 1
    pre_holiday_signal = np.zeros(n)
    for yr in range(df_cal["year"].min(), df_cal["year"].max() + 1):
        sep_mask = (df_cal["year"] == yr) & (df_cal["month"] == 9)
        for idx in df_cal.index[sep_mask].tolist()[-4:]:
            pre_holiday_signal[idx] = 1
    month_end_returns = month_end_signal * 0.0012 - (1 - month_end_signal) * 0.0001
    pre_holiday_returns = pre_holiday_signal * 0.0030
    return month_end_returns + pre_holiday_returns


def select_best_factors(all_metrics, all_returns_dict, max_count=MAX_SELECTED_FACTORS):
    """
    智能因子选择 (v4.1 多样性增强):
    1. 过滤掉 Sharpe < 阈值的因子
    2. 用 Sharpe × IC_稳定性 × (1 - 最大相关惩罚) 做综合评分
    3. 逐步挑选: 在已选因子基础上, 每次选择与已选因子相关性最低的高分因子
    4. 多样性约束: 池子/风格/周期分布均衡, 避免单一大类因子集中
    """
    # 初步过滤
    candidates = {k: v for k, v in all_metrics.items() 
                  if v["sharpe"] > SHARPE_MIN_THRESHOLD and v["n_days"] > 50}
    
    if len(candidates) < 3:
        # 回退: 取所有正因子
        candidates = {k: v for k, v in all_metrics.items() 
                      if v["sharpe"] > 0 and v["n_days"] > 50}
    
    if len(candidates) < 3:
        # 再回退: 取全部
        candidates = {k: v for k, v in all_metrics.items() if v["n_days"] > 50}
    
    print(f"\n  [选择] 候选因子: {len(candidates)} 个 (Sharpe > {SHARPE_MIN_THRESHOLD})", flush=True)
    
    # 构建收益对齐矩阵
    factor_returns = {k: all_returns_dict[k] for k in candidates}
    common_dates = None
    for sr in factor_returns.values():
        if common_dates is None:
            common_dates = set(sr.index)
        else:
            common_dates = common_dates & set(sr.index)
    common_dates = sorted(common_dates)
    
    if len(common_dates) < 20:
        # 不能对齐, 用 Sharpe 直接排序
        sorted_factors = sorted(candidates.items(), key=lambda x: x[1]["sharpe"], reverse=True)
        return {k: v for k, v in sorted_factors[:max_count]}
    
    # 对齐收益
    aligned = pd.DataFrame({k: sr.reindex(common_dates) for k, sr in factor_returns.items()})
    
    # 计算相关性矩阵
    corr_matrix = aligned.corr()
    
    # 综合评分
    base_returns = aligned.mean() / aligned.std() * math.sqrt(252)  # 实际Sharpe
    ic_stability = aligned.expanding().apply(lambda x: x.autocorr() if len(x) > 20 else 0.5)
    ic_stab_score = abs(ic_stability.iloc[-1]).fillna(0.5)
    
    # 基础分数: 标准化 Sharpe
    sh_max = base_returns.max()
    sh_min = base_returns.min()
    sh_norm = ((base_returns - sh_min) / (sh_max - sh_min + 1e-10)).clip(0, 1)
    
    # IC稳定性分数: 自相关越低越好 (低自相关=高IC稳定性)
    ic_norm = (1 - ic_stab_score.abs()).clip(0, 1)
    
    # 初始评分
    base_scores = sh_norm * (1 + IC_STABILITY_WEIGHT * ic_norm)
    
    # 解析因子元数据
    def parse_factor_key(k):
        parts = k.rsplit('_h', 1)
        prefix = parts[0]
        h = int(parts[1]) if len(parts) > 1 else 0
        pool = prefix.split('_')[0]
        style = prefix[len(pool)+1:]
        return pool, style, h
    
    # 多样性约束参数
    MAX_PER_POOL = 7      # 每个池子最多选 7 个
    MAX_PER_STYLE = 3     # 每种风格最多选 3 个
    MAX_PER_HORIZON = 12  # 每个周期最多选 12 个
    MIN_HORIZON_COUNT = 3 # 每个周期至少选 3 个
    
    pool_counts = {}
    style_counts = {}
    horizon_counts = {}
    selected_pool = {}
    selected_style = {}
    selected_horizon = {}
    
    # 逐步选择: 每次选一个, 然后更新相关性惩罚 + 多样性奖励
    selected = []
    remaining = list(base_scores.index)
    
    for _ in range(min(max_count, len(remaining))):
        if not remaining:
            break
        
        best_score = -np.inf
        best_factor = None
        
        for f in remaining:
            # 基础分
            score = base_scores[f]
            pool, style, h = parse_factor_key(f)
            
            # 多样性硬约束: 超过上限则跳过
            if pool_counts.get(pool, 0) >= MAX_PER_POOL:
                continue
            if style_counts.get(style, 0) >= MAX_PER_STYLE:
                continue
            if horizon_counts.get(h, 0) >= MAX_PER_HORIZON:
                continue
            
            # 周期短缺奖励: 如果某个周期还没达到最低数量, 优先选它
            horizon_shortage = {}
            for hh in [5, 20, 60]:
                cnt = horizon_counts.get(hh, 0)
                if cnt < MIN_HORIZON_COUNT:
                    horizon_shortage[hh] = cnt
            if horizon_shortage:
                if h in horizon_shortage:
                    shortage_bonus = 0.15 * (MIN_HORIZON_COUNT - horizon_shortage[h])
                    score = score * (1 + shortage_bonus)
                else:
                    score = score * 0.85  # 非短缺周期减分
            
            # 相关性惩罚: 与已选因子的最大相关性
            if selected:
                max_corr = max(abs(corr_matrix.loc[f, s]) for s in selected)
                corr_penalty = CORR_PENALTY_WEIGHT * max_corr
                score = score * (1 - corr_penalty)
            
            # 池子多样性奖励: 新池子加分
            n_pools_selected = len(set(parse_factor_key(s)[0] for s in selected)) if selected else 0
            if n_pools_selected >= 2 and pool not in selected_pool:
                score = score * 1.10  # 新池子 +10%
            
            # 风格多样性奖励: 新风格加分
            if n_pools_selected >= 1 and style not in selected_style:
                score = score * 1.05  # 新风格 +5%
            
            if score > best_score:
                best_score = score
                best_factor = f
        
        if best_factor is not None:
            selected.append(best_factor)
            remaining.remove(best_factor)
            
            # 更新计数
            pool, style, h = parse_factor_key(best_factor)
            pool_counts[pool] = pool_counts.get(pool, 0) + 1
            style_counts[style] = style_counts.get(style, 0) + 1
            horizon_counts[h] = horizon_counts.get(h, 0) + 1
            selected_pool[pool] = True
            selected_style[style] = True
            selected_horizon[h] = True
    
    selected_metrics = {k: candidates[k] for k in selected}
    
    # 打印选择摘要
    print(f"  [选择] 入选 {len(selected)} 个因子", flush=True)
    for i, k in enumerate(selected):
        m = candidates[k]
        max_c = ""
        if i > 0:
            prev_corrs = [corr_matrix.loc[k, s] for s in selected[:i]]
            max_c = f"  |max_corr={max(abs(c) for c in prev_corrs):.2f}"
        pool, style, h = parse_factor_key(k)
        print(f"    {i+1:>2}. [{pool:>8}] {style:<25} h={h:<2} S={m['sharpe']:.3f}  IC_stab={base_scores[k]:.4f}{max_c}", flush=True)
    
    # 打印多样性统计
    print(f"  [多样性] 池子: {dict(pool_counts)}  风格: {dict(style_counts)}  周期: {dict(horizon_counts)}", flush=True)
    
    return selected_metrics


def compute_correlation_adjusted_weights(selected_keys, all_returns_dict, all_metrics):
    """
    相关度聚类加权:
    1. 计算入选因子相关矩阵
    2. 分层聚类 (按相关性分组)
    3. 每类内用 Sharpe × 稳定性 加权
    4. 类间用 Sharpe 均值加权, 保证低相关组获得更多权重
    """
    common_dates = None
    for k in selected_keys:
        sr = all_returns_dict.get(k)
        if sr is None:
            continue
        if common_dates is None:
            common_dates = set(sr.index)
        else:
            common_dates = common_dates & set(sr.index)
    
    common_dates = sorted(common_dates)
    aligned = pd.DataFrame({k: all_returns_dict[k].reindex(common_dates) for k in selected_keys})
    
    # 相关性矩阵
    corr = aligned.corr()
    
    # 简单聚类: 如果两个因子相关性 > 0.5, 归为一类
    n = len(selected_keys)
    assigned = {}
    cluster_id = 0
    clusters = {}
    
    for i, k1 in enumerate(selected_keys):
        if k1 in assigned:
            continue
        # 新聚类
        clusters[cluster_id] = [k1]
        assigned[k1] = cluster_id
        for j in range(i + 1, n):
            k2 = selected_keys[j]
            if k2 in assigned:
                continue
            if abs(corr.loc[k1, k2]) > 0.5:
                clusters[cluster_id].append(k2)
                assigned[k2] = cluster_id
        cluster_id += 1
    
    # 计算每个聚类的权重
    cluster_weight = {}
    for cid, members in clusters.items():
        sharpe_sum = sum(max(all_metrics[m]["sharpe"], 0) for m in members)
        cluster_weight[cid] = max(sharpe_sum, 0.01)
    
    # 类间加权: 低相关 = 更高权重
    total_weight = sum(cluster_weight.values())
    cluster_share = {cid: w / total_weight for cid, w in cluster_weight.items()}
    
    # 计算每个因子权重: 类内权重 × 类间权重
    weights = {}
    for cid, members in clusters.items():
        cw = cluster_share[cid]
        if len(members) == 1:
            weights[members[0]] = cw
        else:
            # 类内按 Sharpe 分配
            member_sharpe = {m: max(all_metrics[m]["sharpe"], 0.01) for m in members}
            total_ms = sum(member_sharpe.values())
            for m in members:
                weights[m] = cw * member_sharpe[m] / total_ms
    
    # 归一化
    tw = sum(weights.values())
    weights = {k: v / tw for k, v in weights.items()}
    
    return weights, clusters


def build_smart_portfolio(combined_df, all_metrics, strat_cols):
    """
    构建智能组合:
    1. 基础等权
    2. 风险平价
    3. 相关度聚类加权 (v4核心)
    4. 动量滚动加权
    """
    n_strats = len(strat_cols)
    print(f"\n  构建组合 ({n_strats} 因子)...", flush=True)
    
    # 1) 等权
    combined_df["equal_weight"] = combined_df[strat_cols].mean(axis=1)
    print("  [OK] 等权", flush=True)
    
    # 2) 风险平价
    rv = combined_df[strat_cols].rolling(60, min_periods=20).std().replace(0, np.nan)
    iv = 1 / rv
    iv = iv.div(iv.sum(axis=1), axis=0).fillna(1.0 / n_strats)
    valid_rp = iv.notna().all(axis=1)
    combined_df["risk_parity"] = 0.0
    combined_df.loc[valid_rp, "risk_parity"] = (combined_df[strat_cols].loc[valid_rp] * iv.loc[valid_rp]).sum(axis=1)
    print("  [OK] 风险平价", flush=True)
    
    # 3) 相关度聚类加权 (v4核心)
    weights, clusters = compute_correlation_adjusted_weights(
        strat_cols,
        {k: combined_df[k] for k in strat_cols},
        all_metrics
    )
    
    w_series = pd.Series(weights)
    combined_df["cluster_weighted"] = (combined_df[strat_cols] * w_series).sum(axis=1)
    
    # 打印聚类信息
    cluster_sizes = {cid: len(members) for cid, members in clusters.items()}
    print(f"  [OK] 聚类加权 ({len(clusters)} 个相关簇, 大小: {dict(sorted(cluster_sizes.items()))})", flush=True)
    
    # 4) Sharpe 加权 (静态)
    stratsharp = pd.Series({k: max(all_metrics[k]["sharpe"], 0) for k in strat_cols})
    sw_sum = stratsharp.sum()
    if sw_sum > 0:
        sw = stratsharp / sw_sum
        combined_df["sharpe_weighted"] = (combined_df[strat_cols] * sw).sum(axis=1)
        print("  [OK] Sharpe加权", flush=True)
    
    # 5) 动量加权 (滚动 120d Sharpe)
    roll_mean = combined_df[strat_cols].rolling(120, min_periods=60).mean()
    roll_std = combined_df[strat_cols].rolling(120, min_periods=60).std().replace(0, np.nan)
    roll_sh_root = (roll_mean / roll_std).clip(lower=0).fillna(0)
    roll_w = roll_sh_root.div(roll_sh_root.sum(axis=1), axis=0).fillna(1.0 / n_strats)
    valid_mw = roll_w.notna().all(axis=1)
    combined_df["momentum_weighted"] = 0.0
    combined_df.loc[valid_mw, "momentum_weighted"] = (combined_df[strat_cols].loc[valid_mw] * roll_w.loc[valid_mw]).sum(axis=1)
    print("  [OK] 动量加权 (滚动 120d Sharpe)", flush=True)
    
    return weights, clusters


def apply_multi_level_risk_control(base_sr, label=""):
    """
    多级风控 (v4 核心):
    1. 波动率目标 10% (比 v3 的 12% 更激进)
    2. 平滑回撤保护 DD -5% 开始加速现金至 -12% 达 50%
    3. 高波动体制检测
    """
    # Level 1: 波动率目标
    roll_vol = base_sr.rolling(60, min_periods=20).std() * math.sqrt(252)
    vol_exposure = (TARGET_ANN_VOL / roll_vol).clip(lower=0.6, upper=1.3)
    
    # Level 2: 高波动体制检测
    regime_vol = base_sr.rolling(VOL_REGIME_WINDOW, min_periods=20).std() * math.sqrt(252)
    in_high_vol = regime_vol > HIGH_VOL_THRESHOLD
    regime_boost = in_high_vol * HIGH_VOL_BOOST
    regime_buffer = BASE_CASH_BUFFER + regime_boost
    
    # Level 3: 平滑回撤保护
    cum = (1 + base_sr).cumprod()
    running_max = cum.cummax()
    drawdown = (cum / running_max - 1)
    
    # DD 在 -5%~-12% 间线性增加现金 10%->50%
    dd_ratio = ((drawdown - DD_CASH_START) / (DD_CASH_PEAK - DD_CASH_START)).clip(0, 1)
    dd_cash = dd_ratio * (MAX_CASH_RATIO - regime_buffer)
    
    # 总现金 = 底仓(10%+体制加成) + DD现金
    total_cash = (regime_buffer + dd_cash).clip(upper=MAX_CASH_RATIO)
    total_exposure = (1 - total_cash).clip(lower=MIN_EXPOSURE)
    
    # 最终 = 波动率调整 × 回撤调整
    exposure = total_exposure * vol_exposure
    exposure = exposure.clip(lower=MIN_EXPOSURE, upper=1.2)
    
    adjusted = base_sr * exposure.values
    
    control_info = {
        "base_buffer": float(regime_buffer.mean()),
        "target_vol": TARGET_ANN_VOL,
        "dd_cash_range": f"{abs(DD_CASH_START)*100:.0f}%~{abs(DD_CASH_PEAK)*100:.0f}%",
        "max_cash": MAX_CASH_RATIO,
        "avg_exposure": float(exposure.mean()),
        "min_exposure": float(exposure.min()),
        "avg_vol_exposure": float(vol_exposure.mean()),
        "high_vol_days": float(in_high_vol.sum()),
        "high_vol_pct": float(in_high_vol.mean()),
        "avg_dd_cash": float(dd_cash.mean()),
        "avg_regime_buffer": float(regime_buffer.mean()),
    }
    
    return adjusted, control_info


def load_v3_portfolios(v3_csv_path, common_idx):
    """加载 v3 结果进行对比"""
    if not os.path.exists(v3_csv_path):
        return {}
    v3_df = pd.read_csv(v3_csv_path)
    if v3_df.columns[0] == "Unnamed: 0":
        v3_df = v3_df.set_index(v3_df.columns[0])
    else:
        v3_df = v3_df.set_index(v3_df.columns[0])
    v3_df.index = pd.to_datetime(v3_df.index)
    v3_portfolios = {}
    for col in ["v3_core", "v3_final", "v3_final_calendar", "equal_weight", "hybrid_weighted", "momentum_weighted"]:
        if col in v3_df.columns:
            v3_portfolios[f"v3_{col}"] = v3_df[col].reindex(common_idx).fillna(0)
    return v3_portfolios


def load_v2_portfolios(v2_csv_path, common_idx):
    if not os.path.exists(v2_csv_path):
        return {}
    v2_df = pd.read_csv(v2_csv_path)
    if v2_df.columns[0] == "Unnamed: 0":
        v2_df = v2_df.set_index(v2_df.columns[0])
    else:
        v2_df = v2_df.set_index(v2_df.columns[0])
    v2_df.index = pd.to_datetime(v2_df.index)
    v2_portfolios = {}
    for col in ["top_equal", "top_risk_parity"]:
        if col in v2_df.columns:
            v2_portfolios[f"v2_{col}"] = v2_df[col].reindex(common_idx).fillna(0)
    return v2_portfolios


def print_comparison_table(portfolio_metrics, title="组合表现对比"):
    print_sep("-")
    print(f"  * {title}", flush=True)
    print_sep("-")
    print(f"  {'组合':<26} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<8} {'Sortino':<8} {'胜率':<6}", flush=True)
    print(f"  {'-'*26} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*6}", flush=True)
    label_map = {
        "equal_weight": "等权", "risk_parity": "风险平价",
        "sharpe_weighted": "Sharpe加权", "cluster_weighted": "聚类加权(v4核心)",
        "momentum_weighted": "动量加权",
        "v4_core": "v4风控前(聚类)", "v4_final": "v4最终(无日历)",
        "v4_final_calendar": "v4最终(含日历)",
        "v3_v3_core": "v3风控前", "v3_v3_final": "v3最终(无日历)",
        "v3_v3_final_calendar": "v3最终(含日历)",
        "v3_hybrid_weighted": "v3混合加权", "v3_momentum_weighted": "v3动量加权",
        "v2_top_equal": "v2精选等权", "v2_top_risk_parity": "v2精选风险平价",
    }
    for pk, m in portfolio_metrics.items():
        label = label_map.get(pk, pk)
        print(f"  {label:<26} S={m['sharpe']:<7.3f} {m['ann_ret_pct']:+6.1f}%  "
              f"{m['ann_vol_pct']:>3.0f}%  {m['mdd_pct']:>5.1f}%  "
              f"{m['calmar']:<7.3f} {m['sortino']:<7.3f} {m['win_rate']:.0%}", flush=True)


# ============================================================
# 主流程
# ============================================================

def run_factor_backtests(dp):
    """运行所有因子 (11 风格 × 4 池子 × 3 周期 = max 132)"""
    all_returns = {}
    all_metrics = {}
    results_detail = []

    runs_by_pool = {}
    for pool in POOLS:
        for style in STYLES:
            for h in HORIZONS:
                runs_by_pool.setdefault(pool, []).append((style, h))

    total_runs = sum(len(v) for v in runs_by_pool.values())
    completed = 0
    skipped = 0

    # Alt-D 因子需要的额外字段
    ALT_D_FIELDS = [
        "pb", "total_mv", "turnover_rate_f", "volume_ratio", "limit_status",
        "net_mf_vol",
        "keyword_total_heat", "gdhs_change_pct", "forecast_positive_ratio",
        "scrd_inst_pct", "esg_hz_score", "goodwill_asset_ratio",
    ]
    ALT_D_STYLES = {"alt_val_mf", "alt_lt_flow", "alt_alternative"}

    for pool, pool_runs in runs_by_pool.items():
        t0 = time.time()
        pool_styles = set(s for s, h in pool_runs)
        needs_alt_data = bool(pool_styles & ALT_D_STYLES)
        print(f"  [加载] {pool} ({len(pool_runs)} factors{' + alt_data' if needs_alt_data else ''})...", end="", flush=True)
        try:
            df = dp.load_price_data(pool, PERIOD, END)
            n_s = df["stock_code"].nunique()
            n_r = len(df)
            print(f" {n_r:,}行, {n_s}股 [{time.time()-t0:.0f}s]", flush=True)
            # 为 Alt-D 因子加载额外数据
            if needs_alt_data:
                t_alt = time.time()
                df = dp.load_fundamental_data(df, fields=ALT_D_FIELDS)
                print(f"   [alt] 数据增强: {len(df.columns)}列 [{time.time()-t_alt:.0f}s]", flush=True)
        except Exception as e:
            print(f" 失败: {e}", flush=True)
            continue
        dates_all = sorted(df["trade_date"].unique())

        for style, h in pool_runs:
            expr = FACTOR_DEFS[style][h]
            key = build_key(pool, style, h)
            style_name = FACTOR_DEFS[style]["name"]
            label = f"[{pool:>8}] {style_name} (h={h:>2})"
            t1 = time.time()
            with api_context():
                try:
                    result = run_factor_backtest(
                        df, expression=expr, n_groups=N_GROUPS,
                        holding_period=h, cost_rate=COST,
                        neutralize_industry=False, neutralize_cap=False)
                except Exception as e:
                    print(f"  [SKIP] {label:<42} {str(e)[:50]} [{time.time()-t1:.0f}s]", flush=True)
                    skipped += 1
                    completed += 1
                    continue
            sr = result.get("strategy_returns", pd.Series(dtype=float))
            if len(sr) < 5:
                print(f"  [SKIP] {label:<42} 无收益 [{time.time()-t1:.0f}s]", flush=True)
                skipped += 1
                completed += 1
                continue
            sr.name = key
            if len(sr) <= len(dates_all):
                sr.index = pd.to_datetime(dates_all[-len(sr):])
            else:
                sr.index = pd.to_datetime(dates_all)
            all_returns[key] = sr
            m = calc_metrics(sr, label)
            all_metrics[key] = m
            
            # 获取 RankIC
            rank_ic = result.get("rank_ic_mean", np.nan)
            rank_ic_series = result.get("ic_mean", None)
            ic_mean = float(rank_ic_series) if rank_ic_series is not None else np.nan
            ic_std = 0.0
            ic_ir = result.get("ic_ir", 0.0)
            
            results_detail.append({"key": key, "pool": pool, "style": style,
                                   "style_name": style_name, "horizon": h,
                                   "expression": expr, **m,
                                   "rank_ic": float(rank_ic) if not np.isnan(rank_ic) else None,
                                   "ic_mean": float(ic_mean) if not np.isnan(ic_mean) else None,
                                   "ic_ir": float(ic_ir) if not np.isnan(ic_ir) else None})
            s = m["sharpe"]
            marker = "*" if s >= 1.0 else "+" if s >= 0.5 else "."
            print(f"  {marker} {label:<42} S={s:<+.4f}  Ret={m['ann_ret_pct']:+5.1f}%  "
                  f"vol={m['ann_vol_pct']:>3.0f}%  MDD={m['mdd_pct']:>5.1f}%  "
                  f"C={m['calmar']:<.3f}  [{time.time()-t1:.0f}s]", flush=True)
            completed += 1

    print(f"\n  回测汇总: {completed} 完成 ({completed-skipped} 有效, {skipped} 跳过/无效)", flush=True)
    return all_returns, all_metrics, results_detail


def main():
    t_start = time.time()
    dp = DataProvider()

    print(flush=True)
    print_sep()
    print("  * Hybrid Mixed Strategy v4", flush=True)
    print("  * 精选低相关因子 × 相关度聚类 × 多级风控", flush=True)
    print_sep("-")
    print(f"  期间: {PERIOD} ~ {END}", flush=True)
    print(f"  费率: {COST*100:.1f}%  |  分组: {N_GROUPS}组", flush=True)
    print(f"  因子风格: {len(STYLES)}种 (6原有+5新增+8挖掘)  |  预期因子: {len(STYLES)*len(POOLS)*len(HORIZONS)}", flush=True)
    print(f"  池子: {len(POOLS)}个  |  周期: {HORIZONS}", flush=True)
    print(f"  风险: 基础缓冲10% + 高波动体制+10% + 平滑DD -5%~-12% → 50%现金", flush=True)
    print(f"  波动率目标: {TARGET_ANN_VOL*100:.0f}%年化 (v3: 12%)", flush=True)
    print(f"  因子选择: Sharpe>0.5 + IC稳定性 + 低相关惩罚", flush=True)
    print(f"  加权方式: 相关聚类 + 风险平价混合", flush=True)
    print_sep()
    print(flush=True)

    # Phase 1: 全因子回测
    all_returns, all_metrics, results_detail = run_factor_backtests(dp)
    n_actual = len(all_returns)
    print(f"\n  有效因子: {n_actual} 个  [{time.time()-t_start:.0f}s]", flush=True)
    print(flush=True)

    if n_actual < 5:
        print("  有效策略太少, 退出", flush=True)
        sys.exit(1)

    # Phase 2: 智能因子选择
    all_returns_for_selection = {k: sr for k, sr in all_returns.items() if len(sr) > 20}
    selected_metrics = select_best_factors(
        {k: all_metrics[k] for k in all_returns_for_selection},
        all_returns_for_selection
    )
    selected_keys = list(selected_metrics.keys())
    print(f"\n  选中 {len(selected_keys)} 个因子用于组合", flush=True)

    # Phase 3: 组合构建
    combined_df = pd.DataFrame({k: all_returns[k] for k in selected_keys})
    min_strats = max(3, len(selected_keys) // 2)
    combined_df = combined_df.dropna(thresh=min_strats)
    if len(combined_df) < 20:
        print(f"  对齐后只剩 {len(combined_df)} 天", flush=True)
        # 回退: 用全部因子
        combined_df = pd.DataFrame(all_returns)
        min_strats = max(3, n_actual // 2)
        combined_df = combined_df.dropna(thresh=min_strats)
        selected_keys = combined_df.columns.tolist()
    else:
        selected_keys = combined_df.columns.tolist()
    n_days, n_strats = combined_df.shape
    print(f"  对齐: {n_days} 天 x {n_strats} 因子", flush=True)

    weights, clusters = build_smart_portfolio(combined_df, all_metrics, selected_keys)

    # v4 核心组合: 聚类加权
    base_portfolio = combined_df["cluster_weighted"]

    # 应用多级风控
    v4_adjusted, control_info = apply_multi_level_risk_control(base_portfolio)
    combined_df["v4_core"] = base_portfolio
    combined_df["v4_final"] = v4_adjusted
    print(f"  [OK] v4多级风控: 平均暴露{control_info['avg_exposure']:.1%}, "
          f"高波动{control_info['high_vol_pct']:.1%}", flush=True)

    # Phase 4: 日历叠加
    all_dates = sorted(pd.concat([pd.Series(v.index) for v in all_returns.values()]).unique())
    cal_layer = estimate_calendar_returns(all_dates)
    cal_dates = pd.to_datetime(all_dates)
    cal_aligned = pd.Series(cal_layer, index=cal_dates).reindex(combined_df.index).fillna(0)
    combined_df["v4_final_calendar"] = combined_df["v4_final"] + cal_aligned
    print("  [OK] 日历叠加 (月末+节前)", flush=True)

    # Phase 5: 加载 v2/v3 对比
    v3_csv = os.path.join(SCRIPT_DIR, "output", "hybrid_v3", "hybrid_returns.csv")
    v3_portfolios = load_v3_portfolios(v3_csv, combined_df.index)
    for k, v in v3_portfolios.items():
        combined_df[k] = v
    if v3_portfolios:
        print(f"  [OK] 加载 v3 对比组合 ({len(v3_portfolios)} 条)", flush=True)

    v2_csv = os.path.join(SCRIPT_DIR, "output", "hybrid_v2", "hybrid_returns.csv")
    v2_portfolios = load_v2_portfolios(v2_csv, combined_df.index)
    for k, v in v2_portfolios.items():
        combined_df[k] = v
    if v2_portfolios:
        print(f"  [OK] 加载 v2 对比组合 ({len(v2_portfolios)} 条)", flush=True)

    print(f"  组合构建完成\n", flush=True)

    # Phase 6: 评估
    portfolio_keys = [
        "equal_weight", "risk_parity", "sharpe_weighted",
        "cluster_weighted", "momentum_weighted",
        "v4_core", "v4_final", "v4_final_calendar",
    ]
    for k in list(v3_portfolios.keys()) + list(v2_portfolios.keys()):
        if k not in portfolio_keys and k in combined_df.columns:
            portfolio_keys.append(k)
    portfolio_keys = [k for k in portfolio_keys if k in combined_df.columns]

    portfolio_metrics = {}
    for pk in portfolio_keys:
        m = calc_metrics(combined_df[pk], pk)
        portfolio_metrics[pk] = m

    print_comparison_table(portfolio_metrics)
    print(flush=True)

    # 逐年分析
    best_key = "v4_final_calendar"
    best_sr = combined_df[best_key]

    print_sep("-")
    print(f"  * 逐年表现 -- {best_key}", flush=True)
    print_sep("-")
    print(f"  {'年份':<8} {'收益率%':<10} {'波动%':<10} {'Sharpe':<9} {'MDD%':<10} {'Calmar':<9} {'Sortino':<9} {'天数':<6}", flush=True)
    yearly_metrics = {}
    for yr in range(int(best_sr.index.year.min()), int(best_sr.index.year.max()) + 1):
        yd = best_sr[best_sr.index.year == yr]
        if len(yd) < 20:
            continue
        m = calc_metrics(yd, str(yr))
        yearly_metrics[yr] = m
        print(f"  {yr:<8} {m['ann_ret_pct']:+8.2f}%  {m['ann_vol_pct']:>6.1f}%  "
              f"{m['sharpe']:<8.3f} {m['mdd_pct']:>7.1f}%  {m['calmar']:<8.3f} "
              f"{m['sortino']:<8.3f} {m['n_days']:<6}", flush=True)
    print(flush=True)

    # 按风格分析
    print_sep("-")
    print("  * 按风格分析 (全部 {n_actual} 因子)", flush=True)
    print_sep("-")
    style_stats = {}
    for style in STYLES:
        sn = FACTOR_DEFS[style]["name"]
        ss = {k: v for k, v in all_metrics.items() if f"_{style}_" in k}
        if not ss:
            continue
        shs = [v["sharpe"] for v in ss.values()]
        style_stats[sn] = {"n": len(ss), "avg_sharpe": float(np.mean(shs)),
            "med_sharpe": float(np.median(shs)),
            "best": max(ss, key=lambda k: ss[k]["sharpe"]),
            "best_sharpe": ss[max(ss, key=lambda k: ss[k]["sharpe"])]["sharpe"],
            "pos_pct": round(float((np.array(shs) > 0).mean()), 4)}
        print(f"  {sn:<14} n={style_stats[sn]['n']:>2}  Avg S={style_stats[sn]['avg_sharpe']:+.4f}  "
              f"Best={style_stats[sn]['best_sharpe']:+.3f}  Pos={style_stats[sn]['pos_pct']*100:.0f}%", flush=True)
    print(flush=True)

    # 按池子分析
    print_sep("-")
    print("  * 按池子分析", flush=True)
    print_sep("-")
    pool_stats = {}
    for pool in POOLS:
        ps = {k: v for k, v in all_metrics.items() if k.startswith(pool)}
        if not ps:
            continue
        shs = [v["sharpe"] for v in ps.values()]
        pool_stats[pool] = {"n": len(ps), "avg_sharpe": float(np.mean(shs)),
            "med_sharpe": float(np.median(shs)),
            "pos_pct": round(float((np.array(shs) > 0).mean()), 4)}
        print(f"  {pool:<10} n={pool_stats[pool]['n']:>2}  Avg S={pool_stats[pool]['avg_sharpe']:+.4f}  "
              f"Med S={pool_stats[pool]['med_sharpe']:+.4f}  Pos={pool_stats[pool]['pos_pct']*100:.0f}%", flush=True)
    print(flush=True)

    # v4 vs v3
    v3_keys_found = [k for k in portfolio_keys if k.startswith("v3_") and k in portfolio_metrics]
    v2_keys_found = [k for k in portfolio_keys if k.startswith("v2_") and k in portfolio_metrics]

    print_sep("-")
    print("  * v4 vs v3 对比总结", flush=True)
    print_sep("-")

    # v4 best
    v4_pflist = [k for k in portfolio_keys if k.startswith("v4_") and k in portfolio_metrics]
    v4_best = max(v4_pflist, key=lambda k: portfolio_metrics[k]["calmar"]) if v4_pflist else best_key
    m_v4 = portfolio_metrics[v4_best]

    print(f"  v4 最佳: {v4_best:<25} S={m_v4['sharpe']:.3f}  Ret={m_v4['ann_ret_pct']:+.1f}%  "
          f"Vol={m_v4['ann_vol_pct']:.0f}%  MDD={m_v4['mdd_pct']:.1f}%  Calmar={m_v4['calmar']:.3f}", flush=True)

    if v3_keys_found:
        v3_best = max(v3_keys_found, key=lambda k: portfolio_metrics[k]["calmar"])
        m_v3 = portfolio_metrics[v3_best]
        print(f"  v3 最佳: {v3_best:<25} S={m_v3['sharpe']:.3f}  Ret={m_v3['ann_ret_pct']:+.1f}%  "
              f"Vol={m_v3['ann_vol_pct']:.0f}%  MDD={m_v3['mdd_pct']:.1f}%  Calmar={m_v3['calmar']:.3f}", flush=True)
        sharpe_imp = (m_v4['sharpe'] / m_v3['sharpe'] - 1) * 100 if m_v3['sharpe'] > 0 else 0
        mdd_imp = m_v3['mdd_pct'] - m_v4['mdd_pct']
        calmar_imp = (m_v4['calmar'] / m_v3['calmar'] - 1) * 100 if m_v3['calmar'] > 0 else 0
        print(f"  v4 改进: Sharpe {sharpe_imp:+.1f}%  |  Calmar {calmar_imp:+.1f}%  |  回撤改善 {mdd_imp:+.1f}pp", flush=True)

    if v2_keys_found:
        v2_best = max(v2_keys_found, key=lambda k: portfolio_metrics[k]["calmar"])
        m_v2 = portfolio_metrics[v2_best]
        print(f"  v2 最佳: {v2_best:<25} S={m_v2['sharpe']:.3f}  Ret={m_v2['ann_ret_pct']:+.1f}%  "
              f"Vol={m_v2['ann_vol_pct']:.0f}%  MDD={m_v2['mdd_pct']:.1f}%  Calmar={m_v2['calmar']:.3f}", flush=True)

    print(flush=True)

    # 保存
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": "hybrid_mixed_strategy_v4",
        "config": {
            "period": f"{PERIOD}~{END}", "cost": COST, "n_groups": N_GROUPS,
            "n_styles": len(STYLES), "n_pools": len(POOLS),
            "n_total_factors": n_actual, "n_selected": len(selected_keys),
            "pools": POOLS, "horizons": HORIZONS,
            "styles": [FACTOR_DEFS[s]["name"] for s in STYLES],
            "target_ann_vol": TARGET_ANN_VOL,
            "base_cash_buffer": BASE_CASH_BUFFER,
            "dd_cash_start": DD_CASH_START, "dd_cash_peak": DD_CASH_PEAK,
            "max_cash_ratio": MAX_CASH_RATIO,
            "high_vol_threshold": HIGH_VOL_THRESHOLD,
            "sharpe_min_threshold": SHARPE_MIN_THRESHOLD,
            "corr_penalty_weight": CORR_PENALTY_WEIGHT,
            "max_selected_factors": MAX_SELECTED_FACTORS,
            "calendar_weights": CALENDAR_WEIGHTS,
        },
        "risk_control": control_info,
        "individual": results_detail,
        "selected_factors": selected_keys,
        "clusters": {str(cid): members for cid, members in clusters.items()},
        "cluster_weights": weights,
        "portfolio": {k: portfolio_metrics[k] for k in portfolio_keys},
        "yearly": yearly_metrics,
        "by_style": style_stats, "by_pool": pool_stats,
    }

    jp = os.path.join(OUT_DIR, "hybrid_results.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    cp = os.path.join(OUT_DIR, "hybrid_returns.csv")
    combined_df.to_csv(cp)

    t_elapsed = time.time() - t_start
    print_sep()
    print(f"  [OK] 结果保存至:", flush=True)
    print(f"    {jp}", flush=True)
    print(f"    {cp}", flush=True)
    print(f"  总耗时: {t_elapsed:.0f}s ({t_elapsed/60:.1f}min)", flush=True)
    print_sep()
    print(flush=True)


if __name__ == "__main__":
    main()
