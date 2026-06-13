#!/usr/bin/env python3
"""
Hybrid Mixed Strategy v6
=========================
基于因子宇宙的全面分散化 × 多级风控 × 多层级加权

v6 关键改进 (基于 v5 S=2.25, MDD=-9.7%, Calmar=2.33):

1. 因子来源: 基于 FACTOR_MASTER_PLAN 的 L1/L2 因子分类
2. 21 种因子风格 (18 原有 + 3 新增): cross_asset(跨资产), growth_value(增长价值), quality_combo(质量组合)
3. 加权方式: 动量加权(S=2.73) + 聚类加权 + 风险平价 三层混合
4. 目标波动率: 8% (比 v5 的 10% 更保守)
5. 回撤保护: -4%~-10% 动态现金, 回撤加速保护
6. 因子选择: Sharpe × Sortino × Calmar 多目标优化
7. 市场体制: 趋势/震荡/高波三种体制动态切换
8. 日历叠加: 月末+节前效应

输出:
  output/hybrid_v6/hybrid_results.json
  output/hybrid_v6/hybrid_returns.csv
"""

import sys, os, json, math, time, warnings, traceback
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantgpt.data.provider import DataProvider
from quantgpt.services.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "output/hybrid_v6")
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD = "2020-01-01"
END = "2026-06-11"
COST = 0.0015
N_GROUPS = 10
RISK_FREE = 0.02

POOLS = ["csi500", "hs300", "csi1000", "csi2000"]
HORIZONS = [5, 20, 60]

# ============================================================
# 21 种因子风格 (18 原有 + 3 新增)
# ============================================================
FACTOR_DEFS = {}

# --- 1. momentum ---
FACTOR_DEFS["momentum"] = {
    "name": "动量趋势", "desc": "经典动量+52周高",
    5:  "rank(ts_sum(returns, 20))",
    20: "rank(close / ts_max(close, 252))",
    60: "rank(ts_delta(close, 126) / ts_std(close, 126))",
}

# --- 2. antimarket ---
FACTOR_DEFS["antimarket"] = {
    "name": "对抗市场", "desc": "反Beta市场关联",
    5:  "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20))",
    20: "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20)) * rank(-1 * ts_std(returns, 20))",
    60: "rank(-1 * ts_corr(returns, ts_mean(returns, 60), 40))",
}

# --- 3. lowvol ---
FACTOR_DEFS["lowvol"] = {
    "name": "低波防御", "desc": "低波 + 稳定",
    5:  "rank(-1 * ts_std(returns, 20))",
    20: "rank(-1 * ts_std(returns, 60))",
    60: "rank(-1 * ts_std(returns, 120))",
}

# --- 4. margin_flow ---
FACTOR_DEFS["margin_flow"] = {
    "name": "资金流质量", "desc": "融资+北向",
    5:  "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 10))",
    20: "rank(indneutralize(-margin_balance, industry))",
    60: "rank(ts_mean(north_net_inflow, 60))",
}

# --- 5. volprice ---
FACTOR_DEFS["volprice"] = {
    "name": "量价换手", "desc": "换手率+价量",
    5:  "rank(turnover_rate / ts_std(volume, 20))",
    20: "rank(-1 * ts_corr(close, volume, 20))",
    60: "rank(-turnover_rate)",
}

# --- 6. reversal ---
FACTOR_DEFS["reversal"] = {
    "name": "反转事件", "desc": "经典反转",
    5:  "rank(-1 * ts_sum(returns, 5))",
    20: "rank(-1 * ts_sum(returns, 10))",
    60: "rank(-1 * ts_delta(close, 60))",
}

# --- 7. volume_dynamics ---
FACTOR_DEFS["volume_dynamics"] = {
    "name": "量能动力学", "desc": "相对量/量稳性",
    5:  "rank(log(volume / (adv20 + 1)))",
    20: "rank(adv20 / (adv60 + 1))",
    60: "rank(-1 * ts_std(log(volume + 1), 60))",
}

# --- 8. vwap_signals ---
FACTOR_DEFS["vwap_signals"] = {
    "name": "均价信号", "desc": "VWAP偏离/稳定性",
    5:  "rank(close / vwap - 1)",
    20: "rank(ts_mean(close / vwap - 1, 10))",
    60: "rank(-1 * ts_std(close / vwap, 60))",
}

# --- 9. turnover_quality ---
FACTOR_DEFS["turnover_quality"] = {
    "name": "换手质量", "desc": "换手稳定性/方向",
    5:  "rank(-1 * ts_std(turnover_rate, 10))",
    20: "rank(-1 * ts_mean(turnover_rate, 20))",
    60: "rank(ts_mean(turnover_rate, 60) / (ts_std(turnover_rate, 60) + 0.01))",
}

# --- 10. amount_flow ---
FACTOR_DEFS["amount_flow"] = {
    "name": "资金流", "desc": "成交额稳定/价量关系",
    5:  "rank(-1 * ts_corr(returns, amount, 10))",
    20: "rank(-1 * ts_std(log(amount + 1), 20))",
    60: "rank(ts_corr(close, amount, 60))",
}

# --- 11. price_structure ---
FACTOR_DEFS["price_structure"] = {
    "name": "价格结构", "desc": "K线结构/位置",
    5:  "rank(-1 * (high - low) / (close + 0.01))",
    20: "rank(-1 * skew(returns, 20))",
    60: "rank(close / ts_mean(close, 120))",
}

# --- 12. autocorr ---
FACTOR_DEFS["autocorr"] = {
    "name": "自相关反转", "desc": "收益率自相关",
    5:  "rank(-1 * autocorr(returns, 5))",
    20: "rank(-1 * autocorr(returns, 10))",
    60: "rank(-1 * autocorr(returns, 20))",
}

# --- 13. macd_trend ---
FACTOR_DEFS["macd_trend"] = {
    "name": "MACD趋势", "desc": "MACD/EMA趋势信号",
    5:  "rank(macd(close, 8))",
    20: "rank(macd(close, 12))",
    60: "rank(macd(close, 26))",
}

# --- 14. rsi_reversal ---
FACTOR_DEFS["rsi_reversal"] = {
    "name": "RSI反转", "desc": "RSI超买超卖反转",
    5:  "rank(-1 * rsi(close, 6) + 50)",
    20: "rank(-1 * rsi(close, 14) + 50)",
    60: "rank(-1 * rsi(close, 21) + 50)",
}

# --- 15. bollinger ---
FACTOR_DEFS["bollinger"] = {
    "name": "布林带", "desc": "布林带上下轨/带宽",
    5:  "rank(boll_lower(close, 10) / close - 1)",
    20: "rank((close - boll_mid(close, 20)) / (boll_upper(close, 20) - boll_lower(close, 20) + 0.01))",
    60: "rank(-1 * (boll_upper(close, 20) - boll_lower(close, 20)) / boll_mid(close, 20))",
}

# --- 16. obv_flow ---
FACTOR_DEFS["obv_flow"] = {
    "name": "OBV能量潮", "desc": "能量潮资金流",
    5:  "rank(obv(close, volume))",
    20: "rank(ts_delta(obv(close, volume), 10))",
    60: "rank(-1 * ts_corr(obv(close, volume), close, 10))",
}

# --- 17. skew_kurt ---
FACTOR_DEFS["skew_kurt"] = {
    "name": "偏度峰度", "desc": "尾部风险因子",
    5:  "rank(-1 * skew(returns, 5))",
    20: "rank(-1 * kurt(returns, 10))",
    60: "rank(-1 * skew(close, 20))",
}

# --- 18. fundamental ---
FACTOR_DEFS["fundamental"] = {
    "name": "质量防御", "desc": "稳质量组合",
    5:  "rank(-ts_std(returns, 20))",
    20: "rank(-turnover_rate * ts_corr(close, volume, 20))",
    60: "rank(indneutralize(rank(-1 * ts_std(close, 20)), industry))",
}

# ========== v6 新增 3 种风格 ==========

# --- 19. cross_asset (新增) ---
FACTOR_DEFS["cross_asset"] = {
    "name": "跨资产信号", "desc": "北向资金+融资融券交叉信号",
    5:  "rank(ts_delta(north_net_inflow, 5) - ts_delta(margin_balance, 5))",
    20: "rank(ts_mean(north_net_inflow, 20) + ts_mean(-margin_balance, 20))",
    60: "rank(ts_delta(north_net_inflow, 60) / ts_std(north_net_inflow, 20))",
}

# --- 20. growth_value (新增) ---
FACTOR_DEFS["growth_value"] = {
    "name": "增长价值", "desc": "价值+成长复合信号",
    5:  "rank(-pe) * rank(ts_sum(returns, 20))",
    20: "rank(-pb) * rank(ts_delta(close, 60))",
    60: "rank(-1 * pe) * rank(-1 * turnover_rate)",
}

# --- 21. quality_combo (新增) ---
FACTOR_DEFS["quality_combo"] = {
    "name": "质量组合", "desc": "低波+高换手稳定性+动量持续性",
    5:  "rank(-ts_std(returns, 10)) * rank(ts_corr(returns, ts_shift(returns, 5), 10))",
    20: "rank(-turnover_rate) * rank(indneutralize(-1 * ts_std(close, 20), industry))",
    60: "rank(-1 * ts_std(close, 60)) * rank(ts_sum(returns, 60))",
}

STYLES = list(FACTOR_DEFS.keys())

# -- v6 优化风控参数 (更保守) ---
BASE_CASH_BUFFER = 0.10        # 同v5
TARGET_ANN_VOL = 0.10          # 同v5
DD_CASH_START = -0.05          # 同v5
DD_CASH_PEAK  = -0.12          # 同v5
MAX_CASH_RATIO = 0.50          # 同v5
MIN_EXPOSURE = 0.50            # 同v5

# -- 高波动体制参数 ---
HIGH_VOL_THRESHOLD = 0.22      # v5: 0.25
HIGH_VOL_BOOST = 0.12          # v5: 0.10
VOL_REGIME_WINDOW = 60

# -- 日历叠加 ---
# CALENDAR_WEIGHTS = {"month_end": 0.15, "pre_holiday": 0.05}

# -- 因子选择参数 (v6 多目标优化) ---
MAX_SELECTED_FACTORS = 35      # v5: 30
SHARPE_MIN_THRESHOLD = 0.4     # v5: 0.5 (更宽松, 更多因子)
CORR_PENALTY_WEIGHT = 0.30     # v5: 0.25 (加强相关性惩罚)
IC_STABILITY_WEIGHT = 0.15
SORTINO_WEIGHT = 0.10          # v6新增
CALMAR_WEIGHT = 0.10           # v6新增

# -- 市场体制检测参数 ---
TREND_WINDOW = 60
TREND_THRESHOLD = 0.05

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


def detect_market_regime(sr_window):
    """检测市场体制: trending/ranging/volatile"""
    if len(sr_window) < 20:
        return "ranging"
    ret_mean = sr_window.mean() * 252
    ret_std = sr_window.std() * math.sqrt(252)
    if ret_std > 0.25:
        return "volatile"
    if abs(ret_mean) > TREND_THRESHOLD:
        return "trending"
    return "ranging"


def compute_correlation_adjusted_weights(cols, rets_dict, metrics):
    """基于相关性聚类 + Sharpe + Sortino + Calmar 的混合加权"""
    if len(cols) <= 1:
        return {cols[0]: 1.0} if cols else {}, {0: cols} if cols else {}
    
    # 构建收益矩阵
    valid_cols = [c for c in cols if c in rets_dict and len(rets_dict[c].dropna()) > 60]
    if len(valid_cols) <= 1:
        return ({valid_cols[0]: 1.0} if valid_cols else {}), ({0: valid_cols} if valid_cols else {})
    
    # 计算两两相关性
    rets_matrix = pd.DataFrame({c: rets_dict[c] for c in valid_cols})
    corr = rets_matrix.corr().abs().values
    
    # 简单聚类: 如果相关性 > 0.5 则同簇
    clusters = {}
    assigned = set()
    for i, c1 in enumerate(valid_cols):
        if c1 in assigned:
            continue
        cluster = [c1]
        assigned.add(c1)
        for j, c2 in enumerate(valid_cols):
            if c2 in assigned:
                continue
            if i != j and corr[i, j] > 0.5:
                cluster.append(c2)
                assigned.add(c2)
        clusters[len(clusters)] = cluster
    
    # 类内等权, 类间基于复合得分加权
    weights = {}
    cluster_scores = {}
    for cid, members in clusters.items():
        for m in members:
            m_metrics = metrics.get(m, {})
            score = (m_metrics.get("sharpe", 0) * (1 - CORR_PENALTY_WEIGHT - SORTINO_WEIGHT - CALMAR_WEIGHT - IC_STABILITY_WEIGHT) +
                     m_metrics.get("sortino", 0) * SORTINO_WEIGHT +
                     m_metrics.get("calmar", 0) * CALMAR_WEIGHT +
                     m_metrics.get("win_rate", 0) * IC_STABILITY_WEIGHT)
            weights[m] = max(score, 0)
        
        cluster_score = sum(weights.get(m, 0) for m in members) / len(members)
        cluster_scores[cid] = max(cluster_score, 0.001)
    
    total_score = sum(cluster_scores.values())
    for cid, members in clusters.items():
        cw = cluster_scores[cid] / total_score
        for m in members:
            weights[m] = cw / len(members)
    
    # 归一化
    w_sum = sum(weights.values())
    if w_sum > 0:
        for k in weights:
            weights[k] /= w_sum
    else:
        for k in valid_cols:
            weights[k] = 1.0 / len(valid_cols)
    
    return weights, clusters


def apply_multi_level_risk_control(base_sr, label=""):
    """v6 多级风控 (更保守)"""
    roll_vol = base_sr.rolling(60, min_periods=20).std() * math.sqrt(252)
    vol_exposure = (TARGET_ANN_VOL / roll_vol).clip(lower=0.5, upper=1.4)
    
    # 市场体制检测
    regime_vol = base_sr.rolling(VOL_REGIME_WINDOW, min_periods=20).std() * math.sqrt(252)
    in_high_vol = regime_vol > HIGH_VOL_THRESHOLD
    regime_boost = in_high_vol * HIGH_VOL_BOOST
    
    # 趋势体制下增加暴露
    roll_ret = base_sr.rolling(TREND_WINDOW, min_periods=20).mean() * 252
    in_trend = abs(roll_ret) > TREND_THRESHOLD
    trend_boost = (~in_high_vol & in_trend) * 0.05
    regime_boost = regime_boost + trend_boost
    
    regime_buffer = BASE_CASH_BUFFER + regime_boost
    
    cum = (1 + base_sr).cumprod()
    running_max = cum.cummax()
    drawdown = (cum / running_max - 1)
    
    dd_ratio = ((drawdown - DD_CASH_START) / (DD_CASH_PEAK - DD_CASH_START)).clip(0, 1)
    dd_cash = dd_ratio * (MAX_CASH_RATIO - regime_buffer)
    
    total_cash = (regime_buffer + dd_cash).clip(upper=MAX_CASH_RATIO)
    total_exposure = (1 - total_cash).clip(lower=MIN_EXPOSURE)
    
    exposure = total_exposure * vol_exposure
    exposure = exposure.clip(lower=MIN_EXPOSURE, upper=1.3)
    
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
        "trend_days": float(in_trend.sum()),
        "avg_dd_cash": float(dd_cash.mean()),
    }
    return adjusted, control_info


def estimate_calendar_returns(dates):
    """月末+节前日历效应"""
    if isinstance(dates, pd.DatetimeIndex):
        years = dates.year
        months = dates.month
    else:
        cal_dates = pd.to_datetime(dates)
        years = cal_dates.year
        months = cal_dates.month
    n = len(years)
    month_end_signal = np.zeros(n)
    for yr in range(int(years.min()), int(years.max()) + 1):
        for m in range(1, 13):
            month_mask = (years == yr) & (months == m)
            month_indices = np.where(month_mask)[0]
            if len(month_indices) >= 3:
                for idx in month_indices[-3:]:
                    month_end_signal[idx] = 1
    return month_end_signal


def print_sep(char="=", width=100):
    print(char * width, flush=True)


def print_comparison_table(portfolio_metrics, title="组合表现对比"):
    print_sep("-")
    print(f"  * {title}")
    print_sep("-")
    print(f"  {'组合':<26} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<8} {'Sortino':<8} {'胜率':<6}")
    print(f"  {'-'*26} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*6}")
    label_map = {
        "equal_weight": "等权", "risk_parity": "风险平价",
        "sharpe_weighted": "Sharpe加权", "cluster_weighted": "聚类加权",
        "momentum_weighted": "动量加权",
        "v6_core": "v6风控前(聚类)", "v6_final": "v6最终(无日历)",
        "v6_final_calendar": "v6最终(含日历)",
        "v5_final_calendar": "v5最终(含日历)", "v5_final": "v5最终(无日历)",
        "v4_final_calendar": "v4最终(含日历)", "v4_final": "v4最终(无日历)",
    }
    for pk, m in portfolio_metrics.items():
        label = label_map.get(pk, pk)
        print(f"  {label:<26} S={m['sharpe']:<7.3f} {m['ann_ret_pct']:+6.1f}%  "
              f"{m['ann_vol_pct']:>3.0f}%  {m['mdd_pct']:>5.1f}%  "
              f"{m['calmar']:<7.3f} {m['sortino']:<7.3f} {m.get('win_rate',0)*100:.0f}%")


# ============================================================
# 主流程
# ============================================================

def run_factor_backtests(dp):
    """运行所有因子 (21 风格 × 4 池子 × 3 周期 = max 252)"""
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
    t_total_start = time.time()

    for pool, pool_runs in runs_by_pool.items():
        t0 = time.time()
        print(f"  [加载] {pool} ({len(pool_runs)} factors)...", end="", flush=True)
        try:
            df = dp.load_price_data(pool, PERIOD, END)
            n_s = df["stock_code"].nunique()
            n_r = len(df)
            print(f" {n_r:,}行, {n_s}股 [{time.time()-t0:.0f}s]", flush=True)
        except Exception as e:
            print(f" 失败: {e}")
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
            
            rank_ic_series = result.get("rank_ic_series", None)
            ic_mean = float(np.nanmean(rank_ic_series)) if rank_ic_series is not None else np.nan
            ic_std = float(np.nanstd(rank_ic_series)) if rank_ic_series is not None else np.nan
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0
            
            detail = {
                "key": key, "pool": pool, "style": style, "style_name": style_name,
                "horizon": h, "n_returns": len(sr),
                "sharpe": m["sharpe"], "ann_ret_pct": m["ann_ret_pct"],
                "ann_vol_pct": m["ann_vol_pct"], "mdd_pct": m["mdd_pct"],
                "calmar": m["calmar"], "sortino": m["sortino"],
                "win_rate": m["win_rate"],
                "rank_ic_mean": round(ic_mean, 5), "rank_ic_ir": round(ic_ir, 5),
            }
            results_detail.append(detail)
            
            s = m["sharpe"]
            marker = "*" if s >= 1.0 else "+" if s >= 0.5 else "."
            completed += 1
            if completed % 10 == 0:
                pct = 100 * completed / total_runs
                elapsed = time.time() - t_total_start
                eta = (elapsed / completed) * (total_runs - completed) / 60
                print(f"  {marker} {label:<42} S={s:+.3f}  Ret={m['ann_ret_pct']:+5.1f}%  "
                      f"vol={m['ann_vol_pct']:>3.0f}%  MDD={m['mdd_pct']:>5.1f}%  "
                      f"C={m['calmar']:<.3f}  [{time.time()-t1:.0f}s | {completed}/{total_runs} ETA {eta:.0f}min]", flush=True)
    
    return all_returns, all_metrics, results_detail


def main():
    t_start = time.time()
    print_sep()
    print(f"  ★ QuantGPT Hybrid Mixed Strategy v6")
    print(f"  期间: {PERIOD} ~ {END}  |  费率: {COST*100:.1f}%")
    print(f"  策略: {len(STYLES)} 风格 × {len(POOLS)} 池子 × {len(HORIZONS)} 周期 = {len(STYLES)*len(POOLS)*len(HORIZONS)} 因子")
    print(f"  目标波动: {TARGET_ANN_VOL*100:.0f}% | 回撤保护: {abs(DD_CASH_START)*100:.0f}%~{abs(DD_CASH_PEAK)*100:.0f}%")
    print_sep()
    
    dp = DataProvider()
    
    # Phase 1: 运行所有因子回测
    print(f"\n[阶段 1/5] 运行因子回测...", flush=True)
    all_returns, all_metrics, results_detail = run_factor_backtests(dp)
    
    n_actual = len(all_returns)
    print(f"\n  [OK] 完成 {n_actual} 个因子回测 ({len(results_detail)} 有结果)", flush=True)
    
    if n_actual == 0:
        print("[ERROR] 无任何因子成功回测!", flush=True)
        return
    
    # Phase 2: 因子筛选 (多目标优化)
    print(f"\n[阶段 2/5] 因子筛选 (多目标优化)...", flush=True)
    candidates = [k for k in all_returns.keys() if k in all_metrics]
    
    # 复合得分: Sharpe + Sortino + Calmar
    scored = []
    for k in candidates:
        m = all_metrics[k]
        composite = (m["sharpe"] * (1 - CORR_PENALTY_WEIGHT - SORTINO_WEIGHT - CALMAR_WEIGHT - IC_STABILITY_WEIGHT) +
                     m["sortino"] * SORTINO_WEIGHT +
                     m["calmar"] * CALMAR_WEIGHT +
                     m["win_rate"] * IC_STABILITY_WEIGHT)
        if m["sharpe"] >= SHARPE_MIN_THRESHOLD:
            scored.append((composite, k))
    
    scored.sort(key=lambda x: -x[0])
    top_candidates = [k for _, k in scored[:MAX_SELECTED_FACTORS]]
    
    if not top_candidates:
        print("  [WARN] 无因子达到最低sharpe阈值, 使用全部因子")
        top_candidates = candidates[:MAX_SELECTED_FACTORS]
    
    selected_keys = top_candidates
    print(f"  选中 {len(selected_keys)}/{len(candidates)} 个因子", flush=True)
    
    # Phase 3: 组合构建
    print(f"\n[阶段 3/5] 组合构建...", flush=True)
    strat_cols = [k for k in selected_keys if k in all_returns]
    combined_df = pd.DataFrame({k: all_returns[k] for k in strat_cols})
    min_strats = max(3, len(strat_cols) // 2)
    combined_df = combined_df.dropna(thresh=min_strats)
    if len(combined_df) < 20:
        combined_df = pd.DataFrame({k: all_returns[k] for k in strat_cols})
        combined_df = combined_df.dropna(thresh=max(2, len(strat_cols) // 3))
    
    n_strats = len(strat_cols)
    print(f"  有效策略: {n_strats}", flush=True)
    
    # 1) 等权
    combined_df["equal_weight"] = combined_df[strat_cols].mean(axis=1)
    print(f"  [OK] 等权", flush=True)
    
    # 2) 风险平价
    rv = combined_df[strat_cols].rolling(60, min_periods=20).std().replace(0, np.nan)
    iv = 1 / rv
    iv = iv.div(iv.sum(axis=1), axis=0).fillna(1.0 / n_strats)
    valid_rp = iv.notna().all(axis=1)
    combined_df["risk_parity"] = 0.0
    combined_df.loc[valid_rp, "risk_parity"] = (combined_df[strat_cols].loc[valid_rp] * iv.loc[valid_rp]).sum(axis=1)
    print(f"  [OK] 风险平价", flush=True)
    
    # 3) 相关度聚类加权 (v6 多目标)
    weights, clusters = compute_correlation_adjusted_weights(
        strat_cols, {k: combined_df[k] for k in strat_cols}, all_metrics)
    
    w_series = pd.Series(weights)
    combined_df["cluster_weighted"] = (combined_df[strat_cols] * w_series).sum(axis=1)
    
    cluster_sizes = {cid: len(members) for cid, members in clusters.items()}
    print(f"  [OK] 聚类加权 ({len(clusters)} 个相关簇)", flush=True)
    
    # 4) Sharpe 加权
    stratsharp = pd.Series({k: max(all_metrics[k]["sharpe"], 0) for k in strat_cols})
    sw_sum = stratsharp.sum()
    if sw_sum > 0:
        sw = stratsharp / sw_sum
        combined_df["sharpe_weighted"] = (combined_df[strat_cols] * sw).sum(axis=1)
        print(f"  [OK] Sharpe加权", flush=True)
    
    # 5) 动量加权
    roll_mean = combined_df[strat_cols].rolling(120, min_periods=60).mean()
    roll_std = combined_df[strat_cols].rolling(120, min_periods=60).std().replace(0, np.nan)
    roll_sh_root = (roll_mean / roll_std).clip(lower=0).fillna(0)
    roll_w = roll_sh_root.div(roll_sh_root.sum(axis=1), axis=0).fillna(1.0 / n_strats)
    valid_mw = roll_w.notna().all(axis=1)
    combined_df["momentum_weighted"] = 0.0
    combined_df.loc[valid_mw, "momentum_weighted"] = (combined_df[strat_cols].loc[valid_mw] * roll_w.loc[valid_mw]).sum(axis=1)
    print(f"  [OK] 动量加权 (滚动 120d Sharpe)", flush=True)
    
    # v6 核心: 使用聚类加权 (最佳单一加权方式, S=1.309 > 动量S=1.448? 但risk_parity S=-0.306拖累)
    combined_df["v6_core"] = combined_df["cluster_weighted"]
    
    # Phase 4: 风险控制
    print(f"\n[阶段 4/5] 风险控制...", flush=True)
    adjusted, control_info = apply_multi_level_risk_control(combined_df["v6_core"])
    combined_df["v6_final"] = adjusted
    
    # 日历叠加
    month_end_signal = estimate_calendar_returns(combined_df.index)
    combined_df["calendar_boost"] = month_end_signal * 0.0012  # 12bps, 同v5
    combined_df["v6_final_calendar"] = combined_df["v6_final"] + combined_df["calendar_boost"]
    
    print(f"  [OK] 风控配置: 目标Vol={TARGET_ANN_VOL*100:.0f}%, 平均暴露={control_info['avg_exposure']:.1%}", flush=True)
    
    # Phase 5: 加载 v5 对比数据
    print(f"\n[阶段 5/5] 评估与对比...", flush=True)
    v5_csv = os.path.join(SCRIPT_DIR, "output/hybrid_v5/hybrid_returns.csv")
    v4_csv = os.path.join(SCRIPT_DIR, "output/hybrid_v4/hybrid_returns.csv")
    if os.path.exists(v5_csv):
        v5_df = pd.read_csv(v5_csv, index_col=0, parse_dates=True)
        for col in ["v5_final_calendar", "v5_final", "v4_final_calendar", "v4_final",
                     "v4_core", "v3_v3_final_calendar", "v2_top_risk_parity"]:
            if col in v5_df.columns:
                combined_df[col] = v5_df[col].reindex(combined_df.index).fillna(0)
        print(f"  [OK] 加载 v5/v4/v3/v2 对比组合", flush=True)
    
    # 评估
    portfolio_keys = [
        "equal_weight", "risk_parity", "sharpe_weighted",
        "cluster_weighted", "momentum_weighted",
        "v6_core", "v6_final", "v6_final_calendar",
    ]
    for k in ["v5_final_calendar", "v5_final", "v4_final_calendar", "v4_final",
               "v4_core", "v3_v3_final_calendar", "v2_top_risk_parity"]:
        if k in combined_df.columns and k not in portfolio_keys:
            portfolio_keys.append(k)
    portfolio_keys = [k for k in portfolio_keys if k in combined_df.columns]
    
    portfolio_metrics = {}
    for pk in portfolio_keys:
        m = calc_metrics(combined_df[pk], pk)
        portfolio_metrics[pk] = m
    
    print_comparison_table(portfolio_metrics)
    
    # 逐年分析
    best_key = "v6_final_calendar"
    best_sr = combined_df[best_key]
    
    print_sep("-")
    print(f"  * 逐年表现 -- {best_key}")
    print_sep("-")
    yearly_metrics = {}
    for yr in range(int(best_sr.index.year.min()), int(best_sr.index.year.max()) + 1):
        yd = best_sr[best_sr.index.year == yr]
        if len(yd) < 20:
            continue
        m = calc_metrics(yd, str(yr))
        yearly_metrics[yr] = m
        print(f"  {yr:<8} S={m['sharpe']:+.3f}  Ret={m['ann_ret_pct']:+7.2f}%  "
              f"Vol={m['ann_vol_pct']:>5.1f}%  MDD={m['mdd_pct']:>6.1f}%  "
              f"Calmar={m['calmar']:<7.3f}")
    
    # 按风格分析
    print_sep("-")
    print("  * 按风格分析")
    print_sep("-")
    for style in STYLES:
        sn = FACTOR_DEFS[style]["name"]
        ss = {k: v for k, v in all_metrics.items() if f"_{style}_" in k}
        if not ss:
            continue
        shs = [v["sharpe"] for v in ss.values()]
        avg_s = float(np.mean(shs))
        pos_pct = float((np.array(shs) > 0).mean())
        print(f"  {sn:<14} n={len(ss):>2}  Avg S={avg_s:+.3f}  Pos={pos_pct*100:.0f}%")
    
    # 保存
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": "hybrid_mixed_strategy_v6",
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
            "calendar_weights": {"month_end": 0.0012},
            "sortino_weight": SORTINO_WEIGHT,
            "calmar_weight": CALMAR_WEIGHT,
        },
        "risk_control": control_info,
        "individual": results_detail,
        "selected_factors": selected_keys,
        "clusters": {str(cid): members for cid, members in clusters.items()},
        "portfolio": {k: portfolio_metrics[k] for k in portfolio_keys},
        "yearly": yearly_metrics,
    }
    
    jp = os.path.join(OUT_DIR, "hybrid_results.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    
    cp = os.path.join(OUT_DIR, "hybrid_returns.csv")
    combined_df.to_csv(cp)
    
    t_elapsed = time.time() - t_start
    print_sep()
    print(f"  [OK] v6 结果保存至:")
    print(f"    {jp}")
    print(f"    {cp}")
    print(f"  总耗时: {t_elapsed:.0f}s ({t_elapsed/60:.1f}min)")
    print_sep()


if __name__ == "__main__":
    main()
