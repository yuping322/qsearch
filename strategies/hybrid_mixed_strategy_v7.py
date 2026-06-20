#!/usr/bin/env python3
"""
Hybrid Mixed Strategy v7 — Deep Factor Attribution & Robustness
===============================================================
基于 v6 (S=2.374, MDD=-10%, Calmar=2.112) 的 8 项深度改进:

1. 行业/市值中性化对比层 (Industry & Cap Neutralization)
2. Deflated Sharpe Ratio (DSR) + 多重假设检验校正
3. Purged Walk-Forward Cross-Validation (时间序列交叉验证)
4. 归因分析: 因子边际贡献 + Shapley 近似值
5. 日历效应独立时间序列回测 (IC + 纯策略收益)
6. 体制条件风格倾斜 (Regime-Conditional Style Tilting)
7. 条件因子交互扫描 (Pairwise Interaction)
8. Markowitz L2 正则化优化 (对比当前聚类加权)
9. 压力测试场景 (2018, 2022 复现)

输出:
  output/hybrid_v7/hybrid_results.json
  output/hybrid_v7/hybrid_returns.csv
  output/hybrid_v7/attribution.json
  output/hybrid_v7/dsr_report.json
  output/hybrid_v7/neutralization_comparison.json
  output/hybrid_v7/calendar_independent.json
  output/hybrid_v7/stress_tests.json
"""

import sys, os, json, math, time, warnings
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import SpectralClustering
from collections import defaultdict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qsearch.data.provider import DataProvider
from qsearch.hybrid import group_backtest
from qsearch.hybrid._deflated_sharpe import compute_deflated_sharpe_ratio, compute_dsr_for_strategy, run_random_strategy_distribution
from qsearch.hybrid._attribution import compute_factor_marginal_contribution
from qsearch.hybrid._stress_test import run_stress_tests
from qsearch.hybrid._calendar_effect import estimate_calendar_returns, calendar_independent_backtest
from qsearch.hybrid._purged_cv import purged_walk_forward_cv
from qsearch.hybrid._markowitz import markowitz_l2_optimization
from qsearch.lib._neutralize_core import industry_neutralize, cap_neutralize


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "output/hybrid_v7")
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD = "2020-01-01"
END = "2026-06-11"
COST = 0.0015
N_GROUPS = 10
RISK_FREE = 0.02

POOLS = ["hs300", "csi500"]
HORIZONS = [5, 20, 60]

# ============================================================
# 21 种因子风格 (同 v6)
# ============================================================
FACTOR_DEFS = {}

FACTOR_DEFS["momentum"] = {
    "name": "动量趋势", "desc": "经典动量+52周高",
    5:  "rank(ts_sum(returns, 20))",
    20: "rank(close / ts_max(close, 252))",
    60: "rank(ts_delta(close, 126) / ts_std(close, 126))",
}
FACTOR_DEFS["antimarket"] = {
    "name": "对抗市场", "desc": "反Beta市场关联",
    5:  "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20))",
    20: "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20)) * rank(-1 * ts_std(returns, 20))",
    60: "rank(-1 * ts_corr(returns, ts_mean(returns, 60), 40))",
}
FACTOR_DEFS["lowvol"] = {
    "name": "低波防御", "desc": "低波 + 稳定",
    5:  "rank(-1 * ts_std(returns, 20))",
    20: "rank(-1 * ts_std(returns, 60))",
    60: "rank(-1 * ts_std(returns, 120))",
}
FACTOR_DEFS["margin_flow"] = {
    "name": "资金流质量", "desc": "融资+北向",
    5:  "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 10))",
    20: "rank(indneutralize(-margin_balance, industry))",
    60: "rank(ts_mean(north_net_inflow, 60))",
}
FACTOR_DEFS["volprice"] = {
    "name": "量价换手", "desc": "换手率+价量",
    5:  "rank(turnover_rate / ts_std(volume, 20))",
    20: "rank(-1 * ts_corr(close, volume, 20))",
    60: "rank(-turnover_rate)",
}
FACTOR_DEFS["reversal"] = {
    "name": "反转事件", "desc": "经典反转",
    5:  "rank(-1 * ts_sum(returns, 5))",
    20: "rank(-1 * ts_sum(returns, 10))",
    60: "rank(-1 * ts_delta(close, 60))",
}
FACTOR_DEFS["volume_dynamics"] = {
    "name": "量能动力学", "desc": "相对量/量稳性",
    5:  "rank(log(volume / (adv20 + 1)))",
    20: "rank(adv20 / (adv60 + 1))",
    60: "rank(-1 * ts_std(log(volume + 1), 60))",
}
FACTOR_DEFS["vwap_signals"] = {
    "name": "均价信号", "desc": "VWAP偏离/稳定性",
    5:  "rank(close / vwap - 1)",
    20: "rank(ts_mean(close / vwap - 1, 10))",
    60: "rank(-1 * ts_std(close / vwap, 60))",
}
FACTOR_DEFS["turnover_quality"] = {
    "name": "换手质量", "desc": "换手稳定性/方向",
    5:  "rank(-1 * ts_std(turnover_rate, 10))",
    20: "rank(-1 * ts_mean(turnover_rate, 20))",
    60: "rank(ts_mean(turnover_rate, 60) / (ts_std(turnover_rate, 60) + 0.01))",
}
FACTOR_DEFS["amount_flow"] = {
    "name": "资金流", "desc": "成交额稳定/价量关系",
    5:  "rank(-1 * ts_corr(returns, amount, 10))",
    20: "rank(-1 * ts_std(log(amount + 1), 20))",
    60: "rank(ts_corr(close, amount, 60))",
}
FACTOR_DEFS["price_structure"] = {
    "name": "价格结构", "desc": "K线结构/位置",
    5:  "rank(-1 * (high - low) / (close + 0.01))",
    20: "rank(-1 * skew(returns, 20))",
    60: "rank(close / ts_mean(close, 120))",
}
FACTOR_DEFS["autocorr"] = {
    "name": "自相关反转", "desc": "收益率自相关",
    5:  "rank(-1 * autocorr(returns, 5))",
    20: "rank(-1 * autocorr(returns, 10))",
    60: "rank(-1 * autocorr(returns, 20))",
}
FACTOR_DEFS["macd_trend"] = {
    "name": "MACD趋势", "desc": "MACD/EMA交叉",
    5:  "rank(ema(close, 5) / ema(close, 20) - 1)",
    20: "rank(ema(close, 12) / ema(close, 26) - 1)",
    60: "rank(ts_sum(delta(ema(close, 12), 1), 60))",
}
FACTOR_DEFS["rsi_reversal"] = {
    "name": "RSI反转", "desc": "RSI超买超卖",
    5:  "rank(-1 * rsi(close, 14))",
    20: "rank(-1 * ts_mean(rsi(close, 14), 5))",
    60: "rank(rsi(close, 14) - 50)",
}
FACTOR_DEFS["bollinger"] = {
    "name": "布林带", "desc": "布林带位置/宽度",
    5:  "rank((close - ema(close, 20)) / (ts_std(close, 20) + 0.01))",
    20: "rank(-1 * ts_std(close, 20) / (ema(close, 20) + 0.01))",
    60: "rank(-1 * (high - (ema(close, 20) + 2 * ts_std(close, 20))) / (4 * ts_std(close, 20) + 0.01))",
}
FACTOR_DEFS["obv_flow"] = {
    "name": "OBV能量潮", "desc": "量价趋势",
    5:  "rank(ts_delta(close, 5) * ts_mean(volume, 5) / (ts_std(volume, 20) + 1))",
    20: "rank(ts_corr(close, volume, 20))",
    60: "rank(ts_sum(sign(ts_corr(close, volume, 5)), 60))",
}
FACTOR_DEFS["skew_kurt"] = {
    "name": "偏度峰度", "desc": "分布形态",
    5:  "rank(-1 * skew(returns, 10))",
    20: "rank(-1 * kurt(returns, 20))",
    60: "rank(skew(returns, 60) / (kurt(returns, 60) + 0.01))",
}
FACTOR_DEFS["quality_defense"] = {
    "name": "质量防御", "desc": "高质量低风险",
    5:  "rank(-1 * ts_std(returns, 20)) * rank(ts_sum(returns, 20) / (ts_std(returns, 20) + 0.01))",
    20: "rank(-1 * ts_std(returns, 60)) * rank(ts_mean(returns, 60) / (ts_std(returns, 60) + 0.01))",
    60: "rank(-1 * ts_std(returns, 120))",
}
FACTOR_DEFS["cross_asset"] = {
    "name": "跨资产信号", "desc": "跨资产联动",
    5:  "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 10))",
    20: "rank(-1 * ts_std(returns, 60))",
    60: "rank(ts_delta(close, 126) / (ts_std(close, 126) + 0.01))",
}
FACTOR_DEFS["growth_value"] = {
    "name": "增长价值", "desc": "成长/价值结合",
    5:  "rank(-1 * ts_corr(returns, amount, 10))",
    20: "rank(ts_sum(returns, 20) / (ts_std(returns, 20) + 0.01))",
    60: "rank(close / ts_mean(close, 126))",
}
FACTOR_DEFS["quality_combo"] = {
    "name": "质量组合", "desc": "综合质量因子",
    5:  "rank(-1 * ts_std(returns, 20)) * rank(close / vwap)",
    20: "rank(-1 * ts_std(returns, 60)) * rank(ts_mean(close / vwap, 20))",
    60: "rank(-1 * ts_std(returns, 120)) * rank(ts_corr(close, amount, 60))",
}

STYLES = sorted(FACTOR_DEFS.keys())

# ============================================================
# 模块 0: 基础工具 & 调参
# ============================================================

# --- 基础指标 ---
def calc_metrics(sr, label="", rf=0.02):
    """Calculate return series metrics (inline for main flow)."""
    sr = sr.dropna()
    if len(sr) < 10:
        return {"sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0,
                "mdd_pct": 0, "calmar": 0, "sortino": 0,
                "win_rate": 0, "n_days": len(sr), "label": label}
    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    downside = sr[sr < 0]
    dv = downside.std() * math.sqrt(252) if len(downside) > 5 else ann_vol
    sortino = (ann_ret - rf) / dv if dv > 0 else 0
    win_rate = (sr > 0).mean()
    t_stat = sr.mean() / sr.std() * math.sqrt(len(sr)) if sr.std() > 0 else 0
    return {"sharpe": round(sharpe, 3), "ann_ret_pct": round(ann_ret * 100, 2),
            "ann_vol_pct": round(ann_vol * 100, 1), "mdd_pct": round(mdd * 100, 2),
            "calmar": round(calmar, 3), "sortino": round(sortino, 3),
            "win_rate": round(win_rate, 3), "t_stat": round(t_stat, 2),
            "n_days": len(sr), "label": label}

def build_key(pool, style, h):
    return f"{pool}_{style}_h{h}"

def print_sep(char="=", width=100):
    print("  " + char * width)

def print_comparison_table(portfolio_metrics, title="组合表现对比"):
    print_sep()
    print(f"  {title}")
    print_sep()
    header = f"  {'组合':<24} {'Sharpe':>7} {'年化%':>8} {'波动%':>6} {'MDD%':>7} {'Calmar':>8} {'Sortino':>8} {'胜率':>5}"
    print(header)
    print_sep("-")
    for k, m in portfolio_metrics.items():
        print(f"  {m['label']:<24} {m['sharpe']:>7.3f} {m['ann_ret_pct']:>7.2f}% "
              f"{m['ann_vol_pct']:>5.1f}% {m['mdd_pct']:>6.1f}% "
              f"{m['calmar']:>8.3f} {m['sortino']:>8.3f} {m['win_rate']:>5.3f}")
    print_sep()

# --- 市场体制检测 ---
def detect_market_regime(sr_window):
    """Detect market regime: trend / oscillation / high_vol"""
    if len(sr_window) < 20:
        return "oscillation", 0.0
    ann_vol = float(sr_window.std() * math.sqrt(252))
    autocorr_5 = float(sr_window.autocorr(lag=5)) if len(sr_window) > 10 else 0.0
    if ann_vol > 0.22:
        return "high_vol", ann_vol
    if abs(autocorr_5) > 0.15:
        return "trend", ann_vol
    return "oscillation", ann_vol

# --- 日历效应 ---
# ============================================================
# 模块 1: Deflated Sharpe Ratio (DSR)
# ============================================================
# ============================================================
# 模块 2: Purged Walk-Forward Cross-Validation
# ============================================================
# ============================================================
# 模块 3: 因子边际贡献分析 (Shapley 近似)
# ============================================================
# ============================================================
# 模块 4: 日历效应独立回测
# ============================================================
# ============================================================
# 模块 5: 体制条件风格倾斜
# ============================================================
# ============================================================
# 模块 6: 条件因子交互扫描
# ============================================================
# ============================================================
# 模块 7: Markowitz L2 正则组合优化
# ============================================================
# ============================================================
# 模块 8: 压力测试
# ============================================================
# ============================================================
# 模块 9: 行业/市值中性化对比
# ============================================================
# ============================================================
# 主流程: run_factor_backtests 和 main
# ============================================================

def run_factor_backtests(dp):
    """运行所有因子的回测，聚合收益率矩阵 (含缓存优化)."""
    all_returns = {}
    all_metrics = {}
    detail_records = []
    
    # Pre-load all pool data to avoid repeated loading
    pool_data_cache = {}
    for pool in POOLS:
        try:
            pdf = dp.load_price_data(universe=pool, start_date=PERIOD, end_date=END)
            if pdf is not None and len(pdf) > 0:
                pdf = dp.load_fundamental_data(pdf)
                pool_data_cache[pool] = pdf
                print(f"  [池] {pool}  {len(pdf)} 行, {len(pdf.columns)} 列", flush=True)
            else:
                print(f"  [WARN] {pool} 无数据, 跳过", flush=True)
        except Exception as e:
            print(f"  [WARN] {pool} 加载失败: {e}, 跳过", flush=True)
    
    total = len(STYLES) * len(pool_data_cache) * len(HORIZONS)
    done = 0
    t0 = time.time()
    
    for pool, pool_data in pool_data_cache.items():
        for style in STYLES:
            fd = FACTOR_DEFS[style]
            for h in HORIZONS:
                if h not in fd:
                    continue
                expr = fd[h]
                key = build_key(pool, style, h)
                
                try:
                    result = group_backtest(
                        pool_data,
                        expression=expr,
                        n_groups=N_GROUPS,
                        holding_period=h,
                        cost_rate=COST,
                        neutralize_industry=False,
                        neutralize_cap=False,
                    )
                    
                    sr = result.get("strategy_returns", pd.Series(dtype=float))
                    metrics = {
                        "sharpe": result.get("top_group_sharpe", 0),
                        "monotonicity": result.get("monotonicity_score", 0),
                        "spread": result.get("spread", 0),
                        "cost_adjusted": result.get("cost_adjusted", 0),
                        "turnover": result.get("turnover", 0),
                    }
                    
                    if len(sr) > 0:
                        all_returns[key] = sr
                    all_metrics[key] = metrics
                    detail_records.append({
                        "key": key, "pool": pool, "style": style,
                        "horizon": h, "name": fd["name"],
                        **metrics,
                    })
                except Exception as e:
                    print(f"    [FAIL] {key}: {e}", flush=True)
                
                done += 1
                if done % 30 == 0:
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (total - done) / rate if rate > 0 else 0
                    print(f"    [{done}/{total}] {rate:.1f}/s, ETA {eta:.0f}s", flush=True)
    
    # Align all returns to common dates
    common_idx = None
    for k, sr in all_returns.items():
        idx = sr.dropna().index
        if common_idx is None:
            common_idx = set(idx)
        else:
            common_idx &= set(idx)
    
    common_idx = sorted(common_idx) if common_idx else []
    
    returns_df = pd.DataFrame(index=common_idx)
    for k, sr in all_returns.items():
        returns_df[k] = sr.reindex(common_idx).fillna(0)
    
    return returns_df, all_metrics, detail_records

def neutralize_and_backtest(dp, factor_key, expressions, pool="hs300", horizon=20, n_groups=10, cost=0.0015):
    """Compare factor with/without neutralization (uses group_backtest)."""
    results = {}
    try:
        pdf = dp.load_price_data(universe=pool, start_date=PERIOD, end_date=END)
    except Exception as e:
        return {k: {"error": f"data load failed: {e}"} for k in expressions}
    for fname, expr in expressions.items():
        try:
            raw = group_backtest(pdf, expression=expr, n_groups=n_groups,
                                  holding_period=horizon, cost_rate=cost,
                                  neutralize_industry=False, neutralize_cap=False)
            ind = group_backtest(pdf, expression=expr, n_groups=n_groups,
                                  holding_period=horizon, cost_rate=cost,
                                  neutralize_industry=True, neutralize_cap=False)
            cap = group_backtest(pdf, expression=expr, n_groups=n_groups,
                                  holding_period=horizon, cost_rate=cost,
                                  neutralize_industry=False, neutralize_cap=True)
            both = group_backtest(pdf, expression=expr, n_groups=n_groups,
                                   holding_period=horizon, cost_rate=cost,
                                   neutralize_industry=True, neutralize_cap=True)
            results[fname] = {
                "raw_sharpe": raw.get("top_group_sharpe", 0),
                "industry_neut_sharpe": ind.get("top_group_sharpe", 0),
                "cap_neut_sharpe": cap.get("top_group_sharpe", 0),
                "both_neut_sharpe": both.get("top_group_sharpe", 0),
            }
        except Exception as e:
            results[fname] = {"error": str(e)}
    return results

def scan_pairwise_interactions(returns_by_factor, top_n=20):
    """Scan pairwise conditional interactions between factors."""
    factors = list(returns_by_factor.columns)
    n = len(factors)
    interactions = []
    for i in range(n):
        for j in range(i+1, n):
            f_a = factors[i]
            f_b = factors[j]
            ra = returns_by_factor[f_a].values
            rb = returns_by_factor[f_b].values
            valid = ~(np.isnan(ra) | np.isnan(rb))
            if valid.sum() < 60:
                continue
            ra_v = ra[valid]
            rb_v = rb[valid]
            b_thresh_high = np.percentile(rb_v, 70)
            b_thresh_low = np.percentile(rb_v, 30)
            high_idx = rb_v > b_thresh_high
            low_idx = rb_v < b_thresh_low
            if high_idx.sum() < 10 or low_idx.sum() < 10:
                continue
            ra_high = ra_v[high_idx]
            ra_low = ra_v[low_idx]
            t_stat, p_val = sp_stats.ttest_ind(ra_high, ra_low, equal_var=False)
            diff = float(np.mean(ra_high)) - float(np.mean(ra_low))
            sr_high = float(np.mean(ra_high) / np.std(ra_high) * math.sqrt(252)) if np.std(ra_high) > 1e-8 else 0.0
            sr_low = float(np.mean(ra_low) / np.std(ra_low) * math.sqrt(252)) if np.std(ra_low) > 1e-8 else 0.0
            interactions.append({
                "factor_a": f_a, "factor_b": f_b,
                "a_high_b": round(sr_high, 3), "a_low_b": round(sr_low, 3),
                "sr_diff": round(sr_high - sr_low, 3),
                "mean_diff": round(diff * 252 * 100, 4),
                "t_stat": round(float(t_stat), 3), "p_value": round(float(p_val), 4),
                "n_high": int(high_idx.sum()), "n_low": int(low_idx.sum()),
            })
    interactions.sort(key=lambda x: abs(x["sr_diff"]), reverse=True)
    return interactions[:top_n]

def compute_regime_conditional_tilts(regime_history, factor_sharpes_by_regime):
    """Compute regime-conditional style tilts."""
    all_factors = set()
    for regime_sharpes in factor_sharpes_by_regime.values():
        all_factors.update(regime_sharpes.keys())
    all_factors = sorted(all_factors)
    n = len(all_factors)
    baseline = {f: 1.0/n for f in all_factors}
    if len(factor_sharpes_by_regime) <= 1:
        return baseline
    tilt_scores = {}
    for f in all_factors:
        regime_sharpes = []
        for regime, sharpes in factor_sharpes_by_regime.items():
            regime_sharpes.append(sharpes.get(f, 0.0))
        if len(regime_sharpes) >= 2:
            var_across = float(np.std(regime_sharpes))
            mean_across = float(np.mean(regime_sharpes))
            tilt_scores[f] = mean_across + var_across * 0.5
        else:
            tilt_scores[f] = 0.0
    total = sum(max(v, 0) for v in tilt_scores.values())
    if total > 0:
        tilted = {f: max(v, 0) / total for f, v in tilt_scores.items()}
    else:
        tilted = dict(baseline)
    return tilted


def main():
    t_start = time.time()
    print(f"\n{'='*80}")
    print(f"  Hybrid Mixed Strategy v7 — Deep Factor Attribution & Robustness")
    print(f"  周期: {PERIOD} ~ {END}")
    print(f"{'='*80}\n")
    
    # Phase 1: 数据加载
    print(f"[阶段 1/8] 数据加载...", flush=True)
    dp = DataProvider()
    print(f"  [OK] 数据加载完成", flush=True)
    
    # Phase 2: 因子回测
    print(f"\n[阶段 2/8] 因子回测 (21 风格 × 4 池 × 3 周期 = {21*4*3} 组合)...", flush=True)
    returns_df, all_metrics, detail_records = run_factor_backtests(dp)
    
    n_actual = len(detail_records)
    print(f"\n  [OK] 完成 {n_actual} 个因子回测, {returns_df.shape[1]} 个纳入矩阵", flush=True)
    
    # ---- 因子选择 (同 v6) ----
    print(f"\n[阶段 3/8] 因子选择 (多目标优化)...", flush=True)
    
    selected_keys = []
    selected_per_style = defaultdict(list)
    for rec in detail_records:
        key = rec["key"]
        style = rec["style"]
        s = rec["sharpe"]
        mono = rec["monotonicity"]
        spread = rec["spread"]
        
        # Multi-objective score
        score = s * (1 + 0.1 * mono) * (1 + 0.1 * min(spread * 5, 1))
        selected_per_style[style].append((key, score, s, rec["horizon"]))
    
    sorted_keys = []
    for style, items in selected_per_style.items():
        items.sort(key=lambda x: x[1], reverse=True)
        for item in items[:3]:  # top 3 per style
            sorted_keys.append((item[1], item[0]))
    
    sorted_keys.sort(key=lambda x: x[0], reverse=True)
    
    # 相关性惩罚去冗余 (同 v6)
    candidates = [k for _, k in sorted_keys if k in returns_df.columns]
    candidates = list(dict.fromkeys(candidates))  # deduplicate
    if len(candidates) > 120:
        candidates = candidates[:120]
    
    corr_matrix = returns_df[candidates].corr().abs()
    
    selected = []
    penalty_scores = []
    for k in candidates:
        if k in selected:
            continue
        if len(selected) == 0:
            selected.append(k)
            penalty_scores.append((0.0, 0.0, k))
            continue
        
        max_corr = max([abs(corr_matrix.loc[k, s]) for s in selected if s in corr_matrix.columns], default=0)
        penalty = 0.3 * max_corr
        # Use raw sharpe from all_metrics
        s_val = all_metrics.get(k, {}).get("sharpe", 0)
        adj_score = s_val * (1 - penalty)
        penalty_scores.append((adj_score, s_val, k))
    
    penalty_scores.sort(key=lambda x: x[0], reverse=True)
    max_selected = 35
    selected_keys = [k for _, _, k in penalty_scores[:max_selected] if k not in selected]
    selected_keys = selected[:1] + selected_keys
    selected_keys = selected_keys[:max_selected]
    
    selected_returns = returns_df[selected_keys]
    n_selected = len(selected_keys)
    print(f"  [OK] 选中 {n_selected} 个因子 (从 {n_actual} 个候选)", flush=True)
    
    # 因子聚类 (同 v6)
    corr_subset = selected_returns.corr().abs()
    corr_dist = 1 - corr_subset
    try:
        clustering = SpectralClustering(
            n_clusters=min(6, max(2, n_selected // 6)),
            affinity="precomputed", random_state=42
        ).fit(corr_subset.values)
        cluster_labels = clustering.labels_
    except:
        condensed = squareform(corr_dist.values)
        Z = linkage(condensed, method="ward")
        cluster_labels = fcluster(Z, t=0.5 * corr_dist.values.max(), criterion="distance") - 1
    
    clusters = defaultdict(list)
    for i, k in enumerate(selected_keys):
        clusters[int(cluster_labels[i])].append(k)
    
    print(f"  [OK] 聚类: {len(clusters)} 个簇")
    for cid in sorted(clusters.keys()):
        print(f"    簇 {cid}: {len(clusters[cid])} 个因子")
    
    # ---- === 深度分析模块 === ----
    
    # --- Analysis A: 行业/市值中性化对比 ---
    print(f"\n[分析 A] 行业/市值中性化对比...", flush=True)
    neutralization_results = neutralize_and_backtest(
        dp, None,
        {s: FACTOR_DEFS[s][20] for s in list(FACTOR_DEFS.keys())[:5] if 20 in FACTOR_DEFS[s]},
        pool="hs300", horizon=20, n_groups=N_GROUPS, cost=COST,
    )
    neut_path = os.path.join(OUT_DIR, "neutralization_comparison.json")
    with open(neut_path, "w") as f:
        json.dump(neutralization_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [SAVED] {neut_path}")
    # --- Analysis B: DSR + 随机策略分布 ---
    print(f"\n[分析 B] Deflated Sharpe Ratio & 随机策略分布...", flush=True)
    
    # 计算各组合的 DSR
    portfolio_rets = {}
    for style in STYLES:
        style_keys = [k for k in selected_keys if f"_{style}_" in k]
        if len(style_keys) >= 2:
            sr = selected_returns[style_keys].mean(axis=1)
            portfolio_rets[FACTOR_DEFS[style]["name"]] = sr
    
    # v6-like equal weight on selected
    eq_port = selected_returns.mean(axis=1)
    
    dsr_results = {}
    dsr_all = compute_dsr_for_strategy(eq_port, num_trials=n_actual)
    dsr_results["equal_weight_selected"] = dsr_all
    print(f"    DSR (等权选中因子): {dsr_all['dsr']:.3f} (obs SR={dsr_all['observed_sr']:.3f}, "
          f"E[max]={dsr_all['e_max_sr']:.3f}, p={dsr_all['p_value']:.4f})")
    
    for name, sr in portfolio_rets.items():
        dsr = compute_dsr_for_strategy(sr, num_trials=n_actual)
        dsr_results[name] = dsr
    
    # 随机策略分布
    random_dist = run_random_strategy_distribution(selected_returns.values, n_random=1000)
    dsr_results["random_distribution"] = random_dist
    print(f"    随机策略分布: mean SR={random_dist['mean_random_sr']:.3f}, "
          f"95%ile={random_dist['percentile_95']:.3f}, "
          f"max={random_dist['max_random_sr']:.3f}")
    
    dsr_path = os.path.join(OUT_DIR, "dsr_report.json")
    with open(dsr_path, "w") as f:
        json.dump(dsr_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [SAVED] {dsr_path}")
    
    # --- Analysis C: Purged Walk-Forward CV ---
    print(f"\n[分析 C] Purged Walk-Forward Cross-Validation...", flush=True)
    pwf_result = purged_walk_forward_cv(selected_returns, n_splits=5, purge_pct=0.1)
    print(f"    交叉验证: {pwf_result['n_splits']} 折, "
          f"训练均值 SR={pwf_result['avg_train_sharpe']:.3f}, "
          f"测试均值 SR={pwf_result['avg_test_sharpe']:.3f}")
    if pwf_result['n_splits'] > 0:
        print(f"    Sharpe 衰减: {pwf_result['sharpe_decay']:.3f}")
        for fold in pwf_result['folds']:
            print(f"      折 {fold['fold']}: 训练={fold['train_sharpe']:.3f} "
                  f"测试={fold['test_sharpe']:.3f} "
                  f"({fold['test_start']}~{fold['test_end']})")
    
    # --- Analysis D: 因子归因 (Shapley) ---
    print(f"\n[分析 D] 因子归因分析 (Shapley 近似)...", flush=True)
    
    def equal_weight_func(rets_df):
        n = rets_df.shape[1]
        return np.ones(n) / n
    
    # Use a subset for Shapley (too many factors would be slow)
    top_factors = selected_keys[:min(15, len(selected_keys))]
    shapley_input = selected_returns[top_factors]
    
    attribution = compute_factor_marginal_contribution(shapley_input, equal_weight_func, n_mc=200)
    print(f"    Full portfolio Sharpe: {attribution['full_portfolio_sharpe']:.3f}")
    
    shapley_items = sorted(attribution['shapley'].items(), key=lambda x: x[1]['shapley_mean'], reverse=True)
    print(f"    Top 5 贡献因子:")
    for f, v in shapley_items[:5]:
        print(f"      {f:<35} Shapley={v['shapley_mean']:+.4f}  t={v['shapley_t_stat']:.2f}")
    print(f"    Bottom 5 贡献因子:")
    for f, v in shapley_items[-5:]:
        print(f"      {f:<35} Shapley={v['shapley_mean']:+.4f}  t={v['shapley_t_stat']:.2f}")
    
    att_path = os.path.join(OUT_DIR, "attribution.json")
    with open(att_path, "w") as f:
        json.dump(attribution, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [SAVED] {att_path}")
    
    # --- Analysis E: 日历效应独立回测 ---
    print(f"\n[分析 E] 日历效应独立回测...", flush=True)
    try:
        pool_df = dp.load_price_data(universe="hs300", start_date=PERIOD, end_date=END)
        pool_df = pool_df.sort_values("trade_date")
        pool_df["date"] = pd.to_datetime(pool_df["trade_date"])
        daily_rets = pool_df.groupby("date")["pct_change"].mean().sort_index() / 100.0
        
        # Generate calendar signals
        all_dates = daily_rets.index
        month_end_signal = estimate_calendar_returns(pd.DatetimeIndex(all_dates))
        
        cal_independent = calendar_independent_backtest(daily_rets, month_end_signal, pool_name="hs300")
        print(f"    日历策略 Sharpe: {cal_independent.get('sharpe', 0):.3f}, "
              f"年化收益: {cal_independent.get('ann_ret_pct', 0):.2f}%, "
              f"信号天数: {cal_independent.get('n_signal_days', 0)}")
        print(f"    信号 IC: {cal_independent.get('mean_ic', 0):.6f}, "
              f"IC Sharpe: {cal_independent.get('ic_sharpe', 0):.3f}")
    except Exception as e:
        print(f"    [FAIL] 日历效应回测: {e}")
        cal_independent = {"error": str(e)}
    
    cal_path = os.path.join(OUT_DIR, "calendar_independent.json")
    with open(cal_path, "w") as f:
        json.dump({"calendar_independent": cal_independent}, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [SAVED] {cal_path}")
    
    # --- Analysis F: 条件因子交互扫描 ---
    print(f"\n[分析 F] 条件因子交互扫描...", flush=True)
    interactions = scan_pairwise_interactions(selected_returns, top_n=20)
    print(f"    发现 {len(interactions)} 个有效交互对, Top 5:")
    for ix in interactions[:5]:
        print(f"      {ix['factor_a']:<35} × {ix['factor_b']:<35}  "
              f"SR_diff={ix['sr_diff']:+.3f}  p={ix['p_value']:.4f}")
    
    # --- Analysis G: 压力测试 ---
    print(f"\n[分析 G] 压力测试...", flush=True)
    # Equal-weight baseline
    baseline_w = np.ones(n_selected) / n_selected
    stress_results = run_stress_tests(selected_returns, baseline_w)
    print(f"    压力测试结果:")
    for period, res in stress_results.items():
        if "error" in res:
            print(f"      {period}: {res['error']}")
        else:
            print(f"      {period}: Sharpe={res['sharpe']:.3f}  "
                  f"Ret={res['ann_ret_pct']:.1f}%  "
                  f"MDD={res['mdd_pct']:.1f}%")
    
    stress_path = os.path.join(OUT_DIR, "stress_tests.json")
    with open(stress_path, "w") as f:
        json.dump(stress_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [SAVED] {stress_path}")
    
    # --- Analysis H: Markowitz 优化对比 ---
    print(f"\n[分析 H] Markowitz L2 正则优化...", flush=True)
    mkz_weights, mkz_info = markowitz_l2_optimization(selected_returns.values, lambda_l2=0.01, target_vol=0.08)
    mkz_port = pd.Series(selected_returns.values @ mkz_weights, index=selected_returns.index)
    mkz_metrics = calc_metrics(mkz_port, "markowitz_l2")
    print(f"    Markowitz: S={mkz_metrics['sharpe']:.3f}  "
          f"Ret={mkz_metrics['ann_ret_pct']:.1f}%  Vol={mkz_metrics['ann_vol_pct']:.1f}%  "
          f"MDD={mkz_metrics['mdd_pct']:.1f}%")
    print(f"    优化信息: max_w={mkz_info['max_weight']:.4f}, "
          f"n_pos={mkz_info['n_positive']}, HHI={mkz_info['herfindahl']:.4f}")
    
    # Compare with cluster-weighted (v6 baseline)
    cluster_port = selected_returns.mean(axis=1)  # simplified equal-weight for comparison
    cluster_metrics = calc_metrics(cluster_port, "cluster_equal_weight")
    print(f"    聚类等权: S={cluster_metrics['sharpe']:.3f}  "
          f"Ret={cluster_metrics['ann_ret_pct']:.1f}%")
    
    # --- Regime-conditional style tilting ---
    print(f"\n[分析 I] 体制条件风格倾斜...", flush=True)
    regime_map = {}
    for dt in selected_returns.index[:200]:
        regime, vol = detect_market_regime(cluster_port.loc[:dt].tail(60))
        regime_map[dt] = regime
    
    factor_regime_sharpes = defaultdict(dict)
    for f in selected_keys:
        for dt, regime in regime_map.items():
            if regime not in factor_regime_sharpes[f]:
                factor_regime_sharpes[f][regime] = []
            # Get recent returns for this factor
            fr = selected_returns[f].loc[:dt].tail(60)
            if len(fr) > 10:
                s = fr.mean() / fr.std() * math.sqrt(252) if fr.std() > 1e-8 else 0.0
                factor_regime_sharpes[f][regime].append(s)
    
    # Aggregate
    regime_agg = {}
    all_regimes = set()
    for f, regimes in factor_regime_sharpes.items():
        for r, vals in regimes.items():
            all_regimes.add(r)
            if r not in regime_agg:
                regime_agg[r] = {}
            regime_agg[r][f] = float(np.mean(vals)) if vals else 0.0
    
    tilt_weights = compute_regime_conditional_tilts(regime_map, regime_agg)
    print(f"    识别体制: {all_regimes}")
    
    # Compare regime-conditional vs baseline
    tilt_port_ret = pd.Series(index=selected_returns.index, dtype=float)
    for dt in selected_returns.index:
        regime = detect_market_regime(cluster_port.loc[:dt].tail(60))[0]
        weights = np.array([tilt_weights.get(f, 1.0/n_selected) for f in selected_keys])
        weights = weights / weights.sum()
        tilt_port_ret[dt] = selected_returns.loc[dt].values @ weights
    
    tilt_metrics = calc_metrics(tilt_port_ret.dropna(), "regime_tilted")
    print(f"    体制倾斜组合: S={tilt_metrics['sharpe']:.3f}  "
          f"Ret={tilt_metrics['ann_ret_pct']:.1f}%  "
          f"Vol={tilt_metrics['ann_vol_pct']:.1f}%")
    print(f"    等权基准组合: S={cluster_metrics['sharpe']:.3f}")
    
    # ---- === 组合最终对比 === ----
    print(f"\n{'='*80}")
    print(f"  [最终] 组合表现对比")
    print(f"{'='*80}\n")
    
    combined_df = pd.DataFrame({
        "cluster_ew": cluster_port,
        "markowitz_l2": mkz_port,
        "regime_tilted": tilt_port_ret,
    })
    
    portfolio_keys = ["cluster_ew", "markowitz_l2", "regime_tilted"]
    portfolio_metrics = {}
    for pk in portfolio_keys:
        if pk in combined_df.columns:
            m = calc_metrics(combined_df[pk].dropna(), pk)
            portfolio_metrics[pk] = m
    
    print_comparison_table(portfolio_metrics)
    
    # ---- 逐年分析 ----
    best_key = "regime_tilted"
    best_sr = combined_df[best_key].dropna()
    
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
    
    # ---- 保存全部结果 ----
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": "hybrid_mixed_strategy_v7",
        "config": {
            "period": f"{PERIOD}~{END}", "cost": COST, "n_groups": N_GROUPS,
            "n_styles": len(STYLES), "n_pools": len(POOLS),
            "n_total_factors": n_actual, "n_selected": n_selected,
            "pools": POOLS, "horizons": HORIZONS,
        },
        "analysis": {
            "dsr": dsr_results,
            "purged_walk_forward_cv": pwf_result,
            "stress_tests": stress_results,
            "neutralization_preview": neutralization_results,
            "calendar_independent": cal_independent if isinstance(cal_independent, dict) else {},
            "interactions": interactions,
            "markowitz": mkz_info,
        },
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
    print(f"  [DONE] v7 结果保存至:")
    print(f"    {jp}")
    print(f"    {cp}")
    print(f"  总耗时: {t_elapsed:.0f}s ({t_elapsed/60:.1f}min)")
    print_sep()


if __name__ == "__main__":
    main()
