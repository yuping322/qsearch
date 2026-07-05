#!/usr/bin/env python3
"""
Daily Factor Improvement Detector — 每日检测哪些因子正在变好
支持多股票池和多前瞻收益周期

核心理念:
  不只看IC绝对值高低，而是跟踪IC的时间序列趋势，发现"最近正在变好"的因子。
  通过多窗口(5/10/20/60日)的IC趋势、速度、加速度、恢复信号，快速捕捉因子改善。

数据源:
  - FACTOR_SIGNALS_CSI500.parquet (46因子每日截面信号, CSI500)
  - csi500/hs300/csi1000_all9_factors_5y.parquet (9+因子, 多池)
  - fwd_ret_1d.parquet (前向1日收益, 默认)
  - fwd_ret_5d.parquet (前向5日收益, --horizon 5)

输出:
  - output/daily_improvement/latest_report.json (结构化报告)
  - output/daily_improvement/latest_report.txt (终端友好报告)
  - output/daily_improvement/latest_chart.txt (ASCII趋势图)
  - output/daily_improvement/history/ (历史快照)

用法:
  python factor/daily_improvement_detector.py
  python factor/daily_improvement_detector.py --days 60    # 只看最近60天
  python factor/daily_improvement_detector.py --top-k 15   # Top 15
  python factor/daily_improvement_detector.py --pool hs300 # HS300池
  python factor/daily_improvement_detector.py --pool all   # 多池对比
  python factor/daily_improvement_detector.py --horizon 5  # 5日前瞻IC
"""

import json
import os
import sys
import argparse
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, linregress

warnings.filterwarnings("ignore")

# ── 路径 ───────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT_DIR = ROOT / "output" / "daily_improvement"
HISTORY_DIR = OUT_DIR / "history"

# ── 数据路径 ──────────────────────────────────────────────
RELEASES_DATA = BASE / "releases" / "v4_20260621_最优因子组合与策略发布" / "daily_data"
FWD_RET_1D = ROOT / "output" / "research" / "factor_data" / "fwd_ret_1d.parquet"
FWD_RET_5D = ROOT / "output" / "research" / "factor_data" / "fwd_ret_5d.parquet"
NINE_FACTOR_DIR = ROOT / "output" / "research" / "factor_data"

# 9因子数据集路径 (多池共用)
NINE_FACTOR_PATHS = {
    "csi500": NINE_FACTOR_DIR / "csi500_all9_factors_5y.parquet",
    "hs300": NINE_FACTOR_DIR / "hs300_all9_factors_5y.parquet",
    "csi1000": NINE_FACTOR_DIR / "csi1000_all9_factors_5y.parquet",
}

FACTOR_SIGNALS_46F = {
    "csi500": RELEASES_DATA / "FACTOR_SIGNALS_CSI500.parquet",
}

# ── 因子族映射 ──────────────────────────────────────────────
FAMILIES = {
    "mom_5": "动量", "mom_10": "动量", "mom_20": "动量", "mom_60": "动量", "high_pct_52w": "动量",
    "low_vol_20": "低波", "low_vol_60": "低波",
    "vwap_ratio": "技术", "zs_close_20": "技术", "bollinger": "技术", "bias_ratio": "技术", "volume_ratio_5": "技术",
    "net_inflow_20": "资金流", "net_inflow_5": "资金流", "buy_ratio": "资金流", "sell_reverse": "资金流", "neg_buy_lg_vol": "资金流",
    "rzye_delta_5": "融余", "rzye_avdiff_10": "融余", "rzye_mom_20": "融余",
    "pe_inv": "价值", "pb_inv": "价值", "ps_inv": "价值", "market_cap": "价值",
    "cov_ret_vol_5": "量价协方差", "cov_vr_10": "量价协方差",
    "low_turnover_20": "换手率", "turnover_reverse": "换手率",
    "anti_beta": "动量+",
    "ac_mom_reversal": "学术", "ac_low_vol": "学术", "ac_mom_60": "学术", "ac_trend": "学术",
    "ac_52w_high": "学术", "ac_vol_mom": "学术", "ac_industry_mom": "学术", "ac_residual_mom": "学术",
    "ac_value_pb": "学术", "ac_small_mv": "学术", "ac_earnings_mom": "学术", "ac_pair_trade": "学术", "ac_fscore": "学术",
    "short_term_reversal": "其他技术", "high_low_range": "其他技术", "close_position": "其他技术", "amihud_illiq": "其他技术",
}

# ── 9因子 → 内部因子名 映射 (用于多池数据) ────────────────
NINE_FACTOR_MAP = {
    "r_F7_raw":               ("high_pct_52w",           "动量",   "52周新高(9F)"),
    "r_F10_anti_beta":        ("anti_beta",              "动量+",  "AntiBeta(9F)"),
    "r_F15_raw":              ("net_inflow_20",          "资金流", "资金流强度(9F)"),
    "r_F3_raw":               ("low_vol_20",             "低波",   "20日低波动(9F)"),
    "r_pe_inv":               ("pe_inv",                 "价值",   "PE倒数(9F)"),
    "r_F12_mf_buy_ratio":     ("buy_ratio",              "资金流", "大单买入比(9F)"),
    "r_ZH_low_to_low_vol":    ("low_turnover_20",        "换手率", "低换手低波(9F)"),
    "r_CA_basis_signal":      ("vwap_ratio",             "技术",   "均价偏离(9F)"),
    "r_vwap_deviation_pe":    ("vwap_deviation_pe",      "技术",   "VWAP偏离+PE(9F)"),
    "r_netmf_pe":             ("netmf_pe",               "价值",   "净资金流PE(9F)"),
    "r_corr_buy_lg_close_10": ("corr_buy_lg_close",      "资金流", "大单收益相关(9F)"),
    "r_rzye_delta_5":         ("rzye_delta_5",           "融余",   "融余变化(9F)"),
    "r_macd":                 ("macd_signal",            "技术",   "MACD信号(9F)"),
    "r_obv":                  ("obv_signal",             "技术",   "OBV信号(9F)"),
    "r_ret_vol_mom":          ("ret_vol_mom",            "动量",   "收益波动动量(9F)"),
    "r_vol_breakout_pe":      ("vol_breakout_pe",        "技术",   "量突破PE(9F)"),
    "r_L1_lowvol_macd_obv":   ("L1_lowvol_macd_obv",     "低波",   "L1低波MACD-OBV(9F)"),
    "r_dist_up_pe":           ("dist_up_pe",             "技术",   "上偏PE(9F)"),
    "r_gap_pe":               ("gap_pe",                 "价值",   "缺口PE(9F)"),
    "r_log_pe_gdhs":          ("log_pe_gdhs",            "价值",   "对数PE挂单(9F)"),
    "r_pe_gdhs":              ("pe_gdhs",                "价值",   "PE挂单(9F)"),
    "r_ps_gdhs":              ("ps_gdhs",                "价值",   "PS挂单(9F)"),
    "r_pe_pb_gdhs":           ("pe_pb_gdhs",             "价值",   "PE-PB挂单(9F)"),
    "r_pe_ps_gdhs":           ("pe_ps_gdhs",             "价值",   "PE-PS挂单(9F)"),
    "r_pe_gross_margin_gdhs": ("pe_gross_margin_gdhs",   "价值",   "PE毛利率(9F)"),
    "r_pe_turnover_gdhs":     ("pe_turnover_gdhs",        "价值",  "PE换手率(9F)"),
    "r_pe_rzmre":             ("pe_rzmre",               "价值",   "PE融资买入(9F)"),
    "r_pe_neg_rzye":          ("pe_neg_rzye",            "价值",   "PE融资余额(9F)"),
    "r_value_netmf_lowturn":  ("value_netmf_lowturn",    "价值",   "价值净资金流低换手(9F)"),
}

# ── 报告因子名 → 46因子名 映射 (来自目标文件中提到的因子) ──
REPORT_FACTOR_MAP = {
    "F7_52周新高": "high_pct_52w",
    "F10_AntiBeta": "anti_beta",
    "F15_资金流强度": "net_inflow_20",
    "F3_20日低波动": "low_vol_20",
    "F4_60日低波动": "low_vol_60",
    "F5_VWAP偏离": "vwap_ratio",
    "F1_5日动量": "mom_5",
    "F2_10日动量": "mom_10",
    "F12_大单买入比": "buy_ratio",
    "ZH_低换手": "low_turnover_20",
    "PE倒数": "pe_inv",
    "F15_资金流5日": "net_inflow_5",
    "F12_大单卖出比": "sell_reverse",
    "其他_20日Z值": "zs_close_20",
    "其他_布林": "bollinger",
    "其他_偏离度": "bias_ratio",
    "量比_5日": "volume_ratio_5",
}

# ── 因子中文名 ──────────────────────────────────────────────
CN_NAMES = {
    "mom_5": "5日动量", "mom_10": "10日动量", "mom_20": "20日动量", "mom_60": "60日动量",
    "high_pct_52w": "52周新高", "low_vol_20": "20日低波动", "low_vol_60": "60日低波动",
    "vwap_ratio": "VWAP偏离", "zs_close_20": "20日Z值", "bollinger": "布林带",
    "bias_ratio": "偏离度", "volume_ratio_5": "5日量比",
    "net_inflow_20": "20日资金流", "net_inflow_5": "5日资金流",
    "buy_ratio": "大单买入比", "sell_reverse": "大单卖出比", "neg_buy_lg_vol": "大单净买入",
    "rzye_delta_5": "融余变化", "rzye_avdiff_10": "融余均差", "rzye_mom_20": "融余动量",
    "pe_inv": "PE倒数", "pb_inv": "PB倒数", "ps_inv": "PS倒数", "market_cap": "市值",
    "cov_ret_vol_5": "收益波动协方差", "cov_vr_10": "量比波动协方差",
    "low_turnover_20": "20日低换手", "turnover_reverse": "换手反转",
    "anti_beta": "AntiBeta",
    "vwap_deviation_pe": "VWAP偏离+PE",
    "netmf_pe": "净资金流PE",
    "corr_buy_lg_close": "大单收益相关",
    "macd_signal": "MACD信号",
    "obv_signal": "OBV信号",
    "ret_vol_mom": "收益波动动量",
    "vol_breakout_pe": "量突破PE",
    "L1_lowvol_macd_obv": "L1低波MACD-OBV",
    "dist_up_pe": "上偏PE",
    "gap_pe": "缺口PE",
    "log_pe_gdhs": "对数PE挂单",
    "pe_gdhs": "PE挂单",
    "ps_gdhs": "PS挂单",
    "pe_pb_gdhs": "PE-PB挂单",
    "pe_ps_gdhs": "PE-PS挂单",
    "pe_gross_margin_gdhs": "PE毛利率",
    "pe_turnover_gdhs": "PE换手率",
    "pe_rzmre": "PE融资买入",
    "pe_neg_rzye": "PE融资余额",
    "value_netmf_lowturn": "价值净资金流低换手",
    "ac_mom_reversal": "动量反转", "ac_low_vol": "学术低波", "ac_mom_60": "学术60日动量",
    "ac_trend": "趋势因子", "ac_52w_high": "学术52周高", "ac_vol_mom": "量动因子",
    "ac_industry_mom": "行业动量", "ac_residual_mom": "残差动量", "ac_value_pb": "学术价值",
    "ac_small_mv": "小市值", "ac_earnings_mom": "盈余动量", "ac_pair_trade": "配对交易",
    "ac_fscore": "F-Score",
    "short_term_reversal": "短期反转", "high_low_range": "高低区间", "close_position": "收盘位置",
    "amihud_illiq": "Amihud非流动性",
}

# ==========================================================
# 核心功能
# ==========================================================


def load_data(pool: str = "csi500", horizon: int = 1):
    """加载因子信号和前向收益数据

    pool: csi500 | hs300 | csi1000 | all
    horizon: 1 | 5  (前向收益周期)
    """
    pools_to_load = ["csi500", "hs300", "csi1000"] if pool == "all" else [pool]

    all_data = {}
    for p in pools_to_load:
        # ── 选择数据源: 46因子 (csi500 only) vs 9因子 ──
        if p == "csi500" and FACTOR_SIGNALS_46F["csi500"].exists():
            # 46因子数据 (仅CSI500)
            print(f"[加载] 46因子信号 ({p})...")
            factors = pd.read_parquet(FACTOR_SIGNALS_46F[p])
            factors["trade_date"] = pd.to_datetime(factors["trade_date"])
            factor_cols = [c for c in factors.columns if c not in ("trade_date", "stock_code", "universe")]
            print(f"  -> {factors.shape[0]} rows, {factors['trade_date'].nunique()} dates, "
                  f"{factors['stock_code'].nunique()} stocks, {len(factor_cols)} factors")
        elif p in NINE_FACTOR_PATHS and NINE_FACTOR_PATHS[p].exists():
            # 9因子数据 (所有池)
            print(f"[加载] 9因子信号 ({p})...")
            factors = pd.read_parquet(NINE_FACTOR_PATHS[p])
            factors["trade_date"] = pd.to_datetime(factors["trade_date"])
            # 重命名9因子列
            rename_map = {}
            for col in factors.columns:
                if col in NINE_FACTOR_MAP:
                    rename_map[col] = NINE_FACTOR_MAP[col][0]
            if rename_map:
                factors = factors.rename(columns=rename_map)
            factor_cols = [c for c in factors.columns if c not in ("trade_date", "stock_code", "universe",
                                                                    "composite_eq", "composite_core")]
            # 去掉 composite_ 开头的
            factor_cols = [c for c in factor_cols if not c.startswith("composite_")]
            print(f"  -> {factors.shape[0]} rows, {factors['trade_date'].nunique()} dates, "
                  f"{factors['stock_code'].nunique()} stocks, {len(factor_cols)} factors")
            print(f"     46因子映射: {len(rename_map)}个匹配")
        else:
            print(f"[警告] 无{p}数据, 跳过")
            continue

        all_data[p] = {"factors": factors, "factor_cols": factor_cols}

    if not all_data:
        raise FileNotFoundError("无可用数据")

    # ── 前向收益 ──
    fwd_path = FWD_RET_5D if horizon == 5 else FWD_RET_1D
    print(f"[加载] 前向收益 {horizon}d...")
    fwd_ret = pd.read_parquet(fwd_path)
    fwd_ret.index = pd.to_datetime(fwd_ret.index)
    print(f"  -> {fwd_ret.shape[0]} dates x {fwd_ret.shape[1]} stocks")
    print(f"     日期范围: {fwd_ret.index.min():%Y-%m-%d} ~ {fwd_ret.index.max():%Y-%m-%d}")

    return all_data, fwd_ret


def compute_daily_ic(factor_wide: pd.DataFrame, ret_wide: pd.DataFrame,
                     min_stocks: int = 10) -> pd.Series:
    """计算每日截面Spearman Rank IC

    factor_wide: DataFrame[trade_date, stock] — 单因子值
    ret_wide:    DataFrame[trade_date, stock] — 前向收益
    returns: Series[trade_date -> IC]
    """
    common_dates = factor_wide.index.intersection(ret_wide.index)
    common_stocks = factor_wide.columns.intersection(ret_wide.columns)

    ic_values = {}
    for date in common_dates:
        f_vals = factor_wide.loc[date].dropna()
        r_vals = ret_wide.loc[date].dropna()
        common = f_vals.index.intersection(r_vals.index)
        if len(common) < min_stocks:
            continue
        ic_val, _ = spearmanr(f_vals[common], r_vals[common])
        if not np.isnan(ic_val):
            ic_values[date] = ic_val

    ic_series = pd.Series(ic_values).dropna()
    ic_series.index = pd.to_datetime(ic_series.index)
    ic_series = ic_series.sort_index()
    return ic_series


def compute_window_ic_stats(ic_series: pd.Series, window: int) -> dict:
    """计算指定窗口的IC统计"""
    if len(ic_series) < window:
        return {}

    recent = ic_series.iloc[-window:]
    return {
        f"ic_mean_{window}d": float(recent.mean()),
        f"ic_std_{window}d": float(recent.std()),
        f"ic_ir_{window}d": float(recent.mean() / recent.std()) if recent.std() > 1e-8 else 0.0,
        f"ic_winrate_{window}d": float((recent > 0).mean()),
    }


def compute_trend_slope(ic_series: pd.Series, window: int) -> float:
    """计算IC的线性回归斜率 (趋势)"""
    if len(ic_series) < window:
        return 0.0
    recent = ic_series.iloc[-window:].values
    x = np.arange(len(recent))
    try:
        slope, _, r_value, _, _ = linregress(x, recent)
        # 返回斜率 * r^2 (趋势强度乘以拟合优度)
        return float(slope * r_value ** 2)
    except Exception:
        return 0.0


def compute_improvement_metrics(ic_series: pd.Series) -> dict:
    """计算因子改善/变好的综合指标

    核心理念:
      1. IC_velocity: 近期IC均值 - 之前同期IC均值 (正=变好)
      2. IC_trend: IC时间序列斜率 (正=上升趋势)
      3. IC_acceleration: 速度变化 (正=加速变好)
      4. recovery: 因子之前不好但最近好转的恢复信号
    """
    if len(ic_series) < 20:
        return {}

    metrics = {}

    # ── 多窗口速度 ──
    # 5d速度: 最近5日均值 - 之前5日均值
    if len(ic_series) >= 10:
        last_5 = ic_series.iloc[-5:].mean()
        prev_5 = ic_series.iloc[-10:-5].mean()
        metrics["ic_velocity_5d"] = float(last_5 - prev_5)

    # 10d速度: 最近10日均值 - 之前10日均值
    if len(ic_series) >= 20:
        last_10 = ic_series.iloc[-10:].mean()
        prev_10 = ic_series.iloc[-20:-10].mean()
        metrics["ic_velocity_10d"] = float(last_10 - prev_10)

    # 20d速度: 最近20日均值 - 之前20日均值
    if len(ic_series) >= 40:
        last_20 = ic_series.iloc[-20:].mean()
        prev_20 = ic_series.iloc[-40:-20].mean()
        metrics["ic_velocity_20d"] = float(last_20 - prev_20)

    # ── 多窗口趋势斜率 ──
    metrics["ic_trend_5d"] = compute_trend_slope(ic_series, 5)
    metrics["ic_trend_10d"] = compute_trend_slope(ic_series, 10)
    metrics["ic_trend_20d"] = compute_trend_slope(ic_series, 20)
    if len(ic_series) >= 60:
        metrics["ic_trend_60d"] = compute_trend_slope(ic_series, 60)

    # ── 加速度: 速度变化 ──
    if "ic_velocity_5d" in metrics and len(ic_series) >= 20:
        curr_vel = ic_series.iloc[-5:].mean() - ic_series.iloc[-10:-5].mean()
        prev_vel = ic_series.iloc[-15:-10].mean() - ic_series.iloc[-20:-15].mean()
        metrics["ic_acceleration"] = float(curr_vel - prev_vel)

    # ── 恢复信号 ──
    if len(ic_series) >= 40:
        recent_20_mean = ic_series.iloc[-20:].mean()
        prior_20_mean = ic_series.iloc[-40:-20].mean()
        if prior_20_mean < -0.01 and recent_20_mean > 0:
            metrics["recovery_signal"] = 1
        elif prior_20_mean < -0.01 and recent_20_mean > prior_20_mean + 0.01:
            metrics["recovery_signal"] = 0.5
        else:
            metrics["recovery_signal"] = 0
    else:
        metrics["recovery_signal"] = 0

    # ── 近期IC绝对值改善 ──
    if len(ic_series) >= 20:
        metrics["ic_mean_20d"] = float(ic_series.iloc[-20:].mean())
        metrics["ic_mean_10d"] = float(ic_series.iloc[-10:].mean())
        metrics["ic_mean_5d"] = float(ic_series.iloc[-5:].mean())

    if len(ic_series) >= 60:
        metrics["ic_mean_60d"] = float(ic_series.iloc[-60:].mean())

    return metrics


def compute_improvement_score(metrics: dict) -> float:
    """综合改善评分 (0-100)

    权重设计:
      - velocity_5d: 短期速度 (25%)
      - velocity_10d: 中期速度 (15%)
      - trend_5d: 短期趋势斜率 (20%)
      - trend_20d: 中期趋势斜率 (15%)
      - acceleration: 加速度 (10%)
      - recovery: 恢复信号 (10%)
      - ic_mean_5d: 近期IC绝对值 (5%)
    """
    if not metrics:
        return 50.0

    score = 0.0
    total_weight = 0.0

    weights = [
        ("ic_velocity_5d", 0.25, 200.0),
        ("ic_velocity_10d", 0.15, 150.0),
        ("ic_trend_5d", 0.20, 500.0),
        ("ic_trend_20d", 0.15, 300.0),
        ("ic_acceleration", 0.10, 200.0),
        ("ic_mean_5d", 0.05, 50.0),
    ]

    for key, weight, scale in weights:
        if key in metrics:
            val = metrics[key]
            if np.isfinite(val):
                score += weight * float(np.clip(val * scale, -5, 5) + 5) / 10 * 100
                total_weight += weight

    recovery = metrics.get("recovery_signal", 0)
    if recovery > 0:
        score += 0.10 * recovery * 100
        total_weight += 0.10

    if total_weight > 0:
        score = score / total_weight
    else:
        score = 50.0

    return float(np.clip(score, 0, 100))


def classify_improvement_status(score: float, metrics: dict) -> str:
    """对因子改善状态进行分类"""
    if metrics.get("recovery_signal", 0) >= 1 and score > 60:
        return "RECOVERING"
    if metrics.get("recovery_signal", 0) >= 0.5 and score > 55:
        return "RECOVERING"

    if score < 30:
        ic_mean_5d = metrics.get("ic_mean_5d", 0)
        if ic_mean_5d < -0.03:
            return "WEAK"
        return "WEAKENING"

    if score >= 70:
        return "STRONG_UP"
    if score >= 60:
        return "IMPROVING"
    if score >= 45:
        return "STABLE"
    if score >= 30:
        return "WEAKENING"

    return "WEAK"


def get_status_icon(status: str) -> str:
    icons = {
        "STRONG_UP": "🟢",
        "IMPROVING": "🔵",
        "RECOVERING": "🟣",
        "STABLE": "⚪",
        "WEAKENING": "🟡",
        "WEAK": "🔴",
    }
    return icons.get(status, "⚪")


# ==========================================================
# 多池交叉对比
# ==========================================================


def build_cross_pool_comparison(pool_results: dict, top_k: int) -> dict:
    """构建多池交叉对比"""
    pools = list(pool_results.keys())
    common_factors = set(pool_results[pools[0]].keys())
    for p in pools[1:]:
        common_factors &= set(pool_results[p].keys())
    common_factors = sorted(common_factors)

    comparison = {
        "pools": pools,
        "n_common_factors": len(common_factors),
        "summary": {},
        "factor_agreement": [],
        "best_in_pool": {},
    }

    for p in pools:
        res = pool_results[p]
        improving = len([v for v in res.values() if v.get("improvement_status") in ("STRONG_UP", "IMPROVING")])
        weakening = len([v for v in res.values() if v.get("improvement_status") in ("WEAKENING", "WEAK")])
        recovering = len([v for v in res.values() if v.get("improvement_status") == "RECOVERING"])
        comparison["summary"][p] = {
            "n_factors": len(res),
            "improving": improving,
            "weakening": weakening,
            "recovering": recovering,
        }
        ranked = sorted(res.items(), key=lambda x: x[1].get("improvement_score", 0), reverse=True)
        comparison["best_in_pool"][p] = [
            {
                "factor": name,
                "cn_name": entry.get("cn_name", name),
                "score": entry.get("improvement_score", 0),
                "status": entry.get("improvement_status", ""),
            }
            for name, entry in ranked[:5]
        ]

    factor_agreement = []
    for factor in common_factors:
        scores = {}
        for p in pools:
            entry = pool_results[p].get(factor, {})
            scores[p] = entry.get("improvement_score", 50)
        avg_score = sum(scores.values()) / len(scores)
        score_std = max(np.std(list(scores.values())), 0.001)
        agreement = 1.0 / (1.0 + score_std / 10.0)
        factor_agreement.append({
            "factor": factor,
            "cn_name": pool_results[pools[0]].get(factor, {}).get("cn_name", factor),
            "scores": scores,
            "avg_score": round(avg_score, 1),
            "score_std": round(float(score_std), 2),
            "agreement": round(agreement, 3),
        })

    factor_agreement.sort(key=lambda x: x["agreement"])
    comparison["factor_agreement"] = factor_agreement

    return comparison


# ==========================================================
# 主流程
# ==========================================================


def main():
    parser = argparse.ArgumentParser(description="Daily Factor Improvement Detector")
    parser.add_argument("--pool", type=str, default="csi500",
                        choices=["csi500", "hs300", "csi1000", "all"],
                        help="股票池: csi500 (默认, 46因子) | hs300 | csi1000 | all (三池对比)")
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 5],
                        help="前向收益周期天数 (1或5)")
    parser.add_argument("--days", type=int, default=0, help="仅分析最近N天 (0=全部)")
    parser.add_argument("--top-k", type=int, default=10, help="显示Top K个改善因子")
    parser.add_argument("--output", type=str, default=str(OUT_DIR), help="输出目录")
    args = parser.parse_args()

    top_k = args.top_k
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_dir = out_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    # ── 加载数据 ──
    t0 = datetime.now()
    all_data, fwd_ret = load_data(pool=args.pool, horizon=args.horizon)

    print(f"\n[计算] 每日IC + 改善指标 ({args.horizon}d前瞻)...")

    # ── 收集各池结果 ──
    pool_results = {}
    pool_date_ranges = {}

    for p, data in all_data.items():
        factors = data["factors"]
        factor_cols = data["factor_cols"]
        print(f"\n  [{p}] 处理 {len(factor_cols)} 个因子...")

        pool_res = {}
        for i, col in enumerate(factor_cols):
            f_wide = factors.pivot(index="trade_date", columns="stock_code", values=col)
            
            # 优化: 如果指定了days, 在计算IC前就截断数据 (而非计算后再截断)
            if args.days > 0 and len(f_wide) > args.days:
                f_wide = f_wide.iloc[-args.days:]

            ic_series = compute_daily_ic(f_wide, fwd_ret)

            if ic_series is None or len(ic_series) < 20:
                continue

            stats = {"n_ic_dates": len(ic_series)}
            for window in [5, 10, 20, 60]:
                if len(ic_series) >= window:
                    stats.update(compute_window_ic_stats(ic_series, window))

            improvement = compute_improvement_metrics(ic_series)
            score = compute_improvement_score(improvement)
            status = classify_improvement_status(score, improvement)

            # ---- Save IC time series for interactive dashboard ----
            max_ic_points = 250
            if len(ic_series) > max_ic_points:
                ic_series_sample = ic_series.iloc[-max_ic_points:]
            else:
                ic_series_sample = ic_series
            ic_series_dates = [d.strftime('%Y-%m-%d') for d in ic_series_sample.index]
            ic_series_values = [float(v) for v in ic_series_sample.values]

            pool_res[col] = {
                "family": FAMILIES.get(col, "其他"),
                "cn_name": CN_NAMES.get(col, col),
                "pool": p,
                **stats,
                **improvement,
                "improvement_score": round(score, 1),
                "improvement_status": status,
                "status_icon": get_status_icon(status),
                "ic_series_dates": ic_series_dates,
                "ic_series_values": ic_series_values,
            }

        pool_results[p] = pool_res
        pool_date_ranges[p] = f"{factors['trade_date'].min():%Y-%m-%d} ~ {factors['trade_date'].max():%Y-%m-%d}"
        print(f"  [{p}] 完成 {len(pool_res)}/{len(factor_cols)} 因子")

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n  全部完成, 耗时 {elapsed:.1f}s")

    # ── 主池 + 跨池对比 ──
    main_pool = list(pool_results.keys())[0]

    cross_pool_comparison = None
    if len(pool_results) > 1:
        cross_pool_comparison = build_cross_pool_comparison(pool_results, args.top_k)

    generate_reports(pool_results, pool_date_ranges, args, cross_pool_comparison, main_pool)


def generate_reports(pool_results, pool_date_ranges, args, cross_pool_comparison, main_pool):
    """生成所有报告格式 (JSON, 文本, 图表)"""
    top_k = args.top_k
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_dir = out_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    main_res = pool_results[main_pool]

    valid_results = {k: v for k, v in main_res.items() if v.get("n_ic_dates", 0) >= 20}

    ranked = sorted(valid_results.items(), key=lambda x: x[1].get("improvement_score", 0), reverse=True)
    ranked_asc = sorted(valid_results.items(), key=lambda x: x[1].get("improvement_score", 0))

    top_improving = build_top_list(ranked, top_k, main_pool)
    top_decaying = build_top_list(ranked_asc, top_k, main_pool)
    family_stats = build_family_stats(valid_results)

    report_factor_status = {}
    for report_name, factor_name in REPORT_FACTOR_MAP.items():
        if factor_name in valid_results:
            r = valid_results[factor_name]
            report_factor_status[report_name] = {
                "factor": factor_name,
                "improvement_score": r.get("improvement_score", 0),
                "status": r.get("improvement_status", ""),
                "status_icon": r.get("status_icon", ""),
                "ic_mean_20d": r.get("ic_mean_20d", 0),
                "ic_velocity_5d": r.get("ic_velocity_5d", 0),
            }

    pools_used = list(pool_results.keys())

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "report_date": datetime.now().strftime("%Y-%m-%d"),
        "pools_analyzed": pools_used,
        "main_pool": main_pool,
        "forward_horizon": args.horizon,
        "data_period": pool_date_ranges.get(main_pool, ""),
        "data_source": f"FACTOR_SIGNALS_CSI500.parquet + fwd_ret_{args.horizon}d.parquet",
        "method": f"Daily Spearman Rank IC ({args.horizon}d fwd) → Multi-window velocity/trend → Composite score",
        "n_factors_total": len(main_res),
        "n_factors_valid": len(valid_results),
        "summary": {
            "n_improving": len([v for v in valid_results.values() if v.get("improvement_status") in ("STRONG_UP", "IMPROVING")]),
            "n_recovering": len([v for v in valid_results.values() if v.get("improvement_status") == "RECOVERING"]),
            "n_weakening": len([v for v in valid_results.values() if v.get("improvement_status") in ("WEAKENING", "WEAK")]),
            "n_stable": len([v for v in valid_results.values() if v.get("improvement_status") == "STABLE"]),
        },
        "top_improving": top_improving,
        "top_decaying": top_decaying,
        "report_factors": report_factor_status,
        "family_stats": family_stats,
        "all_factors": {
            name: {
                "family": r["family"],
                "cn_name": r["cn_name"],
                "pool": r.get("pool", main_pool),
                "improvement_score": r["improvement_score"],
                "improvement_status": r["improvement_status"],
                "status_icon": r["status_icon"],
                "ic_mean_20d": r.get("ic_mean_20d", 0),
                "ic_velocity_5d": r.get("ic_velocity_5d", 0),
                "ic_series_dates": r.get("ic_series_dates", []),
                "ic_series_values": r.get("ic_series_values", []),
            }
            for name, r in valid_results.items()
        },
    }

    if cross_pool_comparison:
        report["cross_pool_comparison"] = cross_pool_comparison

    json_path = out_dir / "latest_report.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    report_date = datetime.now().strftime("%Y-%m-%d")
    history_path = history_dir / f"report_{report_date}_{main_pool}_h{args.horizon}.json"
    with open(history_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    txt_report = generate_text_report(report, top_improving, top_decaying,
                                       report_factor_status, family_stats,
                                       cross_pool_comparison)
    txt_path = out_dir / "latest_report.txt"
    with open(txt_path, "w") as f:
        f.write(txt_report)

    chart = generate_ascii_chart(valid_results, ranked[:20], top_k)
    chart_path = out_dir / "latest_chart.txt"
    with open(chart_path, "w") as f:
        f.write(chart)

    print(txt_report)
    print(f"\n[完成] JSON报告: {json_path}")
    print(f"[完成] 文本报告: {txt_path}")
    print(f"[完成] 趋势图表: {chart_path}")

    return report


def build_top_list(ranked_list, top_k, pool):
    """从排名列表构建Top K条目"""
    result = []
    for i, (name, entry) in enumerate(ranked_list[:top_k]):
        result.append({
            "rank": i + 1,
            "factor": name,
            "cn_name": entry.get("cn_name", ""),
            "family": entry.get("family", ""),
            "pool": entry.get("pool", pool),
            "improvement_score": entry.get("improvement_score", 0),
            "status": entry.get("improvement_status", ""),
            "status_icon": entry.get("status_icon", ""),
            "ic_mean_20d": entry.get("ic_mean_20d", 0),
            "ic_mean_10d": entry.get("ic_mean_10d", 0),
            "ic_mean_5d": entry.get("ic_mean_5d", 0),
            "ic_velocity_5d": entry.get("ic_velocity_5d", 0),
            "ic_velocity_10d": entry.get("ic_velocity_10d", 0),
            "ic_trend_5d": entry.get("ic_trend_5d", 0),
            "ic_trend_20d": entry.get("ic_trend_20d", 0),
            "recovery_signal": entry.get("recovery_signal", 0),
        })
    return result


def build_family_stats(valid_results):
    """从有效因子构建族统计"""
    family_stats = {}
    for name, r in valid_results.items():
        fam = r.get("family", "其他")
        if fam not in family_stats:
            family_stats[fam] = {
                "n_factors": 0,
                "improving": 0,
                "weakening": 0,
                "recovering": 0,
                "avg_score": 0,
            }
        fs = family_stats[fam]
        fs["n_factors"] += 1
        status = r.get("improvement_status", "")
        if status in ("STRONG_UP", "IMPROVING", "RECOVERING"):
            fs["improving"] += 1
        if status in ("WEAKENING", "WEAK"):
            fs["weakening"] += 1
        if status == "RECOVERING":
            fs["recovering"] += 1
        fs["avg_score"] = (fs["avg_score"] * (fs["n_factors"] - 1) + r.get("improvement_score", 50)) / fs["n_factors"]
    return family_stats


# ==========================================================
# 报告生成
# ==========================================================


def generate_text_report(report, top_improving, top_decaying,
                          report_factor_status, family_stats,
                          cross_pool_comparison=None):
    """生成终端友好的文本报告"""
    lines = []

    s = report["summary"]
    lines.append("=" * 72)
    pools_str = ",".join(report.get("pools_analyzed", ["csi500"]))
    lines.append(f"  每日因子改善检测报告 — {report['report_date']}  [{pools_str}] h={report.get('forward_horizon',1)}d")
    lines.append("=" * 72)
    lines.append(f"  数据: {report['data_period']}")
    lines.append(f"  因子: {report['n_factors_valid']}个有效 / {report['n_factors_total']}个总")
    lines.append(f"  汇总: 🟢🟣改善+恢复 {s['n_improving']+s['n_recovering']} | "
                 f"⚪稳定 {s['n_stable']} | "
                 f"🟡🔴衰减 {s['n_weakening']}")
    lines.append("")

    # ── 多池交叉对比 ──
    if cross_pool_comparison:
        lines.append(f"{'─'*72}")
        lines.append(f"  🌐 跨池交叉对比 ({' vs '.join(cross_pool_comparison['pools'])})")
        lines.append(f"{'─'*72}")
        lines.append(f"  公共因子: {cross_pool_comparison['n_common_factors']}个")
        lines.append("")
        lines.append(f"  {'池':8s} {'因子数':>6s} {'改善':>6s} {'衰减':>6s} {'恢复':>6s}")
        lines.append(f"  {'─'*32}")
        for p, s2 in cross_pool_comparison["summary"].items():
            lines.append(f"  {p:8s} {s2['n_factors']:6d} {s2['improving']:6d} {s2['weakening']:6d} {s2['recovering']:6d}")
        lines.append("")
        for p, best in cross_pool_comparison["best_in_pool"].items():
            lines.append(f"  [{p}] Top 5 改善因子:")
            for b in best:
                lines.append(f"    {b['cn_name']:20s} 得分={b['score']:.1f} {b['status']}")
        lines.append("")
        disagree = cross_pool_comparison["factor_agreement"][:5]
        if disagree:
            lines.append(f"  跨池分歧最大的因子 (一致性最低):")
            for d in disagree:
                pool_scores = ", ".join([f"{p}={d['scores'][p]:.0f}" for p in cross_pool_comparison['pools']])
                lines.append(f"    {d['cn_name']:20s} 一致性={d['agreement']:.3f}  [{pool_scores}]")
        lines.append("")

    # ── Top改善因子 ──
    lines.append(f"{'─'*72}")
    lines.append(f"  🟢 TOP {len(top_improving)} 改善因子 (Improvement Score)")
    lines.append(f"{'─'*72}")
    lines.append(f"  {'排名':>4s} {'因子':20s} {'族':8s} {'得分':>6s} {'状态':>10s}  "
                 f"{'IC_20d':>8s} {'IC_5d':>8s} {'速度5d':>8s} {'趋势5d':>8s}")
    lines.append(f"  {'─'*91}")
    for r in top_improving:
        lines.append(
            f"  {r['rank']:4d} {r['cn_name']:20s} {r['family']:8s} "
            f"{r['improvement_score']:6.1f} {r['status_icon']+r['status']:10s}  "
            f"{r['ic_mean_20d']:8.4f} {r['ic_mean_5d']:8.4f} "
            f"{r['ic_velocity_5d']:8.4f} {r['ic_trend_5d']:8.4f}"
        )
    lines.append("")

    # ── 报告因子对照 ──
    if report_factor_status:
        lines.append(f"{'─'*72}")
        lines.append(f"  📋 报告因子改善状态 (对照报告中的因子)")
        lines.append(f"{'─'*72}")
        lines.append(f"  {'因子名':20s} {'46因子':20s} {'得分':>6s} {'状态':>10s}  "
                     f"{'IC_20d':>8s} {'速度5d':>8s}")
        lines.append(f"  {'─'*72}")
        for rn, r in report_factor_status.items():
            lines.append(
                f"  {rn:20s} {r['factor']:20s} "
                f"{r['improvement_score']:6.1f} {r['status_icon']+r['status']:10s}  "
                f"{r['ic_mean_20d']:8.4f} {r['ic_velocity_5d']:8.4f}"
            )
        lines.append("")

    # ── Top衰减因子 ──
    lines.append(f"{'─'*72}")
    lines.append(f"  🔴 TOP {len(top_decaying)} 衰减因子 (需警惕)")
    lines.append(f"{'─'*72}")
    lines.append(f"  {'排名':>4s} {'因子':20s} {'族':8s} {'得分':>6s} {'状态':>10s}  "
                 f"{'IC_20d':>8s} {'速度5d':>8s}")
    lines.append(f"  {'─'*64}")
    for r in top_decaying:
        lines.append(
            f"  {r['rank']:4d} {r['cn_name']:20s} {r['family']:8s} "
            f"{r['improvement_score']:6.1f} {r['status_icon']+r['status']:10s}  "
            f"{r['ic_mean_20d']:8.4f} {r['ic_velocity_5d']:8.4f}"
        )
    lines.append("")

    # ── 因子族统计 ──
    lines.append(f"{'─'*72}")
    lines.append(f"  📊 因子族改善概览")
    lines.append(f"{'─'*72}")
    lines.append(f"  {'族':12s} {'个数':>4s} {'改善':>4s} {'衰减':>4s} {'恢复':>4s} {'均分':>6s}")
    lines.append(f"  {'─'*40}")
    for fam, st in sorted(family_stats.items(), key=lambda x: x[1]["avg_score"], reverse=True):
        lines.append(
            f"  {fam:12s} {st['n_factors']:4d} {st['improving']:4d} "
            f"{st['weakening']:4d} {st['recovering']:4d} {st['avg_score']:6.1f}"
        )
    lines.append("")

    status_counts = {}
    for name, r in report["all_factors"].items():
        st = r["improvement_status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    lines.append(f"{'─'*72}")
    lines.append(f"  📈 改善状态分布")
    lines.append(f"{'─'*72}")
    for st in ["STRONG_UP", "IMPROVING", "RECOVERING", "STABLE", "WEAKENING", "WEAK"]:
        c = status_counts.get(st, 0)
        icon = get_status_icon(st)
        pct = c / max(len(report["all_factors"]), 1) * 100
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        lines.append(f"  {icon} {st:12s}: {c:3d} ({pct:5.1f}%) {bar}")
    lines.append("")

    lines.append(f"{'─'*72}")
    lines.append(f"  💡 解读指南")
    lines.append(f"{'─'*72}")
    lines.append(f"  - 改善得分0-100, >60=正在变好, <40=正在变差")
    lines.append(f"  - IC_velocity: 近期IC均值与前期差值, 正=变好")
    lines.append(f"  - IC_trend: IC时间序列斜率(经拟合优度调整), 正=上升趋势")
    lines.append(f"  - Recovery: 因子曾长期无效但近期复苏, 最值得关注")
    lines.append(f"  - 评分只反映方向变化, 不反映IC绝对值大小")
    lines.append(f"  - 建议关注: STRONG_UP + RECOVERING 的因子")
    lines.append("")

    return "\n".join(lines)


def generate_ascii_chart(all_results, ranked_list, top_k):
    """生成ASCII趋势图"""
    lines = []

    lines.append("=" * 72)
    lines.append(f"  因子改善趋势图 (Improvement Score 0-100)")
    lines.append("=" * 72)
    lines.append("")

    top20 = ranked_list[:min(20, len(ranked_list))]
    max_score = max(r[1].get("improvement_score", 0) for r in top20) if top20 else 100
    max_score = max(max_score, 1)

    lines.append("  改善得分 Top 20:")
    lines.append(f"  {'0':>5s} {'20':>6s} {'40':>6s} {'60':>6s} {'80':>6s} {'100'}")
    lines.append(f"  {'|':>5s}{'|':>6s}{'|':>6s}{'|':>6s}{'|':>6s}{'|'}")
    lines.append("  " + "─" * 35)

    for name, entry in top20:
        score = entry.get("improvement_score", 0)
        status = entry.get("improvement_status", "")
        icon = get_status_icon(status)
        bar_width = int(score / 100 * 30)
        bar = "█" * bar_width + "░" * (30 - bar_width)
        cn = entry.get("cn_name", name)[:12]
        family = entry.get("family", "")
        lines.append(f"  {icon} {cn:12s} {family:6s} {bar} {score:5.1f}")

    lines.append("")

    lines.append("─" * 72)
    lines.append("  改善 ≥ 60 的因子:")
    improving = [(n, e) for n, e in all_results.items()
                 if e.get("improvement_score", 0) >= 60]
    lines.append(f"  {len(improving)}个因子")
    for name, entry in sorted(improving, key=lambda x: x[1]["improvement_score"], reverse=True):
        score = entry.get("improvement_score", 0)
        cn = entry.get("cn_name", name)[:16]
        status = entry.get("improvement_status", "")
        icon = get_status_icon(status)
        lines.append(f"    {icon} {cn:16s} {status:12s} 得分={score:.1f}")

    lines.append("")
    lines.append("─" * 72)
    lines.append("  衰减 ≤ 40 的因子:")
    decaying = [(n, e) for n, e in all_results.items()
                if e.get("improvement_score", 0) <= 40]
    lines.append(f"  {len(decaying)}个因子")
    for name, entry in sorted(decaying, key=lambda x: x[1]["improvement_score"]):
        score = entry.get("improvement_score", 0)
        cn = entry.get("cn_name", name)[:16]
        status = entry.get("improvement_status", "")
        icon = get_status_icon(status)
        lines.append(f"    {icon} {cn:16s} {status:12s} 得分={score:.1f}")

    lines.append("")
    lines.append(f"  (共{len(all_results)}个因子, 数据截止: {datetime.now().strftime('%Y-%m-%d')})")

    return "\n".join(lines)


if __name__ == "__main__":
    main()
