#!/usr/bin/env python3
"""
因子时间序列趋势分析 — 按 factor_temporal_research_prompt.md 方案实现

核心分析流程:
    1. 全历史 IC 计算 (Daily Spearman Rank IC)
    2. 滚动窗口分析 (40/60/120天)
    3. 趋势 vs 震荡识别 (Mann-Kendall / Hurst / Variance Ratio)
    4. 历史上下界 (仅对趋势型因子)
    5. 短周期改善检测 (3天/1周/1月)
    6. 综合评分与排序

输出:
    - output/temporal_analysis/latest_report.json (结构化报告)
    - output/temporal_analysis/latest_report.txt (终端友好报告)
    - 控制台打印排名最高的因子

用法:
    python3 factor/temporal_factor_analysis.py
    python3 factor/temporal_factor_analysis.py --pool csi500
    python3 factor/temporal_factor_analysis.py --pool all --days 720
"""

import json, os, sys, argparse, warnings, math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, linregress, kendalltau, norm
from scipy import stats
import pymannkendall as mk

warnings.filterwarnings("ignore")

# ── Paths ──
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT_DIR = ROOT / "output" / "temporal_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RELEASES_DATA = BASE / "releases" / "v4_20260621_最优因子组合与策略发布" / "daily_data"
FWD_RET_1D = ROOT / "output" / "research" / "factor_data" / "fwd_ret_1d.parquet"
FWD_RET_5D = ROOT / "output" / "research" / "factor_data" / "fwd_ret_5d.parquet"
NINE_FACTOR_DIR = ROOT / "output" / "research" / "factor_data"

NINE_FACTOR_PATHS = {
    "csi500": NINE_FACTOR_DIR / "csi500_all9_factors_5y.parquet",
    "hs300": NINE_FACTOR_DIR / "hs300_all9_factors_5y.parquet",
    "csi1000": NINE_FACTOR_DIR / "csi1000_all9_factors_5y.parquet",
}
FACTOR_SIGNALS_46F = {"csi500": RELEASES_DATA / "FACTOR_SIGNALS_CSI500.parquet"}

# ── Factor name maps (from detector) ──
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
    "vwap_deviation_pe": "VWAP偏离+PE", "netmf_pe": "净资金流PE",
    "corr_buy_lg_close": "大单收益相关", "macd_signal": "MACD信号",
    "obv_signal": "OBV信号", "ret_vol_mom": "收益波动动量",
    "vol_breakout_pe": "量突破PE", "L1_lowvol_macd_obv": "L1低波MACD-OBV",
    "dist_up_pe": "上偏PE", "gap_pe": "缺口PE",
    "log_pe_gdhs": "对数PE挂单", "pe_gdhs": "PE挂单",
    "ps_gdhs": "PS挂单", "pe_pb_gdhs": "PE-PB挂单",
    "pe_ps_gdhs": "PE-PS挂单", "pe_gross_margin_gdhs": "PE毛利率",
    "pe_turnover_gdhs": "PE换手率", "pe_rzmre": "PE融资买入",
    "pe_neg_rzye": "PE融资余额", "value_netmf_lowturn": "价值净资金流低换手",
    "ac_mom_reversal": "动量反转", "ac_low_vol": "学术低波", "ac_mom_60": "学术60日动量",
    "ac_trend": "趋势因子", "ac_52w_high": "学术52周高", "ac_vol_mom": "量动因子",
    "ac_industry_mom": "行业动量", "ac_residual_mom": "残差动量", "ac_value_pb": "学术价值",
    "ac_small_mv": "小市值", "ac_earnings_mom": "盈余动量", "ac_pair_trade": "配对交易",
    "ac_fscore": "F-Score",
    "short_term_reversal": "短期反转", "high_low_range": "高低区间",
    "close_position": "收盘位置", "amihud_illiq": "Amihud非流动性",
}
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
    "ac_value_pb": "学术", "ac_small_mv": "学术", "ac_earnings_mom": "学术", "ac_pair_trade": "学术",
    "ac_fscore": "学术",
    "short_term_reversal": "其他技术", "high_low_range": "其他技术",
    "close_position": "其他技术", "amihud_illiq": "其他技术",
}
# 9-factor mapping
NINE_FACTOR_MAP = {
    "F1_5日动量": "mom_5", "F2_10日动量": "mom_10", "F3_20日低波动": "low_vol_20",
    "F4_60日低波动": "low_vol_60", "F5_VWAP偏离": "vwap_ratio", "F7_52周新高": "high_pct_52w",
    "F10_AntiBeta": "anti_beta", "F12_大单买入比": "buy_ratio", "F15_资金流强度": "net_inflow_20",
    "ZH低换手": "low_turnover_20", "PE倒数": "pe_inv", "F15_资金流5日": "net_inflow_5",
    "F12_大单卖出比": "sell_reverse",
}
REPORT_FACTOR_MAP = {v: k for k, v in NINE_FACTOR_MAP.items()}

# ================================================================
# 1. Data Loading
# ================================================================

def load_data(pool="csi500", horizon=1):
    """加载因子信号和前向收益数据"""
    pools_to_load = ["csi500", "hs300", "csi1000"] if pool == "all" else [pool]
    all_data = {}
    for p in pools_to_load:
        if p == "csi500" and FACTOR_SIGNALS_46F["csi500"].exists():
            print(f"[加载] 46因子信号 ({p})...")
            factors = pd.read_parquet(FACTOR_SIGNALS_46F[p])
            factors["trade_date"] = pd.to_datetime(factors["trade_date"])
            factor_cols = [c for c in factors.columns if c not in ("trade_date", "stock_code", "universe")]
            factor_cols = [c for c in factor_cols if c in CN_NAMES]
            print(f"  -> {factors.shape[0]} rows, {factors['trade_date'].nunique()} dates, "
                    f"{factors['stock_code'].nunique()} stocks, {len(factor_cols)} factors")
        elif p in NINE_FACTOR_PATHS and NINE_FACTOR_PATHS[p].exists():
            print(f"[加载] 9因子信号 ({p})...")
            factors = pd.read_parquet(NINE_FACTOR_PATHS[p])
            factors["trade_date"] = pd.to_datetime(factors["trade_date"])
            r_cols = [c for c in factors.columns if c.startswith("r_")]
            factor_cols = []
            for c in r_cols:
                base = c[2:]
                mapped = NINE_FACTOR_MAP.get(base, base)
                factor_cols.append(mapped)
            print(f"  -> {factors.shape[0]} rows, {factors['trade_date'].nunique()} dates, "
                    f"{factors['stock_code'].nunique()} stocks, {len(factor_cols)} factors")
            factors.columns = [c[2:] if c.startswith("r_") else c for c in factors.columns]
            factor_cols = [c[2:] if c.startswith("r_") else c for c in factor_cols]
        else:
            print(f"[跳过] {p}: 无数据")
            continue

        all_data[p] = {"factors": factors, "factor_cols": factor_cols}

    fwd_path = FWD_RET_5D if horizon == 5 else FWD_RET_1D
    print(f"[加载] 前向收益 {horizon}d...")
    fwd_ret = pd.read_parquet(fwd_path)
    if "trade_date" in fwd_ret.columns:
        fwd_ret["trade_date"] = pd.to_datetime(fwd_ret["trade_date"])
        if "ret" in fwd_ret.columns:
            ret_wide = fwd_ret.pivot(index="trade_date", columns="stock_code", values="ret")
        else:
            val_col = [c for c in fwd_ret.columns if c not in ("trade_date", "stock_code")][0]
            ret_wide = fwd_ret.pivot(index="trade_date", columns="stock_code", values=val_col)
    elif fwd_ret.index.name == "trade_date" or str(fwd_ret.index.inferred_type) in ("datetime64", "datetime"):
        ret_wide = fwd_ret.copy()
        ret_wide.index = pd.to_datetime(ret_wide.index)
    else:
        raise ValueError(f"unexpected fwd_ret format")
    print(f"  -> {len(ret_wide)} dates x {len(ret_wide.columns)} stocks")
    return all_data, ret_wide


# ================================================================
# 2. Core IC Computation
# ================================================================

def compute_daily_ic(factor_wide, ret_wide, min_stocks=10):
    """计算每日截面Spearman Rank IC"""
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
    return ic_series.sort_index()


# ================================================================
# 3. Rolling Window Analysis
# ================================================================

def rolling_window_analysis(ic_series, windows=[40, 60, 120]):
    """对IC序列做滚动窗口统计

    返回: dict[窗口大小] -> DataFrame[window_end_date, ic_mean, ic_std, ic_ir, ic_winrate]
    """
    if len(ic_series) < min(windows):
        return {}
    result = {}
    for w in windows:
        if len(ic_series) < w:
            continue
        roll_mean = ic_series.rolling(w).mean()
        roll_std = ic_series.rolling(w).std()
        roll_ir = (roll_mean / roll_std.replace(0, np.nan))
        roll_winrate = ic_series.rolling(w).apply(lambda x: (x > 0).mean())

        # 线性趋势斜率 (滚动计算)
        def trend_slope(seq):
            if len(seq) < w:
                return np.nan
            x = np.arange(len(seq))
            try:
                s, _, r, _, _ = linregress(x, seq)
                return s * r ** 2
            except Exception:
                return np.nan

        roll_trend = ic_series.rolling(w).apply(trend_slope, raw=False)

        result[w] = pd.DataFrame({
            "ic_mean": roll_mean,
            "ic_std": roll_std,
            "ic_ir": roll_ir,
            "ic_winrate": roll_winrate,
            "ic_trend": roll_trend,
        })
    return result


# ================================================================
# 4. Trend vs Oscillation Detection
# ================================================================

def mann_kendall_test(ic_series):
    """Mann-Kendall 趋势检验"""
    arr = ic_series.dropna().values
    if len(arr) < 10:
        return {"trend": "insufficient_data", "p": 1.0, "Tau": 0.0}
    try:
        result = mk.original_test(arr)
        return {
            "trend": result.trend,
            "p": float(result.p),
            "Tau": float(result.Tau),
            "slope": float(result.slope),
        }
    except Exception:
        # fallback
        tau, p = kendalltau(np.arange(len(arr)), arr)
        return {"trend": "increasing" if tau > 0 else "decreasing", "p": float(p), "Tau": float(tau), "slope": 0.0}


def hurst_exponent(ts, max_lag=100):
    """Hurst 指数

    H > 0.55: 趋势持续型
    0.45 <= H <= 0.55: 随机游走
    H < 0.45: 均值回归型
    """
    arr = ts.dropna().values
    if len(arr) < 20:
        return 0.5
    lags = range(2, min(len(arr) // 2, max_lag))
    if len(lags) < 3:
        return 0.5
    tau = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
    if any(t == 0 for t in tau):
        return 0.5
    try:
        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return poly[0] * 2.0
    except Exception:
        return 0.5


def variance_ratio_test(ic_series, lag=5):
    """方差比检验 — 粗略实现"""
    arr = ic_series.dropna().values
    if len(arr) < lag * 5:
        return {"vr_stat": 0.0, "p_value": 1.0}

    n = len(arr)
    # 计算VR
    ret = np.diff(arr)
    mu = ret.mean()
    var_1 = np.sum((ret - mu) ** 2) / (n - 1)

    # 聚合lag期的收益
    ret_agg = arr[lag:] - arr[:-lag]
    mu_agg = ret_agg.mean()
    var_q = np.sum((ret_agg - lag * mu) ** 2) / (n - lag)

    vr = var_q / (lag * var_1)

    # 调整后的统计量 (Lo-MacKinlay)
    m = (n - lag + 1) * (1 - lag / n)
    phi = (2 * (2 * lag - 1) * (lag - 1)) / (3 * lag * n)
    vr_stat = (vr - 1) / np.sqrt(phi) if phi > 0 else 0
    p_value = 2 * (1 - norm.cdf(abs(vr_stat))) if np.isfinite(vr_stat) else 1.0

    return {"vr_stat": float(vr_stat), "p_value": float(p_value), "vr": float(vr)}


def classify_trend(ic_series):
    """综合判定因子类型: trending / oscillating / random"""
    if len(ic_series) < 40:
        return {"type": "insufficient_data", "label": "数据不足"}

    mk_res = mann_kendall_test(ic_series)
    h = hurst_exponent(ic_series)
    vr_res = variance_ratio_test(ic_series)

    # 判据
    mk_significant = mk_res["p"] < 0.05 and abs(mk_res["Tau"]) > 0.2
    h_trending = h > 0.55
    h_oscillating = h < 0.45
    vr_reject = vr_res["p_value"] < 0.05

    trend_dir = mk_res.get("trend", "no trend")

    n_trend_signals = sum([mk_significant, h_trending, vr_reject])
    n_oscillate_signals = sum([h_oscillating, (not mk_significant and not vr_reject)])

    if n_trend_signals >= 2 and trend_dir != "no trend":
        ftype = "trending"
        flabel = "趋势型"
        direction = "up" if "increasing" in str(trend_dir) else "down"
    elif n_oscillate_signals >= 2:
        ftype = "oscillating"
        flabel = "震荡型"
        direction = "sideways"
    else:
        ftype = "random"
        flabel = "随机型"
        direction = "noise"

    return {
        "type": ftype,
        "label": flabel,
        "direction": direction,
        "mk_trend": mk_res["trend"],
        "mk_p": mk_res["p"],
        "mk_Tau": mk_res["Tau"],
        "hurst": h,
        "vr_p": vr_res["p_value"],
        "vr_stat": vr_res["vr_stat"],
        "n_trend_signals": n_trend_signals,
        "n_oscillate_signals": n_oscillate_signals,
    }


# ================================================================
# 5. Historical Bounds
# ================================================================
def compute_historical_bounds(ic_series, trend_info, window=120, quantiles=[0.05, 0.95]):
    """计算历史上下界（所有因子）
    
    使用120天滚动窗口的5%/95%分位，所有因子均计算 position_pct"""

    if len(ic_series) < window:
        return {}

    # 5.1 滚动分位数
    roll_upper = ic_series.rolling(window).quantile(quantiles[1])
    roll_lower = ic_series.rolling(window).quantile(quantiles[0])
    roll_mid = ic_series.rolling(window).median()

    # 5.2 趋势通道
    arr = ic_series.values
    x = np.arange(len(arr))
    try:
        slope, intercept, _, _, _ = linregress(x, arr)
        trend_line = intercept + slope * x
        residuals = arr - trend_line
        channel_width = 2 * residuals.std()
        channel_upper = trend_line + channel_width
        channel_lower = trend_line - channel_width
    except Exception:
        slope, channel_upper, channel_lower, channel_width = 0, 0, 0, 0

    # 5.3 当前位置
    current_ic = float(ic_series.iloc[-20:].mean()) if len(ic_series) >= 20 else float(ic_series.iloc[-1])

    # 相对于滚动分位数的位置
    current_upper = float(roll_upper.iloc[-1]) if not pd.isna(roll_upper.iloc[-1]) else current_ic
    current_lower = float(roll_lower.iloc[-1]) if not pd.isna(roll_lower.iloc[-1]) else current_ic
    range_size = current_upper - current_lower
    if range_size > 0:
        position_pct = (current_ic - current_lower) / range_size
    else:
        position_pct = 0.5

    # 突破检测
    near_upper = position_pct > 0.85
    near_lower = position_pct < 0.15
    breakout_up = current_ic > current_upper * 1.05 if current_upper != 0 else False
    breakout_down = current_ic < current_lower * 0.95 if current_lower != 0 else False

    return {
        "roll_upper": round(float(current_upper), 4),
        "roll_lower": round(float(current_lower), 4),
        "position_pct": round(float(position_pct), 4),
        "near_upper": bool(near_upper),
        "near_lower": bool(near_lower),
        "breakout_up": bool(breakout_up),
        "breakout_down": bool(breakout_down),
        "trend_slope": round(float(slope), 6),
        "channel_width": round(float(channel_width), 4),
        "current_ic_20d": round(float(current_ic), 4),
    }


# ================================================================
# 6. Short-term Improvement Detection
# ================================================================

def detect_short_term_improvement(ic_series):
    """检测短周期改善 (3天/1周/1月)

    返回 dict:
        d3_improving, w1_improving, m1_improving: bool
        d3_zscore, w1_zscore, m1_zscore: 标准化后的变化量
        improvement_unanimity: 0~1 三个窗口的一致性
        improvement_signal: Strong Buy / Buy / Watch / None
    """
    if len(ic_series) < 9:
        return {"improvement_signal": "None", "improvement_unanimity": 0}

    results = {}
    std60 = ic_series.iloc[-60:].std() if len(ic_series) >= 60 else ic_series.std()

    # 3天: 最近3天 vs 之前6天
    if len(ic_series) >= 9:
        last3 = ic_series.iloc[-3:].mean()
        prev6 = ic_series.iloc[-9:-3].mean()
        delta3 = last3 - prev6
        results["d3_improving"] = bool(delta3 > 0 and last3 > prev6)
        results["d3_delta"] = round(float(delta3), 5)
        results["d3_zscore"] = round(float(delta3 / std60) if std60 > 1e-8 else 0, 2)
        results["d3_mean"] = round(float(last3), 4)
    else:
        results["d3_improving"] = False
        results["d3_zscore"] = 0

    # 1周: 最近5天 vs 之前10天
    if len(ic_series) >= 15:
        last5 = ic_series.iloc[-5:].mean()
        prev10 = ic_series.iloc[-15:-5].mean()
        delta5 = last5 - prev10
        results["w1_improving"] = bool(delta5 > 0 and last5 > prev10)
        results["w1_delta"] = round(float(delta5), 5)
        results["w1_zscore"] = round(float(delta5 / std60) if std60 > 1e-8 else 0, 2)
        results["w1_mean"] = round(float(last5), 4)
    else:
        results["w1_improving"] = False
        results["w1_zscore"] = 0

    # 1月: 最近20天 vs 之前20天
    if len(ic_series) >= 40:
        last20 = ic_series.iloc[-20:].mean()
        prev20 = ic_series.iloc[-40:-20].mean()
        delta20 = last20 - prev20
        results["m1_improving"] = bool(delta20 > 0 and last20 > prev20)
        results["m1_delta"] = round(float(delta20), 5)
        results["m1_zscore"] = round(float(delta20 / std60) if std60 > 1e-8 else 0, 2)
        results["m1_mean"] = round(float(last20), 4)
    else:
        results["m1_improving"] = False
        results["m1_zscore"] = 0

    # 一致性: 多少个窗口在改善
    improving_count = sum([results.get("d3_improving", False),
                            results.get("w1_improving", False),
                            results.get("m1_improving", False)])
    results["improvement_unanimity"] = improving_count / 3.0

    # 综合信号
    zs = [results.get("d3_zscore", 0), results.get("w1_zscore", 0), results.get("m1_zscore", 0)]
    max_z = max(zs) if zs else 0

    if improving_count == 3 and max_z > 1.0:
        results["improvement_signal"] = "Strong Buy"
    elif improving_count >= 2 or max_z > 1.5:
        results["improvement_signal"] = "Buy"
    elif improving_count == 1:
        results["improvement_signal"] = "Watch"
    else:
        results["improvement_signal"] = "None"

    return results


# ================================================================
# 7. Composite Scoring
# ================================================================

def compute_composite_score(ic_series, trend_info, bounds, st_improve):
    """综合评分 0-100

    权重设计:
        - 趋势得分 25%: 趋势方向 + 统计显著性
        - 短周期改善 25%: 3d/1w/1m 信号 + z-score
        - IC 质量 20%: 近60日 IC 均值 + 稳定性
        - 上下界位置 15%: 离上界还有空间
        - 历史稳定性 15%: 低波动 = 信号可靠
    """
    score = 0.0
    total_w = 0.0
    details = {}

    # 7.1 趋势方向得分 (15%) — 降低权重，允许反转
    trend_type = trend_info.get("type", "random")
    trend_dir = trend_info.get("direction", "noise")
    mk_p = trend_info.get("mk_p", 1.0)
    mk_tau = trend_info.get("mk_Tau", 0.0)
    h = trend_info.get("hurst", 0.5)
    signal = st_improve.get("improvement_signal", "None")
    sig_is_strong = signal in ("Strong Buy", "Buy")

    if trend_type == "trending" and trend_dir == "up":
        trend_score = 100 * (1 - mk_p) * min(abs(mk_tau) * 1.5, 1.0)
        trend_score = np.clip(trend_score, 0, 100)
    elif trend_type == "trending" and trend_dir == "down":
        # 趋势向下但近期改善 = 潜在反转，不惩罚
        if sig_is_strong:
            trend_score = 60  # 潜在反转，给予中性偏好
        else:
            trend_score = 20  # 纯向下趋势
    elif trend_type == "oscillating":
        trend_score = 50
    else:
        # 随机型：短周期改善则给中性，否则偏低
        trend_score = 50 if sig_is_strong else 35

    score += 0.15 * trend_score
    total_w += 0.15
    details["trend_score"] = round(trend_score, 1)

    # 7.2 短周期改善得分 (35%) — 用户最关心的指标
    signal = st_improve.get("improvement_signal", "None")
    unanimity = st_improve.get("improvement_unanimity", 0)
    z_scores = [st_improve.get("d3_zscore", 0),
                st_improve.get("w1_zscore", 0),
                st_improve.get("m1_zscore", 0)]

    signal_map = {"Strong Buy": 100, "Buy": 75, "Watch": 50, "None": 25}
    signal_score = signal_map.get(signal, 25)
    z_mean = np.mean(z_scores) if z_scores else 0
    z_score_norm = np.clip((z_mean + 2) / 4 * 100, 0, 100)
    st_score = 0.7 * signal_score + 0.15 * z_score_norm + 0.15 * (unanimity * 100)

    score += 0.35 * st_score
    total_w += 0.35
    details["st_score"] = round(st_score, 1)

    # 7.3 IC 质量得分 (20%) — 使用近20日IC (更反映当前)
    if len(ic_series) >= 20:
        ic_20 = ic_series.iloc[-20:]
        ic_mean_20 = ic_20.mean()
        ic_std_20 = ic_20.std()
        ic_ir_20 = ic_mean_20 / ic_std_20 if ic_std_20 > 1e-8 else 0
        ic_score = np.clip(abs(ic_mean_20) * 1000, 0, 100)
        ir_bonus = np.clip(ic_ir_20 * 50, -50, 50)
        ic_score = np.clip(ic_score + ir_bonus, 0, 100)
    else:
        ic_score = 50

    score += 0.20 * ic_score
    total_w += 0.20
    details["ic_score"] = round(ic_score, 1)

    # 7.4 上下界位置得分 (0~100)
    if bounds and "position_pct" in bounds:
        pos = bounds["position_pct"]
        # 在 20%~80% 之间 = 还有空间 = 高分
        # 接近上界 (80%+) = 空间有限 = 扣分
        # 接近下界 (20%-) = 超卖 = 高分 (向上空间大)
        if pos < 0.2:
            room_score = 90  # 超卖区域, 向上空间大
        elif pos > 0.8:
            room_score = 30  # 接近上界, 空间有限
        else:
            room_score = 70  # 中间区域, 正常空间
    else:
        room_score = 50

    score += 0.15 * room_score
    total_w += 0.15
    details["room_score"] = round(room_score, 1)

    # 7.5 稳定性得分 (15%)
    if len(ic_series) >= 20:
        ic_std = ic_series.iloc[-20:].std()
        stability_score = np.clip(100 - ic_std * 500, 0, 100)
    else:
        stability_score = 50

    score += 0.15 * stability_score
    total_w += 0.15
    details["stability_score"] = round(stability_score, 1)

    final_score = score / total_w if total_w > 0 else 50
    details["composite_score"] = round(float(final_score), 1)

    return details


# ================================================================
# 8. Main
# ================================================================

def load_industry_map():
    """加载股票→行业映射"""
    path = BASE.parent / "a4_ref_factor" / "data" / "industry_map_v9.json"
    if not path.exists():
        print(f"[警告] 行业映射文件不存在: {path}")
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {code: info["industry"] for code, info in raw.items()}


def run_industry_analysis(industries_df, factor_cols, fwd_ret, industry_map, min_stocks=8):
    """按行业进行时序分析，仅分析指定的因子列表"""
    # 按行业分组
    ind_stocks = {}
    all_codes = set(industries_df["stock_code"].unique())
    for code, industry in industry_map.items():
        if code in all_codes:
            ind_stocks.setdefault(industry, []).append(code)
    valid = {ind: s for ind, s in sorted(ind_stocks.items(), key=lambda x: -len(x[1])) if len(s) >= min_stocks}
    if not valid:
        print("[警告] 无行业达到最小股票数要求")
        return {}
    print(f"  有效行业: {len(valid)} 个 (≥{min_stocks}只股票)")
    for ind, s in list(valid.items())[:5]:
        print(f"    {ind} {len(s)}只")
    if len(valid) > 5:
        print(f"    ... 还有 {len(valid)-5} 个")

    results = {}
    n_total = len(factor_cols) * len(valid)
    n_done = 0
    for col in factor_cols:
        cn = CN_NAMES.get(col, col)
        print(f"\n  [{cn}] 行业穿透...")

        # 对每个行业过滤股票并计算 IC
        f_wide = industries_df.pivot(index="trade_date", columns="stock_code", values=col)
        ind_results = {}

        for industry, stocks in valid.items():
            ind_stocks_filtered = [s for s in stocks if s in f_wide.columns]
            if len(ind_stocks_filtered) < min_stocks:
                continue
            f_ind = f_wide[ind_stocks_filtered]
            ic_series = compute_daily_ic(f_ind, fwd_ret)
            if ic_series is None or len(ic_series) < 20:
                continue

            # ── 标准时序分析管道 ──
            roll = rolling_window_analysis(ic_series)
            smoothed = None
            if roll and 40 in roll:
                si = roll[40]["ic_mean"].dropna()
                if len(si) >= 20:
                    smoothed = si
            trend = classify_trend(smoothed) if smoothed is not None else classify_trend(ic_series)
            bounds = compute_historical_bounds(smoothed, trend) if smoothed is not None else compute_historical_bounds(ic_series, trend)
            if not bounds:
                bounds = {"position_pct": 0.5, "near_upper": False, "near_lower": False}
            st = detect_short_term_improvement(ic_series)
            comp = compute_composite_score(ic_series, trend, bounds, st)

            ic20 = float(ic_series.iloc[-20:].mean()) if len(ic_series) >= 20 else 0.0
            ind_results[industry] = {
                "industry": industry,
                "n_stocks": len(ind_stocks_filtered),
                "ic_20d_mean": round(ic20, 4),
                "signal": st.get("improvement_signal", "None"),
                "position_pct": bounds.get("position_pct", 0.5),
                "composite_score": comp.get("composite_score", 50),
                "trend_type": trend.get("label", ""),
                "trend_direction": trend.get("direction", ""),
                "improvement_unanimity": st.get("improvement_unanimity", 0),
                "st_score": comp.get("st_score", 0),
                "stability_score": comp.get("stability_score", 0),
            }
            n_done += 1

        results[col] = {"cn_name": cn, "industries": ind_results}
    return results


def main():
    parser = argparse.ArgumentParser(description="Factor Temporal Trend Analysis")
    parser.add_argument("--pool", type=str, default="csi500",
                        choices=["csi500", "hs300", "csi1000", "all"],
                        help="股票池")
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 5],
                        help="前向收益周期")
    parser.add_argument("--days", type=int, default=0,
                        help="仅分析最近N天 (0=全部)")
    parser.add_argument("--top-k", type=int, default=20,
                        help="显示Top K个因子")
    parser.add_argument("--by-sector", action="store_true",
                        help="按行业穿透分析（仅第一股票池）")
    parser.add_argument("--sector-factors", type=int, default=6,
                        help="行业分析中分析的因子数量（取排名前N）")
    args = parser.parse_args()

    t0 = datetime.now()
    print("=" * 70)
    print(f"  {datetime.now():%Y-%m-%d %H:%M} — 因子时间序列趋势分析")
    print(f"  Pool: {args.pool}, Horizon: {args.horizon}d, Days: {'全部' if args.days == 0 else args.days}")
    print("=" * 70)

    # ── Load data ──
    all_data, fwd_ret = load_data(pool=args.pool, horizon=args.horizon)

    # ── Analyze each pool ──
    pool_results = {}
    for p, data in all_data.items():
        factors = data["factors"]
        factor_cols = data["factor_cols"]
        print(f"\n[{p}] 分析 {len(factor_cols)} 个因子...")

        pool_res = {}
        for i, col in enumerate(factor_cols):
            f_wide = factors.pivot(index="trade_date", columns="stock_code", values=col)
            if args.days > 0 and len(f_wide) > args.days:
                f_wide = f_wide.iloc[-args.days:]

            ic_series = compute_daily_ic(f_wide, fwd_ret)
            if ic_series is None or len(ic_series) < 20:
                continue

            # ── 滚动窗口分析 ──
            roll_analysis = rolling_window_analysis(ic_series)

            # 用滚动均值IC (40d) 做趋势检测
            smoothed_ic = None
            if roll_analysis and 40 in roll_analysis:
                si = roll_analysis[40]["ic_mean"].dropna()
                if len(si) >= 20:
                    smoothed_ic = si

            # ── 趋势 vs 震荡 ──
            if smoothed_ic is not None:
                trend_info = classify_trend(smoothed_ic)
            else:
                trend_info = classify_trend(ic_series)

            # ── 历史上下界 ──
            if smoothed_ic is not None:
                bounds = compute_historical_bounds(smoothed_ic, trend_info)
            else:
                bounds = compute_historical_bounds(ic_series, trend_info)
            if not bounds:
                bounds = {"position_pct": 0.5, "near_upper": False, "near_lower": False, "breakout_up": False, "breakout_down": False}
            # ── 短周期改善 ──
            st_improve = detect_short_term_improvement(ic_series)

            # ── 综合评分 ──
            comp = compute_composite_score(ic_series, trend_info, bounds, st_improve)
            comp_score = comp.get("composite_score", 50)

            # 当前IC
            ic_20d = float(ic_series.iloc[-20:].mean()) if len(ic_series) >= 20 else float(ic_series.iloc[-5:].mean())
            ic_60d = float(ic_series.iloc[-60:].mean()) if len(ic_series) >= 60 else ic_20d

            pool_res[col] = {
                "cn_name": CN_NAMES.get(col, col),
                "family": FAMILIES.get(col, "其他"),
                "pool": p,
                "n_ic_dates": len(ic_series),
                "ic_20d_mean": round(ic_20d, 4),
                "ic_60d_mean": round(ic_60d, 4),
                "trend_type": trend_info.get("type", "unknown"),
                "trend_label": trend_info.get("label", "未知"),
                "trend_direction": trend_info.get("direction", "unknown"),
                "mk_p": round(trend_info.get("mk_p", 1.0), 4),
                "mk_tau": round(trend_info.get("mk_Tau", 0.0), 4),
                "hurst": round(trend_info.get("hurst", 0.5), 3),
                "n_trend_signals": trend_info.get("n_trend_signals", 0),
                "bounds": bounds,
                **st_improve,
                **comp,
            }
            if (i + 1) % 10 == 0:
                print(f"  [{p}] 已处理 {i+1}/{len(factor_cols)}...")

        pool_results[p] = pool_res
        print(f"  [{p}] 完成 {len(pool_res)}/{len(factor_cols)} 因子")

    # ── Select main pool for ranking ──
    main_pool = list(pool_results.keys())[0]
    results = pool_results[main_pool]

    # ── Rank ──
    ranked = sorted(results.items(), key=lambda x: x[1].get("composite_score", 0), reverse=True)
    top_k = min(args.top_k, len(ranked))

    elapsed = (datetime.now() - t0).total_seconds()

    # ── Output ──
    print("\n" + "=" * 70)
    print(f"  🏆 TOP {top_k} 最佳因子 (综合评分)")
    print(f"  Pool: {main_pool} | 分析耗时: {elapsed:.1f}s")
    print("=" * 70)

    col_headers = f"{'排名':>4} {'因子':<16} {'类型':<8} {'方向':<8} {'信号':<12} {'趋势分':>7} {'改善分':>7} {'IC分':>7} {'综合分':>7}"
    print()
    print(col_headers)
    print("-" * len(col_headers))

    rank = 0
    for name, r in ranked[:top_k]:
        rank += 1
        cn = r.get("cn_name", name)[:12]
        trend_type = r.get("trend_label", "?")
        direction = r.get("trend_direction", "?")
        signal = r.get("improvement_signal", "?")
        trend_s = r.get("trend_score", 0)
        st_s = r.get("st_score", 0)
        ic_s = r.get("ic_score", 0)
        comp_s = r.get("composite_score", 0)
        d = direction[0].upper()
        print(f"{rank:>4} {cn:<16} {trend_type:<8} {d:<8} {signal:<12} {trend_s:>6.1f} {st_s:>6.1f} {ic_s:>6.1f} {comp_s:>6.1f}")

    print()

    # ── Detailed table ──
    print(f"{'排名':>4} {'因子':<16} {'类型':<6} {'信号':<12} {'IC_20d':>7} {'IC_60d':>7} {'MK_Tau':>7} {'Hurst':>6} {'位置%':>6} {'改善一致性':>8}")
    print("-" * 90)
    rank = 0
    for name, r in ranked[:top_k]:
        rank += 1
        cn = r.get("cn_name", name)[:12]
        tt = r.get("trend_label", "?")[:4]
        sig = r.get("improvement_signal", "?")[:10]
        ic20 = r.get("ic_20d_mean", 0)
        ic60 = r.get("ic_60d_mean", 0)
        tau = r.get("mk_tau", 0)
        hurst = r.get("hurst", 0.5)
        pos = r.get("bounds", {}).get("position_pct", 0.5)
        unam = r.get("improvement_unanimity", 0)
        print(f"{rank:>4} {cn:<16} {tt:<6} {sig:<12} {ic20:>7.4f} {ic60:>7.4f} {tau:>7.3f} {hurst:>6.3f} {pos:>5.1%} {unam:>7.1%}")

    # ── Key findings ──
    print("\n" + "=" * 70)
    print("  📊 关键发现")
    print("=" * 70)

    # 趋势分布
    trending = [v for v in results.values() if v.get("trend_type") == "trending"]
    oscillating = [v for v in results.values() if v.get("trend_type") == "oscillating"]
    random_type = [v for v in results.values() if v.get("trend_type") == "random"]
    print(f"  趋势分布: 趋势型 {len(trending)} | 震荡型 {len(oscillating)} | 随机型 {len(random_type)}")

    # 改善信号分布
    strong_buy = [v for v in results.values() if v.get("improvement_signal") == "Strong Buy"]
    buy = [v for v in results.values() if v.get("improvement_signal") == "Buy"]
    watch = [v for v in results.values() if v.get("improvement_signal") == "Watch"]
    none_sig = [v for v in results.values() if v.get("improvement_signal") == "None"]
    print(f"  改善信号: Strong Buy {len(strong_buy)} | Buy {len(buy)} | Watch {len(watch)} | None {len(none_sig)}")

    # 趋势向上中信号为 Strong Buy/Buy 的
    best = [r for r in results.values()
            if r.get("trend_type") == "trending"
            and r.get("trend_direction") == "up"
            and r.get("improvement_signal") in ("Strong Buy", "Buy")]
    if best:
        print(f"\n  🎯 当前最值得关注的因子 (趋势向上 + 改善信号):")
        sorted_best = sorted(best, key=lambda x: x.get("composite_score", 0), reverse=True)
        for r in sorted_best[:5]:
            print(f"     {r.get('cn_name','?'):<12} 综合分={r.get('composite_score',0):.1f} "
                    f"信号={r.get('improvement_signal','?')} "
                    f"Hurst={r.get('hurst',0):.3f} "
                    f"IC_20d={r.get('ic_20d_mean',0):.4f}")

    # ── Save report ──
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pool": main_pool,
        "horizon": args.horizon,
        "days": args.days,
        "n_factors": len(results),
        "n_trending": len(trending),
        "n_oscillating": len(oscillating),
        "n_random": len(random_type),
        "findings": {
            "trend_distribution": {
                "trending": len(trending), "oscillating": len(oscillating), "random": len(random_type),
            },
            "signal_distribution": {
                "strong_buy": len(strong_buy), "buy": len(buy), "watch": len(watch), "none": len(none_sig),
            },
            "best_factors": [
                {
                    "name": name,
                    "cn_name": r.get("cn_name", name),
                    "composite_score": r.get("composite_score", 0),
                    "trend_type": r.get("trend_label", ""),
                    "trend_direction": r.get("trend_direction", ""),
                    "signal": r.get("improvement_signal", ""),
                    "ic_20d": r.get("ic_20d_mean", 0),
                    "hurst": r.get("hurst", 0.5),
                }
                for name, r in sorted(
                    [x for x in results.items()
                        if x[1].get("trend_type") == "trending"
                        and x[1].get("trend_direction") == "up"
                        and x[1].get("improvement_signal") in ("Strong Buy", "Buy")],
                    key=lambda x: x[1].get("composite_score", 0), reverse=True
                )[:10]
            ],
        },
        "rankings": [
            {
                "rank": i + 1,
                "name": name,
                "cn_name": r.get("cn_name", name),
                "composite_score": r.get("composite_score", 0),
                "trend_type": r.get("trend_label", ""),
                "trend_direction": r.get("trend_direction", ""),
                "signal": r.get("improvement_signal", ""),
                "ic_20d_mean": r.get("ic_20d_mean", 0),
                "ic_60d_mean": r.get("ic_60d_mean", 0),
                "mk_tau": r.get("mk_tau", 0),
                "hurst": r.get("hurst", 0.5),
                "position_pct": r.get("bounds", {}).get("position_pct", 0.5),
                "improvement_unanimity": r.get("improvement_unanimity", 0),
                "trend_score": r.get("trend_score", 0),
                "st_score": r.get("st_score", 0),
                "ic_score": r.get("ic_score", 0),
                "room_score": r.get("room_score", 0),
                "stability_score": r.get("stability_score", 0),
            }
            for i, (name, r) in enumerate(ranked[:30])
        ],
    }

    json_path = OUT_DIR / "latest_report.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[完成] JSON报告: {json_path}")
    print(f"[完成] 总耗时 {elapsed:.1f}s")

    # ── 按行业穿透（可选）──
    if args.by_sector:
        print("\n" + "=" * 70)
        print(f"  🔬 行业穿透分析 — {main_pool}")
        print("=" * 70)
        ind_map = load_industry_map()
        if ind_map:
            top_factors = [name for name, _ in ranked[:args.sector_factors]]
            print(f"  分析因子 ({len(top_factors)}): {', '.join(CN_NAMES.get(n,n) for n in top_factors)}")
            ind_results = run_industry_analysis(
                all_data[main_pool]["factors"], top_factors,
                fwd_ret, ind_map
            )

            # 输出行业分析结果
            for col, factor_res in ind_results.items():
                cn = factor_res["cn_name"]
                industries = factor_res["industries"]
                # 按综合分排序
                sorted_ind = sorted(industries.items(), key=lambda x: -x[1]["composite_score"])
                print(f"\n  ── {cn} 行业穿透 ──")
                print(f"  {'信号':<12} {'行业':<14} {'IC_20d':>7} {'位置%':>6} {'综合分':>6} {'改善一致性':>7} {'股票数':>5}")
                print(f"  {'-'*57}")
                for industry, r in sorted_ind[:12]:
                    sig = r.get("signal", "?")
                    pct = r.get("position_pct", 0.5)
                    print(f"  {sig:<12} {industry:<14} {r['ic_20d_mean']:>+7.4f} {pct:>5.1%} {r['composite_score']:>5.1f} {r['improvement_unanimity']:>6.1%} {r['n_stocks']:>4d}")
                if len(sorted_ind) > 12:
                    print(f"  ... 还有 {len(sorted_ind) - 12} 个行业")

            # 保存行业报告
            sector_path = OUT_DIR / "sector_report.json"
            # 可序列化处理
            sector_data = {}
            for col, fr in ind_results.items():
                sector_data[col] = {
                    "cn_name": fr["cn_name"],
                    "industries": {ind: vars for ind, vars in sorted(fr["industries"].items(), key=lambda x: -x[1].get("composite_score", 0))},
                }
            with open(sector_path, "w") as f:
                json.dump(sector_data, f, indent=2, ensure_ascii=False)
            print(f"\n[完成] 行业报告: {sector_path}")

    # 总耗时
    if args.by_sector:
        elapsed_total = (datetime.now() - t0).total_seconds()
        print(f"[完成] 总耗时 {elapsed_total:.1f}s")


if __name__ == "__main__":
    main()
