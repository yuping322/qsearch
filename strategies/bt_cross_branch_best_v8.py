#!/usr/bin/env python3
"""bt_cross_branch_best_v8.py — 进阶突破版 (目标: 年化20-30%)

4个核心创新:
  1. 扩充因子池: S5 + vwap_ratio(技术) + cov_ret_vol_5(量价) + mom_60(动量)
  2. 信号离散度自适应集中: 因子间分歧小时集中, 分歧大时分散
  3. 修正止损: 正确记录-7%亏损, 非跳过
  4. 波动率平价: 每票等风险贡献

杠杆链条:
  因子扩充 → 信号质量↑ → 可更集中 → 收益↑
  离散度自适应 → 动态调集中度 → 收益↑↑
  修正止损+波动率平价 → 风控↑ → 夏普↑
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

# ── 从v6/v7复用已验证的基础函数 ──
from strategies.bt_cross_branch_best_v6 import (
    load_universe, load_panel, compute_metrics, START_DATE, END_DATE, IS_CUT,
    BASE_DIR, DATA_STOCKS, DATA_MF, DATA_DB, UNIVERSE_DIR, OUTPUT_DIR, POOL
)

# ── v8 方案定义 ──
SCHEMES = {
    # === G1: 基线验证 ===
    "v8_s5_t3_lin": {
        "desc": "v7基线: S5@Top3%+lin", 
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    # === G2: 因子扩充 ===
    "v8_s6_t3_lin": {
        "desc": "S6(S5+vwap)@Top3%+lin",
        "factor_set": "S6", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    "v8_s7_t3_lin": {
        "desc": "S7(S5+vwap+cov_ret_vol)@Top3%+lin",
        "factor_set": "S7", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    "v8_s8_t3_lin": {
        "desc": "S8(S5+vwap+cov+mom60)@Top3%+lin",
        "factor_set": "S8", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    # 集中度提升
    "v8_s8_t2_lin": {
        "desc": "S8@Top2%+lin",
        "factor_set": "S8", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    # === G3: 离散度自适应集中 ===
    "v8_s5_disp": {
        "desc": "S5+离散度自适应(Top1-5%)+lin",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": False
    },
    "v8_s8_disp": {
        "desc": "S8+离散度自适应(Top1-5%)+lin",
        "factor_set": "S8", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": False
    },
    # === G4: 修正止损 ===
    "v8_s5_t2_sl": {
        "desc": "S5@Top2%+lin+止损-7%(修正版)",
        "factor_set": "S5", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": True, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    "v8_s8_t2_sl": {
        "desc": "S8@Top2%+lin+止损-7%(修正版)",
        "factor_set": "S8", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": True, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    # === G5: 波动率平价 ===
    "v8_s5_t2_vol": {
        "desc": "S5@Top2%+波动率平价",
        "factor_set": "S5", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": True
    },
    "v8_s8_t2_vol": {
        "desc": "S8@Top2%+波动率平价",
        "factor_set": "S8", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": True
    },
    # === G6: 组合 ===
    "v8_s5_disp_sl": {
        "desc": "S5+离散度+止损-7%",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": True, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": False
    },
    "v8_s8_disp_vol": {
        "desc": "S8+离散度+波动率平价",
        "factor_set": "S8", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": True
    },
    "v8_s8_t2_disp_vol_sl": {
        "desc": "S8@Top2%+离散度+波动率平价+止损",
        "factor_set": "S8", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": True, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": True
    },
    # === G7: 信号强度权重(代替秩线性) ===
    "v8_s5_t2_str": {
        "desc": "S5@Top2%+信号强度权重",
        "factor_set": "S5", "top_pct": 0.02, "horizon": 5, "weighting": "strength",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    "v8_s8_t3_str": {
        "desc": "S8@Top3%+信号强度权重",
        "factor_set": "S8", "top_pct": 0.03, "horizon": 5, "weighting": "strength",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    "v8_s5_disp_vol": {
        "desc": "S5+离散度+波动率平价",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": True
    },
    "v8_s5_disp_agg": {
        "desc": "S5+离散度激进(Top0.5-3%)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": False
    },
    "v8_s5_t2_sl_fixed": {
        "desc": "S5@Top2%+lin+止损-7%(修正v2)",
        "factor_set": "S5", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": True, "multi_signal": False,
        "dispersion_adaptive": False, "vol_target": False
    },
    "v8_s5_disp_sl_fixed": {
        "desc": "S5+离散度+止损-7%(修正v2)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": True, "multi_signal": False,
        "dispersion_adaptive": True, "vol_target": False
    },
}

ORDERED_SCHEMES = list(SCHEMES.keys())


# ════════════════════════════════════════════
#  v8 核心函数
# ════════════════════════════════════════════

def load_benchmark():
    """Load CSI500 index for potential use."""
    df = pd.read_parquet(os.path.join(BASE_DIR, "data", "benchmark", "benchmark_zz500.parquet"))
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["ma200"] = df["close"].rolling(200, min_periods=100).mean()
    df["above_ma200"] = df["close"] >= df["ma200"]
    return df[["trade_date", "close", "ma200", "above_ma200"]]


def compute_new_factors(panel):
    """计算 v8 新增的3个因子: vwap_ratio, cov_ret_vol_5, mom_60"""
    panel = panel.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    
    # 1. vwap_ratio: close / VWAP = close * volume / amount
    #   >1 表示收在均价以上 (看涨)
    panel["vwap_ratio"] = np.where(
        panel["amount"] > 0,
        panel["close"] * panel["volume"] / panel["amount"],
        np.nan
    )
    
    # 2. cov_ret_vol_5: 5日滚动协方差(日收益率, 日成交量变化率)
    panel["ret_1d"] = panel.groupby("stock_code")["close"].pct_change()
    panel["vol_chg"] = panel.groupby("stock_code")["volume"].pct_change()
    
    def rolling_cov_5d(g):
        ret = g["ret_1d"].values
        vol = g["vol_chg"].values
        # rolling 5-day covariance
        n = len(ret)
        cov = np.full(n, np.nan)
        for i in range(4, n):
            rr = ret[i-4:i+1]
            vv = vol[i-4:i+1]
            if np.isfinite(rr).sum() >= 3 and np.isfinite(vv).sum() >= 3:
                cov[i] = np.cov(rr[~np.isnan(rr) & ~np.isnan(vv)], 
                               vv[~np.isnan(rr) & ~np.isnan(vv)], ddof=1)[0,1]
        return cov
    
    panel["cov_ret_vol_5"] = np.concatenate([
        rolling_cov_5d(g) for _, g in panel.groupby("stock_code")
    ])
    
    # 3. mom_60: 60日动量
    panel["mom_60"] = panel.groupby("stock_code")["close"].pct_change(60)
    
    return panel


def compute_factor_set_signals(panel, factor_set):
    """计算指定因子集合的复合信号"""
    s5_cols = ["r_F15_raw","r_F7_raw","r_F3_raw","r_F1_raw","r_F2_raw"]
    
    # 先确保基础 S5 rank cols 已存在
    if "r_F15_raw" not in panel.columns:
        # compute them from existing F*_raw
        for fc in ["F15_raw","F7_raw","F3_raw","F1_raw","F2_raw"]:
            rc = f"r_{fc}"
            if rc not in panel.columns:
                panel[rc] = panel.groupby("trade_date")[fc].rank(pct=True)
    
    # 计算新因子的rank
    for fc in ["vwap_ratio","cov_ret_vol_5","mom_60"]:
        rc = f"r_{fc}"
        if rc not in panel.columns:
            panel[rc] = panel.groupby("trade_date")[fc].rank(pct=True)
    
    if factor_set == "S5":
        cols = s5_cols
        w = [1/5]*5
    elif factor_set == "S6":
        cols = s5_cols + ["r_vwap_ratio"]
        w = [1/6]*6
    elif factor_set == "S7":
        cols = s5_cols + ["r_vwap_ratio", "r_cov_ret_vol_5"]
        w = [1/7]*7
    elif factor_set == "S8":
        cols = s5_cols + ["r_vwap_ratio", "r_cov_ret_vol_5", "r_mom_60"]
        w = [1/8]*8
    else:
        cols = s5_cols
        w = [1/5]*5
    
    signal = sum(w[i] * panel[cols[i]].values for i in range(len(cols)))
    return signal, cols


def compute_dispersion(panel, factor_cols, date_col="trade_date"):
    """计算每日因子离散度: cross-sectional mean of factor-rank std"""
    # For each stock, compute std across factor ranks
    rank_data = np.column_stack([panel[fc].values for fc in factor_cols])
    stock_disp = np.nanstd(rank_data, axis=1)
    panel["_stock_disp"] = stock_disp
    
    # Per day: mean dispersion across all stocks (market-level signal clarity)
    daily_disp = panel.groupby(date_col)["_stock_disp"].mean().to_dict()
    
    # Per day: percentile rank of this dispersion (low = high agreement)
    dates = sorted(daily_disp.keys())
    disp_values = np.array([daily_disp[d] for d in dates])
    # Rank: low dispersion → high rank (low percentile, high confidence)
    # We want: when dispersion is low → concentrate. When high → diversify.
    # disp_pctile: 0% = lowest dispersion (highest agreement), 100% = highest dispersion
    from scipy.stats import rankdata
    disp_pctiles = rankdata(disp_values) / len(disp_values)
    daily_pctile = dict(zip(dates, disp_pctiles))
    
    panel["_disp_pctile"] = panel[date_col].map(daily_pctile)
    
    # Also use stock-level dispersion as confidence weight modifier
    # Normalize stock-level dispersion per day
    panel["_stock_disp_r"] = panel.groupby(date_col)["_stock_disp"].rank(pct=True)
    
    return panel, daily_pctile


def get_adaptive_top_pct(disp_pctile, base_pct=0.03, aggressive=False):
    """根据离散度动态调整集中度"""
    if aggressive:
        if disp_pctile < 0.20:
            return 0.005  # 高度共识: Top0.5%
        elif disp_pctile < 0.50:
            return 0.015  # 中度共识: Top1.5%
        elif disp_pctile < 0.80:
            return base_pct  # 基线
        else:
            return 0.05  # 高度分歧: Top5%
    if disp_pctile < 0.25:
        # 高度共识 → 极集中
        return 0.01
    elif disp_pctile < 0.50:
        # 中度共识 → 稍集中
        return 0.02
    elif disp_pctile < 0.75:
        # 中度分歧 → 基线
        return base_pct
    else:
        # 高度分歧 → 分散
        return 0.05


def build_portfolio_v8(panel, scheme_name, scheme_config, disp_pctile_map=None):
    """v8版本组合构建: 支持自适应集中+修正止损+波动率平价+信号强度权重"""
    sc = scheme_config
    base_top_pct = sc["top_pct"]
    horizon = sc["horizon"]
    weighting = sc["weighting"]
    use_disp = sc["dispersion_adaptive"]
    use_sl = sc["stop_loss"]
    use_vol = sc["vol_target"]
    factor_set = sc["factor_set"]
    
    # ── 构建信号 ──
    signal, factor_cols = compute_factor_set_signals(panel, factor_set)
    signal = signal.flatten() if hasattr(signal, 'flatten') else np.asarray(signal).ravel()
    panel[f"sig_{scheme_name}"] = signal
    panel[f"rsig_{scheme_name}"] = panel.groupby("trade_date")[f"sig_{scheme_name}"].rank(pct=True)
    
    # ── 计算离散度 (如果需要) ──
    if use_disp and disp_pctile_map is None:
        _, disp_pctile_map = compute_dispersion(panel, factor_cols)
    
    # ── 前向收益 ──
    fwd = panel[["trade_date","stock_code","close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code","trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1)/fwd["close"] - 1
    
    # ── 波动率计算 ──
    if use_vol:
        panel["_20d_vol"] = panel.groupby("stock_code")["ret_1d"].transform(
            lambda x: x.rolling(20, min_periods=5).std())
        # Inverse vol weight (per date normalize)
        panel["_inv_vol"] = 1.0 / panel["_20d_vol"].clip(lower=0.005)
        panel["_vol_w"] = panel.groupby("trade_date")["_inv_vol"].transform(
            lambda x: x / x.sum() * len(x))
    
    result = fwd.merge(panel[["trade_date","stock_code",f"rsig_{scheme_name}"]].drop_duplicates(),
                       on=["trade_date","stock_code"], how="inner")
    if use_vol:
        result = result.merge(panel[["trade_date","stock_code","_vol_w"]].drop_duplicates(),
                             on=["trade_date","stock_code"], how="left")
    if use_disp:
        result = result.merge(panel[["trade_date","stock_code","_disp_pctile","_stock_disp_r"]].drop_duplicates(),
                             on=["trade_date","stock_code"], how="left")
    
    result = result[result["trade_date"] >= START_DATE].copy()
    result = result.sort_values(["trade_date","stock_code"]).reset_index(drop=True)
    
    # ── 逐日选股 + 构建cohorts ──
    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        # Determine effective top_pct (adaptive if needed)
        if use_disp and disp_pctile_map is not None:
            date_key = str(d)[:10]
            dp = disp_pctile_map.get(d, disp_pctile_map.get(date_key, 0.5))
            eff_top_pct = get_adaptive_top_pct(dp, base_top_pct)
        else:
            eff_top_pct = base_top_pct
        
        g_sorted = g.sort_values(f"rsig_{scheme_name}", ascending=False)
        n_sel = max(1, int(len(g_sorted) * eff_top_pct))
        daily_selected[d] = (g_sorted.head(n_sel).copy(), eff_top_pct)
    
    daily_data = {d: dict(zip(g["stock_code"], g["fwd_1d"])) for d, g in result.groupby("trade_date")}
    price_map = {d: dict(zip(g["stock_code"], g["close"])) for d, g in result.groupby("trade_date")}
    sorted_dates = sorted(daily_data.keys())

    # ── 遍历建仓 (重叠持仓 + 止损追踪) ──
    # 止损追踪: {stock_code: entry_details}
    # entry_details: [(entry_date, entry_price, weight)]
    active_positions = {}
    is_stopped = set()
    daily_port_ret = []
    
    for di, date in enumerate(sorted_dates):
        # 收集过去horizon天的选股cohorts
        cohorts_info = []
        for ci in range(max(0, di-horizon+1), di+1):
            cdate = sorted_dates[ci]
            if cdate in daily_selected:
                cohorts_info.append(daily_selected[cdate])
        
        if not cohorts_info:
            daily_port_ret.append({"trade_date":date, "port_ret":0.0, "n_held":0, "eff_top_pct":0})
            continue
        
        # ── 构建持仓 ──
        holdings = {}
        
        for cohort_df, eff_tp in cohorts_info:
            n_in = len(cohort_df)
            if n_in == 0:
                continue
            for idx, (_, row) in enumerate(cohort_df.iterrows()):
                code = row["stock_code"]
                
                # 权重计算
                if weighting == "equal":
                    w = 1.0
                elif weighting == "linear":
                    w = float(n_in - idx)
                elif weighting == "strength":
                    # 信号强度权重: 用rank percentile值
                    w = float(row[f"rsig_{scheme_name}"])
                else:
                    w = 1.0
                
                # 离散度置信度调整 (仅当启用)
                if use_disp and "_stock_disp_r" in row and pd.notna(row["_stock_disp_r"]):
                    # 低离散度(高共识) → 权重乘数>1, 高离散度 → 权重乘数<1
                    consensus_mult = 1.0 + 0.5 * (1.0 - row["_stock_disp_r"])
                    w *= consensus_mult
                
                # 波动率平价调整
                if use_vol and "_vol_w" in row and pd.notna(row["_vol_w"]):
                    w *= row["_vol_w"]
                
                holdings[code] = holdings.get(code, 0) + w
        
        # Remove stopped-out stocks from holdings
        for code in list(holdings.keys()):
            if code in is_stopped:
                del holdings[code]
        
        # 归一化
        total_w = sum(holdings.values())
        if total_w > 0:
            for code in holdings:
                holdings[code] /= total_w
        
        # ── 止损检查 (修正版v2: 使用price_map正确计算) ──
        entry_prices = {}
        for ci in range(max(0, di-horizon+1), di+1):
            cdate = sorted_dates[ci]
            if cdate in daily_selected:
                cohort_df, _ = daily_selected[cdate]
                for _, row in cohort_df.iterrows():
                    code = row["stock_code"]
                    if code not in entry_prices:
                        entry_prices[code] = row["close"]
        
        sl_hits = {}
        if use_sl and di + 1 < len(sorted_dates):
            next_date = sorted_dates[di+1]
            next_px = price_map.get(next_date, {})
            for code in list(holdings.keys()):
                if code in entry_prices:
                    entry_px = entry_prices[code]
                    curr_px = next_px.get(code, np.nan)
                    if np.isfinite(curr_px) and np.isfinite(entry_px) and entry_px > 0:
                        cum_ret = curr_px / entry_px - 1
                        if cum_ret < -0.07:
                            sl_hits[code] = -0.07
                            is_stopped.add(code)
        
        # ── 获取下一日收益 ──
        if di + 1 >= len(sorted_dates):
            daily_port_ret.append({"trade_date":date, "port_ret":0.0, "n_held":len(holdings), "eff_top_pct":0})
            continue
        
        next_date = sorted_dates[di+1]
        nh = daily_data.get(next_date, {})
        
        # 计算组合收益
        stock_rets = {}
        for code, weight in holdings.items():
            if use_sl and code in sl_hits:
                stock_rets[code] = (weight, sl_hits[code])
            elif code not in is_stopped:
                r = nh.get(code, np.nan)
                if np.isfinite(r):
                    stock_rets[code] = (weight, r)
        
        if stock_rets:
            total_w_active = sum(w for w, _ in stock_rets.values())
            if total_w_active > 0:
                port_ret = sum(w * r for w, r in stock_rets.values()) / total_w_active * 1.0
            else:
                port_ret = 0.0
        else:
            port_ret = 0.0
        
        daily_port_ret.append({
            "trade_date": date,
            "port_ret": port_ret,
            "n_held": len(holdings),
            "eff_top_pct": base_top_pct if not use_disp else 0
        })
    
    perf = pd.DataFrame(daily_port_ret)
    perf = perf[perf["n_held"] > 0].reset_index(drop=True)
    return perf


# ── 单因子测试辅助 ──
def test_single_factor(panel, factor_name, top_pct=0.03):
    """测试单个因子的组合表现"""
    rc = f"r_{factor_name}"
    if rc not in panel.columns:
        return None
    
    fwd = panel[["trade_date","stock_code","close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code","trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1)/fwd["close"] - 1
    result = fwd.merge(panel[["trade_date","stock_code",rc]].drop_duplicates(),
                       on=["trade_date","stock_code"], how="inner")
    result = result[result["trade_date"] >= "2020-01-01"].copy()
    
    daily_ret = []
    for d, g in result.groupby("trade_date"):
        g_sorted = g.sort_values(rc, ascending=False)
        n_sel = max(1, int(len(g_sorted) * top_pct))
        sel = g_sorted.head(n_sel)
        ret = sel["fwd_1d"].mean()
        daily_ret.append(ret)
    
    return compute_metrics(pd.Series(daily_ret))


def main():
    t_start = time.time()
    print("=" * 110)
    print("  CROSS_BRANCH_BEST_v8 — 进阶突破版 (目标: 年化20-30%)")
    print(f"  4大创新: 因子扩充+离散度自适应+修正止损+波动率平价")
    print(f"  基线(v7最佳实用): S5@Top2%+lin → 17.88%, Sharpe=0.860")
    print(f"  Pool: {POOL} | Period: {START_DATE} ~ {END_DATE}")
    print("=" * 110)
    print()
    for sk, sv in SCHEMES.items():
        tags = [sv["factor_set"]]
        if sv["dispersion_adaptive"]: tags.append("DISP")
        if sv["stop_loss"]: tags.append("SL-fix")
        if sv["vol_target"]: tags.append("VOL")
        tag_str = f" [{'+'.join(tags)}]" if tags else ""
        print(f"  {sk:30s} {sv['desc']}{tag_str}")
    print()
    
    # ── 1. 数据加载 ──
    print("[STEP 1] Loading universe...")
    universe = load_universe(POOL)
    print(f"  {len(universe)} codes\n")
    
    print("[STEP 2] Loading stock data...")
    panel, _ = load_panel(universe, DATA_STOCKS,
                          cols=["stock_code","trade_date","open","high","low","close","volume","amount"])
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"  {len(panel):,} rows\n")
    
    print("[STEP 3] Merging MoneyFlow + DailyBasic...")
    mf, _ = load_panel(universe, DATA_MF, cols=["stock_code","trade_date","buy_lg_vol","sell_lg_vol"])
    db, _ = load_panel(universe, DATA_DB, cols=["stock_code","trade_date","pe","turnover_rate_f"])
    panel = panel.merge(mf, on=["stock_code","trade_date"], how="left")
    panel = panel.merge(db, on=["stock_code","trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")
    
    # ── 2. 因子计算 ──
    print("[STEP 4] Computing S5 factors (v6 engine)...")
    from strategies.bt_cross_branch_best_v6 import compute_s5_factors
    panel, _ = compute_s5_factors(panel)
    print(f"  Panel cols: {len(panel.columns)}\n")
    
    print("[STEP 5] Computing v8 new factors (vwap_ratio, cov_ret_vol_5, mom_60)...")
    panel = compute_new_factors(panel)
    print(f"  Panel cols: {len(panel.columns)}\n")
    
    # ── 单因子测试 ──
    print("[STEP 5b] Single-factor Top3% test...")
    test_factors = [
        "F15_raw","F7_raw","F3_raw","F1_raw","F2_raw",
        "vwap_ratio","cov_ret_vol_5","mom_60"
    ]
    sf_results = {}
    for fc in test_factors:
        sf = test_single_factor(panel, fc, top_pct=0.03)
        if sf:
            sf_results[fc] = sf
            print(f"  {fc:20s}: Sharpe={sf['sharpe']:.3f} Ret={sf['annual_ret_pct']:+6.2f}% Vol={sf['annual_vol_pct']:.1f}% MDD={sf['max_dd_pct']:.1f}%")
    
    # ── 数据质量 ──
    print("\n[STEP 6] Data quality check...")
    panel2020 = panel[panel["trade_date"] >= "2020-01-01"]
    for col in ["r_S5_equal","r_vwap_ratio","r_cov_ret_vol_5","r_mom_60"]:
        if col in panel2020.columns:
            v = panel2020[col].dropna()
            print(f"  {col:20s}: n={len(v):>8,d} mean={v.mean():.4f} nan={panel2020[col].isna().mean():.1%}")
    print()
    
    # ── 计算全局离散度映射 ──
    print("[STEP 6b] Computing dispersion map...")
    _, factor_cols = compute_factor_set_signals(panel, "S5")
    _, disp_pctile_map = compute_dispersion(panel, factor_cols)
    n_disp = len(disp_pctile_map)
    disp_values = np.array(list(disp_pctile_map.values()))
    print(f"  Dispersion days: {n_disp}, mean={disp_values.mean():.3f}, std={disp_values.std():.3f}\n")
    
    # ── 7. 运行回测 ──
    print(f"[STEP 7] Running {len(SCHEMES)} schemes...\n")
    
    results = {}
    for sk, sv in SCHEMES.items():
        desc = sv["desc"]
        print(f"  {sk:30s} {desc}...", end=" ", flush=True)
        t0 = time.time()
        perf = build_portfolio_v8(panel, sk, sv, disp_pctile_map=disp_pctile_map)
        results[sk] = perf
        m = compute_metrics(perf["port_ret"])
        print(f"Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.2f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  MDD={m['max_dd_pct']:.1f}%  ({time.time()-t0:.1f}s)")
    
    # ── 8. 结果汇总 ──
    comparison = {}
    for sk in ORDERED_SCHEMES:
        comparison[sk] = compute_metrics(results[sk]["port_ret"])
    
    print(f"\n{'='*110}")
    print(f"  CROSS_BRANCH_BEST_v8 — 多方案对比 (目标20-30%)")
    print(f"{'='*110}")
    h = (f"  {'方案':<30s} {'因子集':>5s} {'Top':>5s} {'加权':>7s} {'Sharpe':>8s} "
         f"{'年化%':>8s} {'波动%':>8s} {'MDD%':>9s} {'Calmar':>7s}")
    print(h)
    print(f"  {'─'*95}")
    
    sorted_sk = sorted(comparison.keys(), key=lambda k: comparison[k]['annual_ret_pct'], reverse=True)
    
    for sk in sorted_sk:
        m = comparison[sk]
        sv = SCHEMES[sk]
        wgt = sv["weighting"]
        tags = []
        if sv["dispersion_adaptive"]: tags.append("disp")
        if sv["stop_loss"]: tags.append("sl")
        if sv["vol_target"]: tags.append("vol")
        tag_str = f"({'+'.join(tags)})" if tags else ""
        wgt_str = f"{wgt}{tag_str}" if tag_str else wgt
        line = (f"  {sv['desc']:<30s} {sv['factor_set']:>5s} {sv['top_pct']*100:>3.0f}% "
                f"{wgt_str:>12s} "
                f"{m['sharpe']:>8.3f} {m['annual_ret_pct']:>7.2f}% "
                f"{m['annual_vol_pct']:>7.2f}% {m['max_dd_pct']:>8.2f}% {m['calmar']:>7.3f}")
        print(line)
    
    # ── Top 5 详情 ──
    print(f"\n  {'─'*70}")
    print(f"  【Top 5 方案分段表现】")
    print(f"  {'─'*70}")
    for rank, sk in enumerate(sorted_sk[:5], 1):
        m = comparison[sk]
        perf = results[sk]
        print(f"\n  {rank}. {SCHEMES[sk]['desc']} — Sharpe={m['sharpe']:.3f} 年化={m['annual_ret_pct']:+.2f}%")
        segs = []
        for label, mask in [("IS 2020-24", perf["trade_date"] <= IS_CUT),
                            ("OOS 2025", (perf["trade_date"] > IS_CUT) & (perf["trade_date"] < "2026-01-01")),
                            ("OOS 2026", perf["trade_date"] >= "2026-01-01")]:
            sub = perf[mask]
            if len(sub) >= 5:
                s2 = compute_metrics(sub["port_ret"])
                segs.append((label, s2))
        for lb, s2 in segs:
            print(f"     {lb:<12s}: Sharpe={s2['sharpe']:.3f}  Ret={s2['annual_ret_pct']:+7.2f}%  "
                  f"Vol={s2['annual_vol_pct']:.1f}%  DD={s2['max_dd_pct']:.1f}%")
    
    # ── v6/v7/v8三代对比 ──
    print(f"\n{'='*110}")
    print(f"  【三代对比】")
    v6_base = {"sharpe":0.781,"ret":16.03,"vol":20.53,"mdd":-22.55,"calmar":0.711}
    v7_base = {"sharpe":0.860,"ret":17.88,"vol":20.80,"mdd":-21.60,"calmar":0.828}
    
    rows = [("v6 S5@Top3_lin", v6_base),
            ("v7 S5@Top2_lin", v7_base)]
    for sk in sorted_sk[:3]:
        m = comparison[sk]
        rows.append((f"v8 {SCHEMES[sk]['desc'][:22]}", m))
    
    print(f"  {'指标':<22s}", end="")
    for lab, _ in rows:
        print(f" {lab:>24s}", end="")
    print()
    print(f"  {'─'*22}", end="")
    for _ in rows:
        print(f" {'─'*24}", end="")
    print()
    for mk, ml in [("sharpe","Sharpe"),("annual_ret_pct","年化%"),("annual_vol_pct","波动%"),
                    ("max_dd_pct","MDD%"),("calmar","Calmar")]:
        print(f"  {ml:<22s}", end="")
        for _, m in rows:
            print(f" {m.get(mk,0):>23.2f}", end="")
        print()
    
    # ── 单因子对比 ──
    print(f"\n{'='*110}")
    print(f"  【单因子Top3%对比 (v8新增因子 vs S5组件)】")
    print(f"{'='*110}")
    print(f"  {'因子':<22s} {'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>9s} {'Calmar':>7s}")
    print(f"  {'─'*62}")
    for fc in sorted(sf_results.keys(), key=lambda k: sf_results[k]['annual_ret_pct'], reverse=True):
        s = sf_results[fc]
        print(f"  {fc:<22s} {s['sharpe']:>8.3f} {s['annual_ret_pct']:>7.2f}% {s['annual_vol_pct']:>7.2f}% {s['max_dd_pct']:>8.2f}% {s['calmar']:>7.3f}")
    
    # ── 保存 ──
    out = {
        "strategy":"CROSS_BRANCH_BEST_v8",
        "version":8,
        "description":"进阶突破版 — 因子扩充(S8)+离散度自适应+修正止损+波动率平价",
        "config":{"pool":POOL,"start":START_DATE,"end":END_DATE,"is_cut":str(IS_CUT)},
        "baseline_v6":{"sharpe":0.781,"annual_ret_pct":16.03,"scheme":"S5@Top3%+lin"},
        "baseline_v7":{"sharpe":0.860,"annual_ret_pct":17.88,"scheme":"S5@Top2%+lin"},
        "single_factor_tests":{k:{kk:vv for kk,vv in v.items() if kk != 'n_days'} 
                              for k,v in sf_results.items()},
        "schemes":{sk:{"desc":sv["desc"],"factor_set":sv["factor_set"],"top_pct":sv["top_pct"],
                       "weighting":sv["weighting"],"dispersion_adaptive":sv["dispersion_adaptive"],
                       "stop_loss":sv["stop_loss"],"vol_target":sv["vol_target"]}
                   for sk,sv in SCHEMES.items()},
        "comparison":comparison,
        "top5": [{"scheme":sk,"perf":comparison[sk],"desc":SCHEMES[sk]["desc"]} for sk in sorted_sk[:5]],
        "generated_at":datetime.now().isoformat(),
    }
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v8_results.json")
    with open(out_path,"w") as f:
        json.dump(out,f,indent=2,ensure_ascii=False,default=str)
    print(f"\n  Saved to {out_path}")
    total_time = time.time()-t_start
    print(f"\n  Done in {total_time:.1f}s ({total_time/60:.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
