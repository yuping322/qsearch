#!/usr/bin/env python3
"""bt_cross_branch_best_v9.py — 终极突破版 (目标: 年化25-40%)

v8发现:
  - S5+dispersion = 18.37% (Sharpe 0.878) ← 最佳风险调整
  - 单因子F7(52周高点接近度) = 85%年化 (Sharpe 2.938)!
  - S5等权严重稀释了F7
  - 加更多因子(S6/S7/S8)反而降低表现
  - SL逻辑有bug (-100%回报)

v9创新:
  1. F7主导加权: F7权重40%, 其他4因子各15%
  2. Return对齐修复: 使用date而非next_date查daily_data
  3. 修复止损: 累积回报追踪, 不替代日回报
  4. 动态杠杆: 基于离散度0.8x-1.5x
  5. MA200择时: 大盘<MA200时降仓50%
  6. 激进离散度: Top0.5-3%而非1-5%
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from strategies.bt_cross_branch_best_v6 import (
    load_universe, load_panel, compute_metrics, START_DATE, END_DATE, IS_CUT,
    BASE_DIR, DATA_STOCKS, DATA_MF, DATA_DB, UNIVERSE_DIR, OUTPUT_DIR, POOL
)

# ── v9 方案定义 ──
SCHEMES = {
    # === G1: 基线验证 ===
    "v9_s5_disp": {
        "desc": "v8最佳: S5+disp(Top1-5%)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_s5_disp_agg": {
        "desc": "S5+激进disp(Top0.5-3%)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": True,
        "ma200_filter": False, "ma200_cut": 0.0,
    },

    # === G2: F7主导加权 ===
    "v9_s5_f7h_t3": {
        "desc": "S5(F7重40%)@Top3%",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": False, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_s5_f7h_t2": {
        "desc": "S5(F7重40%)@Top2%",
        "factor_set": "S5", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": False, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_s5_f7h_t1": {
        "desc": "S5(F7重40%)@Top1%",
        "factor_set": "S5", "top_pct": 0.01, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": False, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },

    # === G3: F7主导 + 离散度 ===
    "v9_s5_f7h_disp": {
        "desc": "S5(F7重)+disp(Top1-5%)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_s5_f7h_disp_agg": {
        "desc": "S5(F7重)+激进disp(Top0.5-3%)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": True,
        "ma200_filter": False, "ma200_cut": 0.0,
    },

    # === G4: 动态杠杆 ===
    "v9_s5_f7h_disp_lev12": {
        "desc": "F7重+disp+杠杆1.2x",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.2, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_s5_f7h_disp_lev15": {
        "desc": "F7重+disp+杠杆1.5x",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.5, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_s5_f7h_disp_dynlev": {
        "desc": "F7重+disp+动态杠杆(0.8-1.5x)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 0.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "dyn_leverage": True, "ma200_filter": False, "ma200_cut": 0.0,
    },

    # === G5: MA200择时 ===
    "v9_s5_f7h_disp_ma200": {
        "desc": "F7重+disp+MA200择时",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "ma200_filter": True, "ma200_cut": 0.5,
    },

    # === G6: 止损(修复版) ===
    "v9_s5_f7h_disp_sl": {
        "desc": "F7重+disp+止损(修复)",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": True, "dispersion_adaptive": True, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },

    # === G7: 终极组合 ===
    "v9_ultimate_a": {
        "desc": "终极A: F7重+disp+dynlev+MA200",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 0.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "dyn_leverage": True, "ma200_filter": True, "ma200_cut": 0.5,
    },
    "v9_ultimate_b": {
        "desc": "终极B: F7重+激进disp+dynlev+MA200",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 0.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": True,
        "dyn_leverage": True, "ma200_filter": True, "ma200_cut": 0.5,
    },
    "v9_ultimate_c": {
        "desc": "终极C: F7重+激进disp+dynlev+SL",
        "factor_set": "S5", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 0.0, "stop_loss": True, "dispersion_adaptive": True, "disp_aggressive": True,
        "dyn_leverage": True, "ma200_filter": False, "ma200_cut": 0.0,
    },

    # === G8: 极速方案 (Top1% + 激进) ===
    "v9_s5_f7h_t1_disp_agg": {
        "desc": "F7重@Top1%+激进disp",
        "factor_set": "S5", "top_pct": 0.01, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": True,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_s5_f7h_t1_disp_agg_lev": {
        "desc": "F7重@Top1%+激进disp+1.3x",
        "factor_set": "S5", "top_pct": 0.01, "horizon": 5, "weighting": "linear",
        "s5_weights": [0.15, 0.40, 0.15, 0.15, 0.15],
        "leverage": 1.3, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": True,
        "ma200_filter": False, "ma200_cut": 0.0,
    },

    # === 单独F7 ===
    "v9_f7_t3": {
        "desc": "F7单独@Top3%",
        "factor_set": "F7_ONLY", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": False, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_f7_t2": {
        "desc": "F7单独@Top2%",
        "factor_set": "F7_ONLY", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": False, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
    "v9_f7_disp": {
        "desc": "F7单独+disp",
        "factor_set": "F7_ONLY", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "leverage": 1.0, "stop_loss": False, "dispersion_adaptive": True, "disp_aggressive": False,
        "ma200_filter": False, "ma200_cut": 0.0,
    },
}

ORDERED_SCHEMES = list(SCHEMES.keys())

# ════════════════════════════════════════════
#  v9 核心函数
# ════════════════════════════════════════════

def load_benchmark():
    """Load CSI500 index for MA200 timing."""
    df = pd.read_parquet(os.path.join(BASE_DIR, "data", "benchmark", "benchmark_zz500.parquet"))
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["ma200"] = df["close"].rolling(200, min_periods=100).mean()
    df["above_ma200"] = df["close"] >= df["ma200"]
    return df[["trade_date", "close", "ma200", "above_ma200"]]


def compute_new_factors(panel):
    """计算v8新增因子"""
    panel = panel.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    panel["vwap_ratio"] = np.where(
        panel["amount"] > 0,
        panel["close"] * panel["volume"] / panel["amount"],
        np.nan
    )
    panel["ret_1d"] = panel.groupby("stock_code")["close"].pct_change()
    panel["vol_chg"] = panel.groupby("stock_code")["volume"].pct_change()

    def rolling_cov_5d(g):
        ret = g["ret_1d"].values
        vol = g["vol_chg"].values
        n = len(ret)
        cov = np.full(n, np.nan)
        for i in range(4, n):
            rr = ret[i-4:i+1]
            vv = vol[i-4:i+1]
            if np.isfinite(rr).sum() >= 3 and np.isfinite(vv).sum() >= 3:
                m = ~np.isnan(rr) & ~np.isnan(vv)
                if m.sum() >= 3:
                    cov[i] = np.cov(rr[m], vv[m], ddof=1)[0,1]
        return cov

    panel["cov_ret_vol_5"] = np.concatenate([
        rolling_cov_5d(g) for _, g in panel.groupby("stock_code")
    ])
    panel["mom_60"] = panel.groupby("stock_code")["close"].pct_change(60)
    return panel


def compute_s5_signal(panel, s5_weights=None):
    """计算S5复合信号, 支持自定义权重"""
    s5_cols = ["r_F15_raw","r_F7_raw","r_F3_raw","r_F1_raw","r_F2_raw"]
    # Ensure rank cols exist
    for fc in ["F15_raw","F7_raw","F3_raw","F1_raw","F2_raw"]:
        rc = "r_" + fc
        if rc not in panel.columns:
            panel[rc] = panel.groupby("trade_date")[fc].rank(pct=True)

    if s5_weights:
        assert len(s5_weights) == 5, f"Need 5 weights, got {len(s5_weights)}"
        w_arr = np.array(s5_weights) / sum(s5_weights)
        signal = sum(w_arr[i] * panel[s5_cols[i]].values for i in range(5))
    else:
        signal = sum(panel[rc].values for rc in s5_cols) / 5
    return signal, s5_cols


def compute_signal(panel, factor_set, s5_weights=None):
    """计算指定因子组合的信号"""
    if factor_set == "F7_ONLY":
        rc = "r_F7_raw"
        if rc not in panel.columns:
            panel[rc] = panel.groupby("trade_date")["F7_raw"].rank(pct=True)
        return panel[rc].values, [rc]
    else:
        return compute_s5_signal(panel, s5_weights)


def compute_dispersion(panel, factor_cols, date_col="trade_date"):
    """计算因子离散度"""
    rank_data = np.column_stack([panel[fc].values for fc in factor_cols])
    stock_disp = np.nanstd(rank_data, axis=1)
    panel["_stock_disp"] = stock_disp
    daily_disp = panel.groupby(date_col)["_stock_disp"].mean().to_dict()

    dates = sorted(daily_disp.keys())
    disp_values = np.array([daily_disp[d] for d in dates])
    disp_pctiles = rankdata(disp_values) / len(disp_values)
    daily_pctile = dict(zip(dates, disp_pctiles))
    panel["_disp_pctile"] = panel[date_col].map(daily_pctile)
    panel["_stock_disp_r"] = panel.groupby(date_col)["_stock_disp"].rank(pct=True)
    return panel, daily_pctile


def get_adaptive_top_pct(disp_pctile, base_pct=0.03, aggressive=False):
    """根据离散度动态调整集中度"""
    if aggressive:
        if disp_pctile < 0.20:
            return 0.005
        elif disp_pctile < 0.50:
            return 0.015
        elif disp_pctile < 0.80:
            return base_pct
        else:
            return 0.05
    if disp_pctile < 0.25:
        return 0.01
    elif disp_pctile < 0.50:
        return 0.02
    elif disp_pctile < 0.75:
        return base_pct
    else:
        return 0.05


def get_dynamic_leverage(disp_pctile):
    """基于离散度的动态杠杆: 共识高→高杠杆, 分歧高→低杠杆"""
    if disp_pctile < 0.15:
        return 1.5
    elif disp_pctile < 0.35:
        return 1.3
    elif disp_pctile < 0.55:
        return 1.15
    elif disp_pctile < 0.75:
        return 1.0
    else:
        return 0.8


def build_portfolio_v9(panel, scheme_name, scheme_config,
                       disp_pctile_map=None, ma200_map=None):
    """
    v9组合构建 — 关键修复:
    1. Return对齐: 使用 date 而非 next_date 查 daily_data
    2. SL修复: 用 close[date] 检查累积亏损, 不替代日回报
    3. 动态杠杆: 基于离散度
    4. MA200择时: 趋势过滤
    """
    sc = scheme_config
    base_top_pct = sc["top_pct"]
    horizon = sc["horizon"]
    weighting = sc["weighting"]
    base_leverage = sc.get("leverage", 1.0)
    use_sl = sc["stop_loss"]
    use_disp = sc["dispersion_adaptive"]
    disp_agg = sc.get("disp_aggressive", False)
    use_dynlev = sc.get("dyn_leverage", False)
    use_ma200 = sc["ma200_filter"]
    ma200_cut = sc.get("ma200_cut", 0.5)
    factor_set = sc["factor_set"]
    s5_weights = sc.get("s5_weights", None)

    # -- 构建信号 --
    signal, factor_cols = compute_signal(panel, factor_set, s5_weights)
    signal = np.asarray(signal).ravel()
    panel["sig_" + scheme_name] = signal
    panel["rsig_" + scheme_name] = panel.groupby("trade_date")["sig_" + scheme_name].rank(pct=True)

    # -- 离散度 (如果需要) --
    if (use_disp or use_dynlev) and disp_pctile_map is None:
        _, disp_pctile_map = compute_dispersion(panel, factor_cols)

    # -- 前向收益 --
    fwd = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code", "trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1

    result = fwd.merge(
        panel[["trade_date", "stock_code", "rsig_" + scheme_name]].drop_duplicates(),
        on=["trade_date", "stock_code"], how="inner"
    )
    if use_disp:
        result = result.merge(
            panel[["trade_date", "stock_code", "_disp_pctile", "_stock_disp_r"]].drop_duplicates(),
            on=["trade_date", "stock_code"], how="left"
        )

    result = result[result["trade_date"] >= START_DATE].copy()
    result = result.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

    # -- 每日选股 --
    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        if use_disp and disp_pctile_map is not None:
            dp = disp_pctile_map.get(d, 0.5)
            eff_top_pct = get_adaptive_top_pct(dp, base_top_pct, disp_agg)
        else:
            eff_top_pct = base_top_pct
        g_sorted = g.sort_values("rsig_" + scheme_name, ascending=False)
        n_sel = max(1, int(len(g_sorted) * eff_top_pct))
        daily_selected[d] = (g_sorted.head(n_sel).copy(), eff_top_pct)

    daily_data = {d: dict(zip(g["stock_code"], g["fwd_1d"]))
                  for d, g in result.groupby("trade_date")}
    price_map = {d: dict(zip(g["stock_code"], g["close"]))
                 for d, g in result.groupby("trade_date")}
    sorted_dates = sorted(daily_data.keys())

    # -- 遍历建仓 (修复版) --
    active_positions = {}  # stock_code -> (entry_price, entry_date)
    stopped_stocks = set()
    daily_port_ret = []

    for di, date in enumerate(sorted_dates):
        # 1. 收集过去horizon天的选股cohorts
        cohorts_info = []
        for ci in range(max(0, di - horizon + 1), di + 1):
            cdate = sorted_dates[ci]
            if cdate in daily_selected:
                cohorts_info.append(daily_selected[cdate])

        if not cohorts_info:
            daily_port_ret.append({"trade_date": date, "port_ret": 0.0, "n_held": 0})
            continue

        # 2. 构建持仓 (权重)
        holdings = {}
        for cohort_df, eff_tp in cohorts_info:
            n_in = len(cohort_df)
            if n_in == 0:
                continue
            for idx, (_, row) in enumerate(cohort_df.iterrows()):
                code = row["stock_code"]
                if code in stopped_stocks:
                    continue
                if weighting == "equal":
                    w = 1.0
                elif weighting == "linear":
                    w = float(n_in - idx)
                elif weighting == "strength":
                    w = float(row["rsig_" + scheme_name])
                else:
                    w = 1.0
                if use_disp and "_stock_disp_r" in row and pd.notna(row["_stock_disp_r"]):
                    consensus_mult = 1.0 + 0.5 * (1.0 - row["_stock_disp_r"])
                    w *= consensus_mult
                holdings[code] = holdings.get(code, 0) + w

        total_w = sum(holdings.values())
        if total_w > 0:
            for code in holdings:
                holdings[code] /= total_w
        else:
            daily_port_ret.append({"trade_date": date, "port_ret": 0.0, "n_held": 0})
            continue

        # 3. 记录新入场股票的entry price
        for ci in range(max(0, di - horizon + 1), di + 1):
            cdate = sorted_dates[ci]
            if cdate in daily_selected:
                cohort_df, _ = daily_selected[cdate]
                for _, row in cohort_df.iterrows():
                    code = row["stock_code"]
                    if code not in active_positions and code not in stopped_stocks:
                        active_positions[code] = (row["close"], cdate)

        # 4. 止损检查 (修复版: 用 close[date] 检查累积亏损)
        sl_hit_codes = set()
        if use_sl:
            curr_prices = price_map.get(date, {})
            for code in list(holdings.keys()):
                if code in active_positions:
                    entry_px, entry_d = active_positions[code]
                    curr_px = curr_prices.get(code, np.nan)
                    if np.isfinite(curr_px) and np.isfinite(entry_px) and entry_px > 0:
                        cum_ret = curr_px / entry_px - 1
                        if cum_ret < -0.07:
                            sl_hit_codes.add(code)
                            stopped_stocks.add(code)
                            del holdings[code]

        # 5. 计算组合收益 (修复: 使用 date 而非 next_date)
        curr_fwd = daily_data.get(date, {})
        if holdings:
            stock_rets = {}
            for code, weight in holdings.items():
                if code in stopped_stocks and code not in sl_hit_codes:
                    continue
                r = curr_fwd.get(code, np.nan)
                if np.isfinite(r):
                    stock_rets[code] = (weight, r)

            if stock_rets:
                weights_sum = sum(w for w, _ in stock_rets.values())
                port_ret = sum(w * r for w, r in stock_rets.values()) / weights_sum if weights_sum > 0 else 0.0
            else:
                port_ret = 0.0
        else:
            port_ret = 0.0

        # 6. MA200择时
        if use_ma200 and ma200_map is not None:
            above = ma200_map.get(date, True)
            if not above:
                port_ret *= ma200_cut

        # 7. 杠杆
        if use_dynlev:
            dp = disp_pctile_map.get(date, 0.5) if disp_pctile_map is not None else 0.5
            lev = get_dynamic_leverage(dp)
        else:
            lev = base_leverage
        port_ret *= lev

        daily_port_ret.append({
            "trade_date": date,
            "port_ret": port_ret,
            "n_held": len(holdings),
        })

    perf = pd.DataFrame(daily_port_ret)
    perf = perf[perf["n_held"] > 0].reset_index(drop=True)
    return perf


# -- 单因子测试 --
def test_single_factor(panel, factor_name, top_pct=0.03):
    rc = "r_" + factor_name
    if rc not in panel.columns:
        return None
    fwd = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code", "trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1
    result = fwd.merge(panel[["trade_date", "stock_code", rc]].drop_duplicates(),
                       on=["trade_date", "stock_code"], how="inner")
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
    print("  CROSS_BRANCH_BEST_v9 — 终极突破版 (目标: 年化25-40%)")
    print("  5大创新: F7主导加权+return对齐+动态杠杆+MA200择时+修复SL")
    print("  基线(v8最佳): S5+Disp -> 18.37%, Sharpe=0.878")
    print("  Pool: %s | Period: %s ~ %s" % (POOL, START_DATE, END_DATE))
    print("=" * 110)
    print()
    for sk, sv in SCHEMES.items():
        tags = [sv["factor_set"]]
        if sv["dispersion_adaptive"]:
            tags.append("DISP")
        if sv.get("disp_aggressive", False):
            tags.append("AGG")
        if sv["stop_loss"]:
            tags.append("SL-fix")
        if sv.get("dyn_leverage", False):
            tags.append("DYNLEV")
        elif sv["leverage"] != 1.0:
            tags.append("LEV" + str(sv["leverage"]))
        if sv["ma200_filter"]:
            tags.append("MA200")
        if sv.get("s5_weights") and sv["s5_weights"] != [0.2, 0.2, 0.2, 0.2, 0.2]:
            tags.append("F7" + str(int(sv["s5_weights"][1] * 100)) + "%")
        tag_str = " [" + "+".join(tags) + "]" if tags else ""
        print("  %-30s %s%s" % (sk, sv["desc"], tag_str))
    print()

    # -- 1. 数据加载 --
    print("[STEP 1] Loading universe...")
    universe = load_universe(POOL)
    print("  %d codes" % len(universe))

    print("[STEP 2] Loading stock data...")
    panel, _ = load_panel(universe, DATA_STOCKS,
                          cols=["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"])
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print("  %d rows" % len(panel))

    print("[STEP 3] Merging MoneyFlow + DailyBasic...")
    mf, _ = load_panel(universe, DATA_MF, cols=["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol"])
    db, _ = load_panel(universe, DATA_DB, cols=["stock_code", "trade_date", "pe", "turnover_rate_f"])
    panel = panel.merge(mf, on=["stock_code", "trade_date"], how="left")
    panel = panel.merge(db, on=["stock_code", "trade_date"], how="left")
    print("  After merge: %d rows" % len(panel))

    # -- 2. 因子计算 --
    print("[STEP 4] Computing S5 factors...")
    from strategies.bt_cross_branch_best_v6 import compute_s5_factors
    panel, _ = compute_s5_factors(panel)
    print("  Panel cols: %d" % len(panel.columns))

    print("[STEP 4b] Computing v8 new factors...")
    panel = compute_new_factors(panel)
    print("  Panel cols: %d" % len(panel.columns))

    # -- 单因子测试 --
    print("[STEP 4c] Single-factor Top3%% test...")
    test_factors = ["F15_raw", "F7_raw", "F3_raw", "F1_raw", "F2_raw"]
    sf_results = {}
    for fc in test_factors:
        sf = test_single_factor(panel, fc, top_pct=0.03)
        if sf:
            sf_results[fc] = sf
            print("  %-20s: Sharpe=%.3f Ret=%+6.2f%% Vol=%.1f%% MDD=%.1f%%"
                  % (fc, sf["sharpe"], sf["annual_ret_pct"], sf["annual_vol_pct"], sf["max_dd_pct"]))
    print()

    # -- 离散度映射 --
    print("[STEP 5] Computing dispersion map...")
    _, factor_cols = compute_s5_signal(panel)
    _, disp_pctile_map = compute_dispersion(panel, factor_cols)
    print("  Dispersion map: %d days" % len(disp_pctile_map))

    # -- MA200映射 --
    print("[STEP 5b] Loading benchmark for MA200...")
    bm = load_benchmark()
    ma200_map = dict(zip(bm["trade_date"], bm["above_ma200"]))
    pct_above = sum(ma200_map.values()) / len(ma200_map) * 100
    print("  Days above MA200: %.1f%%" % pct_above)

    # -- 回测 --
    print("[STEP 6] Running %d schemes..." % len(SCHEMES))
    print()

    results = {}
    for sk, sv in SCHEMES.items():
        desc = sv["desc"]
        print("  %-30s %s..." % (sk, desc), end=" ", flush=True)
        t0 = time.time()
        perf = build_portfolio_v9(panel, sk, sv,
                                  disp_pctile_map=disp_pctile_map,
                                  ma200_map=ma200_map)
        results[sk] = perf
        m = compute_metrics(perf["port_ret"])
        print("Sharpe=%.3f  Ret=%+.2f%%  Vol=%.1f%%  MDD=%.1f%%  (%.1fs)"
              % (m["sharpe"], m["annual_ret_pct"], m["annual_vol_pct"], m["max_dd_pct"], time.time() - t0))

    # -- 结果汇总 --
    comparison = {}
    for sk in ORDERED_SCHEMES:
        if sk in results:
            comparison[sk] = compute_metrics(results[sk]["port_ret"])

    print()
    print("=" * 110)
    print("  CROSS_BRANCH_BEST_v9 — 多方案对比 (目标25-40%)")
    print("=" * 110)
    h = "  %-35s %8s %8s %8s %9s %7s %5s" % (
         "方案", "Sharpe", "年化%", "波动%", "MDD%", "Calmar", "n天")
    print(h)
    print("  " + "-" * 82)

    sorted_sk = sorted(comparison.keys(),
                       key=lambda k: comparison[k]["annual_ret_pct"], reverse=True)

    for sk in sorted_sk:
        m = comparison[sk]
        sv = SCHEMES[sk]
        tags = []
        if sv["dispersion_adaptive"]:
            t = "DISP"
            if sv.get("disp_aggressive"):
                t += "-AGG"
            tags.append(t)
        if sv.get("dyn_leverage", False):
            tags.append("DYNLEV")
        elif sv["leverage"] != 1.0:
            tags.append("L" + str(sv["leverage"]))
        if sv["stop_loss"]:
            tags.append("SL")
        if sv["ma200_filter"]:
            tags.append("MA200")
        tag_str = " (" + "+".join(tags) + ")" if tags else ""
        line = "  %-35s %8.3f %7.2f%% %7.2f%% %8.2f%% %7.3f %4d" % (
            sv["desc"] + tag_str, m["sharpe"], m["annual_ret_pct"],
            m["annual_vol_pct"], m["max_dd_pct"], m["calmar"], m.get("n_days", 0))
        print(line)

    # -- Top 10 分段表现 --
    print()
    print("  " + "-" * 70)
    print("  【Top 10 方案分段表现】")
    print("  " + "-" * 70)
    for rank, sk in enumerate(sorted_sk[:10], 1):
        m = comparison[sk]
        perf = results[sk]
        sv = SCHEMES[sk]
        print()
        print("  %d. %s — Sharpe=%.3f 年化=%+.2f%%"
              % (rank, sv["desc"], m["sharpe"], m["annual_ret_pct"]))
        segs = []
        for label, mask in [("IS 2020-24", perf["trade_date"] <= IS_CUT),
                            ("OOS 2025", (perf["trade_date"] > IS_CUT) & (perf["trade_date"] < "2026-01-01")),
                            ("OOS 2026", perf["trade_date"] >= "2026-01-01")]:
            sub = perf[mask]
            if len(sub) >= 5:
                s2 = compute_metrics(sub["port_ret"])
                segs.append((label, s2))
        for lb, s2 in segs:
            print("     %-12s: Sharpe=%.3f  Ret=%+7.2f%%  Vol=%.1f%%  DD=%.1f%%"
                  % (lb, s2["sharpe"], s2["annual_ret_pct"], s2["annual_vol_pct"], s2["max_dd_pct"]))

    # -- 四代对比 --
    print()
    print("=" * 110)
    print("  【四代对比】")
    v6_base = {"sharpe": 0.781, "ret": 16.03, "vol": 20.53, "mdd": -22.55, "calmar": 0.711}
    v7_base = {"sharpe": 0.860, "ret": 17.88, "vol": 20.80, "mdd": -21.60, "calmar": 0.828}
    v8_base = {"sharpe": 0.878, "ret": 18.37, "vol": 20.93, "mdd": -24.07, "calmar": 0.763}

    rows = [("v6 S5@Top3_lin", v6_base),
            ("v7 S5@Top2_lin", v7_base),
            ("v8 S5+Disp", v8_base)]
    for sk in sorted_sk[:3]:
        m = comparison[sk]
        rows.append(("v9 " + SCHEMES[sk]["desc"][:20], m))

    print("  %-22s" % "指标", end="")
    for lab, _ in rows:
        print(" %24s" % lab, end="")
    print()
    print("  " + "-" * 22, end="")
    for _ in rows:
        print(" " + "-" * 24, end="")
    print()
    for mk, ml in [("sharpe", "Sharpe"), ("annual_ret_pct", "年化%"),
                    ("annual_vol_pct", "波动%"), ("max_dd_pct", "MDD%"), ("calmar", "Calmar")]:
        print("  %-22s" % ml, end="")
        for _, m in rows:
            print(" %23.2f" % m.get(mk, 0), end="")
        print()

    # -- 保存 --
    out = {
        "strategy": "CROSS_BRANCH_BEST_v9",
        "version": 9,
        "description": "终极突破版 — F7主导加权+return对齐+动态杠杆+MA200择时+修复SL",
        "config": {"pool": POOL, "start": START_DATE, "end": END_DATE, "is_cut": str(IS_CUT)},
        "baseline_v6": {"sharpe": 0.781, "annual_ret_pct": 16.03, "scheme": "S5@Top3%%+lin"},
        "baseline_v7": {"sharpe": 0.860, "annual_ret_pct": 17.88, "scheme": "S5@Top2%%+lin"},
        "baseline_v8_best": {"sharpe": 0.878, "annual_ret_pct": 18.37, "scheme": "S5+Disp"},
        "single_factor_tests": {k: {kk: vv for kk, vv in v.items() if kk != "n_days"}
                                for k, v in sf_results.items()},
        "schemes": {sk: {"desc": sv["desc"], "factor_set": sv["factor_set"],
                         "top_pct": sv["top_pct"], "weighting": sv["weighting"],
                         "s5_weights": sv.get("s5_weights"),
                         "leverage": sv["leverage"], "stop_loss": sv["stop_loss"],
                         "dispersion_adaptive": sv["dispersion_adaptive"],
                         "disp_aggressive": sv.get("disp_aggressive", False),
                         "dyn_leverage": sv.get("dyn_leverage", False),
                         "ma200_filter": sv["ma200_filter"]}
                    for sk, sv in SCHEMES.items()},
        "comparison": comparison,
        "top10": [{"scheme": sk, "perf": comparison[sk], "desc": SCHEMES[sk]["desc"]}
                  for sk in sorted_sk[:10]],
        "generated_at": datetime.now().isoformat(),
    }
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v9_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print()
    print("  Saved to %s" % out_path)
    total_time = time.time() - t_start
    print("  Done in %.1fs (%.1f min)" % (total_time, total_time / 60))
    print("[DONE]")


if __name__ == "__main__":
    main()
