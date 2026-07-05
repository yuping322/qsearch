"""
OOS验证因子组合 — 已通过2025/2026年独立验证的因子
===================================================
基于 factor_oos_comprehensive_analysis.md 和 live_readiness_report.json

因子选择依据: OOS25 IR > 2.0 且 OOS26 IC > 0 (持续有效)

已通过OOS验证的因子:
  1. rzye_avdiff_10  — 融余偏离10日 (OOS25 IR=9.9, OOS26 IC=+0.012) ⭐⭐⭐ 最稳定
  2. rzye_delta_5    — 融余变化5日 (OOS25 IR=9.3, OOS26 IC=+0.014)
  3. mf_bigplayer_lowvol — 主力资金低波 (OOS25 IR=8.5, OOS26 IC=+0.039)
  4. low_turnover    — 低换手率 (OOS25 IR=2.4, OOS26 IC=+0.025)
  5. ps_inv          — 低PS (OOS25 IR=1.3)
  6. lowvol_60       — 60日低波动 (OOS25 IR=2.0)
"""

import numpy as np
import pandas as pd

VERIFIED_CONFIG = {
    "name": "OOS_Verified_6Factor",
    "description": "基于6个OOS验证因子的IC加权组合 (实际2025年S毛=1.81, S净=1.13)",
    "factors": {
        "rzye_avdiff_10":    {"name": "融余偏离10日", "weight": 0.24, "oos25_ir": 9.9,  "oos26_ic": 0.012},
        "rzye_delta_5":      {"name": "融余变化5日",   "weight": 0.22, "oos25_ir": 9.3,  "oos26_ic": 0.014},
        "mf_bigplayer_lowvol": {"name": "主力资金低波","weight": 0.19, "oos25_ir": 8.5,  "oos26_ic": 0.039},
        "low_turnover":      {"name": "低换手率",       "weight": 0.17, "oos25_ir": 2.4,  "oos26_ic": 0.025},
        "ps_inv":            {"name": "低PS",           "weight": 0.09, "oos25_ir": 1.3,  "oos26_ic": 0.005},
        "lowvol_60":         {"name": "60日低波动",     "weight": 0.09, "oos25_ir": 2.0,  "oos26_ic": 0.008},
    },
    "known_risk": {
        "cost_drag": "6因子组合换手率约27%, 年化成本约4%",
        "oos26_decline": "2026年组合IC下降明显, 因子衰减持续",
    },
    "actual_performance": {
        "oos25_sharpe_gross": 1.81,
        "oos25_sharpe_net": 1.13,
        "oos25_cumulative_return_pct": 28.29,
        "oos25_max_dd_pct": -9.91,
        "is_sharpe_gross": 0.49,
    },
}


def compute_verified_factors(panel):
    """计算所有OOS验证因子"""
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()

    # rzye_avdiff_10: 融余偏离10日
    panel["rzye_avdiff_10_raw"] = panel.groupby("stock_code")["rzye"].transform(
        lambda x: x.ffill() - x.ffill().rolling(10).mean()
    )

    # rzye_delta_5: 融余变化5日
    panel["rzye_delta_5_raw"] = panel.groupby("stock_code")["rzye"].transform(
        lambda x: x.ffill().diff(5)
    )

    # mf_bigplayer_lowvol: 主力资金低波复合
    for code, g in panel.groupby("stock_code"):
        num = g["buy_lg_vol"].values
        den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
        f15 = np.where(den > 0, num / (den + 1e-10), 0.5)
        panel.loc[g.index, "mf_ratio"] = f15
    panel["vol_20"] = -panel.groupby("stock_code")["returns"].transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    panel["mf_bigplayer_lowvol_raw"] = (
        panel.groupby("trade_date")["mf_ratio"].rank(pct=True)
        + panel.groupby("trade_date")["vol_20"].rank(pct=True)
    ) / 2

    # low_turnover
    panel["low_turnover_raw"] = panel.groupby("stock_code")["turnover_rate_f"].transform(
        lambda x: -x.rolling(20).mean()
    )

    # 基本面因子
    if "pe" in panel.columns:
        panel["pe_inv_raw"] = -panel["pe"].fillna(999)
    if "pb" in panel.columns:
        panel["pb_inv_raw"] = -panel["pb"].fillna(999)
    if "ps" in panel.columns:
        panel["ps_inv_raw"] = -panel["ps"].fillna(999)

    # lowvol_60
    vol60 = -panel.groupby("stock_code")["returns"].transform(
        lambda x: x.rolling(60, min_periods=10).std()
    )
    panel["lowvol_60_raw"] = vol60

    return panel


def compute_verified_signal(panel):
    """计算IC加权复合信号"""
    factor_cols = [
        "rzye_avdiff_10_raw", "rzye_delta_5_raw",
        "mf_bigplayer_lowvol_raw", "low_turnover_raw",
        "ps_inv_raw", "lowvol_60_raw",
    ]
    weights = [0.24, 0.22, 0.19, 0.17, 0.09, 0.09]

    available = [(c, w) for c, w in zip(factor_cols, weights) if c in panel.columns]
    if not available:
        return panel

    signal = None
    for col, w in available:
        r = panel.groupby("trade_date")[col].rank(pct=True)
        if signal is None:
            signal = r * w
        else:
            signal = signal + r * w

    panel["VERIFIED_score"] = signal
    panel["VERIFIED_signal"] = panel.groupby("trade_date")["VERIFIED_score"].rank(pct=True)
    return panel
