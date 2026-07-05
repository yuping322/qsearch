"""
M6_积极Alpha — 系统最强策略 (Sharpe=0.883)
Sharpe=0.883, 年化17.57%, MaxDD=-27.56%, Calmar=0.637

权重分配:
  F15(资金流强度) 30% — 最强Alpha驱动
  F7(52周新高)    30% — 趋势增强
  MF_Composite    20% — 资金流复合补充
  AntiBeta        20% — 风控/分散化

数据源: OHLCV + MoneyFlow
"""

import numpy as np
import pandas as pd

M6_CONFIG = {
    "name": "M6_积极Alpha",
    "sharpe": 0.8834,
    "annual_return_pct": 17.57,
    "max_dd_pct": -27.56,
    "calmar": 0.637,
    "top_pct": 0.10,
    "horizon": 5,
    "weighting": "linear",
    "factors": {
        "F15_mf_vol_ratio": {"name": "资金流强度", "weight": 0.30, "single_sharpe": 0.645},
        "F7_high_pct_52w": {"name": "52周新高", "weight": 0.30, "single_sharpe": 0.501},
        "MF_Composite": {"name": "资金流复合", "weight": 0.20, "single_sharpe": 0.488},
        "F10_anti_beta": {"name": "AntiBeta", "weight": 0.20, "single_sharpe": 0.444},
    },
    "description": "积极进攻: 资金流Alpha集中 + 动量增强 + AntiBeta风控",
}


def compute_m6_signal(panel):
    """计算M6复合信号"""
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()

    # F15: 资金流强度
    for code, g in panel.groupby("stock_code"):
        num = g["buy_lg_vol"].values
        den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
        panel.loc[g.index, "F15_raw"] = np.where(den > 0, num / (den + 1e-10), 0.5)

    # F7: 52周新高
    for code, g in panel.groupby("stock_code"):
        mh = g["high"].rolling(252, min_periods=60).max().values
        panel.loc[g.index, "F7_raw"] = (g["close"].values / (mh + 1e-10))

    # MF_Composite: 大单买入比 + 净流入5日 等权
    has_buy_lg = "buy_lg_vol" in panel.columns
    has_net_mf = "net_mf_vol" in panel.columns

    if has_buy_lg or has_net_mf:
        if has_buy_lg:
            panel["buy_ratio"] = panel["buy_lg_vol"] / (panel["volume"] + 1e-10)
            r_buy = panel.groupby("trade_date")["buy_ratio"].rank(pct=True)
        else:
            r_buy = 0.5

        if has_net_mf:
            panel["net_5"] = panel.groupby("stock_code")["net_mf_vol"].transform(
                lambda x: x.rolling(5).mean()
            )
            r_net = panel.groupby("trade_date")["net_5"].rank(pct=True)
        else:
            r_net = 0.5

        panel["MF_Composite_raw"] = (r_buy + r_net) / 2
        has_mf = True
    else:
        has_mf = False

    # F10: AntiBeta
    bench_ret = panel.groupby("trade_date")["returns"].transform("mean")
    beta = panel.groupby("stock_code")["returns"].transform(
        lambda x: x.rolling(60).corr(bench_ret.loc[x.index])
    )
    panel["F10_raw"] = -beta.fillna(0)

    # 截面Rank + 加权合成
    f15_r = panel.groupby("trade_date")["F15_raw"].rank(pct=True)
    f7_r = panel.groupby("trade_date")["F7_raw"].rank(pct=True)
    f10_r = panel.groupby("trade_date")["F10_raw"].rank(pct=True)

    signal = f15_r * 0.30 + f7_r * 0.30 + f10_r * 0.20

    if has_mf:
        signal += panel.groupby("trade_date")["MF_Composite_raw"].rank(pct=True) * 0.20
    else:
        # Redistribute MF_Composite weight to F15 and F7
        signal += f15_r * 0.10 + f7_r * 0.10

    panel["M6_score"] = signal
    panel["M6_signal"] = panel.groupby("trade_date")["M6_score"].rank(pct=True)
    return panel
