"""
S5_低波动率动量 — 首选实盘策略
Sharpe=0.787, 年化14.4%, MaxDD=-28.1%, Calmar=0.51

核心思路: 资金流Alpha驱动 + 低波动风控底座 + 动量趋势捕捉
因子: F15(资金流强度) + F7(52周新高) + F2(10日动量) + F1(5日动量) + F3(20日低波动)
数据源: OHLCV + MoneyFlow (Tushare BigQuery均可)
"""

import numpy as np
import pandas as pd

# ─── 策略配置 ───
S5_CONFIG = {
    "name": "S5_低波动率动量",
    "sharpe": 0.787,
    "annual_return_pct": 14.44,
    "max_dd_pct": -28.12,
    "calmar": 0.51,
    "top_pct": 0.10,
    "horizon": 5,
    "weighting": "equal",
    "factors": {
        "F15_mf_vol_ratio": {"name": "资金流强度", "weight": 0.20, "family": "MoneyFlow", "single_sharpe": 0.645},
        "F7_high_pct_52w": {"name": "52周新高", "weight": 0.20, "family": "Momentum", "single_sharpe": 0.501},
        "F2_mom_10": {"name": "10日动量", "weight": 0.20, "family": "Momentum", "single_sharpe": 0.279},
        "F1_mom_5": {"name": "5日动量", "weight": 0.20, "family": "Momentum", "single_sharpe": 0.103},
        "F3_vol_20": {"name": "20日低波动", "weight": 0.20, "family": "LowVol", "single_sharpe": 0.285},
    },
    "description": "资金流Alpha驱动 + 低波动风控底座 + 动量趋势捕捉",
}


# ─── 因子计算 (Panel版, 用于本地回测) ───

def compute_factors(panel):
    """计算S5的5个因子值, 返回DataFrame"""
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()

    # F15: 资金流强度 buy_lg_vol / (buy_lg_vol + sell_lg_vol)
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    panel["F15_raw"] = np.where(denom > 0, buy / (denom + 1e-10), 0.5)

    # F7: 52周新高 close / high.rolling(252).max()
    max_high = panel.groupby("stock_code")["high"].transform(
        lambda x: x.rolling(252, min_periods=60).max()
    )
    panel["F7_raw"] = (panel["close"] / (max_high + 1e-10))

    # F3: 20日低波动 (负值)
    vol = panel.groupby("stock_code")["returns"].transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    panel["F3_raw"] = -vol

    # F1: 5日动量
    panel["F1_raw"] = panel.groupby("stock_code")["close"].pct_change(5)

    # F2: 10日动量
    panel["F2_raw"] = panel.groupby("stock_code")["close"].pct_change(10)

    return panel


def compute_signal(panel):
    """从已计算因子的panel计算最终信号"""
    rank_cols = ["F15_raw", "F7_raw", "F3_raw", "F1_raw", "F2_raw"]
    rcols = []
    for fc in rank_cols:
        rc = f"r_{fc}"
        panel[rc] = panel.groupby("trade_date")[fc].rank(pct=True)
        rcols.append(rc)

    panel["S5_score"] = panel[rcols].mean(axis=1)
    panel["S5_signal"] = panel.groupby("trade_date")["S5_score"].rank(pct=True)
    return panel


# ─── 用于JoinQuant/BigQuant的单股票信号 ───

def s5_signal(stock):
    """
    S5策略原始因子复合分 (单只股票)
    用法: 在handle_data中对全市场股票调用此函数, 再对得分做截面rank(pct=True)

    输入参数:
        stock: 平台提供的股票对象, 有 .close, .high, .vwap, .volume 等属性
    返回:
        float: 原始因子复合分, 需在handle_data中截面rank后使用
        建议买入截面rank > 0.9 的股票
    """
    close = stock.close
    high = stock.high
    vwap = stock.vwap

    # F7: 52周新高
    high_252 = high.rolling(252, min_periods=60).max()
    f7 = close / high_252

    # F1: 5日动量
    f1 = (close - close.shift(5)) / close.shift(5)

    # F2: 10日动量
    f2 = (close - close.shift(10)) / close.shift(10)

    # F3: 20日低波动 (负值)
    pct_chg = close.pct_change()
    f3 = -pct_chg.rolling(20, min_periods=5).std()

    # F5: VWAP偏离
    f5 = vwap / close

    # 如有资金流数据
    buy_lg_vol = getattr(stock, 'buy_lg_vol', None)
    sell_lg_vol = getattr(stock, 'sell_lg_vol', None)
    if buy_lg_vol is not None and sell_lg_vol is not None:
        total = buy_lg_vol + sell_lg_vol
        n = np.where(total > 0, buy_lg_vol / (total + 1e-10), 0.5)
        f15 = pd.Series(n, index=close.index)
    else:
        f15 = None

    values = [f7, f3, f1, f2, f5]
    if f15 is not None:
        values.append(f15)

    score = sum(values) / len(values) if values else 0.5
    return score.iloc[-1] if len(score) > 0 else 0.5


# ─── 调仓规则 ───

REBALANCE_RULES = {
    "pool": "csi500",
    "frequency": "每5个交易日 (周度调仓)",
    "buy_rule": "综合得分Top 10% (约50只)",
    "sell_rule": "不在Top 10%即卖出",
    "cost": "单边0.15% (含滑点)",
    "leverage": "建议不超过1.5倍",
    "stop_loss": "单票-7%止损 (可选)",
}
