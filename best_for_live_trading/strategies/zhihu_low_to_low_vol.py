"""
ZH_low_to_low_vol — 知乎规则因子 (纯OHLCV, 跨池稳健)

来源: 知乎38条量化规则中的规则5+6
  - 规则5: 缩量持有 (低换手率)
  - 规则6: 低波动持有
  - 复合: rank(-turnover_5) + rank(-std_ret_8)

性能: IC=+0.098 (跨池稳健), TO=5% (极低换手)
依赖: 仅OHLCV + volume/amount (任何平台都有)
"""

ZH_LOW_CONFIG = {
    "name": "ZH_low_to_low_vol",
    "type": "single_factor",
    "oos_ic": 0.0393,
    "oos_ir": 3.32,
    "turnover_pct": 5.0,
    "data_source": "纯OHLCV",
    "description": "低换手率+低波动复合因子, 作为组合增强层",
}


def compute_zh_low_to_low_vol(panel):
    """计算低换手+低波动因子"""
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # 用换手率或成交量代理
    vol_field = panel.get("turnover_rate_f", panel.get("volume", panel.get("amount", None)))
    if vol_field is None:
        raise ValueError("Need turnover_rate_f or volume or amount column")

    # 低换手 rank(-turnover)
    panel["zh_turnover"] = panel.groupby("trade_date")[vol_field.name].rank(ascending=True)

    # 低波动 rank(-std_ret_8)
    panel["zh_ret"] = panel.groupby("stock_code")["close"].pct_change()
    panel["zh_lowvol"] = panel.groupby("stock_code")["zh_ret"].transform(
        lambda x: x.rolling(8, min_periods=3).std()
    )
    panel["zh_lowvol"] = panel.groupby("trade_date")["zh_lowvol"].rank(ascending=True)

    panel["ZH_raw"] = (panel["zh_turnover"].values + panel["zh_lowvol"].values) / 2
    panel["ZH_signal"] = panel.groupby("trade_date")["ZH_raw"].rank(pct=True)
    return panel


def compute_zh_oversold_rebound(panel):
    """超跌反弹因子 (Sharpe=3.53, IC=0.093)
    公式: rank(-ts_min(ret,8)) × rank(-ts_mean(turn,5))
    """
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol = panel.get("turnover_rate_f", panel.get("volume", panel.get("amount")))

    min_ret = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(8, min_periods=3).min()
    )
    mean_turn = vol.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(5, min_periods=3).mean()
    )

    r1 = (-min_ret).groupby(panel["trade_date"]).rank(pct=True)
    r2 = (-mean_turn).groupby(panel["trade_date"]).rank(pct=True)
    panel["ZH_OS_signal"] = (r1 * r2).fillna(0)
    return panel
