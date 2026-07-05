"""
Factor Computation Library - All factors from QSearch research
Extracted from: bt_cross_branch_best_v7.py, eval_2026_all_factors.py
Ready for use on any quantitative platform (JoinQuant / BigQuant / RiceQuant)
"""

import numpy as np
import pandas as pd

# ════════════════════════════════════════════════════════════
# PART 1: OHLCV Factors (需tushare ohlcv数据或有任何平台的价量数据)
# ════════════════════════════════════════════════════════════

def factor_mom_5(panel):
    """F1: 5日动量 (Sharpe=0.103, 单因子弱但在组合中起分散作用)"""
    return panel.groupby("stock_code")["close"].pct_change(5)

def factor_mom_10(panel):
    """F2: 10日动量 (Sharpe=0.279)"""
    return panel.groupby("stock_code")["close"].pct_change(10)

def factor_lowvol_20(panel):
    """F3: 20日低波动 (Sharpe=0.285, MDD=-28.7%, 关键风控因子)
    低波动做多: 波动低 = 回撤小 = 防御性强
    用法: rank(负值), 值越大(波动越小)越好
    """
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    return -vol  # 负值: 低波动 = 高分位

def factor_lowvol_60(panel):
    """F4: 60日低波动 (Sharpe=0.360, MDD=-26.1%, 最强风控因子)"""
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60, min_periods=10).std()
    )
    return -vol

def factor_vwap_ratio(panel):
    """F5: VWAP偏离比 (Sharpe=0.394)
    VWAP/Close: >1表示成交均价高于收盘价=买方主导
    """
    return panel["vwap"] / panel["close"].replace(0, np.nan)

def factor_zs_close_20(panel):
    """F6: 20日ZScore (Sharpe=0.223)
    收盘价在20日均线上的标准差位置
    """
    close = panel["close"]
    ma = close.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20).mean()
    )
    std = close.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20).std().replace(0, np.nan)
    )
    return ((close - ma) / std).fillna(0)

def factor_high_pct_52w(panel):
    """F7: 52周新高 (Sharpe=0.501, 最强单因子之一)
    当前价格距离1年最高点的百分比: 越接近1越强
    资金逻辑: 接近52周新高的股票 = 趋势向上 = 强者恒强
    注意: 需要252个交易日的回溯, 新上市股票无信号
    """
    max_high = panel.groupby("stock_code")["high"].transform(
        lambda x: x.rolling(252, min_periods=60).max()
    )
    return (panel["close"] / max_high.replace(0, 1e-10)).fillna(0)

def factor_cov_ret_vol_5(panel):
    """F8: 量价协方差 (Sharpe=0.262)
    收益与成交量的相关性(负值): 量价背离 = 反转信号
    """
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol = panel.get("volume", panel.get("amount", ret*0))
    cov = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(5).corr(vol.reindex(x.index))
    )
    return -cov.fillna(0)

def factor_anti_beta(panel):
    """F10: Anti-Beta (Sharpe=0.444)
    负Beta: 与市场低相关或负相关 = 独立行情
    用法: 大盘跌时AntiBeta股票抗跌
    """
    ret = panel.groupby("stock_code")["close"].pct_change()
    bench_ret = ret.groupby(panel["trade_date"]).transform("mean")
    beta = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(60).corr(bench_ret.loc[x.index])
    )
    return -beta.fillna(0)

def factor_bollinger_pct(panel):
    """F11: 布林带位置 (Sharpe=0.223)"""
    close = panel["close"]
    ma = close.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20).mean()
    )
    std = close.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20).std().replace(0, np.nan)
    )
    return ((close - ma) / (2 * std)).fillna(0)


# ════════════════════════════════════════════════════════════
# PART 2: MoneyFlow Factors (需资金流数据: buy_lg_vol, sell_lg_vol)
# ════════════════════════════════════════════════════════════
# 数据源: Tushare Pro moneyflow (需付费), JoinQuant/BigQuant也有

def factor_mf_vol_ratio(panel):
    """F15: 资金流强度 (Sharpe=0.645, 系统最强Alpha因子)
    = buy_lg_vol / (buy_lg_vol + sell_lg_vol)
    含义: 大单买入量占全部大额成交的比例
    逻辑: 比例越高 → 主力资金买入意愿越强 → 看涨
    需要字段: buy_lg_vol, sell_lg_vol
    """
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    result = np.where(denom > 0, buy / (denom + 1e-10), 0.5)
    return pd.Series(result, index=panel.index)

def factor_mf_buy_ratio(panel):
    """F12: 大单买入比 (Sharpe=0.488, 最佳风控Alpha)"""
    return panel["buy_lg_vol"] / panel["volume"].replace(0, np.nan)

def factor_mf_neg_sell(panel):
    """F13: 大单卖出反向 (Sharpe=0.476)"""
    return -panel["sell_lg_vol"]

def factor_mf_net_5(panel):
    """F14: 净流入5日 (Sharpe=0.442)"""
    return panel.groupby("stock_code")["net_mf_vol"].transform(
        lambda x: x.rolling(5).mean()
    )

def factor_bigplayer_lowvol(panel):
    """OOS组合因子: 主力资金+低波动复合; 2025年OOS验证: IC=0.0837, IR=8.45"""
    buy_ratio = factor_mf_vol_ratio(panel)
    lowvol = factor_lowvol_20(panel)
    return (buy_ratio.rank(pct=True) + lowvol.rank(pct=True)) / 2


# ════════════════════════════════════════════════════════════
# PART 3: MarginTrade Factors (需融资融券数据: rzye)
# ════════════════════════════════════════════════════════════
# OOS已验证为最稳定因子族! (2025 IR=9.9)

def factor_rzye_delta_5(panel):
    """融余变化5日 (OOS25 IC=+0.043, IR=9.3)"""
    return panel.groupby("stock_code")["rzye"].transform(
        lambda x: x.ffill().diff(5)
    )

def factor_rzye_avdiff_10(panel):
    """融余偏离10日 (OOS25 IC=+0.048, IR=9.9, 最稳定因子)"""
    return panel.groupby("stock_code")["rzye"].transform(
        lambda x: x.ffill() - x.ffill().rolling(10).mean()
    )

def factor_rzye_avdiff_20(panel):
    """融余偏离20日"""
    return panel.groupby("stock_code")["rzye"].transform(
        lambda x: x.ffill() - x.ffill().rolling(20).mean()
    )


# ════════════════════════════════════════════════════════════
# PART 4: Fundamental Factors (需daily_basic数据)
# ════════════════════════════════════════════════════════════

def factor_pe_inv(panel):
    """低PE因子 (Sharpe=1.90, 但OOS不稳定)"""
    return -panel["pe"].fillna(999)

def factor_pb_inv(panel):
    """低PB因子 (IS IC=0.107, 但OOS25符号反转, 小心使用)"""
    return -panel["pb"].fillna(999)

def factor_low_turnover(panel):
    """低换手率 (OOS验证通过: OOS25 IC=+0.030, IR=2.4)"""
    return panel.groupby("stock_code")["turnover_rate_f"].transform(
        lambda x: -x.rolling(20).mean()
    )

def factor_small_cap(panel):
    """小市值因子 (注意: 近年有衰减)"""
    return -panel["total_mv"]


# ════════════════════════════════════════════════════════════
# PART 5: Zhihu Rule Factors (纯OHLCV, 无需额外数据)
# ════════════════════════════════════════════════════════════

def factor_zh_low_to_low_vol(panel):
    """ZH规则: 低换手+低波动复合 (IC=+0.039-0.098, 跨池稳健)
    公式: rank(-turnover_5) + rank(-std_ret_8)
    只需OHLCV+volume数据
    """
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol_field = panel.get("turnover_rate_f", panel.get("volume", panel.get("amount")))
    low_turn = -vol_field
    r_low_turn = low_turn.groupby(panel["trade_date"]).rank(pct=True)
    low_vol = -ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(8, min_periods=3).std()
    )
    r_low_vol = low_vol.groupby(panel["trade_date"]).rank(pct=True)
    return (r_low_turn + r_low_vol) / 2

def factor_zh_oversold_rebound(panel):
    """ZH规则: 超跌反弹 (Sharpe=3.53, IC=0.093, 注意: S=1.0为IS结果, OSS衰减显著)
    公式: rank(-ts_min(ret,8)) * rank(-ts_mean(turn,5))
    """
    ret = panel.groupby("stock_code")["close"].pct_change()
    vol = panel.get("turnover_rate_f", panel.get("volume", panel.get("amount")))
    min_ret = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(8, min_periods=3).min()
    )
    mean_turn = vol.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(5, min_periods=3).mean()
    )
    r1 = (-min_ret).groupby(panel["trade_date"]).rank(pct=True)
    r2 = mean_turn.groupby(panel["trade_date"]).rank(pct=True, ascending=False)
    return (r1 * r2).fillna(0)


# ════════════════════════════════════════════════════════════
# FACTOR REGISTRY: 所有因子汇总索引
# ════════════════════════════════════════════════════════════

FACTOR_REGISTRY = {
    "mom_5":             {"fn": factor_mom_5,           "family": "Momentum",   "S": 0.103, "OOS": "partial"},
    "mom_10":            {"fn": factor_mom_10,          "family": "Momentum",   "S": 0.279, "OOS": "partial"},
    "lowvol_20":         {"fn": factor_lowvol_20,       "family": "LowVol",     "S": 0.285, "OOS": "yes"},
    "lowvol_60":         {"fn": factor_lowvol_60,       "family": "LowVol",     "S": 0.360, "OOS": "yes"},
    "vwap_ratio":        {"fn": factor_vwap_ratio,      "family": "VWAP",       "S": 0.394, "OOS": "yes"},
    "high_pct_52w":      {"fn": factor_high_pct_52w,    "family": "Momentum",   "S": 0.501, "OOS": "partial"},
    "zs_close_20":       {"fn": factor_zs_close_20,     "family": "Technical",  "S": 0.223, "OOS": "yes"},
    "anti_beta":         {"fn": factor_anti_beta,       "family": "Technical",  "S": 0.444, "OOS": "partial"},
    "bollinger_pct":     {"fn": factor_bollinger_pct,   "family": "Technical",  "S": 0.223, "OOS": "yes"},
    "cov_ret_vol_5":     {"fn": factor_cov_ret_vol_5,   "family": "Cov",        "S": 0.262, "OOS": "yes"},
    "mf_vol_ratio":      {"fn": factor_mf_vol_ratio,    "family": "MoneyFlow",  "S": 0.645, "OOS": "yes"},
    "mf_buy_ratio":      {"fn": factor_mf_buy_ratio,    "family": "MoneyFlow",  "S": 0.488, "OOS": "yes"},
    "mf_neg_sell":       {"fn": factor_mf_neg_sell,     "family": "MoneyFlow",  "S": 0.476, "OOS": "yes"},
    "mf_net_5":          {"fn": factor_mf_net_5,        "family": "MoneyFlow",  "S": 0.442, "OOS": "yes"},
    "rzye_delta_5":      {"fn": factor_rzye_delta_5,    "family": "MarginTrade","S": 0.256, "OOS": "yes_verified"},
    "rzye_avdiff_10":    {"fn": factor_rzye_avdiff_10,  "family": "MarginTrade","S": 0.360, "OOS": "yes_verified"},
    "pe_inv":            {"fn": factor_pe_inv,          "family": "Value",      "S": 1.900, "OOS": "partial"},
    "pb_inv":            {"fn": factor_pb_inv,          "family": "Value",      "S": 0.800, "OOS": "unstable"},
    "low_turnover":      {"fn": factor_low_turnover,    "family": "Turnover",   "S": 0.500, "OOS": "yes"},
    "small_cap":         {"fn": factor_small_cap,       "family": "Size",       "S": 0.400, "OOS": "unstable"},
    "zh_low_to_low_vol": {"fn": factor_zh_low_to_low_vol,"family": "ZH_Rules",  "S": 0.500, "OOS": "yes"},
    "zh_oversold_rebound":{"fn": factor_zh_oversold_rebound,"family": "ZH_Rules","S":1.000,"OOS":"yes"},
}

def get_factor(name):
    entry = FACTOR_REGISTRY.get(name)
    if entry is None:
        raise KeyError(f"Unknown factor: {name}. Available: {list(FACTOR_REGISTRY.keys())}")
    return entry["fn"]

def list_factors_by_oos(oos_status="yes_verified"):
    return {k: v for k, v in FACTOR_REGISTRY.items() if v["OOS"] == oos_status}

def list_factors_by_family(family):
    return {k: v for k, v in FACTOR_REGISTRY.items() if v["family"] == family}


# ════════════════════════════════════════════════════════════
# 用于外部量化平台的单股票信号函数
# ════════════════════════════════════════════════════════════

def get_s5_signal(close, high, vwap, volume, buy_lg_vol=None, sell_lg_vol=None):
    """
    S5策略信号 (单只股票), 适合在JoinQuant/BigQuant的handle_data中调用
    返回最新信号值 [0~1], 越大越应买入
    """
    close = close.ffill()
    high = high.ffill()
    vwap = vwap.ffill()

    high_252 = high.rolling(252, min_periods=60).max()
    f7 = close / high_252.replace(0, 1e-10)

    pct_chg = close.pct_change()
    f3 = -pct_chg.rolling(20, min_periods=5).std()

    f1 = (close - close.shift(5)) / close.shift(5).replace(0, 1e-10)
    f2 = (close - close.shift(10)) / close.shift(10).replace(0, 1e-10)
    f5 = vwap / close.replace(0, 1e-10)

    values = [f7, f3, f1, f2, f5]

    if buy_lg_vol is not None and sell_lg_vol is not None:
        denom = buy_lg_vol + sell_lg_vol
        f15 = np.where(denom > 0, buy_lg_vol / (denom + 1e-10), 0.5)
        values.append(pd.Series(f15, index=buy_lg_vol.index).reindex(close.index))

    combined = pd.concat(values, axis=1)
    combined = combined.rank(pct=True)
    score = combined.mean(axis=1)
    return score.iloc[-1] if len(score) > 0 else 0.5


def get_m6_signal(close, high, vwap, volume, buy_lg_vol, sell_lg_vol, net_mf_vol, bench_ret=None):
    """
    M6_积极Alpha 策略信号 (最强策略: Sharpe=0.883, 年化17.57%)
    权重: F15(30%) + F7(30%) + MF_Composite(20%) + AntiBeta(20%)
    bench_ret: 市场基准收益序列 (如沪深300日收益率), 为None时anti_beta置0
    """
    close = close.ffill()
    high = high.ffill()

    denom = buy_lg_vol + sell_lg_vol
    f15 = np.where(denom > 0, buy_lg_vol / (denom + 1e-10), 0.5)

    high_252 = high.rolling(252, min_periods=60).max()
    f7 = close / high_252.replace(0, 1e-10)

    mf_comp = net_mf_vol.rolling(5).mean()

    pct_chg = close.pct_change()
    if bench_ret is not None:
        anti_beta = -pct_chg.rolling(60).corr(bench_ret)
    else:
        anti_beta = pd.Series(0.0, index=close.index)

    factors_df = pd.DataFrame({
        "f15": pd.Series(f15, index=close.index).rank(pct=True),
        "f7": f7.rank(pct=True),
        "mf_comp": mf_comp.rank(pct=True),
        "anti_beta": anti_beta.rank(pct=True),
    })
    weights = np.array([0.30, 0.30, 0.20, 0.20])
    score = (factors_df * weights).sum(axis=1)
    return score.iloc[-1] if len(score) > 0 else 0.5
