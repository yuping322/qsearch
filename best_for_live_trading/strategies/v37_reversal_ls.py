"""
v37_短期反转LS — 纯多空策略

核心思路: 用短期(3d/5d/10d/20d)反转因子做多空选股
因子: 反转(=negate(ts_mean(returns, W))) × 波动率调整
  pure_rev = 纯反转 | vol_rev = 反转×波动率 | vol_ratio = 反转×短/长波比

关键发现:
  - CSI2000 10d vol_ratio 月频调仓: ann=+23.1% Sharpe=1.16 DD=-16.7%
  - CSI1000 60d pure_rev  周频调仓: ann=+20.5% Sharpe=1.28 DD=-14.4%
  - CSI2000 20d pure_rev  月频调仓: ann=+22.9% Sharpe=1.07 DD=-23.4%
  - CSI1000 20d vol_rev   周频调仓: ann=+17.7% Sharpe=1.25 DD=-14.7%

数据源: OHLCV
资金类型: 量化中性(LS), FOF组合(作为alpha层), CTA(短线)
"""

import numpy as np
import pandas as pd

V37_CONFIGS = {
    "csi2000_vol_ratio_10d_monthly": {
        "name": "v37_CSI2000_10d_vol_ratio月频",
        "pool": "csi2000", "window": 10, "variant": "vol_ratio",
        "rebalance": "monthly", "top_pct": 0.015,
        "ann_return": 0.231, "sharpe": 1.16, "max_dd": -0.167, "calmar": 1.39,
    },
    "csi1000_pure_rev_60d_weekly": {
        "name": "v37_CSI1000_60d_pure_rev周频",
        "pool": "csi1000", "window": 60, "variant": "pure_rev",
        "rebalance": "weekly", "top_pct": 0.03,
        "ann_return": 0.205, "sharpe": 1.28, "max_dd": -0.144, "calmar": 1.42,
    },
    "csi2000_pure_rev_20d_monthly": {
        "name": "v37_CSI2000_20d_pure_rev月频",
        "pool": "csi2000", "window": 20, "variant": "pure_rev",
        "rebalance": "monthly", "top_pct": 0.015,
        "ann_return": 0.229, "sharpe": 1.07, "max_dd": -0.234, "calmar": 0.98,
    },
    "csi1000_vol_rev_20d_weekly": {
        "name": "v37_CSI1000_20d_vol_rev周频",
        "pool": "csi1000", "window": 20, "variant": "vol_rev",
        "rebalance": "weekly", "top_pct": 0.03,
        "ann_return": 0.177, "sharpe": 1.25, "max_dd": -0.147, "calmar": 1.21,
    },
}

DEFAULT_PRESET = "csi2000_vol_ratio_10d_monthly"


# ─── 公式引擎 (qsearch parser) ───

def make_formula(window, variant):
    """生成 qsearch parser 可解析的公式

    回测中使用的版本, 用 evaluator._parse_fn 计算.
    字段 "returns" 由 qsearch 数据层统一计算 (复权交易口).
    """
    rev = f"negate(ts_mean(returns, {window}))"
    if variant == "pure_rev":
        return f"rank({rev})"
    elif variant == "vol_rev":
        return f"rank(mul({rev}, ts_std(returns, {window})))"
    elif variant == "vol_ratio":
        return f"rank(mul({rev}, div(ts_std(returns, 5), ts_std(returns, {window}))))"
    raise ValueError(f"Unknown variant: {variant}")


def compute_v37_factor_wide(dp, pool, preset_key=None, window=10, variant="vol_ratio"):
    """用 qsearch evaluator 计算完整截面因子 — 与回测口径一致

    这是推荐的生产路径. 在实盘服务器上调用此函数获取全市场因子值,
    然后用中性化+截面排名选 Top/Bottom 做多空.

    Args:
        dp: qsearch.data.provider.DataProvider 实例
        pool: 股票池 (csi2000/csi1000/csi500)
        preset_key: 使用 V37_CONFIGS 中的预设键名
        window/variant: 当 preset_key=None 时使用

    Returns:
        DataFrame [trade_date x stock_code], 因子百分位值 [0~1], 与回测结果一致
    """
    from qsearch.data.market import get_universe
    from qsearch.engine.evaluator import Evaluator

    if preset_key and preset_key in V37_CONFIGS:
        cfg = V37_CONFIGS[preset_key]
        window = cfg["window"]
        variant = cfg["variant"]
        pool = cfg["pool"]

    codes = get_universe(pool)
    ev = Evaluator(
        data_provider=dp, universe=pool,
        start_date="2023-01-01", end_date="2026-06-30",
        horizon=10, use_mock_fallback=True,
    )
    ev._ensure_data_loaded(10)
    if ev.expression_parser is not None and ev._parse_fn is None:
        ev._parse_fn = ev._make_parse_wrapper()
    parser = ev._parse_fn

    formula = make_formula(window, variant)
    raw = parser(formula, ev._price_df)
    factor_wide = raw.unstack().astype(float).sort_index().rank(axis=1, pct=True)
    return factor_wide


# ─── 平台版信号函数 (JoinQuant/BigQuant) ───

def v37_signal(stock, window=10, variant="vol_ratio"):
    """[平台版] v37反转信号 — 单股票 z-score

    注意: 此为轻量本地实现, 用 stock.close.pct_change() 计算.
    qsearch 回测使用 evaluator._parse_fn 内部 'returns' 字段,
    两者在复权处理上可能有差异. 正式生产调用 compute_v37_factor_wide().

    Args:
        stock: 平台股票对象 (需有 .close 属性)
        window: 回溯窗口 (天)
        variant: pure_rev / vol_rev / vol_ratio
    Returns:
        float: z-score (调用方需做截面排名)
    """
    close = stock.close
    pct_chg = close.pct_change()
    ret_mean = pct_chg.rolling(window).mean()
    rev = -ret_mean  # negate = 近期跌多 -> 因子值高

    if variant == "pure_rev":
        raw = rev
    elif variant == "vol_rev":
        raw = rev * pct_chg.rolling(window).std()
    elif variant == "vol_ratio":
        short_vol = pct_chg.rolling(5).std()
        long_vol = pct_chg.rolling(window).std()
        ratio = short_vol / long_vol.replace(0, np.nan)
        raw = rev * ratio
    else:
        return 0.0

    signal = (raw - raw.mean()) / raw.std()
    return float(signal.iloc[-1]) if len(signal) > 0 else 0.0


def multi_horizon_signal(stock):
    """多周期综合信号: 融合 5d/10d/20d/60d 四个反转窗口

    权重依据 IC_SR 实证证据:
      3d=0.08  5d=0.07  10d=0.45  20d=0.47  60d=0.38
      => 中长期窗口 (IC_SR 更高) 权重更大
    """
    windows = [5, 10, 20, 60]
    weights = [0.10, 0.35, 0.30, 0.25]  # IC_SR 加权
    signals = [v37_signal(stock, w, "pure_rev") for w in windows]
    return sum(s * w for s, w in zip(signals, weights))


# ─── 组合构建层 (截面排名 + 中性化 + 波动率目标) ───

def build_ls_portfolio(factor_wide, daily_returns=None,
                       top_k=30, bottom_k=30,
                       industry_labels=None, market_cap=None,
                       target_vol=0.12, reb_freq=20, cost=0.003):
    """完整的 LS 组合构建 (含中性化 + vol targeting)

    Args:
        factor_wide: DataFrame [dates x stocks], 因子值
        daily_returns: DataFrame [dates x stocks], 日收益率
        top_k/bottom_k: 多空头股票数
        industry_labels: Series [MultiIndex], 行业标签
        market_cap: Series [MultiIndex], 市值
        target_vol: 目标年化波动率
        reb_freq: 调仓频率 (天)
        cost: 单边成本

    Returns:
        dict: {nav, ann_return, sharpe, max_dd, exposure}
    """
    from qsearch.lib._neutralize_core import neutralize
    from qsearch.engine._long_only_backtest import long_only_backtest, LongOnlyConfig

    fclean = factor_wide.copy()

    # 行业 + 市值中性化
    if industry_labels is not None or market_cap is not None:
        fv = fclean.stack().to_frame("factor_value")
        if industry_labels is not None:
            fv["industry"] = industry_labels
        if market_cap is not None:
            fv["market_cap"] = market_cap
        nv = neutralize(
            fv["factor_value"], fv,
            industry_col="industry" if industry_labels is not None else None,
            cap_col="market_cap" if market_cap is not None else None,
            method="zscore",
        )
        fclean = nv.unstack().rank(axis=1, pct=True)

    # 波动率目标化 (vol targeting)
    exposure = 1.0
    if daily_returns is not None:
        realized_vol = daily_returns.mean(axis=1).rolling(60).std() * np.sqrt(252)
        ref_vol = realized_vol.median()
        if ref_vol > 0:
            exposure = max(min(target_vol / ref_vol, 1.5), 0.3)

    # LS 回测
    cfg = LongOnlyConfig(rebalance_freq=reb_freq, top_k=top_k, cost_rate=cost)
    ln = long_only_backtest(factor=fclean, daily_returns=daily_returns, config=cfg)
    sn = long_only_backtest(factor=1.0 - fclean, daily_returns=daily_returns, config=cfg)
    nav = 1.0 + (ln.nav - sn.nav) * exposure

    # 度量
    dr = nav.pct_change().dropna()
    ay = max((nav.index[-1] - nav.index[0]).days / 365.25, 0.01)
    tr = float(nav.iloc[-1] - 1.0)
    ann = float((1 + tr) ** (1 / ay) - 1) if tr > -1 else -0.99
    sharpe = float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else 0.0
    dd = float(((nav - nav.cummax()) / nav.cummax()).min())

    return {"nav": nav, "ann_return": ann, "sharpe": sharpe,
            "max_dd": dd, "exposure": exposure}


# ─── 调仓规则 ───

REBALANCE_RULES = {
    "pool": "csi2000/csi1000",
    "frequency": "月频 (20交易日) 或周频 (5交易日)",
    "buy_rule": "中性化后v37因子值 Top 1.5%~3%",
    "sell_rule": "不在Top即卖出",
    "short_rule": "因子值 Bottom 1.5%~3% (与long对称)",
    "cost": "单边0.15% (含滑点), LS双边0.30%",
    "neutralization": "行业+市值中性化 (zscore方法)",
    "vol_target": "目标年化波动率12%, 实际暴露 = target / realized_vol * median",
    "leverage": "建议LS多空各1倍, 净敞口 <= 0.05",
    "stop_loss": "PoisonGuard 触发 -> 降低暴露或暂停",
}


# ─── 组合权重建议 ───

PORTFOLIO_WEIGHTS = {
    "quant_neutral": {
        "description": "量化中性 — 追求纯Alpha, 对冲市场风险",
        "long_short": "1.0x long + 0.95x IM short (对冲至beta~0.05)",
        "suggested": "csi2000_vol_ratio_10d_monthly",
    },
    "fof_alpha_layer": {
        "description": "FOF组合alpha层 — 跟CTA/趋势等低相关性子策略搭配",
        "long_short": "0.5x v37 LS + 0.5x S5 LS (Sharpe=1.31, DD=-10%)",
        "suggested": "suggested_combo",
    },
    "cta_short_term": {
        "description": "CTA短线 — 高频调仓, 重视回撤控制",
        "long_short": "0.8x v37 LS + 0.2x cash reserve",
        "suggested": "csi1000_pure_rev_60d_weekly",
    },
}
