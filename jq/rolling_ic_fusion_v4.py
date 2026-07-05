"""
滚动IC因子融合策略v4最佳版(固定权重简化版) — JoinQuant部署版
=========================================================================

F7(52周新高)+F15(资金流)+F3(20日低波动) 三因子融合
3个独立信号家族(彼此r<0.07)

注意: 本版本使用v4-best长期平均IC权重(F3=53%, F7=29%, F15=18%)作为固定权重简化版。
      v4-best完整版(滚动IC动态加权)回测Sharpe=0.760, 固定权重版保留了三因子融合alpha。

数据依赖:
  - 资金流 (buy_lg_vol, sell_lg_vol)
  - OHLCV日线
"""

import numpy as np


def initialize(context):
    g.pool = '000905.XSHG'       # CSI500
    g.top_pct = 0.10
    g.n_stocks = 50
    g.holding_days = 5

    # 三因子固定权重 (基于v4-best长期平均IC权重)
    g.factor_weights = {'F3': 0.53, 'F7': 0.29, 'F15': 0.18}

    run_daily(select_stocks, time='every_day')


def select_stocks(context):
    current_dt = context.current_dt
    log.info("RollingIC_v4 — 运行中: %s" % current_dt)

    stocks = get_index_stocks(g.pool)
    if len(stocks) < 100:
        return

    df = get_price(stocks, end_date=current_dt, frequency='daily',
                   fields=['close', 'high', 'buy_lg_vol', 'sell_lg_vol'],
                   skip_paused=True, fq='pre', count=260)

    # === 计算三因子 ===

    # F7: 52周新高
    high_252 = df['high'].rolling(252, min_periods=100).max()
    f7_raw = df['close'] / high_252

    # F15: 资金流强度 (大单买入占比)
    total_mf = df['buy_lg_vol'].abs() + df['sell_lg_vol'].abs()
    f15_raw = df['buy_lg_vol'].abs() / total_mf.clip(1)

    # F3: 20日低波动 (方向=负, 低波动越好)
    pct_chg = df['close'].pct_change()
    vol_20 = pct_chg.rolling(20, min_periods=10).std()
    f3_raw = -vol_20  # 低波动→高值

    # === 最新截面排名 ===
    f7 = f7_raw.iloc[-1].fillna(0).rank(pct=True)
    f15 = f15_raw.iloc[-1].fillna(0.5).rank(pct=True)
    f3 = f3_raw.iloc[-1].fillna(0).rank(pct=True)

    # === 加权融合 (固定权重, 基于v4-best长期平均IC权重) ===
    w = g.factor_weights
    score = (f7 * w['F7'] + f15 * w['F15'] + f3 * w['F3'])

    signal = score.rank(pct=True)
    buy_signal = signal[signal > 1 - g.top_pct]
    buy_stocks = buy_signal.sort_values(ascending=False).index[:g.n_stocks]

    log.info("IC融合: F7=%.2f F15=%.2f F3=%.2f | 买入%d只" %
             (f7.mean(), f15.mean(), f3.mean(), len(buy_stocks)))

    # 调仓
    for stock in list(context.portfolio.positions.keys()):
        if stock not in buy_stocks:
            order_target(stock, 0)

    capital_per_stock = context.portfolio.available_cash / max(len(buy_stocks), 1)
    for stock in buy_stocks:
        order_target_value(stock, capital_per_stock)
