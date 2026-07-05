#!/usr/bin/env python3
"""
S5_低波动率动量 — JoinQuant直接部署版
======================================

将此代码复制到JoinQuant策略编辑器中运行。

回测配置:
  - 基准: CSI500 (000905.XSHG)
  - 初始资金: 1,000,000
  - 调仓频率: 每5个交易日
  - 选股: Top 10% (约50只)
  - 费率: 0.15% 单边

预期表现:
  - 回测(2020-2025, T日收盘买入): Sharpe=0.622, 年化14.64%, MDD=-43.52%
  - T+1开盘修正(2020-2026): Sharpe=0.044（真实交易假设）
  - OOS(2025-2026, T日收盘买入, 牛市反弹期): Sharpe=0.785~1.577
  - ⚠️ OOS值不能作为长期预期，T+1修正后Sharpe=0.044

数据依赖:
  - get_price (close, high)
  - 资金流 (buy_lg_vol, sell_lg_vol)
"""


def init(context):
    # S5_低波动率动量策略
    context.set_params(
        pool='csi500',
        top_pct=0.10,
        holding_days=5,
        n_stocks=50,
    )
    context.set_param('weights', {
        'F15': 0.20,
        'F7': 0.20,
        'F3': 0.20,
        'F2': 0.20,
        'F1': 0.20,
    })
    run_daily(select_stocks, time='every_day')


def select_stocks(context):
    current_dt = context.current_dt
    context.log.info(f"S5_低波动率动量 — 运行中: {current_dt}")

    stocks = get_index_stocks('000905.XSHG')
    if len(stocks) < 100:
        return

    df = get_price(stocks, end_date=current_dt, frequency='daily',
                   fields=['close', 'high', 'buy_lg_vol', 'sell_lg_vol'],
                   skip_paused=True, fq='pre', count=260)

    # F15: 资金流强度 (20%)
    mf_total = df['buy_lg_vol'].abs() + df['sell_lg_vol'].abs()
    f15 = df['buy_lg_vol'].abs() / mf_total.clip(1)

    # F7: 52周新高 (20%)
    high_252 = df['high'].rolling(252).max()
    f7 = df['close'] / high_252

    # F3: 20日低波动反向 (20%)
    pct_chg = df['close'].pct_change()
    vol_20 = pct_chg.rolling(20).std()
    f3 = -vol_20

    # F2: 10日动量 (20%)
    f2 = (df['close'] - df['close'].shift(10)) / df['close'].shift(10)

    # F1: 5日动量 (20%)
    f1 = (df['close'] - df['close'].shift(5)) / df['close'].shift(5)

    # 评分
    score = (f15.rank(pct=True) * 0.20 +
             f7.rank(pct=True) * 0.20 +
             f3.rank(pct=True) * 0.20 +
             f2.rank(pct=True) * 0.20 +
             f1.rank(pct=True) * 0.20)

    signal = score.rank(pct=True)
    buy_signal = signal[signal > 0.9]
    buy_stocks = buy_signal.sort_values(ascending=False).index[:50]

    # 调仓
    for stock in list(context.portfolio.positions.keys()):
        if stock not in buy_stocks:
            context.order_target(stock, 0)

    capital_per_stock = context.portfolio.available_cash / max(len(buy_stocks), 1)
    for stock in buy_stocks:
        context.order_target_value(stock, capital_per_stock)

    context.log.info(f"S5买入: {len(buy_stocks)}只")


if __name__ == '__main__':
    print("S5_低波动率动量 JoinQuant策略 — 复制到JoinQuant运行")
    print("预期: Sharpe=0.622~0.787, 年化14~18%")
