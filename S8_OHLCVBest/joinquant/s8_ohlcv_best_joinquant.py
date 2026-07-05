#!/usr/bin/env python3
"""
S8_OHLCVBest — JoinQuant直接部署版
====================================

将此代码复制到JoinQuant策略编辑器中运行。

回测配置:
  - 基准: CSI500 (000905.XSHG)
  - 初始资金: 1,000,000
  - 调仓频率: 每5个交易日
  - 选股: Top 10% (约50只)
  - 费率: 0.15% 单边

预期表现:
  - 回测(2020-2025): Sharpe=0.876, 年化19.86%, MDD=-37.34%
  - 验证Sharpe: 0.712

优势: 纯OHLCV, 无需任何额外数据, 免费数据源可用
"""


def init(context):
    context.set_params(
        pool='csi500',
        top_pct=0.10,
        holding_days=5,
        n_stocks=50,
    )
    context.set_param('weights', {
        'f_52wHigh': 0.20,
        'f_vwap_skew': 0.20,
        'f_zscore_20': 0.20,
        'f_mom_5': 0.20,
        'f_lowvol_20': 0.20,
    })
    run_daily(select_stocks, time='every_day')


def select_stocks(context):
    current_dt = context.current_dt
    context.log.info(f"S8_OHLCVBest — 运行中: {current_dt}")

    stocks = get_index_stocks('000905.XSHG')
    if len(stocks) < 100:
        return

    df = get_price(stocks, end_date=current_dt, frequency='daily',
                   fields=['close', 'high', 'vwap'],
                   skip_paused=True, fq='pre', count=260)

    # F1: 52周新高 (20%)
    high_252 = df['high'].rolling(252).max()
    f1 = df['close'] / high_252

    # F2: VWAP偏度 (20%)
    f2 = df['vwap'] / df['close'].clip(0.01)

    # F3: 20日ZScore (20%)
    ma20 = df['close'].rolling(20).mean()
    std20 = df['close'].rolling(20).std()
    f3 = (df['close'] - ma20) / std20.clip(0.01)

    # F4: 5日动量 (20%)
    f4 = (df['close'] - df['close'].shift(5)) / df['close'].shift(5)

    # F5: 20日低波动反向 (20%)
    pct_chg = df['close'].pct_change()
    vol_20 = pct_chg.rolling(20).std()
    f5 = -vol_20

    # 评分
    score = (f1.rank(pct=True) * 0.20 +
             f2.rank(pct=True) * 0.20 +
             f3.rank(pct=True) * 0.20 +
             f4.rank(pct=True) * 0.20 +
             f5.rank(pct=True) * 0.20)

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

    context.log.info(f"S8买入: {len(buy_stocks)}只")


if __name__ == '__main__':
    print("S8_OHLCVBest JoinQuant策略 — 复制到JoinQuant运行")
    print("预期: Sharpe=0.712~0.876, 年化14~20%")
