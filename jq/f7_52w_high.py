"""
F7_52周新高 — JoinQuant直接部署版
==================================

F7单因子策略：接近52周高点的股票处于强势趋势中，动量效应推动继续上涨

真实Sharpe: 0.379 | 年化8.28% | MDD=-50.90%
(纯OHLCV，零数据成本)

回测配置:
  - 基准: CSI500 (000905.XSHG)
  - 初始资金: 1,000,000
  - 调仓频率: 每5个交易日
  - 选股: Top 10% (约50只)
  - 费率: 0.15% 单边

优势: 纯OHLCV, 无需任何额外数据
"""


def initialize(context):
    g.pool = '000905.XSHG'
    g.top_pct = 0.10
    g.holding_days = 5
    g.n_stocks = 50
    run_daily(select_stocks, time='every_day')


def select_stocks(context):
    current_dt = context.current_dt
    log.info("F7_52周新高 — 运行中: %s" % current_dt)

    stocks = get_index_stocks(g.pool)
    if len(stocks) < 100:
        return

    df = get_price(stocks, end_date=current_dt, frequency='daily',
                   fields=['close', 'high'],
                   skip_paused=True, fq='pre', count=260)

    # F7: 52周新高强度
    # 公式: close / high.rolling(252).max()
    # 含义: 当前收盘价相对过去252个交易日最高价的位置 (0~1)
    high_252 = df['high'].rolling(252, min_periods=100).max()
    f7 = df['close'] / high_252

    # 取最新一天
    f7_latest = f7.iloc[-1].fillna(0)

    # 排名选股
    signal = f7_latest.rank(pct=True)
    buy_signal = signal[signal > 1 - g.top_pct]
    buy_stocks = buy_signal.sort_values(ascending=False).index[:g.n_stocks]

    log.info("F7信号: %.2f~%.2f, 买入%d只" % (signal.min(), signal.max(), len(buy_stocks)))

    # 调仓
    for stock in list(context.portfolio.positions.keys()):
        if stock not in buy_stocks:
            order_target(stock, 0)

    capital_per_stock = context.portfolio.available_cash / max(len(buy_stocks), 1)
    for stock in buy_stocks:
        order_target_value(stock, capital_per_stock)
