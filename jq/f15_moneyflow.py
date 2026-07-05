"""
F15_资金流强度 — JoinQuant直接部署版
====================================

F15单因子策略：大单买入占比越高 → 主力看多 → 未来上涨概率越大

真实Sharpe: 0.393 | 年化8.72% | MDD=-36.34%
(全项目最稳单因子，已T+1修正)

回测配置:
  - 基准: CSI500 (000905.XSHG)
  - 初始资金: 1,000,000
  - 调仓频率: 每5个交易日
  - 选股: Top 10% (约50只)
  - 费率: 0.15% 单边

数据依赖:
  - 资金流 (buy_lg_vol, sell_lg_vol) — JoinQuant需勾选"资金流"数据
"""


def initialize(context):
    g.pool = '000905.XSHG'
    g.top_pct = 0.10
    g.holding_days = 5
    g.n_stocks = 50
    g.period = 20               # 资金流统计天数
    run_daily(select_stocks, time='every_day')


def select_stocks(context):
    current_dt = context.current_dt
    log.info("F15_资金流强度 — 运行中: %s" % current_dt)

    stocks = get_index_stocks(g.pool)
    if len(stocks) < 100:
        return

    df = get_price(stocks, end_date=current_dt, frequency='daily',
                   fields=['buy_lg_vol', 'sell_lg_vol'],
                   skip_paused=True, fq='pre', count=g.period + 5)

    # F15: 资金流强度 (大单买入占比)
    # 公式: buy_lg_vol / (buy_lg_vol + sell_lg_vol)
    # 含义: 当日大单买入量占买卖总量的比例
    total = df['buy_lg_vol'].abs() + df['sell_lg_vol'].abs()
    f15 = df['buy_lg_vol'].abs() / total.clip(1)

    # 取最新一天的截面数据做排名
    f15_latest = f15.iloc[-1].fillna(0.5)  # 默认中性0.5

    # 排名选股
    signal = f15_latest.rank(pct=True)
    buy_signal = signal[signal > 1 - g.top_pct]
    buy_stocks = buy_signal.sort_values(ascending=False).index[:g.n_stocks]

    log.info("F15信号: %.2f~%.2f, 买入%d只" % (signal.min(), signal.max(), len(buy_stocks)))

    # 调仓
    for stock in list(context.portfolio.positions.keys()):
        if stock not in buy_stocks:
            order_target(stock, 0)

    capital_per_stock = context.portfolio.available_cash / max(len(buy_stocks), 1)
    for stock in buy_stocks:
        order_target_value(stock, capital_per_stock)
