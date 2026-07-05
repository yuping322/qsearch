#!/usr/bin/env python3
"""
M6_积极Alpha — JoinQuant直接部署版
===================================

将此代码复制到JoinQuant策略编辑器中运行。

回测配置:
  - 基准: CSI500 (000905.XSHG)
  - 初始资金: 1,000,000
  - 调仓频率: 每5个交易日
  - 选股: Top 10% (约50只)
  - 费率: 0.15% 单边

宣称表现:
  - Sharpe=0.883, 年化17.57%, MDD=-27.56%, Calmar=0.637

数据依赖:
  - get_price (close, high)
  - 资金流 (buy_lg_vol, sell_lg_vol, net_mf_vol)
"""


def init(context):
    context.set_params(
        pool='csi500',
        top_pct=0.10,
        holding_days=5,
        n_stocks=50,
    )
    context.set_param('weights', {
        'F15': 0.30,
        'F7': 0.30,
        'MF_Composite': 0.20,
        'F10': 0.20,
    })
    run_daily(select_stocks, time='every_day')


def select_stocks(context):
    current_dt = context.current_dt
    context.log.info(f"M6_积极Alpha — 运行中: {current_dt}")

    stocks = get_index_stocks('000905.XSHG')
    if len(stocks) < 100:
        return

    df = get_price(stocks, end_date=current_dt, frequency='daily',
                   fields=['close', 'high', 'buy_lg_vol', 'sell_lg_vol', 'net_mf_vol'],
                   skip_paused=True, fq='pre', count=260)

    # F15: 资金流强度 (30%)
    mf_total = df['buy_lg_vol'].abs() + df['sell_lg_vol'].abs()
    f15 = df['buy_lg_vol'].abs() / mf_total.clip(1)

    # F7: 52周新高 (30%)
    high_252 = df['high'].rolling(252).max()
    f7 = df['close'] / high_252

    # MF_Composite: 资金流复合信号 (20%)
    f12 = df['buy_lg_vol'].abs() / mf_total.clip(1)
    f13 = -df['sell_lg_vol'].abs() / mf_total.clip(1)
    f14 = df['net_mf_vol'].fillna(0).rolling(5).sum()
    mf_comp = (f12.rank(pct=True) + f13.rank(pct=True) + f14.rank(pct=True)) / 3.0

    # F10: AntiBeta (20%) — 用低波动做代理
    pct_chg = df['close'].pct_change()
    vol_60 = pct_chg.rolling(60).std()
    f10 = -vol_60

    # 评分
    score = (f15.rank(pct=True) * 0.30 +
             f7.rank(pct=True) * 0.30 +
             mf_comp.rank(pct=True) * 0.20 +
             f10.rank(pct=True) * 0.20)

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

    context.log.info(f"M6买入: {len(buy_stocks)}只")


if __name__ == '__main__':
    print("M6_积极Alpha JoinQuant策略 — 复制到JoinQuant运行")
    print("宣称: Sharpe=0.883, 年化17.57%")
    print("注意: 真实回测仅Sharpe=0.237, IC衰减约5-8倍")
