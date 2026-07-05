"""
S4_最优OHLCV — JoinQuant/BigQuant 纯量价版本
===========================================
Sharpe=0.522, 年化8.5%, MDD=-29.1%

不需要任何付费数据! 仅需价量(任何平台都有)
适合作为S5之前的基线验证

因子: 52周新高 + AntiBeta + VWAP偏离 + 60日低波动 + 20日低波动
"""

import numpy as np
import pandas as pd


def initialize(context):
    g.stock_count = 50
    g.rebalance_days = 5
    run_daily(prepare_data_s4, time='before_open')
    run_monthly(rebalance, 1, time='open')


def prepare_data_s4(context):
    """S4: 纯OHLCV 5因子"""
    stocks = get_index_stocks('000905.XSHG')

    df = pd.DataFrame(index=stocks)

    # 52周新高 (F7)
    h = attribute_history(stocks, 252, fields=['close', 'high'], skip_paused=True, df=True)
    high_252 = h['high'].rolling(252).max()
    df['f_52w'] = (h['close'] / high_252).iloc[-1]

    # AntiBeta (F10)
    pct = attribute_history(stocks, 60, fields=['close'], skip_paused=True, df=True).pct_change()
    market_ret = pct.mean(axis=1)
    beta = pct.T.corrwith(market_ret)
    df['anti_beta'] = -beta

    # VWAP偏离 (F5)
    v = attribute_history(stocks, 1, fields=['close', 'vwap'], skip_paused=True, df=True)
    df['vwap_ratio'] = v['vwap'] / v['close']

    # 60日低波动 (F4)
    vol60 = pct.std()
    df['lowvol_60'] = -vol60

    # 20日低波动 (F3)
    pct20 = attribute_history(stocks, 20, fields=['close'], skip_paused=True, df=True).pct_change()
    vol20 = pct20.std()
    df['lowvol_20'] = -vol20

    # 标准化合成
    for col in df.columns:
        df[col] = df[col].rank(pct=True)
    df['score'] = df.mean(axis=1)

    g.selected_s4 = df['score'].nlargest(g.stock_count).index.tolist()


def rebalance(context) -> None:
    """同S5的调仓函数, 使用g.selected_s4"""
    selected = getattr(g, 'selected_s4', [])
    current = {s for s in context.portfolio.positions
               if context.portfolio.positions[s].total_amount > 0}
    to_sell = current - set(selected)
    to_buy = [s for s in selected if s not in current]

    for s in to_sell:
        order_target(s, 0)
    if to_buy:
        cash = context.portfolio.available_cash / len(to_buy)
        for s in to_buy:
            order_value(s, cash)
