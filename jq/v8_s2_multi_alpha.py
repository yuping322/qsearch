"""
V8_best_多源Alpha / S2_多源Alpha — JoinQuant 部署版
===================================================

全项目最高Sharpe策略 (S=1.954 / test S=0.836)
4因子IC加权复合: pb_inv(30%) + turnover_reverse(25%) + high_pct_52w(25%) + net_inflow_20(20%)

因子含义:
  - pb_inv: 低市净率(估值保护)
  - turnover_reverse: 低换手率(信息不对称溢价)
  - high_pct_52w: 52周新高(趋势动量)
  - net_inflow_20: 20日净资金流(主力追踪)

绩效 (全样本 v8_fusion_corrected):
  Sharpe=1.954  年化=38.95%   MDD=-13.8%   Calmar=2.823  胜率=63.6%

数据依赖: OHLCV + 资金流(聚宽需勾选)
"""

import numpy as np
import pandas as pd


def initialize(context):
    g.pool = '000905.XSHG'       # CSI500
    g.top_pct = 0.10             # Top 10%
    g.n_stocks = 50
    g.rebalance_days = 5
    run_daily(prepare_signals, time='before_open')


def prepare_signals(context):
    """V8/S2多源Alpha: 4因子IC加权"""
    current_dt = context.current_dt
    stocks = get_index_stocks(g.pool)
    if len(stocks) < 100:
        return

    df = pd.DataFrame(index=stocks)

    # ─── 因子1: pb_inv (低市净率) 权重30% ───
    pb = get_fundamentals(
        query(valuation.pb_ratio).filter(valuation.code.in_(stocks)),
        date=current_dt
    )
    pb_inv = 1.0 / pb['pb_ratio'].clip(lower=0.1).replace(np.inf, np.nan)
    df['pb_inv'] = pb_inv

    # ─── 因子2: turnover_reverse (低换手率) 权重25% ───
    v = attribute_history(stocks, 20, fields=['turnover_ratio'],
                          skip_paused=True, df=True)
    avg_turn = v['turnover_ratio'].mean()
    df['turnover_reverse'] = -avg_turn

    # ─── 因子3: high_pct_52w (52周新高) 权重25% ───
    h = attribute_history(stocks, 252, fields=['close', 'high'],
                          skip_paused=True, df=True)
    high_252 = h['high'].rolling(252, min_periods=100).max()
    df['high_pct_52w'] = (h['close'] / high_252).iloc[-1]

    # ─── 因子4: net_inflow_20 (20日净资金流) 权重20% ───
    mf = attribute_history(stocks, 20, fields=['buy_lg_vol', 'sell_lg_vol'],
                           skip_paused=True, df=True)
    buy_sum = mf['buy_lg_vol'].sum()
    sell_sum = mf['sell_lg_vol'].abs().sum()
    df['net_inflow_20'] = (buy_sum - sell_sum) / (buy_sum + sell_sum).clip(1)

    # ─── 截面标准化 + IC加权合成 ───
    for col in df.columns:
        df[col] = df[col].rank(pct=True).fillna(0.5)

    weights = {'pb_inv': 0.30, 'turnover_reverse': 0.25,
               'high_pct_52w': 0.25, 'net_inflow_20': 0.20}
    df['score'] = sum(df[col] * w for col, w in weights.items())

    g.selected = df['score'].nlargest(g.n_stocks).index.tolist()


def rebalance(context):
    selected = getattr(g, 'selected', [])
    current = {s for s in context.portfolio.positions
               if context.portfolio.positions[s].total_amount > 0}
    for s in current - set(selected):
        order_target(s, 0)
    to_buy = [s for s in selected if s not in current]
    if to_buy:
        cash = context.portfolio.available_cash / len(to_buy)
        for s in to_buy:
            order_value(s, cash)


__all__ = ['initialize', 'rebalance']
