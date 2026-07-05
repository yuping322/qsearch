"""
S5_低波动率动量 — JoinQuant/BigQuant 一键部署版本
==================================================
Sharpe=0.787, 年化14.4%, MDD=-28.1%

使用方法:
  1. 复制整个文件内容到JoinQuant/BigQuant的策略编辑器中
  2. 设置基准为 CSI500 (000905.XSHG)
  3. 设置初始资金 1,000,000
  4. 运行回测验证

所需数据:
  - get_price: close, high, vwap, volume (所有平台都有)
  - 可选: get_money_flow (JoinQuant特有), 有则增加F15资金流因子

调仓: 每5个交易日, 选Top 10%买入
"""

import numpy as np
import pandas as pd
from datetime import timedelta


# ============================================================
# 初始化
# ============================================================
def initialize(context):
    # 策略参数
    g.stock_count = 50           # 持仓数量 (CSI500 Top 10%)
    g.rebalance_days = 5         # 每N天调仓
    g.use_money_flow = True      # 是否使用资金流数据 (有则效果更好)
    g.stop_loss_pct = -0.07      # 单票止损 -7%
    g.use_ma200_timing = False   # 是否使用MA200择时

    # 运行函数
    g.last_rebalance_date = None
    run_daily(prepare_data, time='before_open')
    run_weekly(rebalance, 1, time='open')


# ============================================================
# 数据准备 (每天开盘前计算因子)
# ============================================================
def prepare_data(context):
    """
    计算S5五个因子对所有股票的截面rank
    """
    current_dt = context.current_dt
    lookback_252 = current_dt - timedelta(days=370)

    # 获取全市场股票
    stocks = get_index_stocks('000905.XSHG')  # CSI500成分股
    current_data = get_current_data()

    # --- 因子计算 ---
    df = pd.DataFrame(index=stocks)

    # F7: 52周新高
    h = attribute_history(stocks, 252, fields=['close', 'high'], skip_paused=True, df=True)
    high_252 = h['high'].rolling(252).max()
    df['F7'] = (h['close'] / high_252).iloc[-1]

    # F3: 20日低波动 (负值)
    pct = attribute_history(stocks, 20, fields=['close'], skip_paused=True, df=True).pct_change()
    df['F3'] = -pct.xs('close', axis=1, level=0).std()

    # F1: 5日动量
    c = attribute_history(stocks, 5, fields=['close'], skip_paused=True, df=True)
    c_close = c.xs('close', axis=1, level=0)
    df['F1'] = (c_close.iloc[-1] / c_close.iloc[0] - 1)

    # F2: 10日动量
    c10 = attribute_history(stocks, 10, fields=['close'], skip_paused=True, df=True)
    c10_close = c10.xs('close', axis=1, level=0)
    df['F2'] = (c10_close.iloc[-1] / c10_close.iloc[0] - 1)

    # F5: VWAP偏离
    v = attribute_history(stocks, 1, fields=['close', 'vwap', 'volume'], skip_paused=True, df=True)
    df['F5'] = (v['vwap'] / v['close']).iloc[-1]

    # 可选: F15 资金流强度 (需JoinQuant资金流数据)
    if g.use_money_flow:
        try:
            mf = get_money_flow(stocks, current_dt - timedelta(days=5), current_dt, fields=['buy_lg_vol', 'sell_lg_vol'])
            if mf is not None and len(mf) > 0:
                mf_latest = mf.groupby(level=0).last()
                total = mf_latest['buy_lg_vol'] + mf_latest['sell_lg_vol']
                df['F15'] = np.where(total > 0, mf_latest['buy_lg_vol'] / total, 0.5)
        except:
            df['F15'] = 0.5

    # --- 截面Rank标准化 ---
    for col in df.columns:
        df[col] = df[col].rank(pct=True)

    # 等权合成
    df['score'] = df.mean(axis=1)

    # 选Top N
    g.selected = df['score'].nlargest(g.stock_count).index.tolist()
    g.scores = df['score'].to_dict()

    # 记录日志
    log.info(f"[{current_dt.date()}] 选股 {len(g.selected)} 只, "
             f"score范围 {df['score'].min():.3f} ~ {df['score'].max():.3f}")


# ============================================================
# 调仓执行 (每周, 每5个交易日)
# ============================================================
def rebalance(context):
    current_dt = context.current_dt
    last_trading_day = get_last_datetime().replace(hour=0, minute=0, second=0, microsecond=0)

    # MA200择时检查
    if g.use_ma200_timing:
        index_data = attribute_history('000905.XSHG', 200, fields=['close'], skip_paused=True, df=True)
        ma200 = index_data['close'].mean()
        if index_data['close'].iloc[-1] < ma200:
            log.info(f"MA200以下, 半仓运行")
            target_count = max(5, int(g.stock_count * 0.5))
        else:
            target_count = g.stock_count
    else:
        target_count = g.stock_count

    # 计算调仓间隔
    if g.last_rebalance_date is not None:
        days_since = (last_trading_day - g.last_rebalance_date).days
        if days_since < g.rebalance_days:
            return

    # 获取当前持仓
    current_holdings = {s: context.portfolio.positions[s].total_amount
                        for s in context.portfolio.positions
                        if context.portfolio.positions[s].total_amount > 0}

    # 选股
    selected = g.selected[:target_count] if hasattr(g, 'selected') else []

    # 卖出不在列表中的
    for stock in current_holdings:
        if stock not in selected and stock in context.portfolio.positions:
            if context.portfolio.positions[stock].total_amount > 0:
                order_target(stock, 0)
                log.info(f"卖出 {stock}")

    # 买入 (等权)
    buy_count = min(target_count, len(selected))
    if buy_count > 0:
        cash_per_stock = context.portfolio.available_cash / buy_count
        for stock in selected:
            if stock not in current_holdings or context.portfolio.positions[stock].total_amount == 0:
                order_value(stock, cash_per_stock)
                log.info(f"买入 {stock} {cash_per_stock:.0f}")
            else:
                # 已有持仓, 调整至目标仓位
                current_value = context.portfolio.positions[stock].total_amount
                if abs(current_value - cash_per_stock) / cash_per_stock > 0.1:
                    order_target_value(stock, cash_per_stock)

    g.last_rebalance_date = last_trading_day


# ============================================================
# 止损 (每日检查)
# ============================================================
def handle_data(context, data):
    """每日运行: 检查止损"""
    if g.stop_loss_pct and g.stop_loss_pct < 0:
        for stock in list(context.portfolio.positions.keys()):
            position = context.portfolio.positions[stock]
            cost = position.avg_cost
            price = data[stock].close if stock in data else None
            if price and price < cost * (1 + g.stop_loss_pct):
                order_target(stock, 0)
                log.info(f"止损 {stock}: 成本{cost:.2f}, 现价{price:.2f}, "
                         f"跌幅{(price/cost-1)*100:.1f}%")


# ============================================================
# 辅助函数
# ============================================================

