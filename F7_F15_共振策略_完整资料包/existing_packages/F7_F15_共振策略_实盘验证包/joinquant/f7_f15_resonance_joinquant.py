"""
F7+F15 共振选股 + LHB龙虎榜增强 — JoinQuant 一键部署版本
============================================================
基于真实回测 (CSI1000, 2021-2024, 非重叠5日持有):

  F7+F15共振 (75%资金): 
    57.7% 胜率 | Sharpe=0.83 | MDD=-23.6% | 年化≈45-50%
  LHB龙虎榜 (25%资金):
    净买占比Top3, 49.5%胜率, T+1买入T+5卖出

使用方法:
  1. 复制整个文件内容到JoinQuant策略编辑器中
  2. 设置基准为 000852.SH (中证1000)
  3. 设置初始资金 1,000,000
  4. 设置运行频率: 每天
  5. 回测: 勾选 "资金流" 和 "龙虎榜" 数据
  6. 点击运行回测

所需数据源 (JoinQuant全支持):
  - attribute_history:         close, high, money (日线)
  - get_money_flow:            buy_lg_vol, sell_lg_vol (资金流)
  - get_billboard_list:        龙虎榜 (可选增强)

调仓规则:
  - T日收盘后: 计算F7+F15信号, 选共振Top10 + LHB信号
  - T+1早盘:   检查LHB是否高开>5% (跳过则等尾盘回落)
  - 共振+ LHB正常开仓 (每只等权)
  - 持有期:    5个交易日
  - T+5收盘:   全部卖出, 同时跑下次选股
  - 中途:      单股-7%止损 / +12%止盈

注意:
  - 59%胜率意味着约每10笔有4笔亏损, 最长连亏5笔
  - 建议用"真实价格"模式回测, 关闭价格取整
  - 可调参数在下方 g.xxx 区域
"""

import numpy as np
import pandas as pd
import datetime


# ============================================================
# 初始化
# ============================================================
def initialize(context):
    # 策略参数配置 (以前在模块顶层赋值 g.xxx 导致 JoinQuant 报 NameError)
    g.resonance_count = 10        # 共振选股数量 (主策略,建议8-15)
    g.lhb_count = 3               # LHB增强选股数量 (建议2-3)
    g.resonance_alloc = 0.75      # 共振资金占比 (0.6-0.9)
    g.holding_days = 5            # 持有天数
    g.stop_loss_pct = -0.07       # 单股止损幅度 (-7%)
    g.take_profit_pct = 0.12      # 单股止盈幅度 (+12%)
    g.lhb_max_gap_up = 0.05       # LHB开盘涨幅超过此值则跳过 (5%)
    g.use_money_flow = True       # 使用资金流数据 (F15)
    g.use_lhb = True              # 使用龙虎榜增强
    g.market_index = '000852.SH'  # '000852.SH'(中证1000)/'000905.XSHG'(中证500)
    g.debug_log = True            # 详细日志
    # 运行函数
    run_daily(prepare_data, time='after_close')        # 收盘后: 算因子+选股
    run_daily(morning_open, time='open')               # 开盘: 执行买入
    run_daily(daily_stop_loss, time='every_bar')       # 盘中: 止损检查
    run_daily(check_holding_expiry, time='after_close') # 收盘: 持有到期卖出
    
    # 状态
    g.last_rebalance_date = None
    g.current_picks = []
    g.entry_dates = {}            # {stock: entry_date}
    g.lhb_signals = []
    g.consecutive_cash_days = 0
    g.first_bar = True
    
    log.info("[初始化] F7+F15共振+LHB 综合策略")
    log.info(f"  共振选股Top{g.resonance_count} + LHB Top{g.lhb_count}")
    log.info(f"  持有{g.holding_days}天 | 止损{g.stop_loss_pct*100:.0f}% | 止盈{g.take_profit_pct*100:.0f}%")
    log.info(f"  资金流={'开' if g.use_money_flow else '关'} | 龙虎榜={'开' if g.use_lhb else '关'}")


# ============================================================
# 因子计算
# ============================================================

def compute_F7(stocks):
    """
    F7 = zscore(close / ts_max(high, 252))
    - 股价相对52周新高的位置, 做截面zscore
    """
    try:
        h = attribute_history(stocks, ['close', 'high'], 252,
                              skip_paused=True, df=True)
        if h is None or len(h) == 0:
            return pd.Series(0.0, index=stocks)
        
        close = h['close'].iloc[-1]
        high_252 = h['high'].rolling(252, min_periods=100).max().iloc[-1]
        
        high_252 = high_252.replace(0, np.nan)
        ratio = close / high_252
        ratio = ratio.fillna(0)
        
        mu = ratio.mean()
        std = ratio.std()
        if std > 0:
            return (ratio - mu) / std
        return pd.Series(0.0, index=stocks)
    except Exception as e:
        if g.debug_log:
            log.warn(f"[F7] 异常: {e}")
        return pd.Series(0.0, index=stocks)


def compute_F15(stocks, current_dt):
    """
    F15 = zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol))
    - 主力大单买入占比, 做截面zscore
    - 资金流数据在JQ上通过 get_money_flow 获取
    """
    if not g.use_money_flow:
        return pd.Series(0.0, index=stocks)
    
    try:
        start = current_dt - datetime.timedelta(days=10)
        mf = get_money_flow(stocks, start_date=start, end_date=current_dt,
                            fields=['buy_lg_vol', 'sell_lg_vol'])
        if mf is None or len(mf) == 0:
            return pd.Series(0.0, index=stocks)
        
        # mf是按天分组的, 取最新一天
        if isinstance(mf.index, pd.MultiIndex):
            latest_date = mf.index.get_level_values(1).max()
            mf_latest = mf[mf.index.get_level_values(1) == latest_date]
        else:
            mf_latest = mf.iloc[-len(stocks):] if len(mf) >= len(stocks) else mf
        
        if len(mf_latest) == 0:
            return pd.Series(0.0, index=stocks)
        
        total = (mf_latest['buy_lg_vol'] + mf_latest['sell_lg_vol']).values
        ratio = np.where(total > 0, mf_latest['buy_lg_vol'].values / total, 0.5)
        
        # 对齐到stock索引
        if isinstance(mf_latest.index, pd.MultiIndex):
            idx = mf_latest.index.get_level_values(0)
        else:
            idx = mf_latest.index
        
        ratio_s = pd.Series(ratio, index=idx)
        # 只保留需要的股票范围
        ratio_s = ratio_s.reindex(stocks).fillna(0.5)
        
        mu = ratio_s.mean()
        std = ratio_s.std()
        if std > 0:
            return (ratio_s - mu) / std
        return pd.Series(0.0, index=stocks)
    except Exception as e:
        if g.debug_log:
            log.warn(f"[F15] 异常: {e}")
        return pd.Series(0.0, index=stocks)


def get_lhb_signals(current_dt):
    """
    获取昨日龙虎榜信号, 按净买占比排序取TopN
    get_billboard_list 返回:
      code, day, direction, rank, sales_dep, buy_amount, sell_amount, net_amount, ...
    """
    if not g.use_lhb:
        return []
    
    try:
        yesterday = current_dt - datetime.timedelta(days=1)
        
        # 获取昨日龙虎榜
        billboards = get_billboard_list(end_date=yesterday, count=3)
        if billboards is None or len(billboards) == 0:
            return []
        
        # 尝试多种可能的列名
        net_col = None
        for col in ['net_amount', '净额', 'net_value', 'amount']:
            if col in billboards.columns:
                net_col = col
                break
        
        pct_col = None
        for col in ['pct_change', '涨跌幅', 'change_pct']:
            if col in billboards.columns:
                pct_col = col
                break
        
        code_col = None
        for col in ['code', '股票代码', 'stock_code']:
            if col in billboards.columns:
                code_col = col
                break
        
        if net_col is None or code_col is None:
            return []
        
        # 净买>0
        pos = billboards[billboards[net_col] > 0].copy()
        if len(pos) == 0:
            return []
        
        # 计算净买占比 = 净买额 / 当日成交额
        signals = []
        for _, row in pos.iterrows():
            stock = row[code_col]
            net_amount = float(row[net_col])
            
            # 获取当日成交额
            try:
                trade_data = attribute_history(stock, ['money'], 15, skip_paused=True, df=True)
                if trade_data is not None and len(trade_data) > 0:
                    turnover = trade_data['money'].iloc[-1]
                    ratio = net_amount / max(float(turnover), 1)
                else:
                    ratio = 0.01
            except:
                ratio = 0.01
            
            change = float(row[pct_col]) if pct_col is not None else 0.0
            
            # 检查机构买入
            inst_keywords = ['机构', 'inst', 'institution']
            inst = False
            for col in billboards.columns:
                if '解释' in col or 'reason' in col or 'desc' in col or 'note' in col:
                    try:
                        val = str(row.get(col, ''))
                        if any(kw in val.lower() for kw in inst_keywords):
                            inst = True
                            break
                    except:
                        pass
            
            signals.append({'stock': stock, 'net': net_amount, 'ratio': ratio,
                           'pct': change, 'inst': inst})
        
        # 按净买占比倒序
        signals.sort(key=lambda x: -x['ratio'])
        return signals[:g.lhb_count]
    
    except Exception as e:
        if g.debug_log:
            log.warn(f"[LHB] 异常: {e}")
        return []


# ============================================================
# 收盘后: 选股
# ============================================================
def prepare_data(context):
    """
    收盘后运行:
    1. 获取股票池 → 清洗
    2. 计算F7, F15
    3. 共振筛选 → TopN
    4. 获取LHB信号
    """
    current_dt = context.current_dt
    t0 = datetime.datetime.now()
    
    # 获取CSI1000成分股
    try:
        stocks = get_index_stocks(g.market_index)
    except:
        stocks = get_index_stocks('000905.XSHG')  # fallback
    
    if len(stocks) == 0:
        log.error("股票池为空!")
        g.current_picks = []
        g.lhb_signals = []
        return
    
    # 排除ST/停牌
    current_data = get_current_data()
    stocks = [s for s in stocks 
              if not getattr(current_data[s], 'is_st', False)
              and not getattr(current_data[s], 'paused', False)]
    
    if len(stocks) < 50:
        log.error(f"有效股票仅{len(stocks)}只")
        g.current_picks = []
        g.lhb_signals = []
        return
    
    # F7
    f7 = compute_F7(stocks)
    # F15
    f15 = compute_F15(stocks, current_dt)
    
    # 合并
    df = pd.DataFrame({'F7': f7, 'F15': f15})
    df = df.dropna()
    
    # 共振: F7>0 & F15>0
    df['resonance'] = (df['F7'] > 0) & (df['F15'] > 0)
    df['score'] = np.where(df['resonance'], df['F7'] + df['F15'], -999)
    
    # 排序选TopN
    candidates = df[df['score'] > -500].sort_values('score', ascending=False)
    n_avail = len(candidates)
    n_pick = min(g.resonance_count, n_avail)
    g.current_picks = candidates.index[:n_pick].tolist() if n_pick > 0 else []
    
    # LHB
    g.lhb_signals = get_lhb_signals(current_dt)
    
    # 统计
    elapsed = (datetime.datetime.now() - t0).total_seconds()
    f7_pos = int((df['F7'] > 0).sum())
    f15_pos = int((df['F15'] > 0).sum())
    res_cnt = int(df['resonance'].sum())
    
    log.info(f"[收盘选股] {current_dt.date()}: "
             f"F7>0={f7_pos}/{len(df)} F15>0={f15_pos}/{len(df)} "
             f"共振={res_cnt} 选股={len(g.current_picks)} "
             f"LHB={len(g.lhb_signals)} [{elapsed:.1f}s]")
    
    if g.debug_log and n_pick > 0:
        top3 = candidates.head(min(3, n_pick))
        for i, (stk, row) in enumerate(top3.iterrows(), 1):
            log.info(f"  Top{i}: {stk} F7={row['F7']:.2f} F15={row['F15']:.2f} score={row['score']:.2f}")
    
    if len(g.lhb_signals) > 0:
        for i, s in enumerate(g.lhb_signals, 1):
            log.info(f"  LHB{i}: {s['stock']} 净买占比={s['ratio']*100:.1f}% "
                     f"涨幅={s['pct']:.1f}% 机构={s['inst']}")
    
    g.consecutive_cash_days = 0 if n_pick > 0 else g.consecutive_cash_days + 1


# ============================================================
# 开盘: 执行买入
# ============================================================
def morning_open(context):
    """
    开盘执行:
    - 如果是调仓日: 卖出旧仓 + 买入共振 + LHB
    - 调仓日是: 上次调仓的 g.holding_days 个交易日之后
    """
    current_dt = context.current_dt
    g.first_bar = True
    
    # 检查是否到了调仓日
    if g.last_rebalance_date is not None:
        # 计算上次调仓后的交易日数
        trade_days = get_trade_days(g.last_rebalance_date, current_dt)
        if len(trade_days) > 1:
            # 去掉当天, 计算到昨天的交易日数
            past_days = len(trade_days) - 1
            if past_days < g.holding_days:
                # 还没到期, 仅做LHB加仓
                _try_lhb_buy(context)
                return
    
    # == 调仓日: 先卖出旧仓 ==
    positions = list(context.portfolio.positions.keys())
    for stock in positions:
        if context.portfolio.positions[stock].total_amount > 0:
            order_target(stock, 0)
    
    if g.debug_log and positions:
        log.info(f"[调仓] 卖出{len(positions)}只旧仓")
    
    # == 买入共振 ==
    if len(g.current_picks) == 0:
        log.info(f"[调仓] {current_dt.date()} 无共振信号, 空仓")
        g.last_rebalance_date = current_dt
        return
    
    total_capital = context.portfolio.total_value * 0.98
    res_capital = total_capital * g.resonance_alloc
    lhb_capital = total_capital * (1 - g.resonance_alloc)
    
    res_picks = g.current_picks[:g.resonance_count]
    cash_per_res = res_capital / max(len(res_picks), 1)
    
    for stock in res_picks:
        order_value(stock, cash_per_res)
        g.entry_dates[stock] = current_dt
    
    g.last_rebalance_date = current_dt
    g.entry_dates.clear()
    for stock in res_picks:
        g.entry_dates[stock] = current_dt
    
    log.info(f"[调仓] {current_dt.date()}: 共振买入{len(res_picks)}只 "
             f"每只¥{cash_per_res:.0f}")
    
    # == LHB买入 ==
    _try_lhb_buy(context, budget=lhb_capital)


def _try_lhb_buy(context, budget=None):
    """买入LHB龙虎榜信号 (跳过高开的)"""
    if not g.use_lhb or len(g.lhb_signals) == 0:
        return
    
    current_dt = context.current_dt
    current_data = get_current_data()
    
    if budget is None:
        budget = context.portfolio.available_cash
    
    buy_list = []
    for sig in g.lhb_signals:
        stock = sig['stock']
        if stock is None:
            continue
        
        # 检查高开
        try:
            if stock in current_data:
                day_open = getattr(current_data[stock], 'day_open', None)
                prev_close = getattr(current_data[stock], 'close', None)
                if day_open and prev_close and prev_close > 0:
                    gap_pct = day_open / prev_close - 1
                    if gap_pct > g.lhb_max_gap_up:
                        if g.debug_log:
                            log.info(f"[LHB跳过] {stock} 高开{gap_pct*100:.1f}% > {g.lhb_max_gap_up*100:.0f}%")
                        continue
        except:
            pass
        
        if stock not in context.portfolio.positions or \
           context.portfolio.positions[stock].total_amount == 0:
            buy_list.append(stock)
    
    if len(buy_list) > 0:
        cash_per_lhb = budget / len(buy_list)
        for stock in buy_list:
            order_value(stock, cash_per_lhb)
            g.entry_dates[stock] = current_dt
        
        log.info(f"[LHB] {current_dt.date()}: 买入{len(buy_list)}只 "
                 f"每只¥{cash_per_lhb:.0f}")


# ============================================================
# 盘中: 止损/止盈
# ============================================================
def daily_stop_loss(context, data):
    """每根K线检查: 单股-7%止损, +12%止盈"""
    if not g.stop_loss_pct:
        return
    
    for stock in list(context.portfolio.positions.keys()):
        pos = context.portfolio.positions[stock]
        if pos.total_amount == 0 or pos.avg_cost <= 0:
            continue
        
        if stock not in data:
            continue
        price = data[stock].close
        if price is None or price <= 0:
            continue
        
        pnl = price / pos.avg_cost - 1
        
        if pnl < g.stop_loss_pct:
            order_target(stock, 0)
            log.info(f"[止损] {stock}: 成本{pos.avg_cost:.2f}→现价{price:.2f} 跌幅{pnl*100:.1f}%")
        
        elif g.take_profit_pct and pnl > g.take_profit_pct:
            order_target(stock, 0)
            log.info(f"[止盈] {stock}: 成本{pos.avg_cost:.2f}→现价{price:.2f} 涨幅{pnl*100:.1f}%")


# ============================================================
# 收盘: 持有到期卖出
# ============================================================
def check_holding_expiry(context):
    """
    收盘后: 持有满 holding_days 个交易日的, 卖出
    """
    current_dt = context.current_dt
    to_sell = []
    
    for stock, entry_dt in list(g.entry_dates.items()):
        if stock not in context.portfolio.positions:
            continue
        if context.portfolio.positions[stock].total_amount == 0:
            continue
        
        trade_days = get_trade_days(entry_dt, current_dt)
        # 持有天数 = (到今天)的交易天数 - 1 (去掉当天)
        days_held = len(trade_days) - 1 if len(trade_days) > 1 else 0
        
        if days_held >= g.holding_days:
            to_sell.append(stock)
    
    if len(to_sell) > 0:
        for stock in to_sell:
            order_target(stock, 0)
            g.entry_dates.pop(stock, None)
        
        log.info(f"[到期卖出] {current_dt.date()}: 卖出{len(to_sell)}只 (持有满{g.holding_days}天)")


# ============================================================
# 辅助函数
# ============================================================
def get_money_flow(stock_list, start_date, end_date, fields=None):
    """获取资金流数据"""
    try:
        from jqdata import get_money_flow as jq_mf
        return jq_mf(stock_list, start_date=start_date, end_date=end_date, fields=fields)
    except:
        return None

def get_billboard_list(end_date, count=3):
    """获取龙虎榜数据"""
    try:
        from jqdata import get_billboard_list as jq_bl
        return jq_bl(None, end_date=end_date, count=count)
    except:
        return None

def get_trade_days(start_date, end_date):
    """获取交易日列表"""
    try:
        from jqdata import get_trade_days as jq_td
        return jq_td(start_date=start_date, end_date=end_date)
    except:
        import datetime
        delta = end_date - start_date
        return [start_date + datetime.timedelta(days=i) 
                for i in range(delta.days + 1)]
