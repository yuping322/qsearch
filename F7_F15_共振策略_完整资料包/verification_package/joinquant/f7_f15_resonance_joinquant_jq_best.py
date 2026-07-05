import numpy as np
import pandas as pd
import datetime

try:
    from jqdata import get_money_flow as _jq_mf
    from jqdata import get_billboard_list as _jq_bl
    from jqdata import get_trade_days as _jq_td
    _HAS_JQDAT = True
except ImportError:
    _HAS_JQDAT = False


def initialize(context):
    g.resonance_count = 10
    g.lhb_count = 3
    g.resonance_alloc = 0.75
    g.holding_days = 5
    g.stop_loss_pct = -0.07
    g.take_profit_pct = 0.12
    g.lhb_max_gap_up = 0.05
    g.use_money_flow = True
    g.use_lhb = True
    g.market_index = '000852.SH'
    g.debug_log = True

    run_daily(prepare_data, time='after_close')
    run_daily(morning_open, time='open')
    run_daily(daily_stop_loss, time='every_bar')
    run_daily(check_holding_expiry, time='after_close')

    g.current_picks = []
    g.lhb_signals = []
    g.entry_dates = {}
    g.pending_rebalance = False
    g.initialized = True

    log.info('[init] F7+F15 resonance + LHB strategy v3')
    log.info('[init] top=%d, hold=%dd, sl=%.0f%%' % (g.resonance_count, g.holding_days, g.stop_loss_pct * -100))
    log.info('[init] mf=%s, lhb=%s, idx=%s' % (g.use_money_flow, g.use_lhb, g.market_index))


def compute_F7(stocks):
    try:
        h = attribute_history(stocks, 252, fields=['close', 'high'], skip_paused=True, df=True)
        if h is None or h.empty:
            return pd.Series(0.0, index=stocks)
        close = h['close'].iloc[-1]
        high_252 = h['high'].rolling(252, min_periods=100).max().iloc[-1]
        high_252 = high_252.replace(0, np.nan)
        ratio = (close / high_252).fillna(0)
        mu = ratio.mean()
        std = ratio.std()
        if std > 1e-8:
            return (ratio - mu) / std
        return pd.Series(0.0, index=stocks)
    except Exception as e:
        log.warn('[F7] ' + str(e))
        return pd.Series(0.0, index=stocks)


def compute_F15(stocks, current_dt):
    if not g.use_money_flow:
        return pd.Series(0.0, index=stocks)
    try:
        start = current_dt - datetime.timedelta(days=10)
        mf = get_money_flow(stocks, start_date=start, end_date=current_dt, fields=['buy_lg_vol', 'sell_lg_vol'])
        if mf is None or len(mf) == 0:
            return pd.Series(0.0, index=stocks)
        if isinstance(mf.index, pd.MultiIndex):
            latest_date = mf.index.get_level_values(1).max()
            mf_latest = mf[mf.index.get_level_values(1) == latest_date]
        else:
            mf_latest = mf.iloc[-len(stocks):] if len(mf) >= len(stocks) else mf
        if mf_latest.empty:
            return pd.Series(0.0, index=stocks)
        total = mf_latest['buy_lg_vol'] + mf_latest['sell_lg_vol']
        ratio = np.where(total > 0, mf_latest['buy_lg_vol'] / total, 0.5)
        if isinstance(mf_latest.index, pd.MultiIndex):
            idx = mf_latest.index.get_level_values(0)
        else:
            idx = mf_latest.index
        ratio_s = pd.Series(ratio, index=idx).reindex(stocks).fillna(0.5)
        mu = ratio_s.mean()
        std = ratio_s.std()
        if std > 1e-8:
            return (ratio_s - mu) / std
        return pd.Series(0.0, index=stocks)
    except Exception as e:
        log.warn('[F15] ' + str(e))
        return pd.Series(0.0, index=stocks)


def get_lhb_signals(current_dt):
    if not g.use_lhb:
        return []
    try:
        yesterday = current_dt - datetime.timedelta(days=1)
        billboards = get_billboard_list(end_date=yesterday, count=3)
        if billboards is None or len(billboards) == 0:
            return []
        net_col = None
        for col in ['net_amount', 'net_value', 'amount']:
            if col in billboards.columns:
                net_col = col
                break
        if net_col is None:
            return []
        pos = billboards[billboards[net_col] > 0].copy()
        if len(pos) == 0:
            return []
        code_col = None
        for col in ['code', 'stock_code']:
            if col in billboards.columns:
                code_col = col
                break
        if code_col is None:
            return []
        signals = []
        for _, row in pos.iterrows():
            stock = row[code_col]
            if stock is None:
                continue
            net_amount = float(row[net_col])
            try:
                td = attribute_history(stock, 15, fields=['money'], skip_paused=True, df=True)
                turnover = td['money'].iloc[-1] if td is not None and len(td) > 0 else 1e7
            except:
                turnover = 1e7
            ratio = net_amount / max(float(turnover), 1)
            signals.append({'stock': stock, 'net': net_amount, 'ratio': ratio})
        signals.sort(key=lambda x: -x['ratio'])
        top = signals[:g.lhb_count]
        for s in top:
            log.info('[LHB] %s: net=%.0f ratio=%.1f%%' % (s['stock'], s['net'], s['ratio'] * 100))
        return top
    except Exception as e:
        log.warn('[LHB] ' + str(e))
        return []


def prepare_data(context):
    current_dt = context.current_dt
    log.info('=== [close] %s ===' % current_dt.date())
    try:
        stocks = get_index_stocks(g.market_index)
    except:
        stocks = get_index_stocks('000905.XSHG')
    if not stocks:
        log.warn('[close] empty stocks')
        return
    current_data = get_current_data()
    clean = []
    for s in stocks:
        try:
            if getattr(current_data[s], 'is_st', False) or getattr(current_data[s], 'paused', False):
                continue
            clean.append(s)
        except:
            continue
    if len(clean) < 50:
        log.warn('[close] only %d valid' % len(clean))
        return
    log.info('[close] pool=%d valid=%d' % (len(stocks), len(clean)))
    f7 = compute_F7(clean)
    nz = int((abs(f7) > 0.01).sum())
    log.info('[close] F7 done nonzero=%d' % nz)
    f15 = compute_F15(clean, current_dt)
    nz2 = int((abs(f15) > 0.01).sum())
    log.info('[close] F15 done nonzero=%d' % nz2)
    df = pd.DataFrame({'F7': f7, 'F15': f15}).dropna()
    df['resonance'] = (df['F7'] > 0) & (df['F15'] > 0)
    df['score'] = df['F7'] + df['F15']
    df.loc[~df['resonance'], 'score'] = -999
    res_cnt = int(df['resonance'].sum())
    candidates = df[df['score'] > -500].sort_values('score', ascending=False)
    n_pick = min(g.resonance_count, len(candidates))
    if n_pick > 0:
        g.current_picks = list(candidates.index[:n_pick])
        log.info('[close] resonance=%d/%d picks=%d' % (res_cnt, len(df), n_pick))
        for i, stk in enumerate(g.current_picks[:5], 1):
            row = candidates.loc[stk]
            log.info('  top%d: %s F7=%.2f F15=%.2f score=%.2f' % (i, stk, row['F7'], row['F15'], row['score']))
    else:
        g.current_picks = []
        log.info('[close] no resonance (%d/%d)' % (res_cnt, len(df)))
    g.lhb_signals = get_lhb_signals(current_dt)
    log.info('[close] lhb=%d' % len(g.lhb_signals))
    g.pending_rebalance = True
    log.info('[close] pending_rebalance=True')


def morning_open(context):
    current_dt = context.current_dt
    log.info('=== [open] %s ===' % current_dt.date())
    if not g.pending_rebalance:
        try_lhb_buy(context)
        return
    log.info('[open] rebalance day picks=%d' % len(g.current_picks))
    positions = context.portfolio.positions
    pos_list = [s for s in positions if positions[s].total_amount > 0]
    if pos_list:
        for stock in pos_list:
            order_target(stock, 0)
        log.info('[open] sold %d: %s' % (len(pos_list), str(pos_list[:3])))
    else:
        log.info('[open] no positions to sell')
    cash = context.portfolio.available_cash
    total = context.portfolio.total_value
    log.info('[open] total=%.0f cash=%.0f' % (total, cash))
    if not g.current_picks:
        log.info('[open] no picks stay cash')
        g.pending_rebalance = False
        try_lhb_buy(context)
        return
    total_capital = total * 0.98
    res_cap = total_capital * g.resonance_alloc
    lhb_cap = total_capital * (1 - g.resonance_alloc)
    res_picks = g.current_picks[:g.resonance_count]
    cash_per = res_cap / max(len(res_picks), 1)
    log.info('[open] res_cap=%.0f lhb_cap=%.0f cash_per=%.0f' % (res_cap, lhb_cap, cash_per))
    current_data = get_current_data()
    bought = []
    for stock in res_picks:
        try:
            price = current_data[stock].close
            if price is None or price <= 0:
                log.info('[open] %s bad price skip' % stock)
                continue
            shares = int(cash_per / (price * 100)) * 100
            if shares < 100:
                shares = 100
            order(stock, shares)
            g.entry_dates[stock] = current_dt
            bought.append(stock)
            log.info('[open] buy %s: %dshares@%.2f=%.0f' % (stock, shares, price, shares * price))
        except Exception as e:
            log.warn('[open] %s error: %s' % (stock, str(e)))
    log.info('[open] bought %d/%d' % (len(bought), len(res_picks)))
    g.pending_rebalance = False
    try_lhb_buy(context, budget=lhb_cap)


def try_lhb_buy(context, budget=None):
    if not g.use_lhb or not g.lhb_signals:
        return
    current_dt = context.current_dt
    current_data = get_current_data()
    if budget is None or budget <= 0:
        budget = context.portfolio.available_cash * 0.5
    log.info('[LHB] budget=%.0f signals=%d' % (budget, len(g.lhb_signals)))
    buy_list = []
    for sig in g.lhb_signals:
        stock = sig['stock']
        if stock is None:
            continue
        p = context.portfolio.positions.get(stock, None)
        if p is not None and p.total_amount > 0:
            log.info('[LHB] %s already held' % stock)
            continue
        try:
            if stock in current_data:
                day_open = getattr(current_data[stock], 'day_open', 0)
                prev_close = getattr(current_data[stock], 'close', 0)
                if prev_close and prev_close > 0:
                    gap = day_open / prev_close - 1
                    if gap > g.lhb_max_gap_up:
                        log.info('[LHB] %s gap=%.1f%% skip' % (stock, gap * 100))
                        continue
                    else:
                        log.info('[LHB] %s gap=%.1f%% OK' % (stock, gap * 100))
        except:
            pass
        buy_list.append(stock)
    if not buy_list:
        log.info('[LHB] nothing to buy')
        return
    cash_per = budget / len(buy_list)
    for stock in buy_list:
        try:
            price = getattr(current_data[stock], 'close', 10)
            if price is None or price <= 0:
                continue
            shares = max(int(cash_per / (price * 100)) * 100, 100)
            order(stock, shares)
            g.entry_dates[stock] = current_dt
            log.info('[LHB] buy %s: %dshares@%.2f=%.0f' % (stock, shares, price, shares * price))
        except Exception as e:
            log.warn('[LHB] %s error: %s' % (stock, str(e)))


def daily_stop_loss(context, data):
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
            log.info('[SL] %s cost=%.2f price=%.2f pnl=%.1f%%' % (stock, pos.avg_cost, price, pnl * 100))
        elif g.take_profit_pct and pnl > g.take_profit_pct:
            order_target(stock, 0)
            log.info('[TP] %s cost=%.2f price=%.2f pnl=%.1f%%' % (stock, pos.avg_cost, price, pnl * 100))


def check_holding_expiry(context):
    current_dt = context.current_dt
    if not g.entry_dates:
        return
    to_sell = []
    for stock, entry_dt in list(g.entry_dates.items()):
        if stock not in context.portfolio.positions:
            continue
        if context.portfolio.positions[stock].total_amount == 0:
            continue
        trade_days = get_trade_days(entry_dt, current_dt)
        days_held = len(trade_days) - 1 if len(trade_days) > 1 else 0
        if days_held >= g.holding_days:
            to_sell.append(stock)
    if to_sell:
        for stock in to_sell:
            order_target(stock, 0)
            g.entry_dates.pop(stock, None)
        log.info('[expiry] %s: sold %d after %dd' % (current_dt.date(), len(to_sell), g.holding_days))


def get_money_flow(stock_list, start_date, end_date, fields=None):
    if not _HAS_JQDAT:
        return None
    try:
        return _jq_mf(stock_list, start_date=start_date, end_date=end_date, fields=fields)
    except Exception as e:
        log.warn('[mf] ' + str(e))
        return None


def get_billboard_list(end_date, count=3):
    if not _HAS_JQDAT:
        return None
    try:
        return _jq_bl(None, end_date=end_date, count=count)
    except Exception as e:
        log.warn('[billboard] ' + str(e))
        return None


def get_trade_days(start_date, end_date):
    if _HAS_JQDAT:
        try:
            return _jq_td(start_date=start_date, end_date=end_date)
        except:
            pass
    # fallback: approximate (includes weekends/holidays — JoinQuant recommended)
    delta = end_date - start_date
    return [start_date + datetime.timedelta(days=i) for i in range(delta.days + 1)]
