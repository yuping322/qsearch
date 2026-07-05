from jqdata import get_money_flow as _jq_mf
from jqdata import get_billboard_list as _jq_bl
from jqdata import get_trade_days as _jq_td
import numpy as np
import pandas as pd
import datetime


def initialize(context):
    log.info('[init] ===== STARTING F7+F15+LHB resonance strategy =====')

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

    run_daily(prepare_data, time='after_close')
    run_daily(morning_open, time='open')
    run_daily(daily_stop_loss, time='every_bar')
    run_daily(check_holding_expiry, time='after_close')

    g.current_picks = []
    g.lhb_signals = []
    g.entry_dates = {}
    g.pending_rebalance = False
    g.initialized = True

    log.info('[init] top=%d, hold=%dd, sl=%.0f%%' % (g.resonance_count, g.holding_days, g.stop_loss_pct * -100))
    log.info('[init] mf=%s, lhb=%s, idx=%s' % (g.use_money_flow, g.use_lhb, g.market_index))
    log.info('[init] ===== INIT DONE =====')


def prepare_data(context):
    current_dt = context.current_dt
    log.info('[prepare] ===== START prepare_data: %s =====' % current_dt)
    g.pending_rebalance = False
    g.current_picks = []
    g.lhb_signals = []

    stocks = get_index_stocks(g.market_index)
    log.info('[prepare] index %s stocks: %d' % (g.market_index, len(stocks)))

    if len(stocks) == 0:
        log.warn('[prepare] no stocks from index!')
        return

    # F7 factor: 52-week high proximity zscore
    log.info('[prepare] computing F7 factor...')
    h = attribute_history(stocks, 252, fields=['close', 'high'], skip_paused=True, df=True)
    if h is None or h.empty:
        log.warn('[prepare] attribute_history empty!')
        return
    close = h['close'].iloc[-1]
    high_252 = h['high'].rolling(252, min_periods=100).max().iloc[-1]
    high_252 = high_252.replace(0, np.nan)
    ratio = (close / high_252).fillna(0)
    mu = ratio.mean()
    std = ratio.std()
    F7 = (ratio - mu) / std if std > 1e-8 else pd.Series(0.0, index=stocks)
    F7.index = stocks
    n_pos = int((F7 > 0).sum())
    log.info('[prepare] F7>0: %d/%d (%.1f%%)' % (n_pos, len(stocks), n_pos / len(stocks) * 100))

    # F15 factor: large-order buy ratio zscore
    F15 = pd.Series(0.0, index=stocks)
    if g.use_money_flow:
        log.info('[prepare] computing F15 money flow...')
        start = current_dt - datetime.timedelta(days=10)
        mf = _jq_mf(stocks, start_date=start, end_date=current_dt, fields=['buy_lg_vol', 'sell_lg_vol'])
        if mf is not None and len(mf) > 0:
            if isinstance(mf.index, pd.MultiIndex):
                latest_date = mf.index.get_level_values(1).max()
                mf_latest = mf[mf.index.get_level_values(1) == latest_date]
            else:
                mf_latest = mf.iloc[-len(stocks):] if len(mf) >= len(stocks) else mf
            total = mf_latest['buy_lg_vol'] + mf_latest['sell_lg_vol']
            ratio_mf = np.where(total > 0, mf_latest['buy_lg_vol'] / total, 0.5)
            if isinstance(mf_latest.index, pd.MultiIndex):
                idx = mf_latest.index.get_level_values(0)
            else:
                idx = mf_latest.index
            F15_raw = pd.Series(ratio_mf, index=idx)
            mu_f = F15_raw.mean()
            std_f = F15_raw.std()
            if std_f > 1e-8:
                F15 = (F15_raw - mu_f) / std_f
            F15 = F15.reindex(stocks).fillna(0.0)
            n_pos_f = int((F15 > 0).sum())
            log.info('[prepare] F15>0: %d/%d (%.1f%%)' % (n_pos_f, len(stocks), n_pos_f / len(stocks) * 100))
        else:
            log.warn('[prepare] money flow result empty')

    # Resonance: F7>0 AND F15>0
    resonance_mask = (F7 > 0) & (F15 > 0)
    resonance_stocks = stocks[resonance_mask.values]
    resonance_scores = F7[resonance_mask.values] + F15[resonance_mask.values]

    n_res = len(resonance_stocks)
    log.info('[prepare] resonance F7>0&F15>0: %d stocks' % n_res)

    if n_res == 0:
        log.info('[prepare] no resonance signals, no picks')
        return

    sorted_idx = np.argsort(-resonance_scores.values)
    top_n = min(g.resonance_count, n_res)
    pick_stocks = resonance_stocks[sorted_idx[:top_n]]
    pick_scores = resonance_scores.values[sorted_idx[:top_n]]

    g.current_picks = list(zip(pick_stocks, pick_scores))
    g.pending_rebalance = True
    log.info('[prepare] TOP %d picks:' % len(g.current_picks))
    for i, (s, sc) in enumerate(g.current_picks):
        log.info('[prepare]   %d. %s score=%.2f' % (i+1, s, sc))

    # LHB signals (billboard)
    if g.use_lhb:
        yesterday = current_dt - datetime.timedelta(days=1)
        bbs = _jq_bl(None, end_date=yesterday, count=3)
        if bbs is not None and len(bbs) > 0:
            net_col = [c for c in ['net_amount', 'net_value', 'amount'] if c in bbs.columns]
            code_col = [c for c in ['code', 'stock_code'] if c in bbs.columns]
            if net_col and code_col:
                pos = bbs[bbs[net_col[0]] > 0]
                for _, row in pos.iterrows():
                    stock = row[code_col[0]]
                    if stock not in [s for s, _ in g.current_picks]:
                        g.lhb_signals.append({'stock': stock, 'net_amount': row[net_col[0]]})
                log.info('[prepare] LHB signals: %d' % len(g.lhb_signals))

    log.info('[prepare] ===== DONE: %d picks, %d lhb =====' % (len(g.current_picks), len(g.lhb_signals)))


def morning_open(context):
    current_dt = context.current_dt
    log.info('[morning] ===== START: %s =====' % current_dt)

    cash = context.portfolio.available_cash
    positions = context.portfolio.positions
    current_data = get_current_data()
    log.info('[morning] cash=%.0f, n_positions=%d' % (cash, len(positions)))

    if not g.pending_rebalance and not g.lhb_signals:
        log.info('[morning] no signals')
        return

    # Sell all existing if rebalancing
    if g.pending_rebalance:
        for stock in list(positions.keys()):
            if positions[stock].total_amount > 0:
                order_target(stock, 0)
                log.info('[morning] sold %s' % stock)

    # Re-check cash after sells
    cash = context.portfolio.available_cash
    log.info('[morning] cash after sell=%.0f' % cash)

    # Buy resonance picks
    if g.pending_rebalance and g.current_picks:
        n = len(g.current_picks)
        per = cash * g.resonance_alloc / n
        log.info('[morning] buying %d resonance picks, per=%.0f' % (n, per))
        for stock, score in g.current_picks:
            try:
                price = getattr(current_data[stock], 'close', 0) or getattr(current_data[stock], 'day_open', 10)
                if price <= 0:
                    price = 10
                shares = max(int(per / (price * 100)) * 100, 100)
                if shares > 0:
                    order(stock, shares)
                    g.entry_dates[stock] = current_dt
                    log.info('[morning] BUY %s: %d@%.2f=%.0f' % (stock, shares, price, shares * price))
                else:
                    log.info('[morning] %s: shares=0 (per=%.0f price=%.2f)' % (stock, per, price))
            except Exception as e:
                log.warn('[morning] %s error: %s' % (stock, str(e)))
        g.pending_rebalance = False

    # LHB buys
    if g.lhb_signals:
        cash = context.portfolio.available_cash
        budget = max(cash * 0.3, 10000)
        budget = min(budget, cash * 0.5)
        log.info('[morning] LHB budget=%.0f, signals=%d' % (budget, len(g.lhb_signals)))
        buy_list = []
        for sig in g.lhb_signals:
            stock = sig['stock']
            if stock in g.entry_dates:
                log.info('[morning] lhb %s already held via resonance' % stock)
                continue
            p = positions.get(stock, None)
            if p and p.total_amount > 0:
                log.info('[morning] lhb %s already held' % stock)
                continue
            try:
                if stock in current_data:
                    do = getattr(current_data[stock], 'day_open', 0)
                    pc = getattr(current_data[stock], 'close', 0)
                    if pc and pc > 0:
                        gap = do / pc - 1
                        if gap > g.lhb_max_gap_up:
                            log.info('[morning] lhb %s gap=%.1f%% skip' % (stock, gap * 100))
                            continue
            except:
                pass
            buy_list.append(stock)
        if buy_list:
            per = budget / len(buy_list)
            for stock in buy_list:
                try:
                    price = getattr(current_data[stock], 'close', 10) or 10
                    shares = max(int(per / (price * 100)) * 100, 100)
                    if shares > 0:
                        order(stock, shares)
                        g.entry_dates[stock] = current_dt
                        log.info('[morning] LHB BUY %s: %d@%.2f=%.0f' % (stock, shares, price, shares * price))
                except Exception as e:
                    log.warn('[morning] lhb %s error: %s' % (stock, str(e)))
        g.lhb_signals = []

    log.info('[morning] ===== DONE =====')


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
            log.info('[SL] %s pnl=%.1f%% STOP' % (stock, pnl * 100))
        elif g.take_profit_pct and pnl > g.take_profit_pct:
            order_target(stock, 0)
            log.info('[TP] %s pnl=%.1f%% TAKE' % (stock, pnl * 100))


def check_holding_expiry(context):
    current_dt = context.current_dt
    if not g.entry_dates:
        return
    to_sell = []
    for stock, entry_dt in list(g.entry_dates.items()):
        pos = context.portfolio.positions.get(stock, None)
        if pos is None or pos.total_amount == 0:
            continue
        trade_days = get_trade_days(entry_dt, current_dt)
        days_held = len(trade_days) - 1 if len(trade_days) > 1 else 0
        if days_held >= g.holding_days:
            to_sell.append(stock)
    if to_sell:
        for stock in to_sell:
            order_target(stock, 0)
            g.entry_dates.pop(stock, None)
        log.info('[expiry] sold %d after %dd' % (len(to_sell), g.holding_days))


def get_trade_days(start_date, end_date):
    try:
        return _jq_td(start_date=start_date, end_date=end_date)
    except:
        pass
    delta = end_date - start_date
    return [start_date + datetime.timedelta(days=i) for i in range(delta.days + 1)]
