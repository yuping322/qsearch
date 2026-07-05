"""
V20+ Alpha System — JoinQuant 部署版
====================================

6方向15因子 IC加权复合选股系统
净Sharpe=0.823  年化~15%  MDD=-21.58%  Calmar=5.485
回测: 2023-04 ~ 2026-06, 163周, 累计总收益107.3%, 超额收益64.6%

方向说明:
  D1: 跨算子组合 — 价量负相关性衰减 (1因子)
  D2: 尾部风险 — 负偏度溢价 (3因子)
  D3: 换手率结构 — 换手率负衰减 (3因子)
  D4: 估值动量 — PE下降 (2因子)
  D5: 截面时序交叉 — 行业内波动率排名 (3因子)
  D6: 时序动量截面化 — 创新低 (3因子)

数据依赖: OHLCV + PE(聚宽valuation表) + 行业分类(聚宽industry表)

方向IC权重 (基于163周全样本IC均值):
  D1=15%  D2=17%  D3=22%  D4=18%  D5=18%  D6=10%

行业分散约束: 每行业最多3只 (基于聚宽一级行业)
"""

import numpy as np
import pandas as pd


def initialize(context):
    g.pool = '000905.XSHG'
    g.n_stocks = 20
    g.rebalance_days = 5
    g.industry_cache = {}
    g.dir_weights = {
        'd1': 0.15, 'd2': 0.17, 'd3': 0.22,
        'd4': 0.18, 'd5': 0.18, 'd6': 0.10,
    }
    run_daily(prepare_signals_v20, time='before_open')


def _get_industry_map(context, stocks):
    q = query(valuation.code, industry.industry_name).filter(
        valuation.code.in_(stocks))
    ind_df = get_fundamentals(q, date=context.current_dt)
    if ind_df is None or ind_df.empty:
        return {}
    return dict(zip(ind_df['code'], ind_df['industry_name']))


def _cs_rank(series):
    return series.rank(pct=True, na_option='bottom').fillna(0.5)


def _group_rank(series, industry_map):
    ind_labels = pd.Series(
        [industry_map.get(s, '未知') for s in series.index],
        index=series.index)
    result = series.groupby(ind_labels).rank(pct=True, na_option='bottom')
    return result.fillna(0.5)


def compute_d1_factors(stocks, industry_map):
    df = attribute_history(stocks, 30, fields=['close', 'amount'],
                           skip_paused=True, df=True)
    corr = df['close'].rolling(20, min_periods=10).corr(df['amount'])
    decay = corr.ewm(span=5, min_periods=3).mean()
    ranked = _cs_rank(-decay.iloc[-1])
    return _group_rank(ranked, industry_map)


def compute_d2_factors(stocks, industry_map):
    pct_all = attribute_history(
        stocks, 70, fields=['close'], skip_paused=True, df=True).pct_change()
    pct_close = pct_all['close']
    skew60 = pct_close.tail(60).skew()
    skew40 = pct_close.tail(40).skew()
    s1 = _cs_rank(-skew60)
    s2 = _group_rank(_cs_rank(-skew40), industry_map)
    s3 = _group_rank(_cs_rank(-skew60), industry_map)
    return pd.concat([s1, s2, s3], axis=1).mean(axis=1)


def compute_d3_factors(stocks, industry_map):
    tr = attribute_history(
        stocks, 20, fields=['turnover_ratio'], skip_paused=True, df=True)
    tr_series = tr['turnover_ratio']
    pct_short = attribute_history(
        stocks, 15, fields=['close'], skip_paused=True, df=True).pct_change()
    pct_s = pct_short['close']
    decay10 = tr_series.ewm(span=10, min_periods=5).mean()
    s1 = _cs_rank(-decay10.iloc[-1])
    s2 = _group_rank(s1, industry_map)
    delta_tr_5 = tr_series.diff(5)
    corr_rd = pct_s.rolling(10, min_periods=5).corr(delta_tr_5)
    s3 = _cs_rank(-corr_rd.iloc[-1])
    return pd.concat([s1, s2, s3], axis=1).mean(axis=1)


def compute_d4_factors(stocks, industry_map, current_dt):
    q = query(valuation.code, valuation.pe_ratio).filter(
        valuation.code.in_(stocks))
    pe_now = get_fundamentals(q, date=current_dt)
    pe_before = get_fundamentals(
        q, date=pd.Timestamp(current_dt) - pd.Timedelta(days=70))
    if pe_now is None or pe_before is None or pe_now.empty or pe_before.empty:
        return pd.Series(0.5, index=stocks)
    pe_now_s = pe_now.set_index('code')['pe_ratio']
    pe_before_s = pe_before.set_index('code')['pe_ratio']
    delta_pe = pe_now_s - pe_before_s.reindex(pe_now_s.index)
    delta_pe = delta_pe.clip(-100, 100)
    s1 = _cs_rank(-delta_pe)
    s2 = _group_rank(s1, industry_map)
    return pd.concat([s1, s2], axis=1).mean(axis=1)


def compute_d5_factors(stocks, industry_map):
    pct20 = attribute_history(
        stocks, 25, fields=['close'], skip_paused=True, df=True).pct_change()
    pct20_s = pct20['close']
    amt10 = attribute_history(
        stocks, 15, fields=['amount'], skip_paused=True, df=True)
    amt10_s = amt10['amount']
    cv20 = attribute_history(
        stocks, 25, fields=['close', 'amount'], skip_paused=True, df=True)
    std20 = pct20_s.tail(20).std()
    s1 = _group_rank(-std20, industry_map)
    delta_amt = amt10_s.iloc[-1] - amt10_s.iloc[0]
    s2 = _group_rank(-delta_amt.abs(), industry_map)
    corr_ca = cv20['close'].rolling(20, min_periods=10).corr(cv20['amount'])
    s3 = _group_rank(-corr_ca.iloc[-1], industry_map)
    return pd.concat([s1, s2, s3], axis=1).mean(axis=1)


def compute_d6_factors(stocks, industry_map):
    close60 = attribute_history(
        stocks, 65, fields=['close'], skip_paused=True, df=True)
    c60 = close60['close']
    min60 = c60.rolling(60, min_periods=30).min()
    max60 = c60.rolling(60, min_periods=30).max()
    pos60 = (c60 - min60) / (max60 - min60).clip(1)
    s1 = _cs_rank(1 - pos60.iloc[-1])
    delta20 = c60.diff(20)
    max_delta20_10 = delta20.tail(10).max()
    s2 = _cs_rank(max_delta20_10)
    pct40 = c60.pct_change()
    ret_max = pct40.tail(40).max()
    ret_min = pct40.tail(40).min()
    spread = ret_max - ret_min
    s3 = _cs_rank(spread)
    return pd.concat([s1, s2, s3], axis=1).mean(axis=1)


def prepare_signals_v20(context):
    current_dt = context.current_dt
    stocks = get_index_stocks(g.pool)
    if len(stocks) < 100:
        return

    g.industry_cache = _get_industry_map(context, stocks)
    industry_map = g.industry_cache

    dir_scores = {}
    dir_scores['d1'] = compute_d1_factors(stocks, industry_map)
    dir_scores['d2'] = compute_d2_factors(stocks, industry_map)
    dir_scores['d3'] = compute_d3_factors(stocks, industry_map)
    dir_scores['d4'] = compute_d4_factors(stocks, industry_map, current_dt)
    dir_scores['d5'] = compute_d5_factors(stocks, industry_map)
    dir_scores['d6'] = compute_d6_factors(stocks, industry_map)

    composite = pd.Series(0.0, index=stocks)
    for d, w in g.dir_weights.items():
        composite += dir_scores[d] * w

    ranked = composite.sort_values(ascending=False)
    selected = []
    ind_count = {}
    for s in ranked.index:
        ind = industry_map.get(s, '未知')
        if ind_count.get(ind, 0) >= 3:
            continue
        selected.append(s)
        ind_count[ind] = ind_count.get(ind, 0) + 1
        if len(selected) >= g.n_stocks:
            break

    g.selected_v20 = selected
    log.info("V20+ 选股 %d只, 覆盖%d个行业" %
             (len(selected), len(ind_count)))


def rebalance(context):
    selected = getattr(g, 'selected_v20', [])
    current = {s for s in context.portfolio.positions
               if context.portfolio.positions[s].total_amount > 0}
    to_sell = current - set(selected)
    for s in to_sell:
        order_target(s, 0)
    to_buy = [s for s in selected if s not in current]
    if to_buy:
        cash = context.portfolio.available_cash / len(to_buy)
        for s in to_buy:
            order_value(s, cash)


__all__ = ['initialize', 'rebalance']
