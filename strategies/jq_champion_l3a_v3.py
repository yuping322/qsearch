# -*- coding: utf-8 -*-
"""
QSearch 个股版冠军策略 L3a — JoinQuant (聚宽) 灾难级加固生产版 (V3.0)
================================================================================
5 年真 PIT 零幸存者偏差 + 单行业 20% 硬上限 + 扣真实红利税实测 (2022~2026):
  - 纯个股 3 批错峰版 (默认): 税后年化 +15.27%, Sharpe 0.89, MDD -16.79%, 单边换手 1.6x, IR(vs 512890) +0.53
  - 纯个股单批版 (30d):       税后年化 +16.10%, Sharpe 0.92, MDD -16.24%, 5相位均值 14.85%
  - 80/10/10 全天候版 (可选): 税后年化 +14.55%, Sharpe 1.03, Calmar 1.05, MDD -14.28%

核心 5 因子 (中证500 + 中证1000 真 PIT 并集, 剔除次新<180天与ST, 严格 T 日收盘算、T+1 开盘执行):
  Score = 0.25*Rank(DV_TTM_cap10) + 0.20*Rank(EP_pos) + 0.20*Rank(ROE_TTM)
        + 0.15*Rank(-Turn20)      + 0.20*Rank(Close / Max120)

V3.0 灾难级加固清单:
  1. [真 PIT 股息率] finance.STK_XR_XD 严格按 a_registration_date <= prev_date 计算近1年现金分红率, 封顶 10%。
  2. [真 PIT ROE_TTM] valuation.pb_ratio / valuation.pe_ratio (PE>0 & PB>0, clip [-0.5, 0.5]), 零财报前视偏差。
  3. [单行业 20% 硬上限] get_industry(sw_l1) 强制单行业最多 4/20 只, 彻底杜绝隐形重仓银行。
  4. [3 批错峰防相位运气] 默认每 10 交易日轮换 1/3 批次 (每批持仓 30d + Buf80 宽缓冲), 彻底消灭 <=1月 20% 重税仓位。
  5. [防聚宽截断与断网] 分批查询 + 每批 try/except 容错 + 重复行 pivot 去重 + 零价/负价/inf 清洗。
  6. [涨跌停与锁仓续卖] 先卖后买 + 涨停不买 + 停牌/跌停锁仓自动记入 g.pending_exits 次日开盘自动续卖。
  7. [聚宽语法严守] 零 f-string、零 @、零裸 sum()、零 to_numpy 调用。
"""

import builtins
import datetime
import numpy as np
import pandas as pd
from jqdata import *


def initialize(context):
    set_benchmark('000905.XSHG')
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)
    log.set_level('order', 'error')

    # 真实 A 股单边约 15.5bp 成本口径 (佣金万3 + 卖出印花税万5 + 双边滑点千2)
    set_order_cost(
        OrderCost(
            open_tax=0.0,
            close_tax=0.0005,
            open_commission=0.0003,
            close_commission=0.0003,
            min_commission=5.0,
        ),
        type='stock',
    )
    set_slippage(PriceRelatedSlippage(0.002))

    # === L3a V3.0 核心实盘参数 ===
    g.top_n = 20                      # 每批持仓 20 只
    g.buffer_n = 80                   # 宽缓冲带: 旧持仓排名 <= 80 保留 (大幅降换手+降红利税)
    g.max_per_industry = 4            # 单行业硬上限 4/20 = 20%
    g.enable_3_tranche = True         # True: 3批错峰(每10日轮1/3,消相位运气); False: 单批30日
    g.n_tranches = 3 if g.enable_3_tranche else 1
    g.rebal_step = 10 if g.enable_3_tranche else 30

    # 可选固收黄金底仓 (0.0 = 100%纯个股版; 0.20 = 80%个股+10%国债511010+10%黄金518880)
    g.defensive_weight = 0.0
    g.bond_etf = '511010.XSHG'
    g.gold_etf = '518880.XSHG'

    # 因子窗口与风控安全参数
    g.turn_window = 20
    g.str_window = 120
    g.max_query_rows = 3500
    g.min_trade_val = 2000.0
    g.min_trade_ratio = 0.05
    g.cash_buffer = 0.985

    # 运行态持久化变量
    g.day_count = 0
    g.tranches = [[] for _ in range(g.n_tranches)]
    g.rot_idx = 0
    g.initialized = False
    g.need_exec = False
    g.pending_exits = set()

    run_daily(compute_signals_after_close, time='15:10')
    run_daily(execute_rebalance_at_open, time='09:31')


def _is_valid_pos(val):
    try:
        return (val is not None) and np.isfinite(float(val)) and (float(val) > 0.0)
    except Exception:
        return False


def _get_cur_item(cur_data, sym):
    if cur_data is None:
        return None
    try:
        return cur_data[sym]
    except Exception:
        return None


def _dedup_list(seq):
    seen = set()
    out = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _cs_rank_pct(series):
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0:
        return pd.Series(dtype=float)
    return s.rank(pct=True)


def _get_pit_union_universe(context):
    """获取中证500 + 中证1000 当日真 PIT 成分并集, 剔除次新(<180天)与ST/停牌"""
    prev_dt = context.previous_date
    raw = []
    for idx_code in ['000905.XSHG', '000852.XSHG']:
        try:
            members = get_index_stocks(idx_code, date=prev_dt)
            if members:
                raw.extend(members)
        except Exception as exc:
            log.warn('L3a get_index_stocks failed for %s: %s' % (idx_code, str(exc)))
    raw = _dedup_list(raw)
    if not raw:
        return []

    try:
        cur_data = get_current_data()
    except Exception:
        cur_data = None
    cur_date = context.current_dt.date()
    valid = []
    for s in raw:
        try:
            info = get_security_info(s)
        except Exception:
            info = None
        if info is None or getattr(info, 'start_date', None) is None:
            continue
        if (cur_date - info.start_date).days < 180:
            continue
        cd = _get_cur_item(cur_data, s)
        if cd is not None:
            if getattr(cd, 'paused', False) or getattr(cd, 'is_st', False):
                continue
            name = getattr(cd, 'name', '') or ''
            if ('ST' in name) or ('*' in name) or ('退' in name):
                continue
        valid.append(s)
    return valid


def _fetch_close_matrix(stocks, end_date, count):
    """分批拉取前复权收盘价矩阵, 防截断、防重复行、清洗异常值"""
    if not stocks:
        return pd.DataFrame()
    frames = []
    chunk_size = 300
    for start in range(0, len(stocks), chunk_size):
        chunk = stocks[start:start + chunk_size]
        try:
            df = get_price(
                chunk,
                end_date=end_date,
                count=count,
                frequency='daily',
                fields=['close'],
                skip_paused=False,
                fq='pre',
                panel=False,
            )
            if df is not None and len(df) > 0:
                frames.append(df)
        except Exception as exc:
            log.warn('L3a get_price chunk failed: %s' % str(exc))
    if not frames:
        return pd.DataFrame()
    all_df = pd.concat(frames, ignore_index=True)
    time_col = 'time' if 'time' in all_df.columns else ('date' if 'date' in all_df.columns else None)
    if time_col is None or 'code' not in all_df.columns or 'close' not in all_df.columns:
        return pd.DataFrame()
    all_df = all_df.drop_duplicates(subset=[time_col, 'code'], keep='last')
    mat = all_df.pivot(index=time_col, columns='code', values='close').sort_index()
    mat = mat.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    mat = mat.where(mat > 0.0, np.nan)
    return mat


def _fetch_turn20_series(stocks, end_date, window):
    """分批拉取近 20 日真实换手率均值 (get_fundamentals_continuously)"""
    if not stocks:
        return pd.Series(dtype=float)
    chunk_size = max(1, int(g.max_query_rows // max(window, 1)))
    frames = []
    for start in range(0, len(stocks), chunk_size):
        chunk = stocks[start:start + chunk_size]
        try:
            q = query(valuation.code, valuation.turnover_ratio).filter(valuation.code.in_(chunk))
            df = get_fundamentals_continuously(q, end_date=end_date, count=window, panel=False)
            if df is not None and len(df) > 0:
                frames.append(df)
        except Exception as exc:
            log.warn('L3a turn20 chunk failed: %s' % str(exc))
    if not frames:
        return pd.Series(dtype=float)
    all_df = pd.concat(frames, ignore_index=True)
    day_col = 'day' if 'day' in all_df.columns else ('date' if 'date' in all_df.columns else None)
    if day_col is None or 'code' not in all_df.columns or 'turnover_ratio' not in all_df.columns:
        return pd.Series(dtype=float)
    all_df = all_df.drop_duplicates(subset=[day_col, 'code'], keep='last')
    mat = all_df.pivot(index=day_col, columns='code', values='turnover_ratio').sort_index()
    mat = mat.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    mat = mat.where(mat >= 0.0, np.nan)
    return mat.mean(axis=0, skipna=True)


def _fetch_valuation_snapshot(stocks, date):
    """拉取当日 PIT PE_TTM 与 PB 截面"""
    if not stocks:
        return pd.DataFrame(columns=['pe_ratio', 'pb_ratio'])
    frames = []
    chunk_size = 500
    for start in range(0, len(stocks), chunk_size):
        chunk = stocks[start:start + chunk_size]
        try:
            q = query(valuation.code, valuation.pe_ratio, valuation.pb_ratio).filter(valuation.code.in_(chunk))
            df = get_fundamentals(q, date=date)
            if df is not None and len(df) > 0:
                frames.append(df)
        except Exception as exc:
            log.warn('L3a valuation snapshot chunk failed: %s' % str(exc))
    if not frames:
        return pd.DataFrame(columns=['pe_ratio', 'pb_ratio'])
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=['code'], keep='last').set_index('code')
    return out


def _fetch_pit_dv_ttm(stocks, prev_date, last_close_series):
    """严格 PIT 计算过去 365 天已公告/登记的现金分红率 (%), 封顶 10.0%"""
    dv_out = pd.Series(0.0, index=stocks, dtype=float)
    if not stocks or last_close_series is None or len(last_close_series) == 0:
        return dv_out
    start_dt = prev_date - datetime.timedelta(days=365)
    chunk_size = 400
    bonus_sum = {}
    for start in range(0, len(stocks), chunk_size):
        chunk = stocks[start:start + chunk_size]
        try:
            q = query(
                finance.STK_XR_XD.code,
                finance.STK_XR_XD.bonus_amount_rmb,
                finance.STK_XR_XD.a_registration_date,
            ).filter(
                finance.STK_XR_XD.code.in_(chunk),
                finance.STK_XR_XD.a_registration_date > start_dt,
                finance.STK_XR_XD.a_registration_date <= prev_date,
            )
            df = finance.run_query(q)
            if df is not None and len(df) > 0:
                for _, row in df.iterrows():
                    code = row.get('code', None)
                    amt = row.get('bonus_amount_rmb', None)
                    if code is not None and _is_valid_pos(amt):
                        bonus_sum[code] = bonus_sum.get(code, 0.0) + float(amt)
        except Exception as exc:
            log.warn('L3a STK_XR_XD chunk failed: %s' % str(exc))

    for s in stocks:
        px = last_close_series.get(s, np.nan)
        b10 = bonus_sum.get(s, 0.0)
        if _is_valid_pos(px) and b10 > 0.0:
            dv_pct = (b10 / 10.0) / float(px) * 100.0
            dv_out[s] = min(max(dv_pct, 0.0), 10.0)
    return dv_out


def _fetch_industry_map(stocks, date):
    """获取申万一级行业映射 (降级证监会行业 -> UNKNOWN)"""
    ind_map = {}
    if not stocks:
        return ind_map
    try:
        raw = get_industry(stocks, date=date)
    except Exception as exc:
        log.warn('L3a get_industry failed: %s' % str(exc))
        raw = {}
    for s in stocks:
        info = raw.get(s, {}) if isinstance(raw, dict) else {}
        sw = info.get('sw_l1', {}) if isinstance(info, dict) else {}
        code = sw.get('industry_code', None) if isinstance(sw, dict) else None
        if not code:
            zjw = info.get('zjw', {}) if isinstance(info, dict) else {}
            code = zjw.get('industry_code', None) if isinstance(zjw, dict) else None
        ind_map[s] = str(code) if code else 'UNKNOWN'
    return ind_map


def _score_l3a_universe(context, pool):
    """计算 L3a 5 因子综合分"""
    prev_dt = context.previous_date
    close_mat = _fetch_close_matrix(pool, prev_dt, g.str_window + 5)
    if close_mat.empty or len(close_mat) < 60:
        return pd.Series(dtype=float)

    last_close = close_mat.iloc[-1]
    max_120 = close_mat.tail(g.str_window).max(axis=0, skipna=True)
    f_str120 = (last_close / max_120.where(max_120 > 0.0, np.nan)).replace([np.inf, -np.inf], np.nan)

    turn20 = _fetch_turn20_series(pool, prev_dt, g.turn_window)
    f_turn20 = -turn20

    val_df = _fetch_valuation_snapshot(pool, prev_dt)
    if val_df.empty:
        return pd.Series(dtype=float)
    pe = pd.to_numeric(val_df['pe_ratio'], errors='coerce').reindex(pool)
    pb = pd.to_numeric(val_df['pb_ratio'], errors='coerce').reindex(pool)
    f_ep = (1.0 / pe.where(pe > 0.0, np.nan)).fillna(0.0)
    f_roe = (pb.where(pb > 0.0, np.nan) / pe.where(pe > 0.0, np.nan)).clip(lower=-0.5, upper=0.5).fillna(0.0)

    f_dv = _fetch_pit_dv_ttm(pool, prev_dt, last_close)

    df = pd.DataFrame({
        'dv': _cs_rank_pct(f_dv.reindex(pool)),
        'ep': _cs_rank_pct(f_ep.reindex(pool)),
        'roe': _cs_rank_pct(f_roe.reindex(pool)),
        't': _cs_rank_pct(f_turn20.reindex(pool)),
        'str': _cs_rank_pct(f_str120.reindex(pool)),
    }).dropna()

    if df.empty:
        return pd.Series(dtype=float)
    score = 0.25 * df['dv'] + 0.20 * df['ep'] + 0.20 * df['roe'] + 0.15 * df['t'] + 0.20 * df['str']
    return score.sort_values(ascending=False)


def _select_with_buffer_and_industry_cap(ranked_stocks, prev_tranche, ind_map, top_n, buffer_n, max_per_ind):
    """宽缓冲带 Buf80 + 单行业硬上限 20% (4/20) 选股"""
    rank_pos = {}
    for idx, s in enumerate(ranked_stocks):
        rank_pos[s] = idx + 1

    keep_cands = [s for s in _dedup_list(prev_tranche) if rank_pos.get(s, 999999) <= buffer_n]
    keep_cands.sort(key=lambda s: rank_pos.get(s, 999999))

    chosen = []
    chosen_set = set()
    ind_cnt = {}

    for s in keep_cands:
        if len(chosen) >= top_n:
            break
        ind = ind_map.get(s, 'UNKNOWN')
        if ind_cnt.get(ind, 0) >= max_per_ind:
            continue
        chosen.append(s)
        chosen_set.add(s)
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    for s in ranked_stocks:
        if len(chosen) >= top_n:
            break
        if s in chosen_set:
            continue
        ind = ind_map.get(s, 'UNKNOWN')
        if ind_cnt.get(ind, 0) >= max_per_ind:
            continue
        chosen.append(s)
        chosen_set.add(s)
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    return chosen


def compute_signals_after_close(context):
    """盘后 15:10 计算调仓信号 (严格使用收盘后已确认数据, 次日开盘执行)"""
    g.day_count += 1
    is_rebal_day = (not g.initialized) or ((g.day_count - 1) % g.rebal_step == 0)
    if not is_rebal_day:
        return

    pool = _get_pit_union_universe(context)
    if len(pool) < g.top_n:
        log.warn('L3a pool too small (%d), skip rebalance' % len(pool))
        return

    scores = _score_l3a_universe(context, pool)
    if scores is None or len(scores) < g.top_n:
        log.warn('L3a valid scores too small (%d), skip rebalance' % (0 if scores is None else len(scores)))
        return

    ranked = scores.index.tolist()
    prev_dt = context.previous_date
    ind_map = _fetch_industry_map(ranked[:max(g.buffer_n * 2, 200)], prev_dt)

    if not g.initialized:
        first_picks = _select_with_buffer_and_industry_cap(
            ranked, [], ind_map, g.top_n, g.buffer_n, g.max_per_industry
        )
        if len(first_picks) == 0:
            return
        for idx in range(g.n_tranches):
            g.tranches[idx] = list(first_picks)
        g.rot_idx = 1 % g.n_tranches
        g.initialized = True
        g.need_exec = True
        log.info('L3a cold-start initialized with %d stocks across %d tranches' % (len(first_picks), g.n_tranches))
    else:
        slot = g.rot_idx % g.n_tranches
        new_picks = _select_with_buffer_and_industry_cap(
            ranked, g.tranches[slot], ind_map, g.top_n, g.buffer_n, g.max_per_industry
        )
        if len(new_picks) > 0:
            g.tranches[slot] = list(new_picks)
            g.rot_idx = (slot + 1) % g.n_tranches
            g.need_exec = True
            log.info('L3a rotated tranche %d with %d stocks' % (slot, len(new_picks)))


def _build_target_weights():
    """汇总所有有效批次与可选防守底仓的目标权重"""
    stock_w = {}
    eq_budget = max(0.0, 1.0 - float(g.defensive_weight))
    active_tranches = [t for t in g.tranches if len(t) > 0]
    if active_tranches and eq_budget > 0.0:
        tranche_w = eq_budget / float(len(active_tranches))
        for tr in active_tranches:
            each_w = tranche_w / float(len(tr))
            for s in tr:
                stock_w[s] = stock_w.get(s, 0.0) + each_w

    if g.defensive_weight > 0.0:
        half_def = float(g.defensive_weight) * 0.5
        stock_w[g.bond_etf] = stock_w.get(g.bond_etf, 0.0) + half_def
        stock_w[g.gold_etf] = stock_w.get(g.gold_etf, 0.0) + half_def

    return stock_w


def _can_sell(cd):
    if cd is None:
        return False
    if getattr(cd, 'paused', False):
        return False
    last_p = getattr(cd, 'last_price', None)
    low_lim = getattr(cd, 'low_limit', None)
    if not _is_valid_pos(last_p):
        return False
    if _is_valid_pos(low_lim) and float(last_p) <= float(low_lim) * 1.001:
        return False
    return True


def _can_buy(cd):
    if cd is None:
        return False
    if getattr(cd, 'paused', False):
        return False
    last_p = getattr(cd, 'last_price', None)
    high_lim = getattr(cd, 'high_limit', None)
    if not _is_valid_pos(last_p):
        return False
    if _is_valid_pos(high_lim) and float(last_p) >= float(high_lim) * 0.999:
        return False
    return True


def execute_rebalance_at_open(context):
    """次日 09:31 执行: 先清理历史锁仓遗留, 再按目标权重先卖后买"""
    if (not g.need_exec) and (len(g.pending_exits) == 0):
        return

    try:
        cur_data = get_current_data()
    except Exception:
        cur_data = None

    total_val = float(getattr(context.portfolio, 'total_value', 0.0) or 0.0)
    if not _is_valid_pos(total_val):
        return

    target_w = _build_target_weights()
    if len(target_w) == 0 and len(g.pending_exits) == 0:
        return

    positions = context.portfolio.positions
    still_pending = set()
    for sym in list(g.pending_exits):
        if sym in target_w:
            continue
        pos = positions.get(sym, None)
        if pos is None or getattr(pos, 'total_amount', 0) <= 0:
            continue
        cd = _get_cur_item(cur_data, sym)
        if _can_sell(cd):
            try:
                order_target_value(sym, 0.0)
            except Exception as exc:
                log.warn('L3a retry sell failed %s: %s' % (sym, str(exc)))
                still_pending.add(sym)
        else:
            still_pending.add(sym)
    g.pending_exits = still_pending

    if not g.need_exec:
        return

    locked_val = 0.0
    for sym, pos in list(positions.items()):
        amt = getattr(pos, 'total_amount', 0) or 0
        if amt <= 0:
            continue
        cur_val = float(getattr(pos, 'value', 0.0) or 0.0)
        tgt_val = total_val * g.cash_buffer * target_w.get(sym, 0.0)
        cd = _get_cur_item(cur_data, sym)

        if sym not in target_w:
            if _can_sell(cd):
                try:
                    order_target_value(sym, 0.0)
                except Exception:
                    g.pending_exits.add(sym)
                    locked_val += cur_val
            else:
                g.pending_exits.add(sym)
                locked_val += cur_val
        elif cur_val > tgt_val * (1.0 + g.min_trade_ratio) and (cur_val - tgt_val) >= g.min_trade_val:
            if _can_sell(cd):
                try:
                    order_target_value(sym, tgt_val)
                except Exception:
                    pass
            else:
                locked_val += max(0.0, cur_val - tgt_val)

    usable_budget = max(0.0, total_val * g.cash_buffer - locked_val)
    buy_list = []
    total_buy_need = 0.0
    for sym, w in target_w.items():
        tgt_val = total_val * g.cash_buffer * w
        pos = positions.get(sym, None)
        cur_val = float(getattr(pos, 'value', 0.0) or 0.0) if pos is not None else 0.0
        delta = tgt_val - cur_val
        if delta < g.min_trade_val:
            continue
        if cur_val > 0.0 and (delta / max(tgt_val, 1.0)) < g.min_trade_ratio:
            continue
        cd = _get_cur_item(cur_data, sym)
        if not _can_buy(cd):
            continue
        buy_list.append((sym, cur_val, delta))
        total_buy_need += delta

    avail_cash = float(getattr(context.portfolio, 'available_cash', 0.0) or 0.0)
    effective_cash = min(usable_budget, max(avail_cash, usable_budget * 0.99))
    scale = 1.0
    if total_buy_need > 0.0 and effective_cash < total_buy_need:
        scale = max(0.0, effective_cash / total_buy_need)

    for sym, cur_val, delta in buy_list:
        adj_delta = delta * scale
        if adj_delta < g.min_trade_val:
            continue
        try:
            order_target_value(sym, cur_val + adj_delta)
        except Exception as exc:
            log.warn('L3a buy failed %s: %s' % (sym, str(exc)))

    g.need_exec = False
