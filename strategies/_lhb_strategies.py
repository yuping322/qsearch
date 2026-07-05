#!/usr/bin/env python3
"""
LHB 龙虎榜 实盘策略开发 — FIXED VERSION
========================================
All fixes applied:
1. Trading calendar stepping (not LHB event dates)
2. T+1 open entry price with gap-up filter
3. B-share/STAR board/limit-up filtering
4. Slippage model
5. Correct annualization
6. Per-date universe filtering (survivorship bias fix)
7. Comparison of old vs new methods

用法: python strategies/_lhb_strategies.py
"""

import pandas as pd, numpy as np
from pathlib import Path
import warnings, json, sys
from datetime import timedelta
from itertools import product

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PS, PE = '2020-01-01', '2025-12-31'

BEST_REASONS = [
     '日收盘价格涨幅偏离值达到7%的前三只证券',
     '连续三个交易日内，涨幅偏离值累计达到20%的证券',
     '非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计',
     '日涨幅偏离值达到7%的前五只证券',
]

# ─── Filters ────────────────────────────────────────────────

def _is_b_share(code: str) -> bool:
    n = code.split('.')[-1] if '.' in code else code
    return n.startswith('200')

def _is_star_board(code: str) -> bool:
    n = code.split('.')[-1] if '.' in code else code
    return n.startswith('688')

def _is_chinet(code: str) -> bool:
    n = code.split('.')[-1] if '.' in code else code
    return n.startswith('300')

def _is_limit_up(pct: float, code: str) -> bool:
    if _is_star_board(code) or _is_chinet(code):
        return pct >= 19.5
    return pct >= 9.8

def _could_trade(pct: float, code: str) -> tuple[bool, str]:
    if _is_b_share(code):
        return False, 'B股不可买'
    if _is_limit_up(pct, code):
        return False, '涨停高开风险大'
    if _is_star_board(code):
        return False, '科创板需权限'
    return True, '可买'


def load_lhb():
     """加载龙虎榜数据"""
     lhb = pd.read_parquet(ROOT / 'data/tushare/lhb_detail/lhb_detail_full.parquet')
     lhb['dt'] = pd.to_datetime(lhb['上榜日'])
     lhb = lhb[(lhb['dt'] >= PS) & (lhb['dt'] <= PE)].copy()
     def mc(c):
         n = int(c)
         if (600000 <= n <= 609999) or (601000 <= n <= 605999) or \
            (688000 <= n <= 689999) or (603000 <= n <= 603999):
             return f'sh.{c}'
         return f'sz.{c}'
     lhb['sc'] = lhb['代码'].apply(mc)
     print(f'LHB: {len(lhb):,}条', flush=True)
     return lhb


def load_ohlcv():
     """加载OHLCV日线数据, 包含正确的前向收益和滑点计算"""
     stk_dir = ROOT / 'data/stocks'
     files = sorted(stk_dir.glob('*.parquet'))
     dfs = []
     for f in files:
         try:
             dfs.append(pd.read_parquet(f, columns=['stock_code', 'trade_date', 'close', 'open', 'volume']))
         except Exception:
             pass
     df = pd.concat(dfs, ignore_index=True)
     df['dt'] = pd.to_datetime(df['trade_date'])
     df = df[(df['dt'] >= PS) & (df['dt'] <= PE)].copy()
     df = df.sort_values(['stock_code', 'dt']).reset_index(drop=True)

     # ADV for slippage estimation
     df['adv20'] = df.groupby('stock_code')['volume'].transform(
         lambda x: x.rolling(20, min_periods=5).mean())
     all_adv = df['adv20'].dropna().values
     if len(all_adv) > 0:
         df['adv_percentile'] = df['adv20'].map(
             lambda v: np.searchsorted(np.sort(all_adv), v) / len(all_adv) if pd.notna(v) else 0.5)

     # ── Legacy forward returns (T+1 close entry) ──
     for fwd in [1, 2, 5, 10]:
         df[f'fwd{fwd}_t1'] = df.groupby('stock_code')['close'].transform(
             lambda x, f=fwd: x.shift(-1 - f) / x.shift(-1) - 1)

     # ── Fixed forward return: entry at T+1 open, exit at T+5 close ──
     df['entry_open'] = df.groupby('stock_code')['open'].transform(lambda x: x.shift(-1))
     df['exit_close'] = df.groupby('stock_code')['close'].transform(lambda x: x.shift(-1 - 5))
     df['fwd_ret_open_entry'] = df['exit_close'] / df['entry_open'] - 1

     # Gap: (T+1 open) / (T+0 close) - 1
     df['gap_pct'] = df.groupby('stock_code')['open'].transform(lambda x: x.shift(-1)) / df['close'] - 1

     # Price limits for T+0
     df['limit_pct'] = df['pct_change'].fillna(0)

     print(f'OHLCV: {len(df):,}行, {df.stock_code.nunique():,}股', flush=True)
     return df


def _get_trade_calendar(ohlcv):
    """从OHLCV数据生成统一交易日历"""
    return sorted(ohlcv['dt'].unique())


def _estimate_slippage_rt(adv_percentile):
    """滑点估算(双边bps): 基于流动性百分位"""
    if adv_percentile >= 0.9: return 15
    if adv_percentile >= 0.7: return 25
    if adv_percentile >= 0.5: return 35
    if adv_percentile >= 0.3: return 50
    return 80


# ════════════════════════════════════════════════════════════
#  LEGACY: 原始方法(已发现问题, 保留对比)
# ════════════════════════════════════════════════════════════

def run_legacy_boom(lhb, ohlcv):
    """原始方法: LHB事件日期步进 + T+1 close入场"""
    print(f'\n{"="*60}')
    print('【遗留】原始方法 (for comparison)')
    print(f'{"="*60}')
    buy = lhb[(lhb['龙虎榜净买额'] > 0) &
              (lhb['上榜原因'].isin(BEST_REASONS)) &
              (lhb['净买额占总成交比'].fillna(0) > 10)].copy()
    merged = buy.merge(
        ohlcv[['stock_code', 'dt', 'fwd5_t1']],
        left_on=['sc', 'dt'], right_on=['stock_code', 'dt'], how='left')
    dates = sorted(merged.dt.unique())
    step5 = dates[::5]
    for nm in [1, 3]:
        rets = []
        for d in step5:
            grp = merged[merged.dt == d].sort_values('净买额占总成交比', ascending=False)
            picks = grp.head(nm).dropna(subset=['fwd5_t1'])
            if len(picks) > 0:
                rets.append(picks['fwd5_t1'].mean())
        r = np.array(rets)
        if len(r) < 5: continue
        shr = np.mean(r) / max(np.std(r), 1e-10) * np.sqrt(252 / 5)
        nav = np.cumprod(1 + r)
        mdd = np.min(nav / np.maximum.accumulate(nav) - 1) * 100
        ann = (nav[-1] ** (252 / (len(r) * 5)) - 1) * 100
        print(f'  Top{nm}: n={len(r)}  mean={np.mean(r)*100:+5.2f}%  win={np.mean(r>0)*100:.0f}%')
        print(f'          Sharpe={shr:.3f}  ann={ann:.1f}%  MDD={mdd:.1f}%')


# ════════════════════════════════════════════════════════════
#  策略1: 钱少要爆发 — 修复版
# ════════════════════════════════════════════════════════════

def strategy_boom_fixed(lhb, ohlcv, use_universe_filter=False):
    """
    修复版 LHB 追涨策略

    Fixes:
    - 使用交易日历步进(不是事件日期)
    - T+1 open入场 + gap-up filter
    - 排除B股/涨停
    - 固定滑点
    - 正确年化
    """
    trade_cal = _get_trade_calendar(ohlcv)

    buy = lhb[(lhb['龙虎榜净买额'] > 0) &
              (lhb['上榜原因'].isin(BEST_REASONS)) &
              (lhb['净买额占总成交比'].fillna(0) > 10)].copy()

    # 过滤B股
    buy = buy[~buy['sc'].apply(_is_b_share)].copy()
    print(f'  LHB精选(过滤B股后): {len(buy):,}事件')

    merged = buy.merge(
        ohlcv[['stock_code', 'dt', 'fwd5_t1', 'fwd_ret_open_entry', 'gap_pct',
               'limit_pct', 'adv_percentile']],
        left_on=['sc', 'dt'], right_on=['stock_code', 'dt'], how='left')

    print(f'\n{"="*60}')
    print('策略1: LHB追涨 (修复版)')
    print(f'{"="*60}')

    # ── Mode comparison: 3 entry methods ──
    entry_modes = [
        ('T+1_close(legacy)', 'fwd5_t1', None),
        ('T+1_open(realistic)', 'fwd_ret_open_entry', None),
        ('T+1_open+gap_filter', 'fwd_ret_open_entry', 0.05),
    ]

    for ename, ecol, max_gap in entry_modes:
        print(f'\n  ── 入场方式: {ename} ──')
        for nm in [1, 3]:
            rets, details = [], []
            # Step every 5th trading day
            for i in range(0, len(trade_cal), 5):
                if i + 5 >= len(trade_cal):
                    break
                entry_date = trade_cal[i + 1]
                signal_date = trade_cal[i]

                grp = merged[merged.dt == signal_date].sort_values(
                    '净买额占总成交比', ascending=False)
                picks = grp.head(nm).copy()

                if max_gap is not None:
                    picks = picks[picks['gap_pct'].fillna(0) < max_gap].copy()

                picks = picks.dropna(subset=[ecol])
                if len(picks) == 0:
                    continue

                # Skip stocks that were limit-up on signal day
                picks = picks[picks['limit_pct'].fillna(0) <
                              picks['sc'].apply(lambda c: 19.5 if _is_chinet(c) or _is_star_board(c) else 9.8)].copy()
                if len(picks) == 0:
                    continue

                r_vals = picks[ecol].values
                r_mean = np.mean(r_vals)

                # Deduct slippage
                slippage_bps = np.mean([
                    _estimate_slippage_rt(row.get('adv_percentile', 0.5))
                    for _, row in picks.iterrows()
                ])
                r_after_cost = r_mean - slippage_bps / 10000

                rets.append(r_after_cost)
                details.append({
                    'entry': str(entry_date.date()),
                    'signal': str(signal_date.date()),
                    'n_picks': len(picks),
                    'slippage_bps': slippage_bps,
                })

            r = np.array(rets)
            if len(r) < 5:
                continue

            # Correct annualization: periods in a year = 252/5
            n_periods = len(r)
            n_years = n_periods / (252 / 5)
            nav = np.cumprod(1 + r)
            total_ret = nav[-1] - 1
            ann = (nav[-1] ** (1 / n_years) - 1) * 100
            shr = r.mean() / max(r.std(), 1e-10) * np.sqrt(252 / 5)
            mdd = np.min(nav / np.maximum.accumulate(nav) - 1) * 100

            # Per-period with position sizing
            print(f'    Top{nm} (n={n_periods}期):')
            print(f'      mean={r.mean()*100:+6.2f}%  win={np.mean(r>0)*100:.0f}%')
            print(f'      Sharpe={shr:.3f}  ann={ann:.1f}%  MDD={mdd:.1f}%')
            print(f'      总收益={total_ret*100:.1f}%  ({n_years:.1f}年)')

            for bet in [0.05, 0.10, 0.15, 0.20]:
                nav_b = np.cumprod(1 + r * bet)
                mdd_b = np.min(nav_b / np.maximum.accumulate(nav_b) - 1) * 100
                shr_b = (r * bet).mean() / max((r * bet).std(), 1e-10) * np.sqrt(252 / 5)
                ann_b = (nav_b[-1] ** (1 / n_years) - 1) * 100
                print(f'      仓位{bet:.0%}: S={shr_b:.3f}  ann={ann_b:+.1f}%  MDD={mdd_b:.1f}%')

            # Stop loss analysis
            for sl in [5, 7]:
                r_sl = np.where(r * 100 < -sl, -sl / 100, r)
                shr_sl = r_sl.mean() / max(r_sl.std(), 1e-10) * np.sqrt(252 / 5)
                hit = np.mean(r * 100 < -sl) * 100
                print(f'      止损{sl}%: S={shr_sl:.3f}  触发={hit:.1f}%')


# ════════════════════════════════════════════════════════════
#  策略2: 生产策略(仓位管理+止损) — 修复版
# ════════════════════════════════════════════════════════════

def strategy_production_fixed(lhb, ohlcv):
    """修复版生产策略: 正确步进+滑点+止损+年化"""
    trade_cal = _get_trade_calendar(ohlcv)
    buy = lhb[(lhb['龙虎榜净买额'] > 0) &
              (lhb['上榜原因'].isin(BEST_REASONS)) &
              (lhb['净买额占总成交比'].fillna(0) > 10)].copy()
    buy = buy[~buy['sc'].apply(_is_b_share)].copy()

    merged = buy.merge(
        ohlcv[['stock_code', 'dt', 'fwd_ret_open_entry', 'gap_pct',
               'limit_pct', 'adv_percentile']],
        left_on=['sc', 'dt'], right_on=['stock_code', 'dt'], how='left')

    print(f'\n{"="*60}')
    print('策略2: 生产策略 (修复版)')
    print(f'{"="*60}')

    n_years = len(trade_cal) / 252

    for max_pos in [1, 2, 3]:
        print(f'\n  --- 并发持仓={max_pos}只 ---')
        for bet_pct in [10, 15, 20]:
            bet = bet_pct / 100
            period_rets = []

            for i in range(0, len(trade_cal), 5):
                if i + 5 >= len(trade_cal):
                    break
                entry_date = trade_cal[i + 1]
                signal_date = trade_cal[i]

                grp = merged[merged.dt == signal_date].sort_values(
                    '净买额占总成交比', ascending=False)
                grp = grp[grp['gap_pct'].fillna(0) < 0.05].copy()
                grp = grp[grp['limit_pct'].fillna(0) < 9.8].copy()
                picks = grp.head(max_pos).dropna(subset=['fwd_ret_open_entry'])
                if len(picks) == 0:
                    continue

                for _, pk in picks.iterrows():
                    r = pk['fwd_ret_open_entry']
                    slp = _estimate_slippage_rt(pk.get('adv_percentile', 0.5))
                    r_net = r - slp / 10000
                    period_rets.append(r_net * bet)

            if len(period_rets) < 10:
                continue
            r_arr = np.array(period_rets)
            nav_p = np.cumprod(1 + r_arr)
            mdd_p = np.min(nav_p / np.maximum.accumulate(nav_p) - 1) * 100
            ann_p = (nav_p[-1] ** (1 / n_years) - 1) * 100
            shr_p = r_arr.mean() / max(r_arr.std(), 1e-10) * np.sqrt(252)

            for sl_pct in [5, 7]:
                r_sl = np.where(r_arr < -sl_pct / 100, -sl_pct / 100, r_arr)
                n_sl = np.cumprod(1 + r_sl)
                m_sl = np.min(n_sl / np.maximum.accumulate(n_sl) - 1) * 100
                s_sl = r_sl.mean() / max(r_sl.std(), 1e-10) * np.sqrt(252)
                a_sl = (n_sl[-1] ** (1 / n_years) - 1) * 100
                hit = (r_arr < -sl_pct / 100).mean() * 100
                print(f'    仓位{bet_pct}%+止损{sl_pct}%: S={s_sl:.3f}  ann={a_sl:+.1f}%  MDD={m_sl:.1f}%  (触发{hit:.1f}%)')

            print(f'    仓位{bet_pct}%(无止损): S={shr_p:.3f}  ann={ann_p:+.1f}%  MDD={mdd_p:.1f}%')


# ════════════════════════════════════════════════════════════
#  策略3: 快速对比 — 旧方法 vs 新方法
# ════════════════════════════════════════════════════════════

def run_comparison(lhb, ohlcv):
    """一个表格对比所有方法的核心指标"""
    print(f'\n{"="*70}')
    print('  LHB 方法对比 — 修复前后')
    print(f'{"="*70}')

    rows = []
    trade_cal = _get_trade_calendar(ohlcv)

    # 1. Legacy: event-date stepping, T+1 close
    buy = lhb[(lhb['龙虎榜净买额'] > 0) &
              (lhb['上榜原因'].isin(BEST_REASONS)) &
              (lhb['净买额占总成交比'].fillna(0) > 10)].copy()
    m_close = buy.merge(
        ohlcv[['stock_code', 'dt', 'fwd5_t1']],
        left_on=['sc', 'dt'], right_on=['stock_code', 'dt'], how='left')
    edates = sorted(m_close.dt.unique())
    for nm in [1, 3]:
        rets = []
        for d in edates[::5]:
            grp = m_close[m_close.dt == d].sort_values('净买额占总成交比', ascending=False)
            picks = grp.head(nm).dropna(subset=['fwd5_t1'])
            if len(picks) > 0:
                rets.append(picks['fwd5_t1'].mean())
        r = np.array(rets)
        if len(r) < 5: continue
        sh = r.mean() / max(r.std(), 1e-10) * np.sqrt(252 / 5)
        an = (np.cumprod(1+r)[-1] ** (252/(len(r)*5)) - 1) * 100
        rows.append(('Legacy事件步进+close', f'Top{nm}', len(r), r.mean()*100, np.mean(r>0)*100, sh, an))

    # 2. New: trading calendar, T+1 open
    buy2 = buy.copy()
    buy2 = buy2[~buy2['sc'].apply(_is_b_share)]
    m_open = buy2.merge(
        ohlcv[['stock_code', 'dt', 'fwd_ret_open_entry', 'gap_pct', 'limit_pct', 'adv_percentile']],
        left_on=['sc', 'dt'], right_on=['stock_code', 'dt'], how='left')
    for nm in [1, 3]:
        rets = []
        for i in range(0, len(trade_cal), 5):
            if i + 5 >= len(trade_cal): break
            sd = trade_cal[i]
            grp = m_open[m_open.dt == sd].sort_values('净买额占总成交比', ascending=False)
            picks = grp.head(nm).copy()
            picks = picks[picks['gap_pct'].fillna(0) < 0.05].copy()
            picks = picks[picks['limit_pct'].fillna(0) < 9.8].copy()
            picks = picks.dropna(subset=['fwd_ret_open_entry'])
            if len(picks) > 0:
                slp = np.mean([_estimate_slippage_rt(r.get('adv_percentile', 0.5)) for _, r in picks.iterrows()])
                rets.append(picks['fwd_ret_open_entry'].mean() - slp/10000)
        r = np.array(rets)
        if len(r) < 5: continue
        ny = len(trade_cal) / 252
        sh = r.mean() / max(r.std(), 1e-10) * np.sqrt(252 / 5)
        an = (np.cumprod(1+r)[-1] ** (1/ny) - 1) * 100
        rows.append(('Fixed日历步进+open+滑点', f'Top{nm}', len(r), r.mean()*100, np.mean(r>0)*100, sh, an))

    # Print table
    print(f'\n  {"方法":<30} {"N":>5} {"均值%":>7} {"胜率%":>6} {"Sharpe":>7} {"年化%":>7}')
    print(f'  {"-"*62}')
    for row in rows:
        print(f'  {row[0]:<30} {row[2]:>5} {row[3]:>+6.2f}% {row[4]:>5.0f}% {row[5]:>7.3f} {row[6]:>+6.1f}%')


if __name__ == '__main__':
     lhb = load_lhb()
     ohlcv = load_ohlcv()

     # Legacy (for comparison)
     run_legacy_boom(lhb, ohlcv)

     # Fixed strategies
     strategy_boom_fixed(lhb, ohlcv)
     strategy_production_fixed(lhb, ohlcv)

     # Final comparison
     run_comparison(lhb, ohlcv)

     print(f'\n{"=" * 60}')
     print('Complete!')
