#!/usr/bin/env python3
"""
LHB 龙虎榜 实盘信号生成器 ============================
每天收盘后运行, 输出次日可交易信号。
用法:
  python strategies/lhb_live_signals.py
  python strategies/lhb_live_signals.py --date 2026-06-22
  python strategies/lhb_live_signals.py --top_n 3 --min_ratio 10
输出: 终端打印 + output/lhb_signals/YYYY-MM-DD_signals.json
"""

import pandas as pd, numpy as np
from pathlib import Path
import json, sys, warnings, re
from datetime import datetime
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'output' / 'lhb_signals'
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

BEST_REASONS = [
    '日收盘价格涨幅偏离值达到7%的前三只证券',
    '连续三个交易日内，涨幅偏离值累计达到20%的证券',
    '非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计',
    '日涨幅偏离值达到7%的前五只证券',
]
DELIST_PATTERN = re.compile(r'退市|\*ST|ST')

def _is_b_share(code: str) -> bool:
    """B股代码以200开头"""
    return code.startswith('200')

def _is_star_board(code: str) -> bool:
    """科创板688开头"""
    return code.startswith('688')

def _is_chinet(code: str) -> bool:
    """创业板300开头"""
    return code.startswith('300')

def _is_limit_up(pct: float, code: str) -> bool:
    """判断是否涨停"""
    if _is_star_board(code) or _is_chinet(code):
        return pct >= 19.5
    return pct >= 9.8

def _tradeability_grade(code: str, pct: float):
    """A=直接可买, B=需权限, C=高风险/不可买"""
    if _is_b_share(code):
        return 'C', 'B股不可买'
    if _is_limit_up(pct, code):
        if _is_star_board(code):
            return 'C', '科创板涨停, 须权限+高开风险'
        if _is_chinet(code):
            return 'C', '创业板涨停, 须权限+高开风险'
        return 'C', '主板涨停, T+1高开风险大'
    if _is_star_board(code):
        return 'B', '科创板, 需权限'
    if _is_chinet(code):
        return 'B', '创业板, 需权限'
    return 'A', '可直接买入'


def load_lhb(date=None):
    lhb = pd.read_parquet(ROOT / 'data/tushare/lhb_detail/lhb_detail_full.parquet')
    lhb['dt'] = pd.to_datetime(lhb['上榜日'])
    if date:
        lhb = lhb[lhb['dt'] == pd.to_datetime(date)].copy()
    else:
        latest = lhb['dt'].max()
        lhb = lhb[lhb['dt'] == latest].copy()
        date = latest.strftime('%Y-%m-%d')
    for col in ['名称', '上榜原因', '解读']:
        lhb[col] = lhb[col].astype(object)
    lhb['代码'] = lhb['代码'].astype(str)
    lhb['市场代码'] = lhb['代码'].apply(
        lambda c: f"sh.{c}" if c.startswith(('6','9'))
        else (f"bj.{c}" if c.startswith(('4','8')) else f"sz.{c}"))
    print(f'  数据日期: {date}')
    print(f'  总事件: {len(lhb)}条, 股票: {lhb["代码"].nunique()}只')
    return lhb, date


def generate_signals(lhb, date=None, top_n=3, min_ratio=10):
    is_normal = ~lhb['名称'].str.contains(DELIST_PATTERN, na=False)
    normal = lhb[is_normal].copy()
    n_before = len(normal)
    normal = normal[~normal['代码'].apply(_is_b_share)].copy()
    n_removed_b = n_before - len(normal)
    print(f'  排除退市/ST后: {n_before}条')
    if n_removed_b > 0:
        print(f'  排除B股: {n_removed_b}条')

    nb = normal['净买额占总成交比'].fillna(0).astype(float)
    s_mask = normal['上榜原因'].isin(BEST_REASONS) & (nb > min_ratio)
    s = normal[s_mask].sort_values('净买额占总成交比', ascending=False).copy()
    s['信号等级'] = 'S'
    print(f'  S级(最佳原因+净买>{min_ratio}%): {len(s)}只')
    if len(s) > 0:
        for _, r in s.head(5).iterrows():
            print(f'    {r["名称"]}({r["代码"]}) 净买占比{r["净买额占总成交比"]:.1f}%')

    a_mask = nb > min_ratio
    a = normal[a_mask].sort_values('净买额占总成交比', ascending=False).copy()
    a['信号等级'] = 'A'
    print(f'  A级(净买>{min_ratio}%): {len(a)}只')

    b_mask = normal['解读'].str.contains('机构', na=False) & (normal['龙虎榜净买额'].fillna(0).astype(float) > 0)
    b = normal[b_mask].sort_values('龙虎榜净买额', ascending=False).copy()
    b['信号等级'] = 'B'
    print(f'  B级(机构买入+净买>0): {len(b)}只')
    return {'S': s, 'A': a, 'B': b}


def print_signals(signals, date=None, top_n=5):
    print(f'\n{"="*70}')
    print(f'  LHB 实盘信号 — {date or "latest"}')
    print(f'  生成: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print(f'{"="*70}')
    trade_date = pd.to_datetime(date) if date else pd.Timestamp.now()
    nt = trade_date + pd.tseries.offsets.BDay(1)
    ex = nt + pd.tseries.offsets.BDay(4)
    print(f'\n  → T+1买入: {nt.strftime("%Y-%m-%d")}  → T+5卖出: {ex.strftime("%Y-%m-%d")}')

    for level in ['S', 'A', 'B']:
        df = signals.get(level, pd.DataFrame())
        if len(df) == 0:
            continue
        print(f'\n  ── {level}级 (前{top_n}/{len(df)}) ──')
        print(f'  {"代码":>8} {"名称":<8} {"涨幅%":>7} {"净买占比%":>9} {"净买额(万)":>11} {"评级":>4} {"上榜原因":<30}')
        print(f'  {"-"*84}')
        for _, r in df.head(top_n).iterrows():
            nbuy = float(r['龙虎榜净买额']) / 1e4 if pd.notna(r['龙虎榜净买额']) else 0
            pct = float(r['涨跌幅']) if pd.notna(r['涨跌幅']) else 0
            nratio = float(r['净买额占总成交比']) if pd.notna(r['净买额占总成交比']) else 0
            grade, reason_detail = _tradeability_grade(str(r['代码']), pct)
            reason = str(r['上榜原因'])[:28]
            print(f'  {r["代码"]:>8} {r["名称"]:<8} {pct:>+6.2f}% {nratio:>8.2f}% {nbuy:>10.0f}万 {grade:>4} {reason}')

    s, a = signals.get('S', pd.DataFrame()), signals.get('A', pd.DataFrame())
    b = signals.get('B', pd.DataFrame())
    total = len(s) + len(a) + len(b)
    print(f'\n  ── 建议 ──')
    print(f'  总{total}只')
    
    # Filter to A-grade tradeability only
    all_buyable = []
    for df, level in [(s, 'S'), (a, 'A'), (b, 'B')]:
        for _, r in df.iterrows():
            grade, _ = _tradeability_grade(str(r['代码']), float(r['涨跌幅']) if pd.notna(r['涨跌幅']) else 0)
            all_buyable.append((level, grade, r))
    
    a_grade = [x for x in all_buyable if x[1] == 'A']
    b_grade = [x for x in all_buyable if x[1] == 'B']
    c_grade = [x for x in all_buyable if x[1] == 'C']
    
    print(f'  A级(直接可买): {len(a_grade)}只  B级(需权限): {len(b_grade)}只  C级(不可买): {len(c_grade)}只')
    
    if len(a_grade) > 0:
        top = a_grade[:min(3, len(a_grade))]
        codes = [x[2]['代码'] for x in top]
        names = [x[2]['名称'] for x in top]
        print(f'  推荐: {", ".join(f"{n}({c})" for n,c in zip(names, codes))}')
        print(f'  10%仓位/只, 止损-7%')
    elif len(b_grade) > 0 and len(c_grade) == len(all_buyable):
        print(f'  仅B级信号(需权限), 有权限可上')
    else:
        print(f'  今日无实际可买入信号')


def save_signals(signals, date, next_trade):
    out = {'generated_at': datetime.now().isoformat(), 'data_date': date,
           'next_trade_date': next_trade, 'signals': {}}
    for level in ['S', 'A', 'B']:
        df = signals.get(level, pd.DataFrame())
        if len(df) == 0:
            out['signals'][level] = []
            continue
        fields = ['代码','名称','涨跌幅','净买额占总成交比','龙虎榜净买额','上榜原因','信号等级']
        rows = []
        for _, r in df.iterrows():
            rows.append({k: (float(r[k]) if isinstance(r[k], (np.integer, np.floating))
                       else str(r[k])) for k in fields})
        out['signals'][level] = rows
    p = OUTPUT_DIR / f'{date}_signals.json'
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f'\n  已保存: {p}')


def main():
    import argparse
    parser = argparse.ArgumentParser(description='LHB实盘信号生成器')
    parser.add_argument('--date', default=None)
    parser.add_argument('--top_n', type=int, default=5)
    parser.add_argument('--min_ratio', type=float, default=10)
    args = parser.parse_args()
    print('LHB 实盘信号生成器')
    print('='*40)
    lhb, date = load_lhb(args.date)
    signals = generate_signals(lhb, date, args.top_n, args.min_ratio)
    print_signals(signals, date, args.top_n)
    save_signals(signals, date,
                 (pd.to_datetime(date) + pd.tseries.offsets.BDay(1)).strftime('%Y-%m-%d'))


if __name__ == '__main__':
    main()
