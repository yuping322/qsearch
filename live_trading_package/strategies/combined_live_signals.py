#!/usr/bin/env python3
"""
综合实盘信号生成器 — LHB + F7+F15共振
===============================================
每天收盘后运行, 输出次日可交易的信号。
整合三个分支为一个统一输出。

用法:
  python strategies/combined_live_signals.py
  python strategies/combined_live_signals.py --date 2026-06-22

输出:
  output/combined_signals/YYYY-MM-DD_summary.json
"""

import pandas as pd, numpy as np
from pathlib import Path
import json, warnings, re, time
from datetime import datetime
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'output' / 'combined_signals'
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

BEST_REASONS = [
    '日收盘价格涨幅偏离值达到7%的前三只证券',
    '连续三个交易日内，涨幅偏离值累计达到20%的证券',
    '非ST、*ST和S证券连续三个交易日内收盘价格涨幅偏离值累计',
    '日涨幅偏离值达到7%的前五只证券',
]
DELIST_PATTERN = re.compile(r'退市|\*ST')

# ─── Stock filters ──────────────────────────────────────────
def _is_b_share(code: str) -> bool:
    return code.startswith('200')

def _is_star_board(code: str) -> bool:
    return code.startswith('688')

def _is_chinet(code: str) -> bool:
    return code.startswith('300')

def _is_limit_up(pct: float, code: str) -> bool:
    if _is_star_board(code) or _is_chinet(code):
        return pct >= 19.5
    return pct >= 9.8

def _tradeability_grade(code: str, pct: float):
    if _is_b_share(code):
        return 'C', 'B股不可买'
    if _is_limit_up(pct, code):
        return 'C', '涨停高开风险大'
    if _is_star_board(code):
        return 'B', '科创板需权限'
    if _is_chinet(code):
        return 'B', '创业板需权限'
    return 'A', '可直接买入'


# ══════════════════════════════════════════════════════════════
# 1. LHB 信号
# ══════════════════════════════════════════════════════════════

def get_lhb_signals(date="2026-06-22", min_ratio=10):
    lhb = pd.read_parquet(ROOT / 'data/tushare/lhb_detail/lhb_detail_full.parquet')
    lhb['dt'] = pd.to_datetime(lhb['上榜日'])
    lhb = lhb[lhb['dt'] == pd.to_datetime(date)].copy()
    if len(lhb) == 0:
        return {"S": [], "A": []}

    for col in ['名称', '上榜原因', '解读']:
        lhb[col] = lhb[col].astype(object)
    lhb['代码'] = lhb['代码'].astype(str)

    is_normal = ~lhb['名称'].str.contains(DELIST_PATTERN, na=False)
    normal = lhb[is_normal].copy()
    normal = normal[~normal['代码'].apply(_is_b_share)].copy()

    nb = normal['净买额占总成交比'].fillna(0).astype(float)

    # S级: 最佳原因+高净买
    s_mask = normal['上榜原因'].isin(BEST_REASONS) & (nb > min_ratio)
    s = normal[s_mask].sort_values('净买额占总成交比', ascending=False).head(3)

    # A级: 高净买
    a_mask = nb > min_ratio
    a = normal[a_mask].sort_values('净买额占总成交比', ascending=False).head(5)

    def fmt(r):
        return {
            'code': r['代码'], 'name': r['名称'],
            'pct': float(r['涨跌幅']) if pd.notna(r['涨跌幅']) else 0,
            'net_buy_ratio': float(r['净买额占总成交比']) if pd.notna(r['净买额占总成交比']) else 0,
            'net_buy_amount_wan': float(r['龙虎榜净买额']) / 1e4 if pd.notna(r['龙虎榜净买额']) else 0,
            'reason': str(r['上榜原因'])[:40],
        }

    return {
        "S": [fmt(r) for _, r in s.iterrows()],
        "A": [fmt(r) for _, r in a.iterrows()],
    }


# ══════════════════════════════════════════════════════════════
# 2. F7+F15共振信号 (直接parquet读取, 不用DataProvider)
# ══════════════════════════════════════════════════════════════

def _load_moneyflow_direct(codes, start_date, end_date):
    """直接从parquet文件加载资金流数据, 避免DataProvider慢查询"""
    mf_dir = ROOT / 'data/tushare/moneyflow'
    mf_parts = []
    for code in codes:
        fname = code.replace('.', '_') + '.parquet'
        mf_file = mf_dir / fname
        if not mf_file.exists():
            continue
        try:
            part = pd.read_parquet(mf_file)
            part = part[(part['trade_date'] >= start_date) & (part['trade_date'] <= end_date)]
            if len(part) > 0:
                mf_parts.append(part[['stock_code','trade_date','buy_lg_vol','sell_lg_vol']])
        except:
            pass
    if not mf_parts:
        return None
    return pd.concat(mf_parts, ignore_index=True)


def get_f7f15_signals(date="2026-06-22", top_n=10, pool="csi1000"):
    """用stock数据 + moneyflow数据直接计算F7+F15信号"""
    end = pd.to_datetime(date)
    start = end - pd.Timedelta(days=400)

    # ── 1. 加载价格数据 ──
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    price = dp.load_price_data(universe=pool, start_date=start.strftime('%Y-%m-%d'), end_date=date)
    if price is None or len(price) == 0:
        return []
    price = price.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    codes = price['stock_code'].unique().tolist()

    # ── 2. 直接读取资金流parquet ──
    mf = _load_moneyflow_direct(codes, start.strftime('%Y-%m-%d'), date)
    if mf is None or len(mf) == 0:
        print('  F7+F15: 无资金流数据', flush=True)
        return []

    # ── 3. 合并 ──
    df = price.merge(mf, on=['stock_code','trade_date'], how='left')
    print(f'  F7+F15: {len(df):,}行, MF{len(mf):,}行, {len(codes)}只股', flush=True)

    # F7: 52周新高比率
    df['max_252'] = df.groupby('stock_code')['high'].transform(
        lambda x: x.rolling(252, min_periods=100).max())
    df['F7_raw'] = df['close'] / df['max_252']
    df['F7'] = df.groupby('trade_date')['F7_raw'].transform(
        lambda x: (x - x.mean()) / max(x.std(), 1e-10))

    # F15: 大单买入占比
    df['F15_raw'] = df['buy_lg_vol'].fillna(0) / (
        df['buy_lg_vol'].fillna(0) + df['sell_lg_vol'].fillna(0) + 1)
    df['F15'] = df.groupby('trade_date')['F15_raw'].transform(
        lambda x: (x - x.mean()) / max(x.std(), 1e-10))

    # 共振信号
    df['SCORE'] = np.where(
        (df['F7'] > 0) & (df['F15'] > 0),
        (df['F7'] + df['F15']) / 2, -999)

    today = df[df['trade_date'] == pd.to_datetime(date)].copy()
    today = today.dropna(subset=['SCORE'])
    today = today[today['SCORE'] > -998].sort_values('SCORE', ascending=False)

    return [{'code': r['stock_code'], 'name': str(r.get('名称', ''))[:8],
             'F7': round(float(r['F7']), 2), 'F15': round(float(r['F15']), 2),
             'score': round(float(r['SCORE']), 2)}
            for _, r in today.head(top_n).iterrows()]


# ══════════════════════════════════════════════════════════════
# 3. 综合输出
# ══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', default=None)
    parser.add_argument('--top_n', type=int, default=10)
    parser.add_argument('--min_ratio', type=float, default=10)
    parser.add_argument('--pool', default='csi1000')
    parser.add_argument('--resonance_date', default=None,
                        help='F7+F15信号日期(默认同--date, 但资金流可能滞后)')
    args = parser.parse_args()

    date = args.date or '2026-06-22'
    print(f'综合实盘信号 — {date}')
    print('='*50)

    next_trade = (pd.to_datetime(date) + pd.tseries.offsets.BDay(1)).strftime('%Y-%m-%d')

    # ── LHB ──
    print(f'\n── 1. LHB龙虎榜信号 (T+1买入: {next_trade}) ──')
    lhb = get_lhb_signals(date, args.min_ratio)
    for level in ['S', 'A']:
        items = lhb.get(level, [])
        if items:
            print(f'\n  {level}级:')
            for r in items:
                print(f'    {r["name"]}({r["code"]}) 净买{r["net_buy_ratio"]:.0f}% '
                      f'资金{r["net_buy_amount_wan"]:.0f}万 涨幅{r["pct"]:+.2f}%')
        else:
            print(f'\n  {level}级: 无信号')
    print(f'\n  → 操作: {"A级Top3" if len(lhb.get("A",[]))>0 else "空仓"}, 10%仓位/只, 止损-7%')

    # ── F7+F15 ──
    r_date = args.resonance_date or date
    res = []
    print(f'\n── 2. F7+F15共振信号 (数据日期: {r_date}) ──')
    try:
        res = get_f7f15_signals(r_date, args.top_n, args.pool)
        if res:
            print(f'\n  前{min(5, len(res))}只:')
            for r in res[:5]:
                print(f'    {r["name"]}({r["code"]}) F7={r["F7"]:+.2f} F15={r["F15"]:+.2f} 评分={r["score"]:+.2f}')
            print(f'\n  → 操作: Top{min(10, len(res))}只等权, 每只5%仓位')
        else:
            print('  (无信号: 当天无共振信号)')
    except Exception as e:
        print(f'  (计算失败: {e})')

    # ── 综合判断 ──
    print(f'\n── 3. 综合判断 ──')
    lhb_a = lhb.get('A', [])
    lhb_s = lhb.get('S', [])
    has_res = len(res) > 0

    print(f'  LHB: {"S级" + str(len(lhb_s)) + "只, " if lhb_s else ""}A级{len(lhb_a)}只')
    print(f'  共振: {"可用" if has_res else "不可用(资金流滞后)"}')

    if len(lhb_s) >= 3:
        print(f'  最佳: 只做LHB S级3只, 各10%')
        action = 'lhb_s'
    elif len(lhb_s) > 0:
        print(f'  最佳: LHB S级 + A级组合, 总量≤3只')
        action = 'lhb_mix'
    elif len(lhb_a) >= 3:
        print(f'  最佳: LHB A级Top3, 各10%仓位')
        action = 'lhb_a_top3'
    elif has_res:
        print(f'  今日无强LHB信号, 用共振策略')
        action = 'resonance'
    else:
        print(f'  今日无信号, 空仓等待')
        action = 'wait'

    # 保存
    out = {
        'date': date, 'next_trade_date': next_trade,
        'generated_at': datetime.now().isoformat(),
        'lhb_signals': lhb,
        'resonance_signals': res,
        'recommendation': {
            'action': action,
            'lhb_top': [r['code'] for r in (lhb_s[:3] if lhb_s else lhb_a[:3])],
            'resonance_top': [r['code'] for r in (res[:3])] if res else [],
            'position_size': '10%',
            'stop_loss': '-7%',
            'holding_days': 5,
        }
    }
    out_path = OUTPUT_DIR / f'{date}_combined.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f'\n  已保存: {out_path}')


if __name__ == '__main__':
    main()
