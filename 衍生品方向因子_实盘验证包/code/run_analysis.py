#!/usr/bin/env python3
"""
衍生品方向因子 - 实盘验证包 综合分析与选股流水线
===============================================
使用 qsearch 的 V9 因子面板直接分析。

注意（2026-06-25修正）:
  1. IC计算方法修正: 使用日频截面Spearman相关，非pooled相关
  2. 信号方向处理: 部分因子(短反/低波)已标记符号，IC取绝对值理解
  3. 前向收益正确对齐: fwd_ret_5单位是%，直接使用
  4. 上一版报告IC=0.31为错误数据，实际IC≈0.007-0.022

用法:
  python run_analysis.py                     # 默认全量分析+最新选股
  python run_analysis.py --date 2026-06-22   # 指定选股日期
  python run_analysis.py --quick              # 仅最新选股+简表
"""

import argparse, json, os, sys, warnings
from datetime import datetime, date
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ── 路径 ──
QSEARCH = Path(os.environ.get('QSEARCH_DIR', '/Users/yuping/Downloads/git/qsearch'))
ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / 'results'
OUTPUT_DIR = ROOT / 'output'
RESULT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_panel():
    """加载V9因子面板 (含ens_ind_demean, fwd_ret_5等所有列)"""
    panel_path = QSEARCH / 'output/panel_with_returns_v9.parquet'
    if not panel_path.exists():
        raise FileNotFoundError(f"面板不存在: {panel_path}")
    panel = pd.read_parquet(panel_path)
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    return panel

def load_benchmark():
    bm = pd.read_parquet(QSEARCH / 'data/benchmark/benchmark_zz500.parquet')
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    bm.columns = ['trade_date','close','daily_return']
    return bm

def compute_ic_daily(panel, signal_col, ret_col='fwd_ret_5', flip_sign=False):
    """日频 Rank IC (Spearman) — 正确的截面IC计算方法
    
    每天对截面所有股票计算Spearman相关系数，再在时间上平均。
    flip_sign=True 时反转信号方向（部分因子的原始方向是负的）。
    """
    dates = sorted(panel['trade_date'].unique())
    vals = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[signal_col, ret_col])
        if len(sub) < 30: continue
        sig = -sub[signal_col] if flip_sign else sub[signal_col]
        ic = sig.corr(sub[ret_col], method='spearman')
        if not np.isnan(ic): vals.append(ic)
    if not vals:
        return {'mean_ic': 0, 'std_ic': 0, 'icir': 0, 'pos_pct': 0, 'n_dates': 0}
    vals = np.array(vals)
    return {
        'mean_ic': float(np.mean(vals)),
        'std_ic': float(np.std(vals)),
        'icir': float(np.mean(vals)/np.std(vals)) if np.std(vals)>0 else 0,
        'pos_pct': float((vals>0).mean()*100),
        'n_dates': len(vals)
    }

def compute_long_short_spread(panel, signal_col, ret_col='fwd_ret_5', top_pct=0.30, flip_sign=False):
    """多空收益差: Top 30% vs Bottom 30% 的 forward return 差"""
    dates = sorted(panel['trade_date'].unique())
    spreads = []
    for d in dates:
        day = panel[panel['trade_date']==d].dropna(subset=[signal_col, ret_col])
        if len(day) < 30: continue
        sig = -day[signal_col] if flip_sign else day[signal_col]
        th_top = sig.quantile(1-top_pct)
        th_bot = sig.quantile(top_pct)
        top = day[sig>=th_top]
        bot = day[sig<=th_bot]
        if len(top)<5 or len(bot)<5: continue
        spread = top[ret_col].mean() - bot[ret_col].mean()
        spreads.append(spread)
    if not spreads:
        return {'mean_spread': 0, 'std_spread': 0, 'sharpe': 0, 'pos_pct': 0, 'n_dates': 0}
    spreads = np.array(spreads)
    return {
        'mean_spread': float(np.mean(spreads)),
        'std_spread': float(np.std(spreads)),
        'sharpe': float(np.mean(spreads)/np.std(spreads)) if np.std(spreads)>0 else 0,
        'pos_pct': float((spreads>0).mean()*100),
        'n_dates': len(spreads)
    }

def compute_ye_ic(panel):
    """逐年 IC"""
    years = sorted(panel['trade_date'].dt.year.unique())
    rows = []
    for y in years:
        sub = panel[panel['trade_date'].dt.year==y]
        ic_raw = compute_ic_daily(sub, 'v9_ensemble_stock', flip_sign=True)
        ic_neu = compute_ic_daily(sub, 'ens_ind_demean', flip_sign=True)
        alpha_ratio = ic_neu['mean_ic']/(ic_raw['mean_ic']+1e-10)
        rows.append({
            'year': int(y),
            'raw_ic': round(ic_raw['mean_ic'],4),
            'raw_ir': round(ic_raw['icir'],3),
            'neu_ic': round(ic_neu['mean_ic'],4),
            'neu_ir': round(ic_neu['icir'],3),
            'alpha_ratio': f'{alpha_ratio:.0%}'
        })
    return pd.DataFrame(rows)

def forward_period_returns(panel, signal_col='ens_ind_demean', ret_col='fwd_ret_5',
                           top_pct=0.30, period=5, benchmark=None, flip_sign=True):
    """
    非重叠期间收益分析
    fwd_ret_5 的单位是 %
    """
    dates = sorted(panel['trade_date'].unique())
    rows = []
    for i in range(0, len(dates)-period, period):
        d = dates[i]
        day = panel[panel['trade_date']==d].dropna(subset=[signal_col, ret_col])
        if len(day) < 20: continue
        sig = -day[signal_col] if flip_sign else day[signal_col]
        th = sig.quantile(1-top_pct)
        sel = day[sig>=th]
        if len(sel) < 5: continue
        rows.append({
            'date': d,
            'signal_top': float(sel[ret_col].mean()),
            'signal_avg': float(day[ret_col].mean()),
            'n_sel': len(sel),
            'n_total': len(day)
        })
    if not rows: return pd.DataFrame()
    rdf = pd.DataFrame(rows)
    if benchmark is not None:
        bm_ret = []
        for _, r in rdf.iterrows():
            bm_sub = benchmark[benchmark['trade_date']>=r['date']].head(period+1)
            if len(bm_sub) < 2:
                bm_ret.append(0)
            else:
                cum = (1+bm_sub.iloc[1:]['daily_return']).prod() - 1
                bm_ret.append(float(cum)*100)
        rdf['bm_ret'] = bm_ret
        rdf['excess'] = rdf['signal_top'] - rdf['bm_ret']
    return rdf

def portfolio_overlay_simulation(panel, benchmark, signal_col='ens_ind_demean',
                                  top_pct=0.30, period=5, etf_pct=0.6, flip_sign=True):
    """ETF Overlay 模拟: 60% CSI500 ETF + 40% Alpha Top30%"""
    dates = sorted(panel['trade_date'].unique())
    bm_returns = benchmark.set_index('trade_date')['daily_return'].sort_index()
    port_rows = []
    for i in range(0, len(dates)-period, period):
        entry = dates[i]
        exit_d = dates[min(i+period, len(dates)-1)]
        day = panel[panel['trade_date']==entry].dropna(subset=[signal_col, 'fwd_ret_5'])
        if len(day) < 20: continue
        sig = -day[signal_col] if flip_sign else day[signal_col]
        th = sig.quantile(1-top_pct)
        sel = day[sig>=th]
        if len(sel) < 5: continue
        # Alpha组合: 等权 fwd_ret_5 (是%)
        alpha_ret = sel['fwd_ret_5'].mean() / 100.0
        # 基准期间收益
        bm_vals = bm_returns.loc[entry:exit_d].dropna()
        bm_ret = float(np.exp(np.log1p(bm_vals).sum())-1) if len(bm_vals)>0 else 0
        port_ret = etf_pct * bm_ret + (1-etf_pct) * alpha_ret
        port_rows.append({
            'entry': entry, 'exit': exit_d,
            'alpha_ret': alpha_ret, 'bm_ret': bm_ret, 'port_ret': port_ret,
            'excess': port_ret - bm_ret, 'n_sel': len(sel)
        })
    if not port_rows: return {}
    pdf = pd.DataFrame(port_rows)
    te = float(np.std(pdf['excess']) * np.sqrt(252/period))
    ir = float(pdf['excess'].mean() / pdf['excess'].std()) if pdf['excess'].std()>0 else 0
    return {
        'n_rebalance': len(pdf),
        'port_sharpe': float(pdf['port_ret'].mean()/pdf['port_ret'].std()) if pdf['port_ret'].std()>0 else 0,
        'bm_sharpe': float(pdf['bm_ret'].mean()/pdf['bm_ret'].std()) if pdf['bm_ret'].std()>0 else 0,
        'excess_annual_pct': float(pdf['excess'].mean() * (252/period) * 100),
        'tracking_error_pct': float(te*100),
        'info_ratio': float(ir) if te>0 else 0,
        'win_rate': float((pdf['port_ret']>pdf['bm_ret']).mean()),
        'max_excess': float(pdf['excess'].max()),
        'min_excess': float(pdf['excess'].min()),
    }

def select_stocks(panel, target_date, signal_col='ens_ind_demean', top_pct=0.30):
    """行业中性化选股"""
    date_ts = pd.Timestamp(target_date)
    day = panel[panel['trade_date']==date_ts].copy()
    if len(day)==0:
        raise ValueError(f"日期 {target_date} 无数据. 可用: {panel['trade_date'].min().date()}~{panel['trade_date'].max().date()}")
    valid = day.dropna(subset=[signal_col])
    th = valid[signal_col].quantile(1-top_pct)
    sel = valid[valid[signal_col]>=th].sort_values(signal_col, ascending=False)
    return sel

def stock_factor_profile(panel, selected, target_date):
    """选股风格特征"""
    day = panel[panel['trade_date']==pd.Timestamp(target_date)]
    profiles = {}
    factor_names = {
        'v9_pure_strev1': '短反转', 'v9_pure_strev5': '短反转5',
        'v9_pure_mom20': '动量20', 'v9_pure_lowvol20': '低波20',
        'v9_pure_turnover': '换手率', 'v9_pure_amount': '成交额',
        'v9_pure_vpretcorr20': '量价相关性', 'v9_pure_closema20': '均线比'
    }
    for col, label in factor_names.items():
        if col not in selected.columns or col not in day.columns: continue
        sv = float(selected[col].mean())
        uv = float(day[col].mean())
        d = sv - uv
        profiles[label] = {'selected': round(sv,4), 'universe': round(uv,4), 'diff': round(d,4)}
    return profiles

def recent_daily_performance(panel, selected, target_date):
    """获取选中股票近期日线表现 (从面板close价格计算)"""
    codes = selected['stock_code'].tolist()
    p = panel[panel['stock_code'].isin(codes)].copy()
    if len(p)==0: return {}
    p = p.sort_values(['stock_code','trade_date'])
    p['daily_ret'] = p.groupby('stock_code')['close'].pct_change()
    dates = sorted(p['trade_date'].unique())
    if not dates: return {}
    perf = {}
    for period_name, nd in [('近1日',1),('近3日',3),('近5日',5),('近20日',20)]:
        period_dates = dates[-min(nd, len(dates)):]
        sub = p[p['trade_date'].isin(period_dates)]
        if len(sub)==0: continue
        if 'daily_ret' in sub.columns:
            cum = sub.groupby('stock_code')['daily_ret'].apply(lambda x: (1+x).prod()-1).mean()*100
            perf[period_name] = round(float(cum),2)
    return perf

def run_full_analysis(panel, benchmark):
    print("="*70)
    print("V9 衍生品方向因子 — 综合分析")
    print(f"分析日期: {date.today()}  |  数据: {panel['trade_date'].min().date()}~{panel['trade_date'].max().date()}")
    print("="*70)

    # ── 1. IC Analysis ──
    print("\n[1] 信息系数 (IC) 分析 (Spearman日频截面)")
    print("    (所有信号已翻转至正方向)")

    # ensemble_stock
    ic_e = compute_ic_daily(panel, 'v9_ensemble_stock', flip_sign=True)
    spr_e = compute_long_short_spread(panel, 'v9_ensemble_stock', flip_sign=True)
    # ind_demeaned
    ic_n = compute_ic_daily(panel, 'ens_ind_demean', flip_sign=True)
    spr_n = compute_long_short_spread(panel, 'ens_ind_demean', flip_sign=True)
    # mega_ensemble
    ic_m = compute_ic_daily(panel, 'v9_mega_ensemble', flip_sign=True)
    # ensemble_all
    ic_a = compute_ic_daily(panel, 'v9_ensemble_all', flip_sign=True)

    print(f"  ensemble_stock:   IC={ic_e['mean_ic']:.4f}  IR={ic_e['icir']:.3f}  IC>0={ic_e['pos_pct']:.1f}%  "
          f"Spread={spr_e['mean_spread']:.2f}%  S>0={spr_e['pos_pct']:.1f}%")
    print(f"  mega_ensemble:    IC={ic_m['mean_ic']:.4f}  IR={ic_m['icir']:.3f}  IC>0={ic_m['pos_pct']:.1f}%")
    print(f"  ensemble_all:     IC={ic_a['mean_ic']:.4f}  IR={ic_a['icir']:.3f}  IC>0={ic_a['pos_pct']:.1f}%")
    print(f"  ens_ind_demean:   IC={ic_n['mean_ic']:.4f}  IR={ic_n['icir']:.3f}  IC>0={ic_n['pos_pct']:.1f}%  "
          f"Spread={spr_n['mean_spread']:.2f}%  S>0={spr_n['pos_pct']:.1f}%")

    # ── 2. 逐年 IC ──
    print("\n[2] 逐年 ensemble_stock IC (已翻转)")
    ye_ic = compute_ye_ic(panel)
    print(f"  {'年份':>4s} {'原始IC':>8s} {'IR':>7s} {'中性IC':>8s} {'中性IR':>7s} {'S>0%':>6s}")
    for _, r in ye_ic.iterrows():
        sub = panel[panel['trade_date'].dt.year==r['year']]
        spr = compute_long_short_spread(sub, 'ens_ind_demean', flip_sign=True)
        print(f"  {r['year']:>4d} {r['raw_ic']:>8.4f} {r['raw_ir']:>7.3f} {r['neu_ic']:>8.4f} {r['neu_ir']:>7.3f} {spr['pos_pct']:>5.1f}%")

    # ── 2b. 个股因子IC ──
    print("\n[2b] 各纯因子 IC (已修正方向)")
    pure_factors = {
        'v9_pure_strev1': '短反转1', 'v9_pure_strev5': '短反转5',
        'v9_pure_mom20': '动量20', 'v9_pure_lowvol20': '低波20',
        'v9_pure_turnover': '换手率', 'v9_pure_amount': '成交额',
        'v9_pure_vpretcorr20': '量价相关', 'v9_pure_closema20': '均线比'
    }
    need_flip = {'v9_pure_strev1', 'v9_pure_strev5', 'v9_pure_lowvol20'}
    print(f"  {'因子':12s} {'IC':>8s} {'IR':>7s} {'IC>0':>6s} {'方向':>5s}")
    for col, label in pure_factors.items():
        flip = col in need_flip
        ic = compute_ic_daily(panel, col, flip_sign=flip)
        dir_str = '-原始' if flip else '+原始'
        print(f"  {label:12s} {ic['mean_ic']:>8.4f} {ic['icir']:>7.3f} {ic['pos_pct']:>5.1f}% {dir_str:>5s}")

    # ── 2c. CA条件Beta IC ──
    print("\n[2c] Top 10 CA条件Beta因子 IC (2026年)")
    recent = panel[panel['trade_date']>='2026-01-01']
    ca_factors = sorted([c for c in recent.columns if c.startswith('v9_ca_')])
    ca_ics = []
    for col in ca_factors:
        ic = compute_ic_daily(recent, col, flip_sign=True)
        ca_ics.append((col, ic['mean_ic'], ic['icir'], ic['pos_pct']))
    ca_ics.sort(key=lambda x: -abs(x[1]))
    for col, mic, ir, pp in ca_ics[:10]:
        print(f"  {col:35s} IC={mic:+.4f}  IR={ir:+.3f}  IC>0={pp:.0f}%")

    # ── 3. 信号收益 ──
    print("\n[3] 信号收益分析 (非重叠5日再平衡)")
    sig_ret = forward_period_returns(panel, benchmark=benchmark)
    if len(sig_ret)>0:
        ann_signal = sig_ret['signal_top'].mean() * (252/5)
        ann_excess = sig_ret['excess'].mean() * (252/5) if 'excess' in sig_ret.columns else 0
        print(f"  有效再平衡期数: {len(sig_ret)}")
        print(f"  Top30%信号年化: {ann_signal:.1f}%")
        print(f"  相对CSI500年化超额: {ann_excess:.1f}%")
        print(f"  超额正向率: {(sig_ret['excess']>0).mean()*100:.1f}%")
    else:
        sig_ret = pd.DataFrame()
        ann_signal = 0; ann_excess = 0

    # ── 4. ETF Overlay ──
    print("\n[4] ETF Overlay 模拟 (60% CSI500 ETF + 40% Alpha Top30%)")
    overlay = portfolio_overlay_simulation(panel, benchmark)
    if overlay:
        print(f"  再平衡次数: {overlay['n_rebalance']}")
        print(f"  组合 Sharpe: {overlay['port_sharpe']:.3f}  |  基准 Sharpe: {overlay['bm_sharpe']:.3f}")
        print(f"  年化超额: {overlay['excess_annual_pct']:.1f}%  |  跟踪误差: {overlay['tracking_error_pct']:.1f}%")
        print(f"  信息比率: {overlay['info_ratio']:.2f}  |  赢率: {overlay['win_rate']:.1%}")
    else:
        overlay = {}

    # ── 5. YTD ──
    print("\n[5] YTD 表现 (2026)")
    ytd = panel[panel['trade_date']>='2026-01-01']
    ytd_ret = forward_period_returns(ytd, benchmark=benchmark)
    if len(ytd_ret)>0:
        ytd_ann = ytd_ret['signal_top'].mean() * (252/5)
        ytd_exc = ytd_ret['excess'].mean() * (252/5) if 'excess' in ytd_ret.columns else 0
        print(f"  YTD信号年化: {ytd_ann:.1f}%  |  YTD超额年化: {ytd_exc:.1f}%")
        print(f"  YTD超额正向率: {(ytd_ret['excess']>0).mean()*100:.1f}%")
    else:
        ytd_ret = pd.DataFrame(); ytd_ann = 0; ytd_exc = 0

    # ── 6. 最新选股 ──
    latest_date = str(panel['trade_date'].max().date())
    print(f"\n[6] 最新选股: {latest_date}")
    try:
        sel = select_stocks(panel, latest_date)
        profiles = stock_factor_profile(panel, sel, latest_date)
        perf = recent_daily_performance(panel, sel, latest_date)
        print(f"  选中: {len(sel)} 只 (Top 30% by ens_ind_demean)")
        print(f"\n  Top 10:")
        for i, (_, r) in enumerate(sel.head(10).iterrows()):
            print(f"  {i+1:2d}. {r['stock_code']:10s} [{r.get('industry','?'):12s}] signal={r['ens_ind_demean']:.2f}")
        if 'industry' in sel.columns:
            ind_dist = sel['industry'].value_counts().head(8)
            print(f"\n  行业分布 (Top 8):")
            for ind, cnt in ind_dist.items():
                print(f"    {ind:12s}: {cnt:3d} ({cnt/len(sel)*100:4.1f}%)")
        if profiles:
            print(f"\n  风格特征 (选股 vs 全样本):")
            for label, vals in profiles.items():
                arrow = '↑' if vals['diff']>0 else '↓'
                print(f"    {label:8s}: 选股={vals['selected']:+.4f} 全样本={vals['universe']:+.4f} 偏差={vals['diff']:+.4f} {arrow}")
        if perf:
            print(f"\n  选中股票近期表现:")
            for k, v in perf.items():
                print(f"    {k}: {v:+.2f}%")
        latest = {
            'date': latest_date, 'count': len(sel),
            'top_10': [{'code': r['stock_code'], 'industry': r.get('industry',''),
                        'signal': round(float(r['ens_ind_demean']),3)}
                       for _, r in sel.head(10).iterrows()],
            'industry_dist': sel['industry'].value_counts().to_dict(),
            'factor_profile': profiles,
            'recent_perf': perf
        }
    except Exception as e:
        print(f"  选股错误: {e}")
        import traceback; traceback.print_exc()
        latest = {}

    return {
        'analysis_date': str(date.today()),
        'data_range': [str(panel['trade_date'].min().date()), str(panel['trade_date'].max().date())],
        'trading_days': panel['trade_date'].nunique(),
        'stocks': panel['stock_code'].nunique(),
        'ic_ensemble': ic_e, 'ic_neutral': ic_n,
        'ic_mega': ic_m, 'ic_all': ic_a,
        'spread_ensemble': spr_e, 'spread_neutral': spr_n,
        'yearly_ic': ye_ic.to_dict('records'),
        'signal_annualized_pct': round(ann_signal, 1),
        'excess_annualized_pct': round(ann_excess, 1),
        'ytd_signal_ann_pct': round(ytd_ann, 1),
        'ytd_excess_ann_pct': round(ytd_exc, 1),
        'etf_overlay': overlay,
        'latest_selection': latest
    }

def main():
    parser = argparse.ArgumentParser(description='衍生品方向因子 综合分析')
    parser.add_argument('--date', default=None, help='指定选股日期')
    parser.add_argument('--quick', action='store_true', help='仅最新选股+简表')
    parser.add_argument('--save', action='store_true', help='保存结果')
    args = parser.parse_args()

    print("加载数据...")
    panel = load_panel()
    bm = load_benchmark()
    print(f"  面板: {len(panel):,}行, {panel['trade_date'].nunique()}天 "
          f"({panel['trade_date'].min().date()}~{panel['trade_date'].max().date()})")
    print(f"  基准: {len(bm)}行 ({bm['trade_date'].min().date()}~{bm['trade_date'].max().date()})")

    if args.quick:
        target = args.date or str(panel['trade_date'].max().date())
        print(f"\n快速选股: {target}")
        sel = select_stocks(panel, target)
        print(f"  选中 {len(sel)} 只")
        for i, (_, r) in enumerate(sel.head(10).iterrows()):
            print(f"  {i+1:2d}. {r['stock_code']:10s} [{r.get('industry','?'):12s}] {r['ens_ind_demean']:.2f}")
        cols_keep = ['trade_date','stock_code','industry','ens_ind_demean',
                     'v9_ensemble_stock','v9_mega_ensemble','v9_ensemble_all',
                     'v9_pure_mom20','v9_pure_lowvol20','v9_pure_strev1']
        avail = [c for c in cols_keep if c in sel.columns]
        out = sel[avail].copy()
        out['trade_date'] = pd.Timestamp(target)
        out.columns = [c.replace('v9_pure_','').replace('v9_','') for c in out.columns]
        csv_path = RESULT_DIR / 'latest_selection.csv'
        out.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\n已保存: {csv_path} ({len(out)} 只)")
        log_path = RESULT_DIR / 'selection_log.csv'
        if log_path.exists():
            old = pd.read_csv(log_path, encoding='utf-8')
            combined = pd.concat([old, out], ignore_index=True)
            combined.to_csv(log_path, index=False, encoding='utf-8-sig')
        else:
            out.to_csv(log_path, index=False, encoding='utf-8-sig')
    else:
        results = run_full_analysis(panel, bm)
        if results and args.save:
            class NpEncoder(json.JSONEncoder):
                def default(self, obj):
                    if isinstance(obj, (np.integer,)): return int(obj)
                    if isinstance(obj, (np.floating,)): return float(obj)
                    if isinstance(obj, (np.bool_,)): return bool(obj)
                    if isinstance(obj, pd.Timestamp): return str(obj)
                    return super().default(obj)
            with open(OUTPUT_DIR / 'analysis_results.json','w') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, cls=NpEncoder, default=str)
            print(f"\n结果已保存: {OUTPUT_DIR/'analysis_results.json'}")
        if not results:
            print("\n❌ 分析出错")

if __name__ == '__main__':
    main()
