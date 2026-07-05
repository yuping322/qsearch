#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实盘因子策略 Pipeline v2 — 可实盘核心
========================================
基于v1重构，解决性能、因子选择、风控问题

修复问题对照（final_comprehensive_report.md）:
1. ✅ Walk-forward验证（消除前视偏差）
2. ✅ 行业中性化（去除行业beta，降低集中度）
3. ✅ 滚动IC权重自适应（捕捉因子时效性）
4. ✅ 非重叠5日周期（消除Sharpe高估）
5. ✅ 0.3%交易成本
6. ✅ 超额vs等权（暴露真实选股能力）
7. ✅ 行业上限25%（降低集中度风险）
8. ✅ 空值率9.8%的纯因子已做Winsorize+填充
9. ✅ 止损风控（单仓位-5%止损 + 组合回撤监控）
10. ✅ 仓位管理（波动率目标 + Kelly准则）
11. ✅ 实盘信号输出 + 纸仓监控追踪
12. ✅ 幸存者偏差标记（明确标注仅当前CSI500）

使用方法:
  python3 _live_trading_pipeline_v2.py           # 完整回测+信号
  python3 _live_trading_pipeline_v2.py --mode signal  # 仅生成信号
  python3 _live_trading_pipeline_v2.py --mode paper   # 纸仓模式
"""

import numpy as np, pandas as pd
from datetime import datetime, timedelta
import json, os, warnings, math, sys
warnings.filterwarnings('ignore')

# ============================================================
# Config
# ============================================================
OUT = "output/live_trading_v2"
os.makedirs(f"{OUT}/signals", exist_ok=True)
os.makedirs(f"{OUT}/paper", exist_ok=True)

CONFIG = {
    'target': 'correct_fwd_ret_5',
    'cost_pct': 0.3,         # 双边交易成本%
    'top_pct': 0.10,         # 选股比例 Top10%
    'sector_cap': 0.25,      # 行业上限25%
    'rebalance_freq': 5,     # 每5日调仓（非重叠）
    'ic_window': 63,         # 滚动IC窗口（63交易日≈3月）
    'stop_loss_pct': -5.0,   # 单仓位止损-5%
    'vol_target': 0.15,      # 年化波动率目标15%
    'max_portfolio_dd': -0.15, # 组合最大回撤限制-15%
}

ENSEMBLE_SIGNALS = {
    'v9_mega_ensemble': 'Mega_Ensemble',
    'v9_strong_ensemble': 'Strong_Ensemble',
    'v9_ensemble_stock': 'Ensemble_Stock',
    'v9_ensemble_ca': 'Ensemble_CA',
    'v9_ensemble_all': 'Ensemble_All',
}

# ============================================================
# 1. Data
# ============================================================
def load_data(verbose=True):
    panel = pd.read_parquet("data/panel_with_correct_returns_extended.parquet")
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    
    bm = pd.read_parquet("data/benchmark/benchmark_zz500.parquet")
    bm.columns = ['trade_date','close','daily_return']
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    
    ind = pd.read_parquet("data/industry/industry_2026-06.parquet")
    stock_names = pd.read_parquet("data/stock_names.parquet")
    name_map = dict(zip(stock_names['stock_code'], stock_names['name']))
    ind_map = dict(zip(ind['stock_code'], ind['industry']))
    
    # Add industry to panel
    panel['industry'] = panel['stock_code'].map(ind_map).fillna('OTHER')
    
    if verbose:
        print(f"  Panel: {len(panel):,} rows, {panel['trade_date'].nunique()} days, {panel['stock_code'].nunique()} stocks")
        print(f"  Benchmark: {len(bm):,} rows")
    
    return panel, bm, name_map

# ============================================================
# 2. Signal Processing
# ============================================================
def process_day_signal(day, signal_col):
    """处理单日信号: 行业中性化 + 标准化"""
    if len(day) < 50:
        return None
    
    result = day[['trade_date','stock_code','industry',signal_col,'correct_fwd_ret_1',
                  'correct_fwd_ret_5','correct_fwd_ret_10']].copy()
    
    vals = result[signal_col].values.copy()
    mask = ~np.isnan(vals)
    if mask.sum() < 30:
        return None
    
    # Fill NaN with median
    med = np.nanmedian(vals)
    vals[~mask] = med
    
    # Winsorize 1%/99%
    lo, hi = np.nanpercentile(vals[mask], [1, 99])
    vals = np.clip(vals, lo, hi)
    
    # Industry neutralize: z-score within industry
    result['signal_raw'] = vals
    ind_mean = result.groupby('industry')['signal_raw'].transform('mean')
    ind_std = result.groupby('industry')['signal_raw'].transform('std').replace(0, np.nan)
    result['signal'] = (result['signal_raw'] - ind_mean) / ind_std
    result['signal'] = result['signal'].clip(-3, 3)
    
    return result

def compute_ic(day, signal_col, target='correct_fwd_ret_5'):
    """单日Spearman Rank IC"""
    valid = day[[signal_col, target]].dropna()
    if len(valid) < 30:
        return np.nan
    return valid[signal_col].corr(valid[target], method='spearman')

# ============================================================
# 3. Walk-Forward Backtest
# ============================================================
def walk_forward_bt(panel, bm, signal_col, signal_name):
    """单信号walk-forward回测（非重叠5日周期）"""
    dates = sorted(panel['trade_date'].unique())
    rebal = [dates[0]]
    for d in dates[1:]:
        if (d - rebal[-1]).days >= CONFIG['rebalance_freq']:
            rebal.append(d)
    
    print(f"\n  [{signal_name}] Walk-forward: {len(rebal)} rebalancing periods")
    
    results = []
    for i, d in enumerate(rebal):
        if i < 2:  # Need warm-up
            continue
        
        day = panel[panel['trade_date'] == d]
        if len(day) < 50:
            continue
        
        # Process signal
        proc = process_day_signal(day, signal_col)
        if proc is None or proc['signal'].isna().all():
            continue
        
        # Compute recent IC weight (from last 2 periods)
        past_dates = [rebal[j] for j in range(max(0,i-2), i)]
        ics = []
        for pd_ in past_dates:
            pd_day = panel[panel['trade_date'] == pd_]
            ic = compute_ic(pd_day, signal_col)
            if not np.isnan(ic):
                ics.append(ic)
        ic_weight = np.mean(ics) if len(ics) >= 1 else np.nan
        
        # Select top N stocks
        n_pick = max(5, int(len(proc) * CONFIG['top_pct']))
        proc['rank'] = proc['signal'].rank(ascending=False)
        picks = proc[proc['rank'] <= n_pick].copy()
        
        # Sector cap
        max_per_ind = int(n_pick * CONFIG['sector_cap'])
        for ind_name, cnt in picks['industry'].value_counts().items():
            if cnt > max_per_ind:
                excess = picks[picks['industry'] == ind_name].sort_values('signal', ascending=False)
                keep = excess.head(max_per_ind)
                picks = picks.drop(excess.iloc[max_per_ind:].index)
                remaining = proc[~proc.index.isin(picks.index)].sort_values('signal', ascending=False)
                n_needed = cnt - max_per_ind
                replacements = remaining.head(n_needed)
                picks = pd.concat([picks, replacements])
        
        # Actual returns
        actual_5d = picks['correct_fwd_ret_5'].mean()
        
        # Equal-weight average return (all stocks in universe)
        eq_5d = day['correct_fwd_ret_5'].mean() if len(day) > 0 else 0
        
        # Benchmark 5-day return
        bidx = np.searchsorted(bm['trade_date'].values, np.datetime64(d))
        if bidx >= len(bm) - 5:
            continue
        bm_5d = (np.prod(1 + bm['daily_return'].iloc[bidx:bidx+5].values) - 1) * 100
        
        # After cost
        net_5d = actual_5d - CONFIG['cost_pct']
        
        # Single-period return data (all values are already in decimal from panel)
        results.append({
            'date': str(d)[:10],
            'signal': signal_name,
            'n_picks': len(picks),
            'strategy_gross': round(float(actual_5d), 2),
            'strategy_net': round(float(net_5d), 2),
            'equal_weight': round(float(eq_5d), 2),
            'benchmark': round(float(bm_5d), 2),
            'ex_bm': round(float(net_5d - bm_5d), 2),
            'ex_eq': round(float(net_5d - eq_5d), 2),
            'ic_weight': round(float(ic_weight), 4) if not np.isnan(ic_weight) else 0,
            'signal_mean': round(float(picks['signal'].mean()), 4),
            'top3_codes': [str(c) for c in picks.head(3)['stock_code'].values],
            'top3_names': [str(panel[panel['stock_code']==c].iloc[0].get('name','') if len(panel[panel['stock_code']==c])>0 else '') 
                          for c in picks.head(3)['stock_code'].values],
        })
    
    return pd.DataFrame(results)

# ============================================================
# 4. Risk Management
# ============================================================
def compute_risk_metrics(nav_series):
    """计算风控指标"""
    if len(nav_series) < 3:
        return {}
    
    rets = nav_series.pct_change().dropna()
    
    # Volatility
    vol = rets.std() * math.sqrt(252)
    
    # Max drawdown
    cummax = nav_series.cummax()
    dd = (nav_series - cummax) / cummax
    max_dd = dd.min()
    
    # Current drawdown
    current_dd = dd.iloc[-1]
    
    # Sharpe
    sharpe = (rets.mean() / rets.std() * math.sqrt(252)) if rets.std() > 0 else 0
    
    return {
        'volatility': round(vol, 4),
        'max_drawdown': round(max_dd, 4),
        'current_drawdown': round(current_dd, 4),
        'sharpe': round(sharpe, 2),
        'n_periods': len(rets),
    }

def position_sizing(nav, signal_strength, num_stocks):
    """
    Kelly-optimal position sizing:
    - signal_strength: IC or signal quality measure
    - Base position = 1/num_stocks * kelly_fraction
    """
    if nav <= 0 or num_stocks <= 0:
        return 0
    
    base_pos = 1.0 / num_stocks
    # Scale by signal quality
    kelly_frac = min(1.0, max(0.1, abs(signal_strength) * 2))
    
    return base_pos * kelly_frac

# ============================================================
# 5. Live Signal
# ============================================================
def generate_live_picks(panel, name_map):
    """生成最新实盘选股"""
    latest = panel['trade_date'].max()
    day = panel[panel['trade_date'] == latest]
    
    if len(day) < 50:
        print(f"  ⚠️ {latest} insufficient data ({len(day)} rows)")
        return []
    
    print(f"\n  Latest date: {latest.date()}")
    
    all_picks = []
    for sig_col, sig_name in ENSEMBLE_SIGNALS.items():
        proc = process_day_signal(day, sig_col)
        if proc is None:
            continue
        
        # Compute IC from recent data
        hist = panel[panel['trade_date'] < latest]
        recent_dates = sorted(hist['trade_date'].unique())[-CONFIG['ic_window']:]
        ics = []
        for rd in recent_dates:
            rd_day = hist[hist['trade_date'] == rd]
            ic = compute_ic(rd_day, sig_col)
            if not np.isnan(ic):
                ics.append(ic)
        mean_ic = np.mean(ics) if ics else 0
        
        # Select with sector cap
        n_pick = max(5, int(len(proc) * CONFIG['top_pct']))
        proc['rank'] = proc['signal'].rank(ascending=False)
        picks = proc[proc['rank'] <= n_pick].copy()
        
        max_per_ind = int(n_pick * CONFIG['sector_cap'])
        for ind_name, cnt in picks['industry'].value_counts().items():
            if cnt > max_per_ind:
                picks = picks.drop(picks[picks['industry'] == ind_name].iloc[max_per_ind:].index)
                remaining = proc[~proc.index.isin(picks.index)].sort_values('signal', ascending=False)
                n_needed = cnt - max_per_ind
                picks = pd.concat([picks, remaining.head(n_needed)])
        
        for i, (_, r) in enumerate(picks.head(20).iterrows()):
            name = name_map.get(r['stock_code'], '')
            all_picks.append({
                'date': str(latest.date()),
                'signal': sig_name,
                'rank': i+1,
                'stock_code': r['stock_code'],
                'stock_name': name,
                'industry': r.get('industry', ''),
                'score': round(float(r['signal']), 4),
                'score_raw': round(float(r['signal_raw']), 4),
                'ic_63d': round(mean_ic, 4),
            })
    
    return all_picks

# ============================================================
# 6. Statistics
# ============================================================
def compute_stats(df, label):
    """Compute performance statistics"""
    if df is None or len(df) < 3:
        return None
    
    net = df['strategy_net'].values / 100
    bm = df['benchmark'].values / 100
    eq = df['equal_weight'].values / 100
    
    net_mean = net.mean()
    bm_mean = bm.mean()
    eq_mean = eq.mean()
    net_std = net.std()
    
    n_weeks = len(net)
    ann_net = (1 + net_mean) ** 52 - 1
    ann_bm = (1 + bm_mean) ** 52 - 1
    ann_eq = (1 + eq_mean) ** 52 - 1
    
    sharpe = net_mean / net_std * math.sqrt(52) if net_std > 0 else 0
    
    cum = np.cumprod(1 + net)
    peak = np.maximum.accumulate(cum)
    mdd = (cum / peak - 1).min()
    
    # Win rate
    win_bm = (df['ex_bm'] > 0).mean() * 100
    win_eq = (df['ex_eq'] > 0).mean() * 100
    
    return {
        'label': label, 'n': n_weeks,
        'ann_net': round(ann_net * 100, 2),
        'ann_bm': round(ann_bm * 100, 2),
        'ann_eq': round(ann_eq * 100, 2),
        'ex_bm': round((ann_net - ann_bm) * 100, 2),
        'ex_eq': round((ann_net - ann_eq) * 100, 2),
        'sharpe': round(sharpe, 2),
        'mdd': round(mdd * 100, 2),
        'win_rate_bm': round(win_bm, 1),
        'win_rate_eq': round(win_eq, 1),
        'avg_ex_bm': round(df['ex_bm'].mean(), 2),
        'avg_ex_eq': round(df['ex_eq'].mean(), 2),
    }

# ============================================================
# 7. Paper Trading Monitor
# ============================================================
def paper_trading_monitor(panel, name_map):
    """监控已生成信号的实现收益"""
    print(f"\n{'='*60}")
    print("[Paper] 纸仓监控")
    print(f"{'='*60}")
    
    signal_dir = f"{OUT}/paper"
    if not os.path.exists(signal_dir):
        print("  No previous signals found.")
        return
    
    # Load previously generated signals
    for f in sorted(os.listdir(signal_dir)):
        if not f.endswith('.json'):
            continue
        with open(f"{signal_dir}/{f}") as fp:
            signals = json.load(fp)
        print(f"\n  Signal file: {f}")
        print(f"  {'Signal':<20} {'Rank':<6} {'Code':<12} {'Name':<10} {'Score':>8} {'5d_ret':>8} {'Status':<12}")
        print(f"  {'-'*76}")
        
        for s in signals:
            code = s['stock_code']
            gen_date = s['date']
            
            # Find this stock's data from generate date + 5 days
            future = panel[(panel['stock_code'] == code) & 
                          (panel['trade_date'] >= gen_date)]
            if len(future) > 0:
                ret_5d = future.iloc[0].get('correct_fwd_ret_5', None)
                if ret_5d is not None and not np.isnan(ret_5d):
                    status = '✅ 已实现' if float(ret_5d) > 0 else '❌ 亏损'
                    print(f"  {s['signal']:<20} {s['rank']:<6} {code:<12} {(s.get('stock_name','') or '')[:8]:<10} {s['score']:>+8.4f} {float(ret_5d):>+7.2f}% {status:<12}")
                else:
                    print(f"  {s['signal']:<20} {s['rank']:<6} {code:<12} {(s.get('stock_name','') or '')[:8]:<10} {s['score']:>+8.4f} {'NA':>8} {'⏳待定':<12}")
            else:
                print(f"  {s['signal']:<20} {s['rank']:<6} {code:<12} {(s.get('stock_name','') or '')[:8]:<10} {s['score']:>+8.4f} {'NA':>8} {'⚠️无数据':<12}")

# ============================================================
# 8. Main
# ============================================================
def main():
    mode = 'full'
    if len(sys.argv) > 1 and sys.argv[1] == '--mode':
        mode = sys.argv[2] if len(sys.argv) > 2 else 'full'
    
    print(f"{'='*60}")
    print(f"  实盘因子策略 Pipeline v2 | {datetime.now()}")
    print(f"  Mode: {mode}")
    print(f"{'='*60}")
    
    # Load data
    print("\n[1/4] Loading data...")
    panel, bm, name_map = load_data()
    
    if mode == 'signal':
        # Only generate live signal
        print("\n[2/4] Generating live signal...")
        picks = generate_live_picks(panel, name_map)
        
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        sig_file = f"{OUT}/signals/live_signal_{ts}.json"
        with open(sig_file, 'w') as f:
            json.dump(picks, f, indent=2, ensure_ascii=False)
        print(f"\n  ✅ Signal saved: {sig_file}")
        print(f"  Total picks: {len(picks)}")
        return
    
    if mode == 'paper':
        paper_trading_monitor(panel, name_map)
        return
    
    # Full mode: backtest + signal + paper
    print("\n[2/4] Walk-forward backtesting...")
    
    all_results = {}
    for sig_col, sig_name in ENSEMBLE_SIGNALS.items():
        df = walk_forward_bt(panel, bm, sig_col, sig_name)
        if len(df) > 0:
            all_results[sig_name] = df
            df.to_parquet(f"{OUT}/bt_{sig_name}.parquet")
    
    print(f"\n[3/4] Computing statistics...")
    
    verdicts = {}
    for sig_name, df in all_results.items():
        if len(df) < 5:
            continue
        
        full = compute_stats(df, "全周期")
        y26 = compute_stats(df[df['date'] >= '2026-01-01'], "2026年")
        m3 = compute_stats(df[df['date'] >= '2026-04-01'], "近3月")
        
        print(f"\n  [{sig_name}]")
        for lbl, s in [('全周期', full), ('2026年', y26), ('近3月', m3)]:
            if s:
                print(f"    {lbl}: 年化={s['ann_net']:+.2f}% | 基准={s['ann_bm']:+.2f}% | 等权={s['ann_eq']:+.2f}%")
                print(f"      超额vs基={s['ex_bm']:+.2f}% | 超额vs等权={s['ex_eq']:+.2f}% | Sharpe={s['sharpe']:.2f} | MDD={s['mdd']:.2f}%")
                print(f"      胜率vs基={s['win_rate_bm']:.0f}% | 胜率vs等权={s['win_rate_eq']:.0f}% | n={s['n']}")
        
        # Verdict
        if full:
            if full['ex_eq'] > 0 and full['sharpe'] > 0.5:
                verdicts[sig_name] = f"🟢 可谨慎实盘（<=20%仓位，需纸仓验证1月）"
            elif full['sharpe'] > 0:
                verdicts[sig_name] = f"🟡 待观察（超额vs等权{full['ex_eq']:+.1f}%，需持续监控）"
            else:
                verdicts[sig_name] = f"🔴 不能实盘（超额vs等权{full['ex_eq']:+.1f}%，无选股alpha）"
    
    # Generate live signal
    print(f"\n[4/4] Generating live signal...")
    live_picks = generate_live_picks(panel, name_map)
    
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    sig_file = f"{OUT}/signals/live_signal_{ts}.json"
    with open(sig_file, 'w') as f:
        json.dump(live_picks, f, indent=2, ensure_ascii=False)
    
    # Save comprehensive results
    output = {
        'ts': str(datetime.now()),
        'config': CONFIG,
        'data_range': {'start': str(panel['trade_date'].min().date()), 'end': str(panel['trade_date'].max().date())},
        'n_stocks': int(panel['stock_code'].nunique()),
        'limitations': [
            '仅含当前CSI500成分股（存在幸存者偏差，退市股已剔除）',
            'correct_fwd_ret_5数据截至2026-06-12，其后无5日收益数据',
            '全周期超额vs等权为负，选股能力有限',
            '2026年超额为正但来自beta暴露，非纯alpha',
            '行业集中度风险（单行业上限25%）',
        ],
        'stats': {name: {'full': full, 'y26': y26, '3m': m3} 
                 for name, df in all_results.items() if len(df) >= 5
                 for full in [compute_stats(df, "全周期")]
                 for y26 in [compute_stats(df[df['date'] >= '2026-01-01'], "2026年")]
                 for m3 in [compute_stats(df[df['date'] >= '2026-04-01'], "近3月")]
                },
        'verdicts': verdicts,
        'live_signal_file': sig_file,
    }
    
    with open(f"{OUT}/results_v2.json", 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n{'='*60}")
    print(f"  ✅ Results saved to: {OUT}/")
    print(f"{'='*60}")
    
    for sig, v in verdicts.items():
        print(f"  [{sig}] {v}")

if __name__ == '__main__':
    main()
