#!/usr/bin/env python3
"""
综合周度选股分析 Pipeline
最近3个月（2026-03-22 ~ 2026-06-22）逐周选股、收益、IC、回撤分析
数据中的 correct_fwd_ret_* 已经是百分比值（如 -0.9696 = -0.97%）
"""

import pandas as pd
import numpy as np
import json, os, warnings
from datetime import datetime
from collections import OrderedDict
warnings.filterwarnings('ignore')

OUT = '/Users/yuping/Downloads/git/qsearch/output/weekly_analysis'
os.makedirs(OUT, exist_ok=True)

print("=" * 80)
print("  综合周度选股分析 Pipeline")
print("  运行时间:", datetime.now())
print("=" * 80)

# ─────────────────────────────────────────────
# 1. 加载面板数据
# ─────────────────────────────────────────────
print("\n[1/6] 加载面板数据...")
panel_path = '/Users/yuping/Downloads/git/qsearch/data/panel_with_correct_returns_extended.parquet'
df = pd.read_parquet(panel_path)
# 返回收益已经是百分比值，转为小数用于计算
for c in ['correct_fwd_ret_1', 'correct_fwd_ret_5', 'correct_fwd_ret_10', 'correct_fwd_ret_20']:
    df[c] = df[c] / 100.0
print(f"  已加载 {len(df):,} 行 × {len(df.columns)} 列")
print(f"  日期范围: {df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")
print(f"  股票数量: {df['stock_code'].nunique()}, 交易日: {df['trade_date'].nunique()}")

# 股票名称
names_path = '/Users/yuping/Downloads/git/qsearch/data/stock_names.parquet'
stock_names = pd.read_parquet(names_path)
name_map = dict(zip(stock_names['stock_code'], stock_names['name']))
print(f"  已加载 {len(name_map)} 条股票名称映射")

# ─────────────────────────────────────────────
# 2. 过滤近3月 & 添加周标记
# ─────────────────────────────────────────────
print("\n[2/6] 过滤近3月数据并标记周别...")
cutoff = pd.Timestamp('2026-03-22')
df_3m = df[df['trade_date'] >= cutoff].copy()
print(f"  近3月数据: {len(df_3m):,} 行, {df_3m['trade_date'].nunique()} 交易日")

# ISO week
iso = df_3m['trade_date'].dt.isocalendar()
df_3m['year'] = iso['year'].astype(int)
df_3m['week'] = iso['week'].astype(int)
df_3m['week_label'] = df_3m['year'].astype(str) + '-W' + df_3m['week'].astype(str).str.zfill(2)

week_start_map = df_3m.groupby('week_label')['trade_date'].min().to_dict()
df_3m['week_start'] = df_3m['week_label'].map(week_start_map)

week_labels = sorted(df_3m['week_label'].unique())
print(f"  涉及 {len(week_labels)} 个交易周:")
for wl in week_labels:
    days = df_3m[df_3m['week_label'] == wl]['trade_date'].nunique()
    print(f"    {wl} ({week_start_map[wl].date()}) - {days} 交易日")

# ─────────────────────────────────────────────
# 3. 周度因子IC分析
# ─────────────────────────────────────────────
print("\n[3/6] 周度因子IC分析...")

signal_groups = OrderedDict([
    ('v9_pure_strev1', '纯因子_短期反转1d'),
    ('v9_pure_strev5', '纯因子_短期反转5d'),
    ('v9_pure_mom20', '纯因子_动量20d'),
    ('v9_pure_lowvol20', '纯因子_低波20d'),
    ('v9_pure_turnover', '纯因子_换手率'),
    ('v9_pure_amount', '纯因子_成交额'),
    ('v9_pure_vpretcorr20', '纯因子_VP反转相关'),
    ('v9_pure_closema20', '纯因子_收盘均线'),
    ('v9_comp_strev1', '复合_反转1d'),
    ('v9_rr_mom_lowvol_strev', 'RR_低波动量反转'),
    ('v9_nl_strev1', 'NL_反转1d'),
    ('v9_hyb_strev1', 'Hyb_反转1d'),
    ('v9_ensemble_stock', 'Ensemble_Stock'),
    ('v9_ensemble_ca', 'Ensemble_CA'),
    ('v9_ensemble_all', 'Ensemble_All'),
    ('v9_strong_ensemble', 'Strong_Ensemble'),
    ('v9_mega_ensemble', 'Mega_Ensemble'),
])

target_cols = ['correct_fwd_ret_1', 'correct_fwd_ret_5', 'correct_fwd_ret_10', 'correct_fwd_ret_20']

weekly_ic_records = []
for (wl, grp) in df_3m.groupby('week_label'):
    for sig_col, sig_name in signal_groups.items():
        for tc in target_cols:
            valid = grp[[sig_col, tc]].dropna()
            if len(valid) < 30:
                continue
            ic = valid[sig_col].corr(valid[tc], method='spearman')
            weekly_ic_records.append({
                'week_label': wl,
                'week_start': str(week_start_map[wl].date()),
                'signal': sig_name,
                'factor': sig_col,
                'target': tc,
                'ic': round(ic, 5),
                'n': len(valid),
            })

ic_df = pd.DataFrame(weekly_ic_records)
print(f"  共 {len(ic_df):,} 条IC记录")

print("\n  近3月各信号平均IC（vs 5日收益）:")
print("  {:<28} {:>10} {:>8} {:>8} {:>6} {:>6}".format('信号', 'Mean IC', 'Std IC', 'ICIR', 'Pos%', 'N'))
print("  " + "-"*70)
ic_5d = ic_df[ic_df['target'] == 'correct_fwd_ret_5'].copy()
for sig_col, sig_name in signal_groups.items():
    s_ic = ic_5d[ic_5d['factor'] == sig_col]
    if len(s_ic) < 3:
        continue
    mean_ic = s_ic['ic'].mean()
    std_ic = s_ic['ic'].std()
    pos_pct = (s_ic['ic'] > 0).mean() * 100
    print("  {:<28} {:>+10.4f} {:>8.4f} {:>+8.3f} {:>6.1f} {:>6}".format(
        sig_name[:26], mean_ic, std_ic, mean_ic/std_ic if std_ic>0 else 0, pos_pct, len(s_ic)))

# ─────────────────────────────────────────────
# 4. 周度选股表现
# ─────────────────────────────────────────────
print("\n[4/6] 周度选股表现分析...")

ensemble_signals = [
    ('v9_ensemble_stock', 'Ensemble_Stock'),
    ('v9_ensemble_ca', 'Ensemble_CA'),
    ('v9_ensemble_all', 'Ensemble_All'),
    ('v9_strong_ensemble', 'Strong_Ens'),
    ('v9_mega_ensemble', 'Mega_Ens'),
]

all_weekly_rets = []

for (wl, grp) in sorted(df_3m.groupby('week_label')):
    last_day = grp['trade_date'].max()
    week_data = grp[grp['trade_date'] == last_day].copy()
    if len(week_data) < 30:
        continue
    
    ws = week_start_map[wl].date()
    row = {
        'week_label': wl,
        'week_start': str(ws),
        'pick_date': str(last_day.date()),
        'n_stocks': len(week_data),
    }
    
    for sig_col, sig_name in ensemble_signals:
        sub = week_data.dropna(subset=[sig_col, 'correct_fwd_ret_5'])
        if len(sub) < 20:
            continue
        
        n_pick = max(5, min(20, int(len(sub) * 0.04)))
        top = sub.nlargest(n_pick, sig_col).copy()
        bot = sub.nsmallest(n_pick, sig_col).copy()
        
        row[f'{sig_name}_n'] = n_pick
        row[f'{sig_name}_top_ret1'] = round(float(top['correct_fwd_ret_1'].mean() * 100), 2)
        row[f'{sig_name}_bot_ret1'] = round(float(bot['correct_fwd_ret_1'].mean() * 100), 2)
        row[f'{sig_name}_spread1'] = round(row[f'{sig_name}_top_ret1'] - row[f'{sig_name}_bot_ret1'], 2)
        row[f'{sig_name}_win1'] = round(float((top['correct_fwd_ret_1'] > 0).mean() * 100), 1)
        
        row[f'{sig_name}_top_ret5'] = round(float(top['correct_fwd_ret_5'].mean() * 100), 2)
        row[f'{sig_name}_bot_ret5'] = round(float(bot['correct_fwd_ret_5'].mean() * 100), 2)
        row[f'{sig_name}_spread5'] = round(row[f'{sig_name}_top_ret5'] - row[f'{sig_name}_bot_ret5'], 2)
        row[f'{sig_name}_win5'] = round(float((top['correct_fwd_ret_5'] > 0).mean() * 100), 1)
        
        if 'correct_fwd_ret_10' in top.columns:
            row[f'{sig_name}_top_ret10'] = round(float(top['correct_fwd_ret_10'].mean() * 100), 2)
            row[f'{sig_name}_spread10'] = round(row[f'{sig_name}_top_ret10'] - float(bot['correct_fwd_ret_10'].mean() * 100), 2)
        
        # 选股明细
        picks_detail = []
        for i, (_, r) in enumerate(top.iterrows(), 1):
            nm = name_map.get(r['stock_code'], '')
            ind = r.get('industry', '')
            picks_detail.append({
                'rank': i,
                'stock_code': r['stock_code'],
                'stock_name': nm,
                'industry': ind,
                'score': round(float(r[sig_col]), 4),
                'ret_1d_pct': round(float(r['correct_fwd_ret_1'] * 100), 2) if not np.isnan(r['correct_fwd_ret_1']) else None,
                'ret_5d_pct': round(float(r['correct_fwd_ret_5'] * 100), 2) if not np.isnan(r['correct_fwd_ret_5']) else None,
            })
        row[f'{sig_name}_picks_detail'] = picks_detail
    
    all_weekly_rets.append(row)

weekly_df = pd.DataFrame(all_weekly_rets).sort_values('week_start').reset_index(drop=True)
print(f"  共 {len(weekly_df)} 周数据")

# 5日spread表
print("\n  近3月周度选股表现 (spread5/top_ret5/win5%):")
print("  注：收益单位为百分比(%)")
header = "  {:<12} {:<7}".format('周起始', '选股日')
for _, sn in ensemble_signals:
    header += " {:>26}".format(sn[:16])
print(header)
print("  " + "-"*(21 + 28*len(ensemble_signals)))

for _, row in weekly_df.iterrows():
    line = "  {:<12} {:<7}".format(row['week_start'], row['pick_date'][-5:])
    for sig_col, sig_name in ensemble_signals:
        sp = row.get(f'{sig_name}_spread5')
        tp = row.get(f'{sig_name}_top_ret5')
        wn = row.get(f'{sig_name}_win5')
        if sp is not None and not np.isnan(sp):
            line += " {:>+6.2f}/{:>+6.2f}/{:>3.0f}%".format(sp, tp, wn)
        else:
            line += " {:>26}".format('')
    print(line)

# 汇总统计
print("\n  近3月周度选股汇总:")
for sig_col, sig_name in ensemble_signals:
    spreads = weekly_df[f'{sig_name}_spread5'].dropna()
    top5    = weekly_df[f'{sig_name}_top_ret5'].dropna()
    wins    = weekly_df[f'{sig_name}_win5'].dropna()
    spr1    = weekly_df[f'{sig_name}_spread1'].dropna()
    top1    = weekly_df[f'{sig_name}_top_ret1'].dropna()
    if len(spreads) == 0:
        continue
    pos_rate = (spreads > 0).mean() * 100
    print(f"\n  [{sig_name}]")
    print(f"    5日多空spread: 均值={spreads.mean():+.2f}% | 正向率={pos_rate:.0f}% | 范围=[{spreads.min():+.1f}%, {spreads.max():+.1f}%]")
    print(f"    5日做多收益:   均值={top5.mean():+.2f}% | 胜率={wins.mean():.1f}%")
    print(f"    1日多空spread: 均值={spr1.mean():+.2f}% | 1日做多收益均值={top1.mean():+.2f}%")

# ─────────────────────────────────────────────
# 5. 逐周选股明细
# ─────────────────────────────────────────────
print("\n[5/6] 逐周选股明细（Mega_Ensemble Top 10）...")

for _, row in weekly_df.iterrows():
    picks = row.get('Mega_Ens_picks_detail')
    if not picks or not isinstance(picks, list) or len(picks) == 0:
        continue
    
    print(f"\n  === 周 {row['week_label']} (选股日 {row['pick_date']}) ===")
    print("  {:<4} {:<12} {:<10} {:<10} {:>8} {:>10} {:>10}".format(
        '#', '代码', '名称', '行业', '得分', '1日收益%', '5日收益%'))
    print("  " + "-"*70)
    
    for p in picks[:10]:
        name = (p['stock_name'] or '')[:8]
        ind = (p['industry'] or '')[:8]
        r1 = f"{p['ret_1d_pct']:+7.2f}" if p['ret_1d_pct'] is not None else '    NA '
        r5 = f"{p['ret_5d_pct']:+7.2f}" if p['ret_5d_pct'] is not None else '    NA '
        print("  {:<4} {:<12} {:<10} {:<10} {:>8.4f} {:>10} {:>10}".format(
            p['rank'], p['stock_code'], name, ind, p['score'], r1, r5))

# ─────────────────────────────────────────────
# 6. 回撤分析 + 累计净值
# ─────────────────────────────────────────────
print("\n[6/6] 累计收益与回撤分析...")

for sig_col, sig_name in ensemble_signals:
    top5 = weekly_df[f'{sig_name}_top_ret5'].dropna()
    if len(top5) < 3:
        continue
    
    # 转回小数用于计算净值
    top5_dec = top5.values / 100.0
    
    cum_nav = np.cumprod(1 + top5_dec)
    peak = np.maximum.accumulate(cum_nav)
    dd = (cum_nav - peak) / peak * 100
    max_dd = dd.min()
    
    n_weeks = len(cum_nav)
    total_ret = cum_nav[-1] - 1
    ann_ret = (1 + total_ret) ** (52 / n_weeks) - 1 if n_weeks > 0 else 0
    
    # 月度收益
    monthly_rets = []
    for i in range(0, len(top5_dec), 4):
        chunk = top5_dec[i:i+4]
        monthly_rets.append(np.prod(1 + chunk) - 1)
    monthly_series = pd.Series(monthly_rets)
    pos_months = (monthly_series > 0).mean() * 100 if len(monthly_series) > 0 else 0
    
    print(f"\n  [{sig_name}] 收益与回撤:")
    print(f"    总收益:    {total_ret*100:+7.2f}% ({n_weeks}周)")
    print(f"    年化收益:  {ann_ret*100:+7.2f}%")
    print(f"    最大回撤:  {max_dd:6.2f}%")
    print(f"    月胜率:    {pos_months:5.0f}%")
    
    sharpe = np.mean(top5_dec) / np.std(top5_dec) * np.sqrt(52) if np.std(top5_dec) > 0 else 0
    print(f"    夏普比:    {sharpe:6.2f}")
    
    calmar = ann_ret / abs(max_dd / 100) if max_dd != 0 else float('inf')
    print(f"    Calmar比:  {calmar:6.2f}")

# ─────────────────────────────────────────────
# 保存
# ─────────────────────────────────────────────
print("\n  保存结果...")

result = {
    'timestamp': str(datetime.now()),
    'date_range': ['2026-03-22', '2026-06-22'],
    'n_weeks': len(weekly_df),
    'n_stocks': int(df_3m['stock_code'].nunique()),
    'signal_summary': {},
    'weekly_performance': [],
    'weekly_picks_detail': {},
}

for sig_col, sig_name in ensemble_signals:
    top5 = weekly_df[f'{sig_name}_top_ret5'].dropna()
    if len(top5) == 0:
        continue
    top5_dec = top5.values / 100.0
    cum_nav = np.cumprod(1 + top5_dec)
    peak = np.maximum.accumulate(cum_nav)
    dd = ((cum_nav - peak) / peak * 100).min()
    total_ret = cum_nav[-1] - 1
    n_w = len(cum_nav)
    ann = (1 + total_ret) ** (52 / n_w) - 1 if n_w > 0 else 0
    sharpe = float(np.mean(top5_dec) / np.std(top5_dec) * np.sqrt(52)) if np.std(top5_dec) > 0 else 0
    calmar = ann / abs(dd / 100) if dd != 0 else float('inf')
    spreads = weekly_df[f'{sig_name}_spread5'].dropna()
    
    result['signal_summary'][sig_name] = {
        'total_return_pct': round(total_ret * 100, 2),
        'annualized_return_pct': round(ann * 100, 2),
        'max_drawdown_pct': round(float(dd), 2),
        'sharpe_ratio': round(sharpe, 2),
        'calmar_ratio': round(calmar, 2),
        'avg_spread_5d_pct': round(float(spreads.mean()), 2),
        'avg_top_ret_5d_pct': round(float(top5.mean()), 2),
        'spread_win_rate_pct': round(float((spreads > 0).mean() * 100), 1),
        'n_weeks': len(spreads),
    }

for _, r in weekly_df.iterrows():
    wk = {'week_label': r['week_label'], 'week_start': r['week_start'], 'pick_date': r['pick_date'], 'n_stocks': r['n_stocks']}
    for sig_col, sig_name in ensemble_signals:
        for k in ['spread1', 'spread5', 'top_ret1', 'top_ret5', 'win1', 'win5', 'n', 'spread10']:
            v = r.get(f'{sig_name}_{k}')
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                wk[f'{sig_name}_{k}'] = v
    result['weekly_performance'].append(wk)

for _, r in weekly_df.iterrows():
    wl = r['week_label']
    details = {}
    for sig_col, sig_name in ensemble_signals:
        picks = r.get(f'{sig_name}_picks_detail')
        if picks and isinstance(picks, list) and len(picks) > 0:
            details[sig_name] = picks[:10]
    result['weekly_picks_detail'][wl] = details

with open(os.path.join(OUT, 'comprehensive_weekly_results.json'), 'w') as f:
    json.dump(result, f, indent=2, ensure_ascii=False, default=str)
print(f"  结果保存至: {OUT}/comprehensive_weekly_results.json")

csv_path = os.path.join(OUT, 'weekly_performance.csv')
weekly_df.to_csv(csv_path, index=False)
print(f"  CSV表格: {csv_path}")

print()
print("=" * 80)
print("  分析完成!")
print("=" * 80)
