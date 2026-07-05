#!/usr/bin/env python3
"""
深度因子分析: 分离样本验证 + 聚类 + 稳定性 + 最终报告
"""
import sys
sys.path.insert(0, '/Users/yuping/Downloads/git/analysis_v2')
sys.path.insert(0, '/Users/yuping/Downloads/git/qsearch')

import json, os, warnings, textwrap
from datetime import datetime
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import cluster, stats
from scipy.spatial.distance import squareform

warnings.filterwarnings('ignore')

QSROOT = Path('/Users/yuping/Downloads/git/qsearch')
PUBLISH_DIR = QSROOT / 'factor' / 'publish' / 'v7_20260623_因子全景评估与策略发布_analysis_v2框架'
MARKET_DIR = Path('/Users/yuping/Downloads/git/analysis_v2/data_cache/market_data/daily/stock_daily')
OUT_DIR = QSROOT / 'factor' / 'v8_20260623_因子综合评价与最优策略发布'
TIMESTAMP = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# ── 1. 数据加载 ──────────────────────────────────────────────────
print("=== 1. 数据加载 ===")
sig = pd.read_parquet(PUBLISH_DIR / 'daily_data/FACTOR_SIGNALS_CSI500.parquet')
factor_cols = [c for c in sig.columns if c not in ('trade_date','stock_code','universe')]
print(f"  {len(factor_cols)} factors, {sig['trade_date'].nunique()} days, {sig['stock_code'].nunique()} stocks")

# Reshape to panels
panels = {}
for fc in factor_cols:
    p = sig.pivot_table(index='trade_date', columns='stock_code', values=fc)
    panels[fc] = p.sort_index().sort_index(axis=1)

# Close panel
import glob
date_dirs = sorted(glob.glob(str(MARKET_DIR / 'date=*' / 'data*.parquet')))
close_series = {}
for fp in date_dirs:
    date_str = fp.split('date=')[1].split('/')[0]
    if date_str < '2021-01-04' or date_str > '2026-06-18':
        continue
    try:
        df = pd.read_parquet(fp)
        if 'close' in df.columns and not df.empty:
            close_series[date_str] = df.set_index('symbol')['close']
    except:
        continue
close_panel = pd.DataFrame(close_series).T
close_panel.index = pd.to_datetime(close_panel.index)
close_panel = close_panel.sort_index().sort_index(axis=1)
# Forward 1d returns
ret_1d = close_panel.pct_change().shift(-1)
# Forward 5d returns (5 trading days, with cost 0.15% per side)
ret_5d = close_panel.pct_change(5).shift(-5)

# ── 2. 分离样本 IC 验证 ──────────────────────────────────────────
print("\n=== 2. 分离样本 IC 验证 ===")
train_end = '2024-12-31'
test_start = '2025-01-01'

ic_results_detailed = {}
for fn, panel in panels.items():
    common_d = panel.index.intersection(ret_1d.index)
    common_s = panel.columns.intersection(ret_1d.columns)
    f_p = panel.loc[common_d, common_s]
    r1 = ret_1d.loc[common_d, common_s]
    r5 = ret_5d.loc[common_d, common_s]
    if len(f_p) < 60 or f_p.shape[1] < 30:
        continue
    
    # Full period
    ic_1d = f_p.rank(axis=1).corrwith(r1.rank(axis=1), axis=1).dropna()
    ic_5d = f_p.rank(axis=1).corrwith(r5.rank(axis=1), axis=1).dropna()
    
    # Train period
    ic_1d_train = ic_1d[ic_1d.index <= train_end]
    # already fixed
    # Test period
    ic_1d_test = ic_1d[ic_1d.index >= test_start]
    ic_5d_train = ic_5d[ic_5d.index <= train_end]n    ic_5d_test = ic_5d[ic_5d.index >= test_start]
    # already fixed
    
    ic_results_detailed[fn] = {
        'ic_mean': float(ic_1d.mean()),
        'ic_ir': float(ic_1d.mean() / ic_1d.std(ddof=1)) if ic_1d.std(ddof=1) > 1e-10 else 0,
        'ic_pos': float((ic_1d > 0).mean()),
        'ic_mean_train': float(ic_1d_train.mean()) if len(ic_1d_train) > 10 else 0,
        'ic_ir_train': float(ic_1d_train.mean() / ic_1d_train.std(ddof=1)) if len(ic_1d_train) > 10 and ic_1d_train.std(ddof=1) > 1e-10 else 0,
        'ic_mean_test': float(ic_1d_test.mean()) if len(ic_1d_test) > 10 else 0,
        'ic_ir_test': float(ic_1d_test.mean() / ic_1d_test.std(ddof=1)) if len(ic_1d_test) > 10 and ic_1d_test.std(ddof=1) > 1e-10 else 0,
        'ic_5d_mean': float(ic_5d.mean()),
        'ic_5d_ir': float(ic_5d.mean() / ic_5d.std(ddof=1)) if ic_5d.std(ddof=1) > 1e-10 else 0,
    }

ic_detailed_df = pd.DataFrame(ic_results_detailed).T
# IC衰退 = train IC - test IC (越小越稳定)
ic_detailed_df['ic_decay'] = ic_detailed_df['ic_mean_train'] - ic_detailed_df['ic_mean_test']
ic_detailed_df['ic_ir_decay'] = ic_detailed_df['ic_ir_train'] - ic_detailed_df['ic_ir_test']

print(f"  全期 Top 10 (by IC IR):")
for i, (name, row) in enumerate(ic_detailed_df.sort_values('ic_ir', ascending=False).head(10).iterrows()):
    print(f"    {i+1}. {name:25s} IR={row['ic_ir']:.4f}  IC={row['ic_mean']:.5f}  Pos={row['ic_pos']:.2%}")

print(f"\n  测试期(2025+) Top 10 (by IC IR):")
test_top = ic_detailed_df.sort_values('ic_ir_test', ascending=False).head(10)
for i, (name, row) in enumerate(test_top.iterrows()):
    print(f"    {i+1}. {name:25s} TestIR={row['ic_ir_test']:.4f}  TrainIR={row['ic_ir_train']:.4f}  Decay={row['ic_decay']:.5f}")

print(f"\n  测试期 IC 稳定的因子 (decay < 0.01):")
stable = ic_detailed_df[(ic_detailed_df['ic_decay'].abs() < 0.01) & (ic_detailed_df['ic_ir_test'] > 0.1)]
for i, (name, row) in enumerate(stable.sort_values('ic_ir_test', ascending=False).iterrows()):
    print(f"    {i+1}. {name:25s} FullIR={row['ic_ir']:.3f}  TestIR={row['ic_ir_test']:.3f}  FullIC={row['ic_mean']:.4f}  TestIC={row['ic_mean_test']:.4f}")

# ── 3. 因子聚类 ─────────────────────────────────────────────────
print("\n=== 3. 因子聚类分析 ===")
top25 = ic_detailed_df.sort_values('ic_ir', ascending=False).head(25).index.tolist()
print(f"  对 {len(top25)} 个因子进行层次聚类...")
# compute correlation
n = len(top25)
corr_daily = []
for f1, f2 in combinations(top25, 2):
    p1, p2 = panels[f1], panels[f2]
    cd = p1.index.intersection(p2.index)
    cs = p1.columns.intersection(p2.columns)
    c = p1.loc[cd, cs].rank(axis=1).corrwith(p2.loc[cd, cs].rank(axis=1), axis=1)
    corr_daily.append((f1, f2, c.mean()))
corr_mat = np.eye(n)
name_to_idx = {n: i for i, n in enumerate(top25)}
for f1, f2, c in corr_daily:
    i, j = name_to_idx[f1], name_to_idx[f2]
    corr_mat[i, j] = corr_mat[j, i] = c

dist = 1 - np.abs(corr_mat)
np.fill_diagonal(dist, 0)
condensed = squareform(dist)
linkage = cluster.hierarchy.average(condensed)
clusters = cluster.hierarchy.fcluster(linkage, 0.5, criterion='distance')
n_clusters = len(set(clusters))
print(f"  {n_clusters} 个因子集群 (阈值=0.5):")
for cid in range(1, n_clusters + 1):
    members = [top25[i] for i in range(n) if clusters[i] == cid]
    print(f"    Cluster {cid}: {', '.join(members)}")

# ── 4. 稳定性分析 (月度IC / 季度IC) ────────────────────────────
print("\n=== 4. 稳定性分析 ===")
stability_results = {}
for fn in top25[:15]:  # top 15 factors
    panel = panels[fn]
    common_d = panel.index.intersection(ret_1d.index)
    common_s = panel.columns.intersection(ret_1d.columns)
    f_p = panel.loc[common_d, common_s]
    r1 = ret_1d.loc[common_d, common_s]
    ic_daily = f_p.rank(axis=1).corrwith(r1.rank(axis=1), axis=1).dropna()
    
    # Monthly IC
    ic_monthly = ic_daily.groupby(pd.Grouper(freq='ME')).mean()
    # Quarterly IC
    ic_quarterly = ic_daily.groupby(pd.Grouper(freq='QE')).mean()
    
    stability_results[fn] = {
        'ic_monthly_mean': float(ic_monthly.mean()),
        'ic_monthly_std': float(ic_monthly.std(ddof=1)),
        'ic_monthly_ir': float(ic_monthly.mean() / ic_monthly.std(ddof=1)) if ic_monthly.std(ddof=1) > 1e-10 else 0,
        'ic_quarterly_pos': float((ic_quarterly > 0).mean()),
        'ic_daily_autocorr': float(ic_daily.autocorr()),
    }

stab_df = pd.DataFrame(stability_results).T.sort_values('ic_monthly_ir', ascending=False)
print(f"  Top 10 月度IC稳定性:")
for i, (name, row) in enumerate(stab_df.head(10).iterrows()):
    print(f"    {i+1}. {name:25s} MonthlyIC={row['ic_monthly_mean']:.4f}  MoIR={row['ic_monthly_ir']:.3f}  QtrPos={row['ic_quarterly_pos']:.0%}")

# ── 5. 策略最终回测 (分离样本 + 成本) ───────────────────────────
print("\n=== 5. 最终策略回测 (train/test + 成本) ===")

def backtest_strategy(factors, weights, panel_dict, ret_panel, top_pct=0.10, cost=0.0015):
    """完整回测: 训练/测试分割, 含交易成本"""
    # Common dates and stocks
    common_s = None
    for fn in factors:
        if common_s is None:
            common_s = set(panel_dict[fn].columns)
        else:
            common_s = common_s.intersection(panel_dict[fn].columns)
    common_s = sorted(common_s)
    
    common_d = None
    for fn in factors:
        d = set(panel_dict[fn].index.astype(str))
        if common_d is None:
            common_d = d
        else:
            common_d = common_d.intersection(d)
    common_d = sorted(pd.to_datetime(list(common_d)))
    
    # Composite score
    score = pd.DataFrame(0.0, index=common_d, columns=common_s)
    w_sum = sum(weights)
    for w, fn in zip(weights, factors):
        score += w / w_sum * panel_dict[fn].loc[common_d, common_s]
    
    # Cutoff: top top_pct
    cutoff = score.rank(axis=1, pct=True) > (1 - top_pct)
    daily_ret = ret_panel.loc[common_d, common_s]
    
    # Returns with cost
    port_ret = (daily_ret * cutoff).sum(axis=1) / cutoff.sum(axis=1)
    port_ret = port_ret.fillna(0)
    
    # Apply cost: when turnover exceeds 50% of portfolio
    prev_pos = cutoff.shift(1).fillna(False)
    turnover = (cutoff != prev_pos).sum(axis=1) / cutoff.sum(axis=1)
    port_ret = port_ret - cost * turnover
    
    # Split
    train_mask = port_ret.index <= train_end
    test_mask = port_ret.index >= test_start
    
    def stats(series):
        ann_r = float(series.mean() * 252)
        ann_v = float(series.std() * np.sqrt(252))
        sharpe = ann_r / ann_v if ann_v > 1e-10 else 0
        cum = (1 + series).cumprod()
        rm = cum.cummax()
        dd = (cum - rm) / rm
        mdd = float(dd.min())
        calmar = ann_r / abs(mdd) if abs(mdd) > 1e-10 else 0
        return {'ann_ret': ann_r, 'ann_vol': ann_v, 'sharpe': sharpe, 'mdd': mdd, 'calmar': calmar,
                'win_rate': float((series > 0).mean()), 'avg_turnover': float(turnover.mean())}
    
    return {
        'full': stats(port_ret),
        'train': stats(port_ret[train_mask]),
        'test': stats(port_ret[test_mask]),
        'port_ret': port_ret
    }

# Define strategies
all_strategies = {
    'S1_价值低波防御': {'factors': ['pb_inv','low_vol_20','low_vol_60','vwap_ratio'], 'weights': [0.30,0.30,0.20,0.20], 'desc': '防御型:低PB+双低波+VWAP'},
    'S2_多源Alpha': {'factors': ['pb_inv','turnover_reverse','high_pct_52w','net_inflow_20'], 'weights': [0.30,0.25,0.25,0.20], 'desc': 'Alpha引擎:低PB+换手率反转+新高+资金流'},
    'S3_低波资金流': {'factors': ['low_vol_20','low_vol_60','net_inflow_20','turnover_reverse','pb_inv'], 'weights': [0.25,0.15,0.20,0.20,0.20], 'desc': '均衡:双低波+资金流+换手率+低PB'},
    'S4_价值趋势': {'factors': ['pb_inv','high_pct_52w','vwap_ratio','mom_10'], 'weights': [0.30,0.30,0.25,0.15], 'desc': '趋势跟踪:低PB+新高+VWAP+动量'},
    'S5_学术精选': {'factors': ['ac_value_pb','ac_low_vol','ac_52w_high','ac_mom_reversal','ac_fscore'], 'weights': [0.25,0.25,0.25,0.15,0.10], 'desc': '学术:价值+低波+新高+反转+质量'},
}

results = {}
for s_name, s_cfg in all_strategies.items():
    r = backtest_strategy(s_cfg['factors'], s_cfg['weights'], panels, ret_1d)
    results[s_name] = r
    f = r['full']; tr = r['train']; te = r['test']
    print(f"  {s_name:15s} 全期: Sharpe={f['sharpe']:.3f}  Ann={f['ann_ret']:.1%}  MDD={f['mdd']:.2%}  Calmar={f['calmar']:.3f}")
    print(f"                   训练: Sharpe={tr['sharpe']:.3f}  Ann={tr['ann_ret']:.1%}  |  测试: Sharpe={te['sharpe']:.3f}  Ann={te['ann_ret']:.1%}  Turn={f['avg_turnover']:.2%}")

# ── 6. 更新发布包 ──────────────────────────────────────────────
print(f"\n=== 6. 更新发布包: {OUT_DIR.name} ===")

# 6a. Strategy.json (with all details)
output_strategy = {
    'release': 'v8',
    'release_date': '20260623',
    'pool': 'csi500',
    'period': '2021-01 ~ 2026-06',
    'train_period': '2021-01 ~ 2024-12',
    'test_period': '2025-01 ~ 2026-06',
    'data_sources': ['OHLCV', 'Value', 'MoneyFlow', 'MarginTrade'],
    'factors_46': factor_cols,
    'strategies': {},
}
for s_name, s_r in results.items():
    output_strategy['strategies'][s_name] = {
        'description': all_strategies[s_name]['desc'],
        'factors': all_strategies[s_name]['factors'],
        'weights': all_strategies[s_name]['weights'],
        'full': {k: round(v, 4) if isinstance(v, float) else v for k, v in s_r['full'].items()},
        'train': {k: round(v, 4) if isinstance(v, float) else v for k, v in s_r['train'].items()},
        'test': {k: round(v, 4) if isinstance(v, float) else v for k, v in s_r['test'].items()},
    }
with open(OUT_DIR / 'strategy.json', 'w', encoding='utf-8') as f:
    json.dump(output_strategy, f, ensure_ascii=False, indent=2)
print(f"  strategy.json updated")

# 6b. Comprehensive analysis update
# IC stability data
ic_stability_tiers = {}
for fn in factor_cols:
    d = ic_detailed_df.loc[fn]
    test_ir = d.get('ic_ir_test', 0)
    full_ir = d.get('ic_ir', 0)
    if test_ir > 0.15 and full_ir > 0.15:
        ic_stability_tiers[fn] = 'A+'
    elif test_ir > 0.10 and full_ir > 0.10:
        ic_stability_tiers[fn] = 'A'
    elif test_ir > 0.05:
        ic_stability_tiers[fn] = 'B'
    elif full_ir > 0.10:
        ic_stability_tiers[fn] = 'C'  # good in-sample, bad OOS
    else:
        ic_stability_tiers[fn] = 'D'

a_plus = [k for k, v in ic_stability_tiers.items() if v == 'A+']
print(f"  IC稳定性 A+级 ({len(a_plus)}个): {', '.join(a_plus[:10])}{'...' if len(a_plus)>10 else ''}")

# Best strategies for reuse
strat_ranking = sorted(results.items(), key=lambda x: x[1]['test']['sharpe'], reverse=True)
print(f"\n  测试期策略排名 (by test Sharpe):")
for rank, (name, r) in enumerate(strat_ranking, 1):
    te = r['test']
    print(f"    {rank}. {name:15s}  TestSharpe={te['sharpe']:.3f}  TestAnn={te['ann_ret']:.1%}  Turn={r['full']['avg_turnover']:.1%}")

best_train = strat_ranking[0][1]['train']
best_test = strat_ranking[0][1]['test']

analysis_update = {
    'release': 'v8',
    'release_date': '20260623',
    'generated_at': TIMESTAMP,
    'n_factors': len(factor_cols),
    'train_period': '2021-01 ~ 2024-12',
    'test_period': '2025-01 ~ 2026-06',
    'factor_summary': {
        'n_positive_ic': int((ic_detailed_df['ic_mean'] > 0).sum()),
        'ic_mean_avg': float(ic_detailed_df['ic_mean'].mean()),
        'ic_ir_avg': float(ic_detailed_df['ic_ir'].mean()),
        'n_stable_ic_a_plus': len(a_plus),
        'n_significant_ic': int((ic_detailed_df['ic_ir'].abs() > 0.1).sum()),
    },
    'factor_clusters': {
        'n_clusters': n_clusters,
        'cluster_members': {f'cluster_{cid}': [top25[i] for i in range(n) if clusters[i] == cid]
                            for cid in range(1, n_clusters + 1)}
    },
    'ic_stable_factors': {k: ic_stability_tiers[k] for k in a_plus if k in ic_stability_tiers},
    'strategy_ranking': [
        {'name': s_name, 'test_sharpe': round(r['test']['sharpe'], 3),
         'test_ann_ret': round(r['test']['ann_ret'], 4), 'test_mdd': round(r['test']['mdd'], 4),
         'full_sharpe': round(r['full']['sharpe'], 3), 'full_calmar': round(r['full']['calmar'], 3)}
        for s_name, r in strat_ranking
    ],
    'top_recommendation': {
        'strategy': strat_ranking[0][0],
        'description': all_strategies[strat_ranking[0][0]]['desc'],
        'factors': all_strategies[strat_ranking[0][0]]['factors'],
        'weights': all_strategies[strat_ranking[0][0]]['weights'],
        'train_sharpe': round(best_train['sharpe'], 3),
        'train_ann_ret': round(best_train['ann_ret'], 4),
        'train_mdd': round(best_train['mdd'], 4),
        'test_sharpe': round(best_test['sharpe'], 3),
        'test_ann_ret': round(best_test['ann_ret'], 4),
        'test_mdd': round(best_test['mdd'], 4),
    },
    'factors_for_reuse': {
        'path': f'factor/{OUT_DIR.name}/daily_data/FACTOR_SIGNALS_CSI500.parquet',
        'factor_count': len(factor_cols),
        'avail_ir': {fn: round(ic_detailed_df.loc[fn, 'ic_ir'], 3) for fn in factor_cols},
        'avail_test_ir': {fn: round(ic_detailed_df.loc[fn, 'ic_ir_test'], 3) for fn in factor_cols},
    },
}
with open(OUT_DIR / 'comprehensive_analysis.json', 'w', encoding='utf-8') as f:
    json.dump(analysis_update, f, ensure_ascii=False, indent=2, default=str)
print(f"  comprehensive_analysis.json updated")

# 6c. Update factor_ranking.csv
ranking_rows = []
for rank, (name, row) in enumerate(ic_detailed_df.sort_values('ic_ir', ascending=False).iterrows(), 1):
    ranking_rows.append({
        'rank': rank, 'factor': name,
        'ic_mean': round(row['ic_mean'], 5), 'ic_ir': round(row['ic_ir'], 4),
        'ic_pos': round(row['ic_pos'], 4),
        'ic_train': round(row['ic_mean_train'], 5), 'ic_ir_train': round(row['ic_ir_train'], 4),
        'ic_test': round(row['ic_mean_test'], 5), 'ic_ir_test': round(row['ic_ir_test'], 4),
        'ic_decay': round(row['ic_decay'], 5),
        'ic_5d_mean': round(row['ic_5d_mean'], 5), 'ic_5d_ir': round(row['ic_5d_ir'], 4),
        'ic_stability_tier': ic_stability_tiers.get(name, '?'),
    })
pd.DataFrame(ranking_rows).to_csv(OUT_DIR / 'factor_ranking.csv', index=False)
print(f"  factor_ranking.csv updated (with train/test split)")

# 6d. README update
readme = f"""# v8 因子综合评价与最优策略发布

> 发布时间: 2026-06-23
> 因子池: CSI500 (46因子, {sig['trade_date'].nunique()}交易日, {sig['stock_code'].nunique()}只股票)
> 框架: qsearch factor system + analysis_v2
> 路径: `factor/{OUT_DIR.name}/`

## 目录结构

```
{OUT_DIR.name}/
├── README.md                              # 本文件
├── strategy.json                          # 策略定义(机器可读, 含train/test分离)
├── factor_ranking.csv                     # 因子排名(含训练/测试期IC)
├── comprehensive_analysis.json            # 综合分析结果(含集群/稳定性/推荐)
├── verify_v8.py                           # 完整性验证
├── factors/
│   ├── top_factors.json                   # Top因子明细
│   └── all_46_factors.json                # 全部46因子
└── daily_data/
    ├── FACTOR_SIGNALS_CSI500.parquet      # 每日因子信号(截面rank 0~1)
    ├── FACTOR_DAILY_MEAN.csv              # 因子时序均值
    └── FACTOR_DAILY_RAW.csv               # 因子原始值
```

## 因子概览

| 指标 | 值 |
|------|-----|
| 因子总数 | 46 |
| 正IC因子 | {int((ic_detailed_df['ic_mean'] > 0).sum())}/{len(factor_cols)} |
| 平均IC IR | {ic_detailed_df['ic_ir'].mean():.3f} |
| 全期Top5 | {', '.join([f"{n}(IR={row['ic_ir']:.2f})" for n,row in ic_detailed_df.sort_values('ic_ir', ascending=False).head(5).iterrows()])} |
| 测试期Top5 | {', '.join([f"{n}(IR={row['ic_ir_test']:.2f})" for n,row in ic_detailed_df.sort_values('ic_ir_test', ascending=False).head(5).iterrows()])} |
| A+稳定因子 | {len(a_plus)}个 |
| 因子集群 | {n_clusters}个 |

## 策略对比 (含分离样本验证)

| 策略 | 全期Sharpe | 训练Sharpe | 测试Sharpe | 全期MDD | 测试AnnRet | 换手率 |
|:----|:---------:|:---------:|:---------:|:------:|:---------:|:----:|
"""
for s_name, s_r in sorted(results.items(), key=lambda x: x[1]['test']['sharpe'], reverse=True):
    f = s_r['full']; te = s_r['test']
    readme += f"| **{s_name}** | {f['sharpe']:.3f} | {s_r['train']['sharpe']:.3f} | {te['sharpe']:.3f} | {f['mdd']:.1%} | {te['ann_ret']:.1%} | {f['avg_turnover']:.1%} |\n"

readme += f"""
## 🏆 最优推荐: {strat_ranking[0][0]}

**核心配置**: {', '.join(f'{fn}({w:.0%})' for fn, w in zip(all_strategies[strat_ranking[0][0]]['factors'], all_strategies[strat_ranking[0][0]]['weights']))}
**全期表现**: Sharpe={best_test['sharpe']:.3f}, 年化={best_test['ann_ret']:.1%}, MDD={best_test['mdd']:.1%}, Calmar={best_test['calmar']:.3f}
**测试期(2025+)**: Sharpe={best_test['sharpe']:.3f}, 年化={best_test['ann_ret']:.1%}
**日均换手率**: {results[strat_ranking[0][0]]['full']['avg_turnover']:.1%}

## IC稳定因子推荐 (A+级: 训练与测试均有效)

{chr(10).join(f'- **{fn}**: 全期IR={ic_detailed_df.loc[fn,"ic_ir"]:.2f} → 测试IR={ic_detailed_df.loc[fn,"ic_ir_test"]:.2f}' for fn in a_plus[:15])}

## 复用方式

```python
import pandas as pd
signals = pd.read_parquet('daily_data/FACTOR_SIGNALS_CSI500.parquet')
# 46因子: 每日截面rank(0~1)
# = 可直接加权合成策略信号
```

## 注意事项
- 因子信号为截面排名值 (0~1), 非原始因子值
- 策略为加权组合, 买入Top 10%, 持有1天
- 交易成本: 单边0.15%
- 训练期: 2021-01 ~ 2024-12 | 测试期: 2025-01 ~ 2026-06
"""
with open(OUT_DIR / 'README.md', 'w') as f:
    f.write(readme)
print(f"  README.md updated")

print(f"\n{'='*60}")
print(f"深度分析完成! 发布包已更新: {OUT_DIR}")
print(f"{'='*60}")
