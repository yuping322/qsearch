#!/usr/bin/env python3
"""
深度因子分析 v2: 分离样本验证 + 聚类 + 稳定性 + 最终报告
"""
import sys
sys.path.insert(0, '/Users/yuping/Downloads/git/analysis_v2')
sys.path.insert(0, '/Users/yuping/Downloads/git/qsearch')

import json, os, warnings, glob
from datetime import datetime
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import cluster
from scipy.spatial.distance import squareform

warnings.filterwarnings('ignore')

QSROOT = Path('/Users/yuping/Downloads/git/qsearch')
PUBLISH_DIR = QSROOT / 'factor' / 'publish' / 'v7_20260623_因子全景评估与策略发布_analysis_v2框架'
MARKET_DIR = Path('/Users/yuping/Downloads/git/analysis_v2/data_cache/market_data/daily/stock_daily')
OUT_DIR = QSROOT / 'factor' / 'v8_20260623_因子综合评价与最优策略发布'
TIMESTAMP = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# ── 1. Data ──────────────────────────────────────────────────────
print("=== 1. Load data ===")
sig = pd.read_parquet(PUBLISH_DIR / 'daily_data/FACTOR_SIGNALS_CSI500.parquet')
factor_cols = [c for c in sig.columns if c not in ('trade_date','stock_code','universe')]
print(f"  {len(factor_cols)} factors")

panels = {}
for fc in factor_cols:
    p = sig.pivot_table(index='trade_date', columns='stock_code', values=fc)
    panels[fc] = p.sort_index().sort_index(axis=1)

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
ret_1d = close_panel.pct_change().shift(-1)
ret_5d = close_panel.pct_change(5).shift(-5)

# ── 2. Train/Test IC ────────────────────────────────────────────
print("\n=== 2. Train/Test IC ===")
train_end = pd.Timestamp('2024-12-31')
test_start = pd.Timestamp('2025-01-01')

ic_all = {}
for fn in factor_cols:
    panel = panels[fn]
    cd = panel.index.intersection(ret_1d.index)
    cs = panel.columns.intersection(ret_1d.columns)
    fp = panel.loc[cd, cs]
    r1 = ret_1d.loc[cd, cs]
    r5 = ret_5d.loc[cd, cs]
    if len(fp) < 60 or fp.shape[1] < 30:
        continue
    
    ic1d = fp.rank(axis=1).corrwith(r1.rank(axis=1), axis=1).dropna()
    ic5d = fp.rank(axis=1).corrwith(r5.rank(axis=1), axis=1).dropna()
    
    # Split by date
    idx_train = ic1d.index <= train_end
    idx_test = ic1d.index >= test_start
    idx5_train = ic5d.index <= train_end
    idx5_test = ic5d.index >= test_start
    
    ic_all[fn] = {
        'ic_mean': float(ic1d.mean()),
        'ic_ir': float(ic1d.mean() / ic1d.std(ddof=1)) if ic1d.std(ddof=1) > 1e-10 else 0,
        'ic_pos': float((ic1d > 0).mean()),
        'ic_mean_train': float(ic1d[idx_train].mean()),
        'ic_ir_train': float(ic1d[idx_train].mean() / ic1d[idx_train].std(ddof=1)) if idx_train.sum() > 10 and ic1d[idx_train].std(ddof=1) > 1e-10 else 0,
        'ic_mean_test': float(ic1d[idx_test].mean()),
        'ic_ir_test': float(ic1d[idx_test].mean() / ic1d[idx_test].std(ddof=1)) if idx_test.sum() > 10 and ic1d[idx_test].std(ddof=1) > 1e-10 else 0,
        'ic_decay': float(ic1d[idx_train].mean()) - float(ic1d[idx_test].mean()),
        'ic_5d_mean': float(ic5d.mean()),
        'ic_5d_ir': float(ic5d.mean() / ic5d.std(ddof=1)) if ic5d.std(ddof=1) > 1e-10 else 0,
    }

ic_df = pd.DataFrame(ic_all).T.sort_values('ic_ir', ascending=False)

print(f"  Top 10 (full IR):")
for i, (n, r) in enumerate(ic_df.head(10).iterrows()):
    print(f"    {i+1:2d}. {n:25s} IR={r['ic_ir']:.3f}  IC={r['ic_mean']:.4f}  TrainIC={r['ic_mean_train']:.4f}  TestIC={r['ic_mean_test']:.4f}")

print(f"\n  Top 10 (test IR):")
test_top = ic_df.sort_values('ic_ir_test', ascending=False).head(10)
for i, (n, r) in enumerate(test_top.iterrows()):
    print(f"    {i+1:2d}. {n:25s} TestIR={r['ic_ir_test']:.3f}  TrainIR={r['ic_ir_train']:.3f}  Decay={r['ic_decay']:.4f}")

# IC stability tiers
stability_tiers = {}
for fn, r in ic_df.iterrows():
    if r['ic_ir_test'] > 0.15 and r['ic_ir'] > 0.15:
        stability_tiers[fn] = 'A+'
    elif r['ic_ir_test'] > 0.10 and r['ic_ir'] > 0.10:
        stability_tiers[fn] = 'A'
    elif r['ic_ir'] > 0.15:
        stability_tiers[fn] = 'B'  # good in-sample
    elif r['ic_ir'] > 0.10:
        stability_tiers[fn] = 'C'
    else:
        stability_tiers[fn] = 'D'

a_plus = [k for k, v in stability_tiers.items() if v == 'A+']
print(f"\n  A+ stable factors ({len(a_plus)}): {', '.join(a_plus[:8])}{'...' if len(a_plus)>8 else ''}")

# ── 3. Clustering ───────────────────────────────────────────────
print(f"\n=== 3. Factor Clustering ===")
top25 = ic_df.head(25).index.tolist()
n = len(top25)
corr_pairs = []
for f1, f2 in combinations(top25, 2):
    p1, p2 = panels[f1], panels[f2]
    cd = p1.index.intersection(p2.index).intersection(ret_1d.index)
    cs = p1.columns.intersection(p2.columns)
    if len(cs) < 10:
        continue
    c = p1.loc[cd, cs].rank(axis=1).corrwith(p2.loc[cd, cs].rank(axis=1), axis=1)
    corr_pairs.append((f1, f2, float(c.mean())))
corr_mat = np.eye(n)
name_to_idx = {n: i for i, n in enumerate(top25)}
for f1, f2, c in corr_pairs:
    i, j = name_to_idx[f1], name_to_idx[f2]
    corr_mat[i, j] = corr_mat[j, i] = c

dist = 1 - np.abs(corr_mat)
np.fill_diagonal(dist, 0)
condensed = squareform(dist)
linkage = cluster.hierarchy.average(condensed)
clusters = cluster.hierarchy.fcluster(linkage, 0.5, criterion='distance')
n_clust = len(set(clusters))
print(f"  {n_clust} clusters:")
for cid in range(1, n_clust + 1):
    members = [top25[i] for i in range(n) if clusters[i] == cid]
    print(f"    C{cid}: {', '.join(members)}")

# ── 4. Monthly IC Stability ─────────────────────────────────────
print(f"\n=== 4. Monthly IC Stability ===")
stab = {}
for fn in top25:
    panel = panels[fn]
    cd = panel.index.intersection(ret_1d.index)
    cs = panel.columns.intersection(ret_1d.columns)
    fp = panel.loc[cd, cs]
    ic1d = fp.rank(axis=1).corrwith(ret_1d.loc[cd, cs].rank(axis=1), axis=1).dropna()
    ic_m = ic1d.groupby(pd.Grouper(freq='ME')).mean()
    ic_q = ic1d.groupby(pd.Grouper(freq='QE')).mean()
    stab[fn] = {
        'ic_monthly_mean': float(ic_m.mean()),
        'ic_monthly_ir': float(ic_m.mean() / ic_m.std(ddof=1)) if len(ic_m) > 3 and ic_m.std(ddof=1) > 1e-10 else 0,
        'ic_quarterly_pos': float((ic_q > 0).mean()),
        'ic_daily_ac': float(ic1d.autocorr()),
    }
stab_df = pd.DataFrame(stab).T.sort_values('ic_monthly_ir', ascending=False)
print(f"  Top 10 (monthly stability):")
for idx_s, (fn_name, r) in enumerate(stab_df.head(10).iterrows()):
    print(f"    {idx_s+1:2d}. {fn_name:25s} MoIC={r['ic_monthly_mean']:.4f}  MoIR={r['ic_monthly_ir']:.3f}  QtrPos={r['ic_quarterly_pos']:.0%}")

# ── 5. Strategy Backtest ────────────────────────────────────────
print(f"\n=== 5. Strategy Backtest (train/test + cost) ===")

def bt(factors, weights, panel_dict, ret, top_pct=0.10, cost=0.0015):
    cs = None
    for fn in factors:
        cs = set(panel_dict[fn].columns) if cs is None else cs.intersection(panel_dict[fn].columns)
    cs = sorted(cs)
    cd = None
    for fn in factors:
        d = set(panel_dict[fn].index)
        cd = d if cd is None else cd.intersection(d)
    cd = sorted(pd.to_datetime(list(cd)))
    
    score = pd.DataFrame(0.0, index=cd, columns=cs)
    w_sum = sum(weights)
    for w, fn in zip(weights, factors):
        score += w / w_sum * panel_dict[fn].loc[cd, cs]
    
    cutoff = score.rank(axis=1, pct=True) > (1 - top_pct)
    dr = ret.loc[cd, cs]
    pr = (dr * cutoff).sum(axis=1) / cutoff.sum(axis=1)
    pr = pr.fillna(0)
    prev = cutoff.shift(1).fillna(False)
    to = (cutoff != prev).sum(axis=1) / cutoff.sum(axis=1).clip(1)
    pr = pr - cost * to
    
    train = pr[pr.index <= train_end]
    test = pr[pr.index >= test_start]
    
    def stats(s):
        ar = float(s.mean() * 252)
        av = float(s.std() * np.sqrt(252))
        sh = ar / av if av > 1e-10 else 0
        cum = (1 + s).cumprod()
        dd = (cum / cum.cummax() - 1)
        return {'ann_ret': ar, 'sharpe': sh, 'mdd': float(dd.min()),
                'calmar': ar / abs(dd.min()) if abs(dd.min()) > 1e-10 else 0,
                'win_rate': float((s > 0).mean())}
    
    return {
        'full': stats(pr), 'train': stats(train), 'test': stats(test),
        'avg_turnover': float(to.mean())
    }

strategies_spec = {
    'S1_价值低波防御': (['pb_inv','low_vol_20','low_vol_60','vwap_ratio'], [0.30,0.30,0.20,0.20], '防御型'),
    'S2_多源Alpha': (['pb_inv','turnover_reverse','high_pct_52w','net_inflow_20'], [0.30,0.25,0.25,0.20], 'Alpha驱动'),
    'S3_低波资金流': (['low_vol_20','low_vol_60','net_inflow_20','turnover_reverse','pb_inv'], [0.25,0.15,0.20,0.20,0.20], '均衡'),
    'S4_价值趋势': (['pb_inv','high_pct_52w','vwap_ratio','mom_10'], [0.30,0.30,0.25,0.15], '趋势跟踪'),
    'S5_学术精选': (['ac_value_pb','ac_low_vol','ac_52w_high','ac_mom_reversal','ac_fscore'], [0.25,0.25,0.25,0.15,0.10], '学术'),
}

strat_results = {}
for s_name, (fac, wt, desc) in strategies_spec.items():
    r = bt(fac, wt, panels, ret_1d)
    strat_results[s_name] = {**r, 'desc': desc}
    f, tr, te = r['full'], r['train'], r['test']
    print(f"  {s_name:15s}: Full Sharp={f['sharpe']:.3f} Ann={f['ann_ret']:.1%} DD={f['mdd']:.1%} Calmar={f['calmar']:.3f}")
    print(f"                  TrainS={tr['sharpe']:.3f} TestS={te['sharpe']:.3f} Turn={r['avg_turnover']:.1%}")

ranked = sorted(strat_results.items(), key=lambda x: x[1]['test']['sharpe'], reverse=True)
best_name, best_r = ranked[0]

# ── 6. Update publication ──────────────────────────────────────
print(f"\n=== 6. Update publication ===")

# strategy.json (full detail)
out_strat = {
    'release': 'v8', 'release_date': '20260623', 'pool': 'csi500',
    'period': '2021-01 ~ 2026-06', 'train_period': '2021-01 ~ 2024-12', 'test_period': '2025-01 ~ 2026-06',
    'factors_46': factor_cols, 'strategies': {},
}
for sn, sr in strat_results.items():
    out_strat['strategies'][sn] = {
        'description': sr['desc'],
        'factors': strategies_spec[sn][0], 'weights': strategies_spec[sn][1],
        'full': {k: round(v, 4) for k, v in sr['full'].items()},
        'train': {k: round(v, 4) for k, v in sr['train'].items()},
        'test': {k: round(v, 4) for k, v in sr['test'].items()},
        'avg_turnover': round(sr['avg_turnover'], 4),
    }
with open(OUT_DIR / 'strategy.json', 'w', encoding='utf-8') as f:
    json.dump(out_strat, f, ensure_ascii=False, indent=2)

# comprehensive_analysis.json
analysis = {
    'release': 'v8', 'release_date': '20260623', 'generated_at': TIMESTAMP,
    'n_factors': len(factor_cols), 'n_trading_days': len(sig['trade_date'].unique()),
    'factor_clusters': {'n_clusters': int(n_clust),
        'cluster_members': {f'C{int(cid)}': [top25[i] for i in range(n) if int(clusters[i]) == int(cid)]
                            for cid in sorted(set(int(c) for c in clusters))}},
    'ic_summary': {
        'ic_mean_avg': round(float(ic_df['ic_mean'].mean()), 5),
        'ic_ir_avg': round(float(ic_df['ic_ir'].mean()), 4),
        'n_positive_ic': int((ic_df['ic_mean'] > 0).sum()),
        'n_stable_a_plus': len(a_plus),
    },
    'ic_stable_factors': {k: stability_tiers[k] for k in a_plus},
    'top_factors_by_ir': [{'name': n, 'ic_ir': round(r['ic_ir'], 3), 'ic_mean': round(r['ic_mean'], 5),
                            'test_ic_ir': round(r['ic_ir_test'], 3)}
                           for n, r in ic_df.head(15).iterrows()],
    'strategy_comparison': {
        sn: {'full_sharpe': round(sr['full']['sharpe'], 3), 'full_mdd': round(sr['full']['mdd'], 4),
             'test_sharpe': round(sr['test']['sharpe'], 3), 'test_ann_ret': round(sr['test']['ann_ret'], 4),
             'calmar': round(sr['full']['calmar'], 3), 'turnover': round(sr['avg_turnover'], 4)}
        for sn, sr in ranked
    },
    'best_strategy': {
        'name': best_name, 'desc': best_r['desc'],
        'factors': strategies_spec[best_name][0], 'weights': strategies_spec[best_name][1],
        'full_sharpe': round(best_r['full']['sharpe'], 3), 'full_calmar': round(best_r['full']['calmar'], 3),
        'test_sharpe': round(best_r['test']['sharpe'], 3), 'test_ann_ret': round(best_r['test']['ann_ret'], 4),
        'test_mdd': round(best_r['test']['mdd'], 4),
    },
    'reuse_path': f'factor/{OUT_DIR.name}/daily_data/FACTOR_SIGNALS_CSI500.parquet',
}
with open(OUT_DIR / 'comprehensive_analysis.json', 'w', encoding='utf-8') as f:
    json.dump(analysis, f, ensure_ascii=False, indent=2, default=str)

# factor_ranking.csv
rows = []
for rank, (name, row) in enumerate(ic_df.iterrows(), 1):
    rows.append({
        'rank': rank, 'factor': name,
        'ic_mean': round(row['ic_mean'], 5), 'ic_ir': round(row['ic_ir'], 3),
        'ic_pos': round(row['ic_pos'], 4),
        'ic_train': round(row['ic_mean_train'], 5), 'ic_ir_train': round(row['ic_ir_train'], 3),
        'ic_test': round(row['ic_mean_test'], 5), 'ic_ir_test': round(row['ic_ir_test'], 3),
        'ic_decay': round(row['ic_decay'], 5),
        'ic_5d_mean': round(row['ic_5d_mean'], 5), 'ic_5d_ir': round(row['ic_5d_ir'], 3),
        'stability_tier': stability_tiers.get(name, '?'),
    })
pd.DataFrame(rows).to_csv(OUT_DIR / 'factor_ranking.csv', index=False)

# README
readme = f"""# v8 因子综合评价与最优策略发布

> 因子池: CSI500 (46因子, {sig['trade_date'].nunique()}交易日)
> 框架: qsearch factor + analysis_v2  |  路径: `factor/{OUT_DIR.name}/`

## 目录结构

```
{OUT_DIR.name}/
├── README.md                   # 本文件
├── strategy.json               # 策略定义(trian/test分离验证)
├── factor_ranking.csv          # 因子排名(含trian/test IC)
├── comprehensive_analysis.json # 综合分析(集群/稳定性/推荐)
├── verify_v8.py                # 完整性验证
├── factors/                    # 因子明细
└── daily_data/                 # 因子信号(核心可复用数据)
    └── FACTOR_SIGNALS_CSI500.parquet  # 46因子截面rank(0~1)
```

## 因子评估

| 指标 | 值 |
|------|-----|
| 正IC因子 | {int((ic_df['ic_mean'] > 0).sum())}/{len(ic_df)} |
| 平均IC | {ic_df['ic_mean'].mean():.4f} |
| 平均IC IR | {ic_df['ic_ir'].mean():.3f} |
| A+稳定因子(双样本有效) | {len(a_plus)}个 |
| 因子集群 | {n_clust}个 |

## 策略对比 (含trian/test分样本验证)

| 策略 | 全期Sharp | 训练Sharp | 测试Sharp | 全期MDD | Calmar | 换手率 |
|:----|:---------:|:---------:|:---------:|:------:|:-----:|:-----:|
"""
for sn, sr in sorted(strat_results.items(), key=lambda x: x[1]['test']['sharpe'], reverse=True):
    readme += f"| **{sn}** | {sr['full']['sharpe']:.3f} | {sr['train']['sharpe']:.3f} | {sr['test']['sharpe']:.3f} | {sr['full']['mdd']:.1%} | {sr['full']['calmar']:.3f} | {sr['avg_turnover']:.1%} |\n"

readme += f"""
## 🏆 最优推荐: {best_name}

**因子权重**: {', '.join(f'{fn}({wt:.0%})' for fn, wt in zip(strategies_spec[best_name][0], strategies_spec[best_name][1]))}
**全期**: Sharpe={best_r['full']['sharpe']:.3f} 年化={best_r['full']['ann_ret']:.1%} MDD={best_r['full']['mdd']:.1%}
**测试期(2025+)**: Sharpe={best_r['test']['sharpe']:.3f} 年化={best_r['test']['ann_ret']:.1%}

## A+稳定因子推荐 (trian+test均有效)

| 因子 | 全期IC IR | 测试IC IR | 说明 |
|:----|:--------:|:--------:|:----|
"""
for fn in a_plus:
    r = ic_df.loc[fn]
    readme += f"| {fn:20s} | {r['ic_ir']:.3f} | {r['ic_ir_test']:.3f} | IR={r['ic_ir']:.2f} IC={r['ic_mean']:.4f} |\n"

readme += f"""
## 复用方式

```python
import pandas as pd
signals = pd.read_parquet('factor/{OUT_DIR.name}/daily_data/FACTOR_SIGNALS_CSI500.parquet')
# 46个因子, 每日截面rank(0~1), 可直接加权合成策略
```

## 注意事项
- 因子信号为截面排名值 (0~1)
- 策略: 加权Top10%选股, 持有1天, 单边成本0.15%
- 训练: 2021~2024 | 测试: 2025~2026 (分样本验证)
"""
with open(OUT_DIR / 'README.md', 'w') as f:
    f.write(readme)

print(f"\n✅ 发布包更新完成: {OUT_DIR}")
print(f"{'='*60}")
print(f"DONE: {TIMESTAMP}")
