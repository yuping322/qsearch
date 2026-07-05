#!/usr/bin/env python3
"""
综合因子评估 + 策略优化 + 发布包生成

用法:
    cd /Users/yuping/Downloads/git/qsearch/factor
    python3 _comprehensive_evaluation.py

输出:
    v8_20260623_因子综合评价与最优策略发布/
"""
import sys
sys.path.insert(0, '/Users/yuping/Downloads/git/analysis_v2')
sys.path.insert(0, '/Users/yuping/Downloads/git/qsearch')

import json, os, shutil, time, warnings, textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

# ── 路径 ──────────────────────────────────────────────────────────
QSROOT = Path('/Users/yuping/Downloads/git/qsearch')
FACTOR_DIR = QSROOT / 'factor'
PUBLISH_DIR = FACTOR_DIR / 'publish' / 'v7_20260623_因子全景评估与策略发布_analysis_v2框架'
EVAL_DIR = FACTOR_DIR / 'evaluation'
OUT_DIR = FACTOR_DIR / f'v8_20260623_因子综合评价与最优策略发布'

MARKET_DIR = Path('/Users/yuping/Downloads/git/analysis_v2/data_cache/market_data/daily/stock_daily')
TIMESTAMP = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

print(f"[{TIMESTAMP}] 开始综合因子评估...")
print(f"  因子信号: {PUBLISH_DIR / 'daily_data/FACTOR_SIGNALS_CSI500.parquet'}")
print(f"  回测行情: {MARKET_DIR}")
print(f"  输出目录: {OUT_DIR}")

# ── 1. 加载因子信号 ─────────────────────────────────────────────
print("\n=== 1. 加载因子信号 ===")
sig = pd.read_parquet(PUBLISH_DIR / 'daily_data/FACTOR_SIGNALS_CSI500.parquet')
# 字段：trade_date, stock_code, universe, 46 factor columns
dates = sig['trade_date'].unique()
print(f"  数据范围: {dates[0]} ~ {dates[-1]} ({len(dates)} 交易日)")
print(f"  股票数: {sig['stock_code'].nunique()}")
factor_cols = [c for c in sig.columns if c not in ('trade_date','stock_code','universe')]
print(f"  因子数: {len(factor_cols)}")

# reshape to {factor: DataFrame[date x stock]}
print("  Reshaping to panel format...")
panels = {}
for fc in factor_cols:
    p = sig.pivot_table(index='trade_date', columns='stock_code', values=fc)
    # only keep stocks consistently covered
    mask = p.notna().sum(axis=1) >= p.shape[1] * 0.9
    p = p.loc[mask]
    panels[fc] = p.sort_index().sort_index(axis=1)
print(f"  Done. {len(panels)} panels loaded.")

# ── 2. 加载收盘价 → 计算收益率 ─────────────────────────────────
print("\n=== 2. 加载收盘价面板 ===")
import glob
date_dirs = sorted(glob.glob(str(MARKET_DIR / 'date=*' / 'data*.parquet')))
close_series = {}
for fp in date_dirs:
    date_str = fp.split('date=')[1].split('/')[0]
    if date_str < '2021-01-04' or date_str > '2026-06-18':
        continue
    try:
        df = pd.read_parquet(fp)
        if 'close' not in df.columns or df.empty:
            continue
        close_series[date_str] = df.set_index('symbol')['close']
    except:
        continue
close_panel = pd.DataFrame(close_series).T
close_panel.index = pd.to_datetime(close_panel.index)
close_panel = close_panel.sort_index().sort_index(axis=1)
print(f"  收盘面板: {close_panel.shape[0]} 天 x {close_panel.shape[1]} 股票")

# 计算 forward 1d/5d 收益
ret_1d = close_panel.pct_change().shift(-1)
ret_5d = close_panel.pct_change(5).shift(-5)

# ── 3. 计算各因子 IC ─────────────────────────────────────────────
print("\n=== 3. 计算各因子 IC ===")
ic_results = {}
for fn, panel in panels.items():
    common_d = panel.index.intersection(ret_1d.index)
    common_s = panel.columns.intersection(ret_1d.columns)
    f_p = panel.loc[common_d, common_s]
    r1 = ret_1d.loc[common_d, common_s]
    r5 = ret_5d.loc[common_d, common_s]
    if len(f_p) < 30 or f_p.shape[1] < 30:
        continue
    # Rank IC (Spearman correlation)
    ic_1d = f_p.rank(axis=1).corrwith(r1.rank(axis=1), axis=1).dropna()
    ic_5d = f_p.rank(axis=1).corrwith(r5.rank(axis=1), axis=1).dropna()
    ic_results[fn] = {
        '1d_mean': float(ic_1d.mean()),
        '1d_std': float(ic_1d.std(ddof=1)),
        '1d_ir': float(ic_1d.mean() / ic_1d.std(ddof=1)) if ic_1d.std(ddof=1) > 1e-10 else 0.0,
        '1d_pos_ratio': float((ic_1d > 0).mean()),
        '1d_n': len(ic_1d),
        '5d_mean': float(ic_5d.mean()),
        '5d_ir': float(ic_5d.mean() / ic_5d.std(ddof=1)) if ic_5d.std(ddof=1) > 1e-10 else 0.0,
        '5d_pos_ratio': float((ic_5d > 0).mean()),
        '5d_n': len(ic_5d),
    }

# 排序
ic_df = pd.DataFrame(ic_results).T
ic_df = ic_df.sort_values('1d_ir', ascending=False)
print(f"  Top 10 因子 (by IC IR 1d):")
for i, (name, row) in enumerate(ic_df.head(10).iterrows()):
    print(f"    {i+1}. {name:25s} IR={row['1d_ir']:.4f}  IC={row['1d_mean']:.5f}  Pos={row['1d_pos_ratio']:.2%}")

# ── 4. 计算因子分组收益 ─────────────────────────────────────────
print("\n=== 4. 计算因子分组收益 (Q1-Q5 spread) ===")
group_results = {}
for fn, panel in panels.items():
    common_d = panel.index.intersection(ret_1d.index)
    common_s = panel.columns.intersection(ret_1d.columns)
    f_p = panel.loc[common_d, common_s]
    r1 = ret_1d.loc[common_d, common_s]
    try:
        # 分5组
        q = f_p.rank(axis=1, pct=True)
        q1 = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
        q5 = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
        q1_ret = (r1 * q1).sum(axis=1) / q1.sum(axis=1)
        q5_ret = (r1 * q5).sum(axis=1) / q5.sum(axis=1)
        spread = (q5_ret - q1_ret).dropna()
        group_results[fn] = {
            'spread_mean': float(spread.mean()),
            'spread_ann': float(spread.mean() * 252),
            'spread_ir': float(spread.mean() / spread.std(ddof=1)) if spread.std(ddof=1) > 1e-10 else 0.0,
            'q1_ret_ann': float(q1_ret.mean() * 252),
            'q5_ret_ann': float(q5_ret.mean() * 252),
        }
    except:
        continue

gr_df = pd.DataFrame(group_results).T
gr_df = gr_df.sort_values('spread_ir', ascending=False)
print(f"  Top 10 因子 (by Spread IR):")
for i, (name, row) in enumerate(gr_df.head(10).iterrows()):
    print(f"    {i+1}. {name:25s} SpreadIR={row['spread_ir']:.4f}  AnnSpread={row['spread_ann']:.4%}  Q5={row['q5_ret_ann']:.2%}")

# ── 5. 因子相关性 + 聚类 ─────────────────────────────────────────
print("\n=== 5. 因子相关性分析 ===")
# 取20个最佳因子做相关性矩阵
top_n = min(20, len(factor_cols))
top_factors = ic_df.head(top_n).index.tolist()
from itertools import combinations
daily_corrs = []
for fn1, fn2 in combinations(top_factors, 2):
    p1 = panels[fn1]
    p2 = panels[fn2]
    common_d = p1.index.intersection(p2.index)
    common_s = p1.columns.intersection(p2.columns)
    corr = p1.loc[common_d, common_s].rank(axis=1).corrwith(
        p2.loc[common_d, common_s].rank(axis=1), axis=1)
    daily_corrs.append((fn1, fn2, corr.mean(), corr.std()))
corr_df = pd.DataFrame(daily_corrs, columns=['f1','f2','mean_corr','std_corr'])

print(f"  高相关对 (|ρ|>0.5):")
high_corr = corr_df[corr_df['mean_corr'].abs() > 0.5].sort_values('mean_corr', ascending=False)
for _, row in high_corr.iterrows():
    print(f"    {row['f1']:20s} vs {row['f2']:20s}: ρ={row['mean_corr']:.3f}")

# 低相关对 (|ρ|<0.2) = good for diversification
low_corr = corr_df[corr_df['mean_corr'].abs() < 0.2].sort_values('mean_corr')
print(f"  低相关对 (|ρ|<0.2): {len(low_corr)} 对")

# ── 6. 策略优化 ──────────────────────────────────────────────────
print("\n=== 6. 策略权重优化 ===")

# Load existing v7 strategy definitions
with open(PUBLISH_DIR / 'strategy.json') as f:
    v7_strategy = json.load(f)

# Strategy optimization candidates (we need low drawdown + high return)
# Strategy: find top factors with high IC IR, low correlation, good spread
# We'll design 3 strategies:
#   - S1: 稳健型 (价值+低波+资金流) — 低回撤
#   - S2: 积极型 (Alpha引擎+动量) — 高收益
#   - S3: 均衡型 (最优分散组合) — 最佳风险收益

def compute_strategy_bt(weights, factor_names, panels, ret_panel, top_pct=0.10):
    """计算策略收益率"""
    common_d = None
    for fn in factor_names:
        d = panels[fn].index
        if common_d is None:
            common_d = d
        else:
            common_d = common_d.intersection(d)
    common_d = sorted(common_d)
    common_s = panels[factor_names[0]].columns
    for fn in factor_names[1:]:
        common_s = common_s.intersection(panels[fn].columns)
    
    # Composite score
    score = pd.DataFrame(0.0, index=pd.to_datetime(common_d), columns=common_s)
    w_sum = sum(weights)
    for w, fn in zip(weights, factor_names):
        score += w / w_sum * panels[fn].loc[common_d, common_s]
    
    # Select top_pct stocks
    cutoff = score.rank(axis=1, pct=True) > (1 - top_pct)
    daily_ret = ret_panel.loc[common_d, common_s]
    port_ret = (daily_ret * cutoff).sum(axis=1) / cutoff.sum(axis=1)
    port_ret = port_ret.fillna(0)
    
    # Performance stats
    ann_ret = float(port_ret.mean() * 252)
    ann_vol = float(port_ret.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-10 else 0.0
    cum = (1 + port_ret).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    mdd = float(drawdown.min())
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-10 else 0.0
    win_rate = float((port_ret > 0).mean())
    
    return {k: v for k, v in locals().items() if k in ['ann_ret','ann_vol','sharpe','mdd','calmar','win_rate','port_ret']}

# Build the 3 strategies
# Since we're using rank signals (0~1), factors already normalized
strategies = {}
all_ret_panel = ret_1d  # Use 1d forward returns

# S1_价值低波防御 (low drawdown)
s1_factors = ['pb_inv', 'low_vol_20', 'low_vol_60', 'vwap_ratio']
s1_weights = [0.30, 0.30, 0.20, 0.20]
result1 = compute_strategy_bt(s1_weights, s1_factors, panels, all_ret_panel)
strategies['S1_价值低波防御'] = {
    'factors': s1_factors, 'weights': s1_weights,
    'description': '低PB + 双低波动 + VWAP偏离, 防御型最低回撤',
    **result1
}
del result1['port_ret']

# S2_多源Alpha (high return)
s2_factors = ['pb_inv', 'turnover_reverse', 'high_pct_52w', 'net_inflow_20']
s2_weights = [0.30, 0.25, 0.25, 0.20]
result2 = compute_strategy_bt(s2_weights, s2_factors, panels, all_ret_panel)
strategies['S2_多源Alpha'] = {
    'factors': s2_factors, 'weights': s2_weights,
    'description': '低PB + 换手率反转 + 52周新高 + 资金流, Alpha驱动',
    **result2
}
del result2['port_ret']

# S3_低波资金流 (balanced)
s3_factors = ['low_vol_20', 'low_vol_60', 'net_inflow_20', 'turnover_reverse', 'pb_inv']
s3_weights = [0.25, 0.15, 0.20, 0.20, 0.20]
result3 = compute_strategy_bt(s3_weights, s3_factors, panels, all_ret_panel)
strategies['S3_低波资金流'] = {
    'factors': s3_factors, 'weights': s3_weights,
    'description': '双低波动 + 资金流 + 换手率 + 低PB, 均衡策略',
    **result3
}
del result3['port_ret']

# S4_价值趋势 (value + momentum)
s4_factors = ['pb_inv', 'high_pct_52w', 'vwap_ratio', 'mom_10']
s4_weights = [0.30, 0.30, 0.25, 0.15]
result4 = compute_strategy_bt(s4_weights, s4_factors, panels, all_ret_panel)
strategies['S4_价值趋势'] = {
    'factors': s4_factors, 'weights': s4_weights,
    'description': '低PB + 52周新高 + VWAP偏离 + 10日动量, 趋势跟踪',
    **result4
}
del result4['port_ret']

# S5_学术精选 (academic)
s5_factors = ['ac_value_pb', 'ac_low_vol', 'ac_52w_high', 'ac_mom_reversal', 'ac_fscore']
s5_weights = [0.25, 0.25, 0.25, 0.15, 0.10]
result5 = compute_strategy_bt(s5_weights, s5_factors, panels, all_ret_panel)
strategies['S5_学术精选'] = {
    'factors': s5_factors, 'weights': s5_weights,
    'description': '学术优选: 价值+低波+新高+反转+质量',
    **result5
}
del result5['port_ret']

# Print strategy comparison
strat_df = pd.DataFrame(strategies).T
print(f"\n  策略对比:")
for name, row in strat_df.iterrows():
    print(f"    {name:15s} Sharpe={row['sharpe']:.3f}  AnnRet={row['ann_ret']:.2%}  MDD={row['mdd']:.2%}  Calmar={row['calmar']:.3f}  WinR={row['win_rate']:.2%}")

# ── 7. 生成发布目录 ──────────────────────────────────────────────
print(f"\n=== 7. 生成发布目录: {OUT_DIR.name} ===")
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True)

# 7a. 复制核心数据
os.makedirs(OUT_DIR / 'daily_data')
shutil.copy2(PUBLISH_DIR / 'daily_data/FACTOR_SIGNALS_CSI500.parquet', OUT_DIR / 'daily_data/')
shutil.copy2(PUBLISH_DIR / 'daily_data/FACTOR_DAILY_MEAN.csv', OUT_DIR / 'daily_data/')
shutil.copy2(PUBLISH_DIR / 'daily_data/FACTOR_DAILY_RAW.csv', OUT_DIR / 'daily_data/')

# 7b. 复制 factors
os.makedirs(OUT_DIR / 'factors')
shutil.copy2(PUBLISH_DIR / 'factors/top_factors.json', OUT_DIR / 'factors/')

# 7c. 因子明细
factor_details = []
for fc in factor_cols:
    f_data = ic_df.loc[fc] if fc in ic_df.index else {}
    g_data = gr_df.loc[fc] if fc in gr_df.index else {}
    # Try to get family from v7 strategy
    family = v7_strategy['strategies'].get(fc.split('_')[0], {}).get('factors', ['未知'])[0]
    factor_det = {
        'factor_name': fc,
        'ic_1d_mean': round(f_data.get('1d_mean', 0), 5),
        'ic_1d_ir': round(f_data.get('1d_ir', 0), 4),
        'ic_1d_pos_ratio': round(f_data.get('1d_pos_ratio', 0), 4),
        'spread_ann': round(g_data.get('spread_ann', 0), 4),
        'spread_ir': round(g_data.get('spread_ir', 0), 4),
    }
    factor_details.append(factor_det)
with open(OUT_DIR / 'factors/all_46_factors.json', 'w') as f:
    json.dump(factor_details, f, ensure_ascii=False, indent=2)

# 7d. 写入 strategy.json (包含新的优化策略)
output_strategy = {
    'release': 'v8',
    'release_date': '20260623',
    'pool': 'csi500',
    'period': '2021-01 ~ 2026-06',
    'factors_46': factor_cols,
    'strategies': {},
}
for s_name, s_data in strategies.items():
    output_strategy['strategies'][s_name] = {
        'description': s_data['description'],
        'factors': s_data['factors'],
        'weights': s_data['weights'],
        'expected_sharpe': round(s_data['sharpe'], 3),
        'expected_ann_ret': round(s_data['ann_ret'], 4),
        'expected_mdd': round(s_data['mdd'], 4),
        'expected_calmar': round(s_data['calmar'], 3),
        'expected_win_rate': round(s_data['win_rate'], 4),
    }
with open(OUT_DIR / 'strategy.json', 'w', encoding='utf-8') as f:
    json.dump(output_strategy, f, ensure_ascii=False, indent=2)

# 7e. 因子排名 CSV
ranking_rows = []
for rank, (name, row) in enumerate(ic_df.iterrows(), 1):
    # Get family from v7 scoring data
    g = gr_df.loc[name] if name in gr_df.index else {}
    ranking_rows.append({
        'rank': rank,
        'factor': name,
        'ic_mean': round(row['1d_mean'], 5),
        'ic_ir': round(row['1d_ir'], 4),
        'ic_pos_ratio': round(row['1d_pos_ratio'], 4),
        'ic_n_obs': int(row['1d_n']),
        'spread_ann': round(g.get('spread_ann', 0), 5),
        'spread_ir': round(g.get('spread_ir', 0), 4),
    })
ranking_df = pd.DataFrame(ranking_rows)
ranking_df.to_csv(OUT_DIR / 'factor_ranking.csv', index=False)

# 7f. comprehensive_analysis.json
# Load family info from v7
family_map = {fc: fc.split('_')[0] for fc in factor_cols}
# Simplified: use the prefix as family hint
analysis = {
    'release': 'v8',
    'release_date': '20260623',
    'generated_at': TIMESTAMP,
    'n_factors': len(factor_cols),
    'n_trading_days': len(dates),
    'n_stocks': sig['stock_code'].nunique(),
    'ic_summary': {
        'ic_mean_avg': float(ic_df['1d_mean'].mean()),
        'ic_ir_avg': float(ic_df['1d_ir'].mean()),
        'ic_pos_ratio_avg': float(ic_df['1d_pos_ratio'].mean()),
        'n_positive_ic': int((ic_df['1d_mean'] > 0).sum()),
        'n_significant_ic': int((ic_df['1d_ir'].abs() > 0.1).sum()),
    },
    'strategy_comparison': {
        s_name: {
            'sharpe': round(s_data['sharpe'], 3),
            'ann_ret': round(s_data['ann_ret'], 4),
            'mdd': round(s_data['mdd'], 4),
            'calmar': round(s_data['calmar'], 3),
            'win_rate': round(s_data['win_rate'], 4),
        }
        for s_name, s_data in strategies.items()
    },
    'top_factors_by_ic_ir': [{'name': name, 'ic_ir': round(row['1d_ir'], 4), 'ic': round(row['1d_mean'], 5)}
                              for name, row in ic_df.head(10).iterrows()],
    'top_factors_by_spread': [{'name': name, 'spread_ir': round(row['spread_ir'], 4), 'spread_ann': round(row['spread_ann'], 5)}
                               for name, row in gr_df.head(10).iterrows()],
}
with open(OUT_DIR / 'comprehensive_analysis.json', 'w', encoding='utf-8') as f:
    json.dump(analysis, f, ensure_ascii=False, indent=2)

# 7g. 生成验证脚本
verify_code = textwrap.dedent(f'''\
#!/usr/bin/env python3
"""验证 v8 发布包完整性"""
import os, json, sys
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
errors = []
def check(cond, msg):
    if cond: print(f"  ✅ {{msg}}")
    else:
        print(f"  ❌ {{msg}}")
        errors.append(msg)
print("=== v8 发布包验证 ===")
check(os.path.isdir(BASE + '/daily_data'), 'daily_data/')
check(os.path.isdir(BASE + '/factors'), 'factors/')
check(os.path.isfile(BASE + '/strategy.json'), 'strategy.json')
check(os.path.isfile(BASE + '/factor_ranking.csv'), 'factor_ranking.csv')
check(os.path.isfile(BASE + '/comprehensive_analysis.json'), 'comprehensive_analysis.json')
# strategy.json
with open(BASE + '/strategy.json') as f:
    s = json.load(f)
check('strategies' in s, 'strategy.json has strategies')
check(len(s.get('strategies',[])) > 0, f"Has {{len(s.get('strategies',[]))}} strategies")
# parquet
parquet_path = BASE + '/daily_data/FACTOR_SIGNALS_CSI500.parquet'
if os.path.isfile(parquet_path):
    sz_mb = os.path.getsize(parquet_path) / 1024 / 1024
    check(sz_mb > 10, f"parquet={{sz_mb:.1f}}MB")
print()
if errors:
    print(f"⚠️  {{len(errors)}} problems found")
    sys.exit(1)
else:
    print("✅ v8 发布包完整可用!")
    sys.exit(0)
''')
with open(OUT_DIR / 'verify_v8.py', 'w') as f:
    f.write(verify_code)
os.chmod(OUT_DIR / 'verify_v8.py', 0o755)

# 7h. README
readme = textwrap.dedent(f'''\
# v8 因子综合评价与最优策略发布

> 发布时间: 2026-06-23
> 因子池: CSI500 (46因子, {len(dates)}交易日, {sig['stock_code'].nunique()}只股票)
> 框架: qsearch factor system + analysis_v2

## 目录结构
```
v8_xxxx/
├── README.md                              # 本文件
├── strategy.json                          # 策略定义(机器可读)
├── factor_ranking.csv                     # 因子排名
├── comprehensive_analysis.json            # 综合分析结果
├── verify_v8.py                           # 完整性验证
├── factors/
│   ├── top_factors.json                   # Top因子明细
│   └── all_46_factors.json                # 全部46因子
└── daily_data/
    ├── FACTOR_SIGNALS_CSI500.parquet      # 每日因子信号(标准格式)
    ├── FACTOR_DAILY_MEAN.csv              # 因子时序均值
    └── FACTOR_DAILY_RAW.csv               # 因子原始值
```

## 策略对比
| 策略 | Sharpe | 年化% | MDD% | Calmar | 胜率 |
|:----|:-----:|:----:|:----:|:-----:|:---:|
''')
for s_name, s_data in sorted(strategies.items()):
    readme += f"| {s_name:15s} | {s_data['sharpe']:.3f} | {s_data['ann_ret']*100:.1f}% | {s_data['mdd']*100:.2f}% | {s_data['calmar']:.3f} | {s_data['win_rate']:.2%} |\n"

readme += f'''
## 复用方式
```python
import pandas as pd
signals = pd.read_parquet('daily_data/FACTOR_SIGNALS_CSI500.parquet')
# signals: 每日截面 rank(0~1), 可直接加权合成
```

## 说明
- 因子信号为截面排名值 (0~1), 非原始因子值
- 策略为等权/加权组合, 买入Top 10%, 持有1天
- 预期表现基于2021-01 ~ 2026-06 CSI500内样本回测
'''
with open(OUT_DIR / 'README.md', 'w') as f:
    f.write(readme)

print(f"\n✅ 发布包已生成: {OUT_DIR}")
print(f"   文件列表:")
for f in sorted(OUT_DIR.rglob('*')):
    if f.is_file():
        print(f"     {f.relative_to(OUT_DIR)} ({f.stat().st_size/1024:.1f}KB)")

# ── 8. 更新 publish/INDEX.md ──────────────────────────────────────
publish_index = FACTOR_DIR / 'publish' / 'INDEX.md'
with open(publish_index) as f:
    idx_text = f.read()
new_entry = f'| [v8](v8_20260623_因子综合评价与最优策略发布/) | 20260623 | 46 | analysis_v2 Evaluator + 策略优化 |\n'
if '| v8 |' not in idx_text:
    idx_text = idx_text.replace('| v7', new_entry + '| v7')
    with open(publish_index, 'w') as f:
        f.write(idx_text)
    print(f"\n✅ publish/INDEX.md updated")

# Update latest symlink
latest_link = FACTOR_DIR / 'publish' / 'latest'
if latest_link.is_symlink() or not latest_link.exists():
    if latest_link.exists() or latest_link.is_symlink():
        latest_link.unlink()
    os.symlink(OUT_DIR.name, latest_link)
    print(f"✅ latest symlink updated -> {OUT_DIR.name}")

print(f"\n{'='*60}")
print(f"因子综合评估完成!")
print(f"发布包: {OUT_DIR}")
print(f"{'='*60}")
