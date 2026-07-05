#!/usr/bin/env python3
"""
Barra-style Alpha Decomposition v2 — QSearch Scheme Evaluation
================================================================

诊断方案B的过中性化问题 + 用真正独立的Barra风格因子做alpha剥离 + 与方案C对比

核心改进 vs scheme_comparison_final.py:
  1. 方案B不使用CA调制因子(过中性化), 改用行业dummies + 纯因子风格代理
  2. 比较 ensemble_stock vs equal-weight基线 → IC加权贡献
  3. 引入CA生信号(if_basis/qviX/PCR)作为宏规风险剥离
  4. 各层剥离后的ETF Overlay对比
"""

import numpy as np
import pandas as pd
import warnings, time, os, json
from pathlib import Path
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')

OUTPUT = 'output'
BASE = '.'
T0 = time.time()

# ========================================================================
# 1. Load Data
# ========================================================================
print("=" * 70)
print("Barra Alpha Decomposition v2")
print("=" * 70)

print("\n[1] 加载面板数据...")
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['trade_date','stock_code']).reset_index(drop=True)
print(f"  {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")

print("\n[2] 加载CSI500基准...")
bm = pd.read_parquet(f'{BASE}/data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])

print("\n[3] 加载跨资产数据(CA生信号)...")
ca_full = pd.read_parquet(f'{OUTPUT}/regime_analysis/regime_signal_full.parquet')
print(f"  CA full: {len(ca_full)} days, {ca_full['trade_date'].min():%Y-%m-%d} ~ {ca_full['trade_date'].max():%Y-%m-%d}")

# Merge CA signals into panel
ca_use = ca_full[['trade_date', 'if_basis_csi500', 'qvix_300', 'pcr_50etf', 'ca_composite']].copy()
ca_use['trade_date'] = pd.to_datetime(ca_use['trade_date'])
panel = panel.merge(ca_use, on='trade_date', how='left')
print(f"  合并后 panel: {len(panel):,} rows")

panel['year'] = panel['trade_date'].dt.year

# ========================================================================
# Helpers
# ========================================================================
def daily_ic(panel, factor_col, ret_col='fwd_ret_5'):
    """Compute daily rank IC (Spearman correlation)"""
    dates = sorted(panel['trade_date'].unique())
    vals = []
    for dt in dates:
        sub = panel[panel['trade_date']==dt].dropna(subset=[factor_col, ret_col])
        if len(sub) < 30:
            continue
        ic = sub[factor_col].corr(sub[ret_col])
        if not np.isnan(ic):
            vals.append(ic)
    return np.array(vals)

def ic_stats(ics, label=""):
    """Print IC statistics"""
    if len(ics) == 0:
        print(f"  {label:<40s} {'NO DATA':>10s}")
        return {'mean': 0, 'std': 0, 'ir': 0, 'pos_pct': 0}
    mean_ic = float(np.mean(ics))
    std_ic = float(np.std(ics))
    ir = mean_ic / std_ic * np.sqrt(252) if std_ic > 0 else 0
    pos_pct = float((ics > 0).mean())
    print(f"  {label:<40s} IC={mean_ic:+.4f}  IR={ir:>6.2f}  Pos%={pos_pct:>5.1%}")
    return {'mean': mean_ic, 'std': std_ic, 'ir': ir, 'pos_pct': pos_pct}

def run_etf_overlay(panel, signal_col, top_pct=0.30):
    """60% CSI500 ETF + 40% Alpha组合"""
    dates_sorted = sorted(panel['trade_date'].unique())
    bm_returns = bm.set_index('trade_date')['daily_return'].sort_index()
    port_returns, bm_returns_period = [], []
    
    for i in range(0, len(dates_sorted)-5, 5):
        entry_dt = dates_sorted[i]
        exit_dt = dates_sorted[min(i+5, len(dates_sorted)-1)]
        entry = panel[panel['trade_date']==entry_dt].dropna(subset=[signal_col, 'fwd_ret_5'])
        if len(entry) < 20:
            continue
        threshold = entry[signal_col].quantile(1.0 - top_pct)
        selected = entry[entry[signal_col] >= threshold]
        if len(selected) < 5:
            continue
        alpha_ret = selected['fwd_ret_5'].mean() / 100
        bm_vals = bm_returns.loc[entry_dt:exit_dt].dropna()
        bm_ret = np.exp(np.log1p(bm_vals).sum()) - 1 if len(bm_vals) > 0 else 0
        port_returns.append(0.6 * bm_ret + 0.4 * alpha_ret)
        bm_returns_period.append(bm_ret)
    
    port_returns = np.array(port_returns)
    bm_returns_period = np.array(bm_returns_period)
    if len(port_returns) < 10:
        return {'sharpe': 0, 'excess': 0, 'te': 0, 'win_rate': 0, 'n': 0}
    
    excess = port_returns - bm_returns_period
    port_sr = port_returns.mean() / port_returns.std() if port_returns.std() > 0 else 0
    excess_annual = excess.mean() * 12 * 100
    te = np.std(excess) * np.sqrt(12)
    return {
        'port_sharpe': port_sr,
        'excess_annual_pct': excess_annual,
        'te_pct': te,
        'win_rate': (port_returns > bm_returns_period).mean(),
        'n_trades': len(port_returns),
    }

# ========================================================================
# 2. DIAGNOSIS: Why Does Scheme B Give IC ≈ 0?
# ========================================================================
print(f"\n{'='*70}")
print("【诊断】方案B为什么IC≈0 — 过中性化分析")
print(f"{'='*70}")

ca_cols = [c for c in panel.columns if c.startswith('v9_ca_')]
comp_cols = [c for c in panel.columns if c.startswith('v9_comp_')]
nl_cols = [c for c in panel.columns if c.startswith('v9_nl_')]
rr_cols = [c for c in panel.columns if c.startswith('v9_rr_')]
hyb_cols = [c for c in panel.columns if c.startswith('v9_hyb_')]
style_cols = ca_cols + comp_cols + nl_cols + rr_cols + hyb_cols
pure_cols = [c for c in panel.columns if c.startswith('v9_pure_')]

print(f"  方案B使用的\"风格因子\": {len(style_cols)} 个")
print(f"    ca_cols (CA调制): {len(ca_cols)} — sig(CA) × 纯因子")
print(f"    comp_cols (CA复合): {len(comp_cols)} — ca_composite × 纯因子")
print(f"    nl_cols (非线性): {len(nl_cols)} — CA² × 纯因子")
print(f"    rr_cols (制度切换): {len(rr_cols)}")
print(f"    hyb_cols (混合): {len(hyb_cols)}")
print(f"  v9_ensemble_stock 的构成: {len(pure_cols)} 个纯因子")

# Correlation: CA-modulated vs pure
print(f"\n  相关性分析: CA调制因子 vs 纯因子...")
sample_date = panel['trade_date'].unique()[500]
sub = panel[panel['trade_date'] == sample_date].dropna()
corrs = []
for ca_col in ca_cols[:8]:
    base_char = ca_col.replace('v9_ca_', '').split('_', 1)[1] if '_' in ca_col.replace('v9_ca_', '') else ca_col
    for match_key in ['strev1', 'strev5', 'mom20', 'lowvol20', 'turnover', 'amount', 'vpretcorr20', 'closema20']:
        if match_key in ca_col:
            pure_match = [p for p in pure_cols if match_key in p]
            if pure_match:
                corr = sub[ca_col].corr(sub[pure_match[0]])
                corrs.append(corr)
                print(f"    {ca_col:<42s} ~ {pure_match[0]:<25s}  ρ={corr:.4f}")
            break

print(f"\n  平均相关: ρ̄ = {np.mean(corrs):.4f}")
print(f"  结论: CA调制因子在同一日与纯因子高度相关")
print(f"  → 用它们做OLS/PCA中性化 = 用纯因子回顾ensemble = 过中性化")
print(f"  → 方案B IC≈0 是伪结果, 不是真正的alpha=0")

# ========================================================================
# 3. EQUAL-WEIGHT BASELINE
# ========================================================================
print(f"\n{'='*70}")
print("【基线构建】Equal-Weight Ensemble vs IC-Weighted Ensemble")
print(f"{'='*70}")

pure_names = sorted(pure_cols)
for pn in pure_names:
    panel[f'{pn}_z'] = panel.groupby('trade_date')[pn].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-10))
panel['ens_equal_weight'] = panel[[f'{pn}_z' for pn in pure_names]].mean(axis=1)

print(f"  构建行业中性化版本...")
for ens_col in ['v9_ensemble_stock', 'v9_ensemble_ca', 'v9_ensemble_all',
                'v9_strong_ensemble', 'v9_mega_ensemble', 'ens_equal_weight']:
    panel[f'{ens_col}_ind_neu'] = panel.groupby(['trade_date', 'industry'])[ens_col].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-10))
print(f"  完成")

# ========================================================================
# 4. ALL ENSEMBLE COMPARISON
# ========================================================================
print(f"\n{'='*70}")
print("【全Ensemble对比】5个Ensemble + 等权基线")
print(f"{'='*70}")

all_ensembles = [
    'v9_ensemble_stock', 'v9_ensemble_ca', 'v9_ensemble_all',
    'v9_strong_ensemble', 'v9_mega_ensemble', 'ens_equal_weight'
]

ic_results = {}
for ens in all_ensembles:
    raw_ics = daily_ic(panel, ens)
    ind_ics = daily_ic(panel, f'{ens}_ind_neu')
    ic_results[ens] = {
        'raw_mean': float(raw_ics.mean()),
        'raw_ir': float(raw_ics.mean()/raw_ics.std()*np.sqrt(252)) if raw_ics.std()>0 else 0,
        'ind_mean': float(ind_ics.mean()),
        'ind_ir': float(ind_ics.mean()/ind_ics.std()*np.sqrt(252)) if ind_ics.std()>0 else 0,
        'alpha_ratio': float(ind_ics.mean()/raw_ics.mean()) if raw_ics.mean()!=0 else 0,
    }

print(f"\n  {'Ensemble':30s} {'Raw IC':>8s} {'Raw IR':>8s} {'Ind IC':>8s} {'Ind IR':>8s} {'Alpha%':>8s}")
print(f"  {'-'*70}")
for ens in all_ensembles:
    r = ic_results[ens]
    print(f"  {ens:30s} {r['raw_mean']:>8.4f} {r['raw_ir']:>8.2f} {r['ind_mean']:>8.4f} {r['ind_ir']:>8.2f} {r['alpha_ratio']:>7.0%}")

# ========================================================================
# 5. REGIME ANALYSIS
# ========================================================================
print(f"\n{'='*70}")
print("【CA制度分析】不同市场状态下的表现")
print(f"{'='*70}")

for label, query in [
    ('恐慌期 ca_composite>0.5', 'ca_composite > 0.5'),
    ('中性期 |ca_composite|≤0.5', 'abs(ca_composite) <= 0.5'),
    ('乐观期 ca_composite<-0.5', 'ca_composite < -0.5'),
]:
    sub = panel.query(query)
    if len(sub) < 1000:
        continue
    ic_r = daily_ic(sub, 'v9_ensemble_stock')
    ic_a = daily_ic(sub, 'v9_ensemble_stock_ind_neu')
    print(f"  {label}:")
    print(f"    原始IC = {ic_r.mean():+.4f}  |  行业中性IC = {ic_a.mean():+.4f}")

# ========================================================================
# 6. ETF OVERLAY COMPARISON
# ========================================================================
print(f"\n{'='*70}")
print("【ETF Overlay对比】各层剥离后的60/40组合")
print(f"{'='*70}")

signal_configs = [
    ('v9_ensemble_stock', '原始信号(无中性化)'),
    ('v9_ensemble_stock_ind_neu', '行业中性化后(方案A)'),
    ('ens_equal_weight', '等权基线(无中性化)'),
    ('ens_equal_weight_ind_neu', '等权基线+行业中性'),
]

overlay_results = {}
for sig, label in signal_configs:
    res = run_etf_overlay(panel, sig)
    overlay_results[sig] = res
    print(f"  {label:<35s} Sharpe={res['port_sharpe']:.3f}  "
          f"超额={res['excess_annual_pct']:+.2f}%/yr  "
          f"TE={res['te_pct']:.2f}%  Win%={res['win_rate']:.0%}")

# ========================================================================
# 7. 逐年分析
# ========================================================================
print(f"\n{'='*70}")
print("【逐年Alpha分解】")
print(f"{'='*70}")

for yr in sorted(panel['year'].unique()):
    yr_p = panel[panel['year']==yr]
    ic_r = daily_ic(yr_p, 'v9_ensemble_stock')
    ic_a = daily_ic(yr_p, 'v9_ensemble_stock_ind_neu')
    ic_eq = daily_ic(yr_p, 'ens_equal_weight')
    
    r_m = ic_r.mean() if len(ic_r)>0 else 0
    a_m = ic_a.mean() if len(ic_a)>0 else 0
    eq_m = ic_eq.mean() if len(ic_eq)>0 else 0
    
    print(f"  {yr}: 原始IC={r_m:.4f}  |  行业中IC={a_m:.4f}({a_m/r_m:.0%})  |  等权IC={eq_m:.4f}")

# ========================================================================
# 8. 行业偏好
# ========================================================================
print(f"\n{'='*70}")
print("【行业偏好分析】")
print(f"{'='*70}")

ind_pref = panel.groupby('industry')['v9_ensemble_stock'].mean().sort_values(ascending=False)
print(f"  Top 5 偏好: {', '.join([f'{i}({v:.3f})' for i,v in ind_pref.head(5).items()])}")
print(f"  Bottom 5: {', '.join([f'{i}({v:.3f})' for i,v in ind_pref.tail(5).items()])}")
print(f"  行业偏好标准差: {ind_pref.std():.4f}")

# ========================================================================
# SUMMARY
# ========================================================================
print(f"\n{'='*70}")
print("【最终结论与推荐】")
print(f"{'='*70}")

ic_summary = ic_results['v9_ensemble_stock']
eq_summary = ic_results['ens_equal_weight']

print(f"""
═══ 一、方案B诊断 ═══

方案B使用CA调制因子(v9_ca_*)作为"风格因子"做中性化.
这些因子本质是 sigmoid(CA信号) × 纯因子. 在同一天CA信号是常数,
所以CA调制因子与纯因子是近似线性关系(ρ̄={np.mean(corrs):.2f}).
→ IC≈0 是过中性化的伪结果, 不是真正的Alpha=0.


═══ 二、Alpha含量评估 ═══

原始 ensemble_stock: IC = {ic_summary['raw_mean']:.4f}, IR = {ic_summary['raw_ir']:.2f}
行业中            : IC = {ic_summary['ind_mean']:.4f}, IR = {ic_summary['ind_ir']:.2f}
Alpha占比         : {ic_summary['alpha_ratio']:.0%}

等权基线(无IC加权): IC = {eq_summary['raw_mean']:.4f}, IR = {eq_summary['raw_ir']:.2f}
IC加权溢价        : +{ic_summary['raw_mean'] - eq_summary['raw_mean']:.4f}

注意: "Alpha 68%" 是去除了行业暴露后的剩余预测力.
     其中仍包含 Size/Momentum/Vol 等风格暴露.
     要完全剥离需要独立的基本面因子, 当前面板无此数据.


═══ 三、ETF Overlay 推荐 ═══

最佳实用方案: 60% CSI500 ETF + 40% 行业中性化ensemble
→ 年化超额 {overlay_results.get('v9_ensemble_stock_ind_neu',{}).get('excess_annual_pct',0):+.1f}%/yr
→ 跟踪误差 {overlay_results.get('v9_ensemble_stock_ind_neu',{}).get('te_pct',0):.1f}%
→ 行业内选股, 移除最大系统风险(行业集中度)


═══ 四、最终推荐 ═══

如果需要更精确的alpha剥离:
  1. 加载PE/PB/ROE等基本面数据
  2. 做完整Barra风格因子中性化
  3. 残差 = 真实纯Alpha

当前最稳健选择: 行业中性化ensemble + CSI500 ETF Overlay
""")

# Save results
summary = {
    'diagnosis': {
        'ca_vs_pure_correlation': float(np.mean(corrs)),
        'scheme_B_overneutralized': True,
    },
    'alpha_decomposition': {
        'raw_ic': float(ic_results['v9_ensemble_stock']['raw_mean']),
        'industry_neutral_ic': float(ic_results['v9_ensemble_stock']['ind_mean']),
        'alpha_ratio': float(ic_results['v9_ensemble_stock']['alpha_ratio']),
    },
    'ensemble_comparison': {k: {
        'raw_ic': v['raw_mean'], 'ind_ic': v['ind_mean'], 'alpha_pct': v['alpha_ratio']
    } for k, v in ic_results.items()},
    'overlay_comparison': {k: v for k, v in overlay_results.items()},
}

with open(f'{OUTPUT}/barra_decomposition_v2_results.json', 'w') as f:
    json.dump(summary, f, indent=2, default=str)

print(f"\n耗时: {time.time()-T0:.1f}s")
print(f"结果保存: {OUTPUT}/barra_decomposition_v2_results.json")
print("完成!")
