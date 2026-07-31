#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three schemes deep comparison v6 - 21 panels with comprehensive multi-source analysis."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import json, os, warnings
from collections import Counter
warnings.filterwarnings('ignore')

# ---- Font setup ----
_FONT_PATH = '/System/Library/Fonts/STHeiti Medium.ttc'
if os.path.exists(_FONT_PATH):
    fp_obj = fm.FontProperties(fname=_FONT_PATH)
    _FONT_NAME = fp_obj.get_name()
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [_FONT_NAME, 'Heiti SC', 'PingFang SC', 'Songti SC']
    plt.rcParams['axes.unicode_minus'] = False
    fm.fontManager.addfont(_FONT_PATH)
    print(f"Font loaded: {_FONT_NAME}")
else:
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Heiti SC', 'PingFang SC']
    plt.rcParams['axes.unicode_minus'] = False
    _FONT_NAME = 'Heiti SC'
    print("Warning: STHeiti Medium.ttc not found, using fallback")

def _get_fp():
    return fm.FontProperties(fname=_FONT_PATH) if os.path.exists(_FONT_PATH) else None

def _t(ax, x, y, s, **kw):
    f = _get_fp()
    if f: kw.setdefault('fontproperties', f)
    return ax.text(x, y, s, **kw)

def _title(ax, s, **kw):
    f = _get_fp()
    if f: kw.setdefault('fontproperties', f)
    kw.setdefault('fontweight', 'bold'); kw.setdefault('fontsize', 10)
    return ax.set_title(s, **kw)

def _ylabel(ax, s, **kw):
    f = _get_fp()
    if f: kw.setdefault('fontproperties', f)
    return ax.set_ylabel(s, **kw)

def _xlabel(ax, s, **kw):
    f = _get_fp()
    if f: kw.setdefault('fontproperties', f)
    return ax.set_xlabel(s, **kw)

def _legend(ax, **kw):
    f = _get_fp()
    if f: kw.setdefault('prop', f)
    return ax.legend(**kw)

# ---- Paths ----
DATA_DIR = "/Users/fengzhi/Downloads/git2/QuantGPT/strategies/output/hybrid_v7"
OUTPUT_DIR = "/Users/fengzhi/Downloads/git2/qsearch/qsearch/production/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Data loading ----
print("Loading data...")
ret_raw = pd.read_csv(os.path.join(DATA_DIR, "hybrid_returns_v7.csv"))
ret_raw['date'] = pd.to_datetime(ret_raw['Unnamed: 0'])
ret_df = ret_raw.set_index('date')[['equal_weight', 'markowitz_l2', 'regime_tilted']]
cols = ['equal_weight', 'markowitz_l2', 'regime_tilted']
labels = ['等权组合', 'Markowitz L2', 'Regime倾斜']
C = {'equal_weight': '#4C72B0', 'markowitz_l2': '#DD8452', 'regime_tilted': '#55A868'}

with open(os.path.join(DATA_DIR, "detail_records.json")) as f:
    detail = json.load(f)
detail_df = pd.DataFrame(detail)

with open(os.path.join(DATA_DIR, "hybrid_results_v7.json")) as f:
    v7 = json.load(f)

with open(os.path.join(DATA_DIR, "attribution.json")) as f:
    attr = json.load(f)

with open(os.path.join(OUTPUT_DIR, "three_schemes.json")) as f:
    s3 = json.load(f)
with open(os.path.join(OUTPUT_DIR, "three_schemes_final.json")) as f:
    s3f = json.load(f)

dsr_rep_path = os.path.join(DATA_DIR, "dsr_report.json")
dsr_rep = {}
if os.path.exists(dsr_rep_path):
    with open(dsr_rep_path) as f:
        dsr_rep = json.load(f)

# ---- Color maps ----
POOL_CN = {'csi500': '中证500', 'hs300': '沪深300', 'csi1000': '中证1000', 'csi2000': '中证2000'}
POOL_C = {'csi500': '#E45756', 'hs300': '#4C72B0', 'csi1000': '#F58518', 'csi2000': '#54A24B'}
pool_order = ['hs300', 'csi500', 'csi1000', 'csi2000']

STYLE_CN = {
    'amount_flow': '资金流', 'antimarket': '反市场', 'autocorr': '自相关',
    'bollinger': '布林带', 'cross_asset': '跨资产', 'growth_value': '成长价值',
    'lowvol': '低波', 'macd_trend': 'MACD趋势', 'margin_flow': '融资流',
    'momentum': '动量', 'obv_flow': 'OBV流', 'price_structure': '价格结构',
    'quality_combo': '质量组合', 'quality_defense': '质量防御', 'reversal': '反转',
    'rsi_reversal': 'RSI反转', 'skew_kurt': '偏度峰度', 'turnover_quality': '换手质量',
    'volprice': '量价', 'volume_dynamics': '量能动态', 'vwap_signals': 'VWAP信号'
}
MONTH_CN = ['1月','2月','3月','4月','5月','6月','7月','8月','9月','10月','11月','12月']

# ================================================================
# Compute common metrics per scheme
# ================================================================
def compute_metrics(returns, af=252):
    cum = (1 + returns).cumprod()
    td = len(returns)
    yr = td / af
    ann_ret = float(cum.iloc[-1] ** (1.0 / yr) - 1.0)
    ann_vol = float(returns.std() * np.sqrt(af))
    sr = float(ann_ret / ann_vol) if ann_vol != 0 else 0.0
    rm = cum.cummax()
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cal = float(ann_ret / abs(mdd)) if mdd != 0 else 0.0
    wr = float((returns > 0).sum() / td)
    neg = returns[returns < 0]
    ds = float(neg.std() * np.sqrt(af)) if len(neg) > 0 else 1.0
    sort = float(ann_ret / ds) if ds != 0 else 0.0
    roll_sr = returns.rolling(126).apply(
        lambda x: (x.mean() * af) / (x.std() * np.sqrt(af)) if x.std() != 0 else 0, raw=False)
    monthly = returns.resample('ME').apply(lambda x: (1.0 + x).prod() - 1.0)
    yearly = returns.resample('YE').apply(lambda x: (1.0 + x).prod() - 1.0)
    return {'ann_ret': ann_ret, 'ann_vol': ann_vol, 'sr': sr, 'mdd': mdd,
            'cal': cal, 'wr': wr, 'sort': sort, 'dd': dd, 'roll_sr': roll_sr,
            'cum': cum, 'monthly': monthly, 'yearly': yearly}

m = {}
for c in cols:
    m[c] = compute_metrics(ret_df[c])

# ---- Pool stats ----
pool_stats = detail_df.groupby('pool').agg(
    n_factors=('key', 'count'), avg_sharpe=('sharpe', 'mean'),
    avg_mono=('monotonicity', 'mean'), avg_turnover=('turnover', 'mean')
).reset_index()

# ---- Style stats ----
style_stats = detail_df.groupby('style').agg(
    n_factors=('key', 'count'), avg_sharpe=('sharpe', 'mean'),
    n_pos=('sharpe', lambda x: (x > 0).sum()),
    avg_mono=('monotonicity', 'mean')
).reset_index()
style_stats = style_stats.sort_values('avg_sharpe', ascending=True)

# ---- Three scheme factor sets for Jaccard ----
scheme_names = ['极致精选 5因子', '均衡配置 10因子', '全A指增 51因子']
scheme_keys = ['scheme1_elite', 'scheme2_balanced', 'scheme3_full_a']
scheme_factor_sets = {}
for name, key in zip(scheme_names, scheme_keys):
    scheme_factor_sets[name] = set(s3[key]['factors'])

# ================================================================
# 21-PANEL FIGURE
# ================================================================
print("Building 21-panel figure...")
fig = plt.figure(figsize=(40, 48))
gs = GridSpec(7, 4, figure=fig, hspace=0.30, wspace=0.30,
              height_ratios=[1.0, 1.0, 0.95, 0.95, 0.95, 0.95, 0.12])

ax1 = fig.add_subplot(gs[0, :2])  # [1] Cumulative
ax2 = fig.add_subplot(gs[0, 2])   # [2] Drawdown
ax3 = fig.add_subplot(gs[0, 3])   # [3] Metrics

ax4 = fig.add_subplot(gs[1, 0])   # [4] Rolling Sharpe
ax5 = fig.add_subplot(gs[1, 1])   # [5] Yearly bar
ax6 = fig.add_subplot(gs[1, 2])   # [6] Monthly heatmap
ax7 = fig.add_subplot(gs[1, 3])   # [7] Correlation

ax8 = fig.add_subplot(gs[2, 0])   # [8] Pool sharpe
ax9 = fig.add_subplot(gs[2, 1])   # [9] Style sharpe
ax10 = fig.add_subplot(gs[2, 2])  # [10] Quality scatter
ax11 = fig.add_subplot(gs[2, 3])  # [11] Turnover boxplot

ax12 = fig.add_subplot(gs[3, 0])  # [12] Interactions
ax13 = fig.add_subplot(gs[3, 1])  # [13] Attribution
ax14 = fig.add_subplot(gs[3, 2])  # [14] Stress tests
ax15 = fig.add_subplot(gs[3, 3])  # [15] Walk-forward CV

ax16 = fig.add_subplot(gs[4, 0])  # [16] Jaccard
ax17 = fig.add_subplot(gs[4, 1])  # [17] Markowitz weights
ax18 = fig.add_subplot(gs[4, 2])  # [18] DSR comparison
ax19 = fig.add_subplot(gs[4, 3])  # [19] Calendar independence

ax20 = fig.add_subplot(gs[5, :2])  # [20] Yearly metrics heatmap
ax21 = fig.add_subplot(gs[5, 2:])  # [21] Walk-forward decay

ax_bot = fig.add_subplot(gs[6, :])  # Info banner

# ======== [1] Cumulative returns ========
for col, lbl in zip(cols, labels):
    cum = m[col]['cum']
    ax1.plot(cum.index, cum * 100, label=lbl, color=C[col], linewidth=2.0, alpha=0.85)
for year in range(2020, 2027):
    ax1.axvline(x=pd.Timestamp(f'{year}-01-01'), color='gray', ls='--', alpha=0.25, lw=0.6)
_title(ax1, '累计收益曲线对比 (2020-2026)')
_ylabel(ax1, '累计收益 (%)')
_legend(ax1, fontsize=10)
ax1.grid(True, alpha=0.25)

# ======== [2] Drawdown ========
for col, lbl in zip(cols, labels):
    dd = m[col]['dd']
    ax2.fill_between(dd.index, 0, dd.values * 100, color=C[col], alpha=0.08)
    ax2.plot(dd.index, dd.values * 100, color=C[col], linewidth=1.5, alpha=0.8)
for year in range(2020, 2027):
    ax2.axvline(x=pd.Timestamp(f'{year}-01-01'), color='gray', ls='--', alpha=0.2, lw=0.5)
_title(ax2, '最大回撤曲线')
_ylabel(ax2, '回撤 (%)')
_legend(ax2, fontsize=8, loc='lower left')
ax2.grid(True, alpha=0.25)

# ======== [3] Metrics table ========
ax3.axis('off')
cell_data = []
for col, lbl in zip(cols, labels):
    cell_data.append([lbl,
                      f"{m[col]['ann_ret'] * 100:.1f}%",
                      f"{m[col]['ann_vol'] * 100:.1f}%",
                      f"{m[col]['sr']:.3f}",
                      f"{m[col]['mdd'] * 100:.1f}%",
                      f"{m[col]['cal']:.3f}",
                      f"{m[col]['sort']:.3f}",
                      f"{m[col]['wr']:.3f}"])
tbl = ax3.table(cellText=cell_data,
                colLabels=['方案', '年化收益', '年化波动', '夏普', '最大回撤',
                           '卡玛', '索提诺', '胜率'],
                loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.8)
for k, cell in tbl.get_celld().items():
    cell.set_edgecolor('#cccccc')
    if k[0] == 0:
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold')
    elif k[0] % 2 == 0:
        cell.set_facecolor('#f5f5f5')
_title(ax3, '核心绩效指标')

# ======== [4] Rolling Sharpe 126d ========
for col, lbl in zip(cols, labels):
    rs = m[col]['roll_sr']
    ax4.plot(rs.index, rs.values, label=lbl, color=C[col], linewidth=1.2, alpha=0.8)
ax4.axhline(y=0, color='gray', ls='--', lw=0.5)
_title(ax4, '滚动夏普 (126天)')
_legend(ax4, fontsize=8)
ax4.grid(True, alpha=0.25)

# ======== [5] Yearly returns ========
all_years = sorted(set().union(*[set(m[c]['yearly'].index.year) for c in cols]))
all_years = [y for y in all_years if 2020 <= y <= 2026]
x5 = np.arange(len(all_years))
for i, (col, lbl) in enumerate(zip(cols, labels)):
    yr = m[col]['yearly']
    vals = []
    for y in all_years:
        mask = yr.index.year == y
        vals.append(float(yr[mask].values[0] * 100) if mask.any() else 0)
    ax5.bar(x5 + i * 0.25 - 0.25, vals, 0.22, label=lbl, color=C[col], alpha=0.8)
    for j, v in enumerate(vals):
        if abs(v) > 0.3:
            off = 0.8 if v >= 0 else -2.5
            va = 'bottom' if v >= 0 else 'top'
            ax5.text(j + i * 0.25 - 0.25, v + off, f'{v:.1f}%', fontsize=6.5,
                     ha='center', va=va, color=C[col], fontweight='bold')
ax5.axhline(y=0, color='gray', lw=0.5)
ax5.set_xticks(x5)
ax5.set_xticklabels(all_years, fontsize=8)
_title(ax5, '逐年收益对比')
_legend(ax5, fontsize=7, loc='upper left')
ax5.grid(True, alpha=0.2, axis='y')

# ======== [6] Monthly heatmap ========
best_col = 'regime_tilted'
mr_best = m[best_col]['monthly']
mp_best = mr_best.groupby([mr_best.index.year, mr_best.index.month]).mean().unstack()
im6 = ax6.imshow(mp_best.values * 100, cmap='RdYlGn', aspect='auto', vmin=-3, vmax=3)
ax6.set_xticks(range(12))
ax6.set_xticklabels(MONTH_CN, fontsize=6.5, rotation=45)
ax6.set_yticks(range(len(mp_best.index)))
ax6.set_yticklabels(mp_best.index, fontsize=7.5)
for i in range(len(mp_best.index)):
    for j in range(12):
        val = mp_best.values[i, j] * 100
        if not np.isnan(val):
            ax6.text(j, i, f'{val:.1f}', fontsize=6, ha='center', va='center',
                     color='white' if abs(val) > 0.8 else 'black')
_title(ax6, f'月度收益热力图 - {labels[2]}')
fig.colorbar(im6, ax=ax6, shrink=0.7, format='%.1f%%', pad=0.02)

# ======== [7] Correlation ========
corr = ret_df[cols].corr()
im7 = ax7.imshow(corr, cmap='RdYlBu_r', vmin=0.7, vmax=1.0, aspect='auto')
for i in range(3):
    for j in range(3):
        ax7.text(j, i, f'{corr.iloc[i, j]:.4f}', ha='center', va='center', fontsize=11,
                 color='white' if corr.iloc[i, j] > 0.85 else 'black')
ax7.set_xticks(range(3)); ax7.set_yticks(range(3))
ax7.set_xticklabels(labels, fontsize=8, rotation=20)
ax7.set_yticklabels(labels, fontsize=8)
_title(ax7, '三方案相关性')
fig.colorbar(im7, ax=ax7, shrink=0.7, pad=0.02)

# ======== [8] Pool sharpe ========
for pool in pool_order:
    row = pool_stats[pool_stats['pool'] == pool]
    if row.empty:
        continue
    r = row.iloc[0]
    ax8.bar(POOL_CN[pool], r['avg_sharpe'], color=POOL_C[pool], alpha=0.7, width=0.5)
    ax8.text(pool, r['avg_sharpe'] + 0.02, f'SR={r["avg_sharpe"]:.3f}\nn={int(r["n_factors"])}',
             ha='center', fontsize=7, va='bottom')
ax8.axhline(y=0, color='gray', lw=0.5)
ax8.set_xticks(range(len(pool_order)))
ax8.set_xticklabels([POOL_CN[p] for p in pool_order], fontsize=9)
_title(ax8, '各池因子平均夏普')
ax8.grid(True, alpha=0.25, axis='y')

# ======== [9] Style sharpe ========
s_sorted = style_stats.tail(20)
y9 = np.arange(len(s_sorted))
bar_c = ['#2ECC71' if r['avg_sharpe'] > 0 else '#E74C3C' for _, r in s_sorted.iterrows()]
ax9.barh(y9, s_sorted['avg_sharpe'].values, color=bar_c, alpha=0.7, height=0.7)
for idx, (_, r) in enumerate(s_sorted.iterrows()):
    pos = r['avg_sharpe'] + (0.03 if r['avg_sharpe'] > 0 else -0.03)
    ha = 'left' if r['avg_sharpe'] > 0 else 'right'
    ax9.text(pos, idx,
             f'{r["avg_sharpe"]:.3f} ({r["n_pos"]}/{r["n_factors"]})',
             fontsize=6.5, va='center', ha=ha)
ax9.set_yticks(y9)
ax9.set_yticklabels([STYLE_CN.get(s, s) for s in s_sorted['style']], fontsize=7.5)
ax9.axvline(x=0, color='gray', lw=0.5)
_title(ax9, '各风格因子平均夏普')
ax9.grid(True, alpha=0.2, axis='x')

# ======== [10] Quality scatter ========
for pool in pool_order:
    sub = detail_df[detail_df['pool'] == pool]
    ax10.scatter(sub['monotonicity'], sub['sharpe'], c=POOL_C[pool],
                 label=POOL_CN[pool], alpha=0.5, s=20, edgecolors='none')
ax10.axhline(y=0, color='gray', lw=0.5, ls='--')
ax10.axvline(x=0.5, color='gray', lw=0.5, ls='--')
_xlabel(ax10, '单调性')
_ylabel(ax10, '夏普比率')
_legend(ax10, fontsize=8)
ax10.grid(True, alpha=0.25)

# ======== [11] Turnover boxplot ========
bp_data = [detail_df[detail_df['pool'] == p]['turnover'].values for p in pool_order]
bp11 = ax11.boxplot(bp_data, labels=[POOL_CN[p] for p in pool_order],
                    patch_artist=True, widths=0.5)
for patch, pool in zip(bp11['boxes'], pool_order):
    patch.set_facecolor(POOL_C[pool])
    patch.set_alpha(0.5)
_title(ax11, '各池因子换手率分布')
ax11.grid(True, alpha=0.2, axis='y')

# ======== [12] Interactions heatmap ========
interactions = v7.get('interactions', [])
if interactions:
    factor_counts = Counter()
    pair_dict = {}
    for item in interactions:
        a, b = item['factor_a'], item['factor_b']
        factor_counts[a] += 1
        factor_counts[b] += 1
        sr_diff = item.get('sr_diff', 0)
        pair_dict[(a, b)] = sr_diff
        pair_dict[(b, a)] = sr_diff
    top_n = min(8, len(factor_counts))
    top_factors = [f for f, _ in factor_counts.most_common(top_n)]
    nf = len(top_factors)
    int_mat = np.zeros((nf, nf))
    for i, fa in enumerate(top_factors):
        for j, fb in enumerate(top_factors):
            if i != j:
                int_mat[i, j] = pair_dict.get((fa, fb), 0)
    vmax = max(abs(int_mat.max()), abs(int_mat.min()), 1)
    im12 = ax12.imshow(int_mat, cmap='RdBu_r', aspect='auto', vmin=-vmax, vmax=vmax)
    short_lbls = [f.rsplit('_', 1)[0][-10:] for f in top_factors]
    ax12.set_xticks(range(nf))
    ax12.set_yticks(range(nf))
    ax12.set_xticklabels(short_lbls, fontsize=6, rotation=45, ha='right')
    ax12.set_yticklabels(short_lbls, fontsize=6)
    for i in range(nf):
        for j in range(nf):
            if i != j:
                val = int_mat[i, j]
                ax12.text(j, i, f'{val:.1f}', ha='center', va='center',
                          fontsize=6.5, color='white' if abs(val) > vmax * 0.6 else 'black')
    fig.colorbar(im12, ax=ax12, shrink=0.7, pad=0.02)
_title(ax12, '因子交互强度 (SR差)')

# ======== [13] SHAP + LOO attribution ========
shapley = attr.get('shapley', {})
loo = attr.get('leave_one_out', {})
shap_sorted = sorted(shapley.items(), key=lambda x: x[1]['shapley_mean'], reverse=True)[:10]
svals = [v['shapley_mean'] for _, v in shap_sorted]
lvals = []
for k, _ in shap_sorted:
    if k in loo:
        lvals.append(loo[k].get('sharpe_delta', 0) * 5)
    else:
        lvals.append(0)
x13 = np.arange(len(shap_sorted))
w13 = 0.35
ax13.bar(x13 - w13 / 2, svals, w13, label='SHAP', alpha=0.7, color='#4C72B0')
ax13.bar(x13 + w13 / 2, lvals, w13, label='LOO×5', alpha=0.7, color='#DD8452')
ax13.set_xticks(x13)
ax13.set_xticklabels([k[:14] for k, _ in shap_sorted], fontsize=6, rotation=45, ha='right')
_title(ax13, 'SHAP + LOO归因 (Top 10)')
_legend(ax13, fontsize=7)
ax13.grid(True, alpha=0.25, axis='y')

# ======== [14] Stress tests ========
stress_tests = v7.get('stress_tests', {})
st_names_list = []; st_sharpes_list = []; st_ret_list = []
for sk, sv in stress_tests.items():
    if 'sharpe' in sv:
        sn = {'2018_bear': '2018熊市', '2022_stagflation': '2022滞胀'}.get(sk, sk)
        st_names_list.append(sn)
        st_sharpes_list.append(sv['sharpe'])
        st_ret_list.append(sv.get('ann_ret_pct', 0))
if st_names_list:
    x14 = np.arange(len(st_names_list))
    w14 = 0.3
    ax14.bar(x14 - w14 / 2, st_sharpes_list, w14, label='夏普', alpha=0.7, color='#4C72B0')
    ax14.bar(x14 + w14 / 2, [r / 10 for r in st_ret_list], w14,
             label='年化收益/10', alpha=0.7, color='#55A868')
    ax14.set_xticks(x14)
    ax14.set_xticklabels(st_names_list, fontsize=8)
    _legend(ax14, fontsize=7)
    ax14.axhline(y=0, color='gray', lw=0.5)
_title(ax14, '压力测试')
ax14.grid(True, alpha=0.25, axis='y')

# ======== [15] Walk-forward CV ========
wfcv = v7.get('walk_forward_cv', {})
folds_list = wfcv.get('folds', [])
if folds_list:
    fold_nums = [f['fold'] for f in folds_list]
    train_sr = [f['train_sharpe'] for f in folds_list]
    test_sr = [f['test_sharpe'] for f in folds_list]
    x15 = np.arange(len(fold_nums))
    w15 = 0.3
    ax15.bar(x15 - w15 / 2, train_sr, w15, label='训练夏普', alpha=0.7, color='#4C72B0')
    ax15.bar(x15 + w15 / 2, test_sr, w15, label='测试夏普', alpha=0.7, color='#55A868')
    ax15.set_xticks(x15)
    ax15.set_xticklabels([f'折{f}' for f in fold_nums], fontsize=8)
    for i, (tr, te) in enumerate(zip(train_sr, test_sr)):
        ax15.text(i, max(tr, te) + 0.02, f'Δ={tr - te:.2f}',
                  fontsize=7, ha='center', color='#333')
    _legend(ax15, fontsize=7)
_title(ax15, 'Walk-Forward CV夏普')
ax15.axhline(y=0, color='gray', lw=0.5)
ax15.grid(True, alpha=0.25, axis='y')

# ======== [16] Jaccard overlap matrix ========
names16 = scheme_names
n16 = len(names16)
overlap = np.zeros((n16, n16))
for i in range(n16):
    for j in range(n16):
        if i == j:
            overlap[i][j] = 1.0
        else:
            si = scheme_factor_sets[names16[i]]
            sj = scheme_factor_sets[names16[j]]
            overlap[i][j] = len(si & sj) / len(si | sj) if (si | sj) else 0
im16 = ax16.imshow(overlap, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
for i in range(n16):
    for j in range(n16):
        ax16.text(j, i, f'{overlap[i][j]:.1%}', ha='center', va='center',
                  fontsize=12, color='white' if overlap[i][j] > 0.4 else 'black',
                  fontweight='bold')
ax16.set_xticks(range(n16))
ax16.set_yticks(range(n16))
ax16.set_xticklabels(names16, fontsize=9, rotation=15)
ax16.set_yticklabels(names16, fontsize=9)
_title(ax16, '三方案因子重叠 (Jaccard)')
fig.colorbar(im16, ax=ax16, shrink=0.7, pad=0.02)

# ======== [17] Markowitz weights distribution ========
mw_weights = v7.get('markowitz', {}).get('weights', [])
mw_info = v7.get('markowitz', {}).get('info', {})
if mw_weights:
    sorted_w = sorted(mw_weights, reverse=True)
    x17 = np.arange(len(sorted_w))
    colors17 = ['#3498DB' if w > 0.05 else '#95A5A6' for w in sorted_w]
    ax17.bar(x17, sorted_w, width=0.6, color=colors17, alpha=0.8, edgecolor='white', lw=0.3)
    ax17.axhline(y=0.05, color='red', ls='--', lw=0.7, alpha=0.5)
    for i, w in enumerate(sorted_w):
        if w > 0.07:
            ax17.text(i, w + 0.002, f'{w:.1%}', fontsize=7, ha='center', color='#333')
    _xlabel(ax17, '因子序号 (按权重排序)')
    _ylabel(ax17, '权重')
    n_over5 = sum(1 for w in mw_weights if w > 0.05)
    hhi = mw_info.get('herfindahl', 0)
    max_w = mw_info.get('max_weight', max(mw_weights))
    _t(ax17, 0.95, 0.95, f'HHI={hhi:.4f}\n>5%: {n_over5}/{len(mw_weights)}\nMax={max_w:.1%}',
       fontsize=7.5, ha='right', va='top', transform=ax17.transAxes,
       bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
_title(ax17, 'Markowitz因子权重分布')

# ======== [18] DSR comparison ========
if dsr_rep:
    dsr_items = sorted(dsr_rep.items(), key=lambda x: x[1].get('dsr', 0), reverse=True)
    dsr_names = [k for k, _ in dsr_items]
    dsr_vals = [v.get('dsr', 0) for _, v in dsr_items]
    dsr_pvals = [v.get('p_value', 1) for _, v in dsr_items]
    n18 = min(12, len(dsr_names))
    dsr_names = dsr_names[:n18][::-1]
    dsr_vals = dsr_vals[:n18][::-1]
    dsr_pvals = dsr_pvals[:n18][::-1]
    y18 = np.arange(len(dsr_names))
    colors18 = ['#27AE60' if v > 0 else '#E74C3C' for v in dsr_vals]
    ax18.barh(y18, dsr_vals, color=colors18, alpha=0.7, height=0.6)
    for idx, (v, p) in enumerate(zip(dsr_vals, dsr_pvals)):
        ax18.text(v + (-0.02 if v < 0 else 0.02), idx,
                  f'{v:.3f} (p={p:.2f})', fontsize=7, va='center',
                  ha='left' if v >= 0 else 'right')
    ax18.set_yticks(y18)
    ax18.set_yticklabels(dsr_names, fontsize=7)
    ax18.axvline(x=0, color='gray', lw=0.5)
_title(ax18, '分因子组DSR (Deflated SR)')
ax18.grid(True, alpha=0.2, axis='x')

# ======== [19] Calendar independence ========
cal_data = {}
for col in cols:
    mr_cal = m[col]['monthly']
    cal_data[col] = mr_cal.groupby(mr_cal.index.month).mean()
cal_df = pd.DataFrame({labels[i]: cal_data[cols[i]] for i in range(3)})
x19 = np.arange(12)
w19 = 0.25
for i, (col, lbl) in enumerate(zip(cols, labels)):
    vals = cal_df[lbl].values * 100
    ax19.bar(x19 + i * w19 - 0.25, vals, w19 * 0.9, label=lbl, color=C[col], alpha=0.7)
    for j, v in enumerate(vals):
        if abs(v) > 0.1:
            ax19.text(j + i * w19 - 0.25, v + (0.3 if v >= 0 else -0.8),
                      f'{v:.1f}', fontsize=6, ha='center')
ax19.set_xticks(x19)
ax19.set_xticklabels(MONTH_CN, fontsize=6.5, rotation=45)
ax19.axhline(y=0, color='gray', lw=0.5)
_title(ax19, '日历月度效应 (各方案月均收益)')
_legend(ax19, fontsize=6)
ax19.grid(True, alpha=0.2, axis='y')

# ======== [20] Yearly metrics heatmap ========
v7_yearly = v7.get('yearly', {})
yr_keys = sorted(v7_yearly.keys())
y20_labels = ['夏普', '年化收益%', '年化波动%', '最大回撤%', '卡玛']
y20_matrix = np.zeros((len(yr_keys), 5))
for idx, yr in enumerate(yr_keys):
    yd = v7_yearly[yr]
    y20_matrix[idx, 0] = yd.get('sharpe', 0)
    y20_matrix[idx, 1] = yd.get('ann_ret_pct', 0)
    y20_matrix[idx, 2] = yd.get('ann_vol_pct', 0)
    y20_matrix[idx, 3] = yd.get('mdd_pct', 0)
    y20_matrix[idx, 4] = yd.get('calmar', 0)
im20 = ax20.imshow(y20_matrix, cmap='RdYlGn' if y20_matrix.shape[0] > 0 else 'viridis',
                   aspect='auto')
ax20.set_xticks(range(5))
ax20.set_xticklabels(y20_labels, fontsize=8, rotation=20)
ax20.set_yticks(range(len(yr_keys)))
ax20.set_yticklabels(yr_keys, fontsize=8)
for i in range(len(yr_keys)):
    for j in range(5):
        val = y20_matrix[i, j]
        txt = f'{val:.1f}' if j != 4 else f'{val:.3f}'
        ax20.text(j, i, txt, ha='center', va='center', fontsize=8,
                  color='white' if abs(val) > np.nanmean(np.abs(y20_matrix[:, j])) * 0.7
                  else 'black')
_title(ax20, '逐年详细指标 (Regime方案)')
fig.colorbar(im20, ax=ax20, shrink=0.7, pad=0.02)

# ======== [21] Walk-forward decay ========
if folds_list:
    fold_nums_dec = [f['fold'] for f in folds_list]
    train_sr_d = [f['train_sharpe'] for f in folds_list]
    test_sr_d = [f['test_sharpe'] for f in folds_list]
    ax21.plot(fold_nums_dec, train_sr_d, 'o-', color='#4C72B0', label='训练夏普',
              linewidth=2, markersize=8)
    ax21.plot(fold_nums_dec, test_sr_d, 's-', color='#55A868', label='测试夏普',
              linewidth=2, markersize=8)
    for i, fold in enumerate(fold_nums_dec):
        ax21.plot([fold, fold], [train_sr_d[i], test_sr_d[i]], '--',
                  color='#888', lw=0.8, alpha=0.5)
        ax21.text(fold, (train_sr_d[i] + test_sr_d[i]) / 2,
                  f'Δ={train_sr_d[i] - test_sr_d[i]:.2f}',
                  fontsize=7, ha='center', va='center',
                  bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.8))
    ax21.set_xticks(fold_nums_dec)
    ax21.set_xticklabels([f'{f}' for f in fold_nums_dec], fontsize=8)
    _legend(ax21, fontsize=8)
    _xlabel(ax21, '交叉验证折数')
    _ylabel(ax21, '夏普比率')
if wfcv:
    avg_tr = wfcv.get('avg_train_sharpe', 0)
    avg_te = wfcv.get('avg_test_sharpe', 0)
    decay = wfcv.get('sharpe_decay', 0)
    _t(ax21, 0.95, 0.05,
       f'平均训练SR={avg_tr:.3f} | 平均测试SR={avg_te:.3f} | 衰减={decay:.3f}',
       fontsize=8, ha='right', va='bottom', transform=ax21.transAxes,
       bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))
ax21.axhline(y=0, color='gray', lw=0.5, ls='--')
_title(ax21, 'Walk-Forward衰减分析')
ax21.grid(True, alpha=0.25)

# ================================================================
# Bottom info banner
# ================================================================
ax_bot.axis('off')
detail_pos = detail_df[detail_df['sharpe'] > 0]
n_tot = len(detail_df)
n_pos = len(detail_pos)
avg_sr_all = detail_df['sharpe'].mean()
avg_mono_all = detail_df['monotonicity'].mean()
best_pool_idx = pool_stats['avg_sharpe'].idxmax()
best_pool_name = pool_stats.loc[best_pool_idx, 'pool']
best_pool_sr = pool_stats.loc[best_pool_idx, 'avg_sharpe']
best_style_row = style_stats.loc[style_stats['avg_sharpe'].idxmax()]
best_style_name = STYLE_CN.get(best_style_row['style'], best_style_row['style'])
best_style_sr = best_style_row['avg_sharpe']

best_scheme_idx = max(range(3), key=lambda i: m[cols[i]]['sr'])
best_scheme_label = labels[best_scheme_idx]
best_scheme_sr = m[cols[best_scheme_idx]]['sr']

info_bot = (
    f'因子总览: {n_tot}因子 ({n_pos}个夏普>0) | '
    f'平均夏普={avg_sr_all:.3f} | 平均单调性={avg_mono_all:.3f} | '
    f'最佳池={POOL_CN.get(best_pool_name, best_pool_name)} (SR={best_pool_sr:.3f}) | '
    f'最佳风格={best_style_name} (SR={best_style_sr:.3f}) | '
    f'最优方案={best_scheme_label} (SR={best_scheme_sr:.3f})'
)

ax_bot.text(0.5, 0.5, info_bot, fontsize=8.5, ha='center', va='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f0f0', edgecolor='#ccc'))

fig.suptitle('三因子加权方案深度对比分析 (v6 · 21面板全景诊断 · 多源数据聚合)',
             fontsize=22, fontweight='bold', y=0.988)

output_path = os.path.join(OUTPUT_DIR, 'three_schemes_deep_analysis_v6.png')
plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white',
            pil_kwargs={'optimize': True})
print(f"\nSaved: {output_path}")
print(f"Size: {os.path.getsize(output_path)} bytes")
plt.close()
print("Done.")
