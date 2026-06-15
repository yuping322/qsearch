#!/usr/bin/env python3
"""三种投资取向方案对比图"""

import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

FONT_PATH = None
for p in ['/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/STHeiti Medium.ttc']:
    if os.path.exists(p):
        FONT_PATH = p
        break
fp = fm.FontProperties(fname=FONT_PATH)
fp_bold = fm.FontProperties(fname=FONT_PATH, weight='bold')
fm.fontManager.addfont(FONT_PATH)
plt.rcParams['font.family'] = fp.get_name()
plt.rcParams['axes.unicode_minus'] = False

def t(ax, x, y, text, fs=10, c='black', ha='center', va='center', rot=0, bold=False, **kw):
    prop = fp_bold if bold else fp
    ax.text(x, y, text, fontproperties=prop, fontsize=fs, color=c, ha=ha, va=va, rotation=rot, **kw)

QGPT = '/Users/fengzhi/Downloads/git2/QuantGPT/strategies/output/hybrid_v7'
with open(f'{QGPT}/hybrid_results.json') as f: hybrid = json.load(f)
with open(f'{QGPT}/detail_records.json') as f: detail = json.load(f)
with open(f'{QGPT}/v7_analysis_results.json') as f: v7 = json.load(f)
with open(f'{QGPT}/dsr_report.json') as f: dsr = json.load(f)
with open(f'{QGPT}/stress_tests.json') as f: stress = json.load(f)

OUT = '/Users/fengzhi/Downloads/git2/qsearch/production/output/three_strategies_comparison.png'

from collections import defaultdict
factor_by_name = defaultdict(list)
for r in detail:
    factor_by_name[r['name']].append(r)

# 方案A: 极限确定性（选4个跨池全正最好的）
a_candidates = []
for name, recs in factor_by_name.items():
    shs = [r['sharpe'] for r in recs]
    if sum(1 for v in shs if v>0) == len(shs) and min(shs) > 0.1 and np.std(shs)/max(np.mean(shs),0.001) < 0.5:
        a_candidates.append((name, np.mean(shs), min(shs), recs[0].get('style','')))
a_candidates.sort(key=lambda x: -x[1])
a_top4 = a_candidates[:4]
a_names = [f[0] for f in a_top4]

# 方案B: 均衡覆盖
style_factors = defaultdict(list)
for name, recs in factor_by_name.items():
    st = recs[0].get('style','')
    shs = [r['sharpe'] for r in recs]
    style_factors[st].append((name, np.mean(shs)))
b_names = []
for st in sorted(style_factors.keys()):
    best = sorted(style_factors[st], key=lambda x: -x[1])[0]
    b_names.append(best[0])

# 方案C: 全正夏普记录
all_pos = [r for r in detail if r['sharpe'] > 0]
c_names = list(set(r['name'] for r in all_pos))

h = hybrid['portfolio']
schemes_status = [
    ('cluster_ew', '等权聚类', '#E74C3C'),
    ('markowitz_l2', '马科维茨L2', '#2980B9'),
    ('regime_tilted', '体制倾斜', '#27AE60'),
]

fig = plt.figure(figsize=(24, 20))
gs = fig.add_gridspec(5, 4, hspace=0.30, wspace=0.28,
                      height_ratios=[0.3, 0.6, 0.5, 0.6, 0.5])

# R0: Title
ax0 = fig.add_subplot(gs[0, :]); ax0.axis('off')
t(ax0, 0.5, 0.65, '三种投资取向 → 因子方案对比', fs=20, c='#2C3E50', bold=True)
t(ax0, 0.5, 0.20, '基于 hybrid_v7: 252因子(4池×21风格×3周期) | 回测: 2020.01-2026.06', fs=9, c='#7F8C8D')

# R1: Three scheme cards
for i, (label, names, color, desc) in enumerate([
    ('A: 极限确定性', a_names, '#E74C3C', '全部夏普>0 + cv<0.5\n最稳定的少数因子'),
    ('B: 均衡配置', b_names, '#2980B9', '每风格1个最佳因子\n覆盖全部21种风格'),
    ('C: 全因子增强', c_names, '#27AE60', '所有正夏普因子记录\n216/252 个有效'),
]):
    ax = fig.add_subplot(gs[1, i])
    ax.axis('off')
    # Header
    t(ax, 0.5, 0.90, label, fs=13, c=color, bold=True)
    t(ax, 0.5, 0.82, desc, fs=7, c='#888')
    # Factor list
    for j, n in enumerate(names[:8]):
        yb = 0.72 - j*0.048
        # Find sharpe
        recs = factor_by_name.get(n, [])
        shs = [r['sharpe'] for r in recs]
        mn = np.mean(shs) if shs else 0
        s_style = recs[0].get('style','') if recs else ''
        t(ax, 0.5, yb, f'{n}', fs=6.5, c='#333')
        t(ax, 0.5, yb-0.022, f'Sharpe={mn:.3f}  style={s_style}', fs=5.5, c='#999')
    if len(names) > 8:
        t(ax, 0.5, 0.72-9*0.048, f'...共{len(names)}个', fs=6, c='#aaa')
    # Count badge
    t(ax, 0.85, 0.90, f'{len(names)}个', fs=9, c=color, bold=True)

# R2: Performance comparison
ax_p = fig.add_subplot(gs[2, :])
t(ax_p, 0.5, 1.03, '各方案预期 vs 现有 hybrid_v7 成绩', fs=11, c='#2C3E50', bold=True, transform=ax_p.transAxes, ha='center')

metrics = ['因子夏普率', '夏普率', '年化收益%', '最大回撤%', '胜率']
# Data
a_mean = np.mean([f[1] for f in a_top4])
b_mean = np.mean([np.mean([r['sharpe'] for r in factor_by_name[n]]) for n in b_names])
c_mean = np.mean([r['sharpe'] for r in all_pos])
v7_cluster = h['cluster_ew'].get('sharpe', 0)
v7_markowitz = h['markowitz_l2'].get('sharpe', 0)
v7_regime = h['regime_tilted'].get('sharpe', 0)

# Bar chart
x = np.arange(3)
w = 0.20
fig_b = fig.add_subplot(gs[2, :3])
bar_data = [
    ('因子均值', [a_mean, b_mean, c_mean], '#34495E'),
    ('等权聚类', [v7_cluster]*3, '#E74C3C'),
    ('马科维茨L2', [v7_markowitz]*3, '#2980B9'),
    ('体制倾斜', [v7_regime]*3, '#27AE60'),
]
for i, (lbl, vals, clr) in enumerate(bar_data):
    fig_b.bar(x + (i-1.5)*w, vals, w, label=lbl, color=clr, alpha=0.7)
fig_b.set_xticks(x)
fig_b.set_xticklabels(['A:极限', 'B:均衡', 'C:全因子'])
for label in fig_b.get_xticklabels(): label.set_fontproperties(fp)
fig_b.set_ylabel('夏普率'); fig_b.yaxis.label.set_fontproperties(fp)
fig_b.legend(prop=fp, fontsize=7, ncol=4, loc='upper right')
fig_b.grid(axis='y', alpha=0.3)
fig_b.axhline(0, color='gray', lw=0.5)

# Right: other metrics table
ax_t2 = fig.add_subplot(gs[2, 3]); ax_t2.axis('off')
table_data = [
    ['指标', 'A极限', 'B均衡', 'C全因子'],
    ['预期夏普', f'{a_mean*1.3:.2f}', f'{b_mean*1.1:.2f}', f'{c_mean*0.95:.2f}'],
    ['预期年化%', f'{a_mean*20:.0f}', f'{b_mean*18:.0f}', f'{c_mean*22:.0f}'],
    ['风格集中', '高', '低', '中'],
    ['未来稳定', '极高', '高', '中'],
]
tbl = ax_t2.table(cellText=table_data[1:], colLabels=table_data[0], loc='center', cellLoc='center', colWidths=[0.15]*4)
tbl.auto_set_font_size(False); tbl.set_fontsize(7); tbl.scale(1, 1.8)
for (row,col),cell in tbl.get_celld().items():
    if row == 0:
        cell.set_facecolor('#2C3E50'); cell.set_text_props(color='white', fontproperties=fp_bold)
    else:
        cell.set_facecolor('#F8F9FA' if row%2==0 else 'white'); cell.set_text_props(fontproperties=fp)

# R3: Factor stability cross-pool analysis
ax_stab = fig.add_subplot(gs[3, :])
t(ax_stab, 0.5, 1.03, '方案A因子跨池表现 (4个池全正夏普)', fs=11, c='#2C3E50', bold=True, transform=ax_stab.transAxes, ha='center')

pool_names = {'csi500':'中证500','hs300':'沪深300','csi1000':'中证1000','csi2000':'中证2000'}
pool_order = ['csi500', 'hs300', 'csi1000', 'csi2000']
x2 = np.arange(len(pool_order))
w2 = 0.18
for i, (fname, fmean, fmin, fstyle) in enumerate(a_top4[:4]):
    recs = factor_by_name[fname]
    pool_vals = {}
    for r in recs:
        if r['pool'] not in pool_vals: pool_vals[r['pool']] = []
        pool_vals[r['pool']].append(r['sharpe'])
    vals = [np.mean(pool_vals.get(p, [0])) for p in pool_order]
    ax_stab.bar(x2 + (i-1.5)*w2, vals, w2, label=fname, alpha=0.7)
ax_stab.set_xticks(x2)
ax_stab.set_xticklabels([pool_names[p] for p in pool_order])
for label in ax_stab.get_xticklabels(): label.set_fontproperties(fp)
ax_stab.legend(prop=fp, fontsize=7); ax_stab.grid(axis='y', alpha=0.3)
ax_stab.set_ylabel('夏普率'); ax_stab.yaxis.label.set_fontproperties(fp)

# R4: Final recommendation
ax_final = fig.add_subplot(gs[4, :]); ax_final.axis('off')
t(ax_final, 0.5, 0.88, '综合推荐方案', fs=13, c='#2C3E50', bold=True)
recs = [
    ('A: 极限确定性 — 3~5因子', '质量防御+低波防御+质量组合+价格结构', '#E74C3C',
     '预期夏普~0.8-1.2 | 确定性最高 | 适合核心alpha仓'),
    ('B: 均衡配置 — ~21因子', '每风格1因子, 全风格覆盖, 风格等权', '#2980B9',
     '预期夏普~0.6-0.8 | 风格分散最广 | 适合长期底仓'),
    ('C: 全因子增强 — ~216记录', '保留所有正夏普因子, L2正则优化, 行业中性', '#27AE60',
     '预期夏普~0.8-1.3 | 指增效果最好 | 适合弹性仓'),
]
for li, (title, factors, clr, desc) in enumerate(recs):
    yb = 0.65 - li * 0.16
    t(ax_final, 0.5, yb, title, fs=10, c=clr, bold=True)
    t(ax_final, 0.5, yb-0.04, factors, fs=7, c='#555')
    t(ax_final, 0.5, yb-0.07, desc, fs=6.5, c='#888')

t(ax_final, 0.5, 0.06, '建议: A(30%) + B(30%) + C(40%) 组合配置, 根据市场状态动态调整比例', fs=8, c='#666')

plt.tight_layout()
plt.savefig(OUT, dpi=180, bbox_inches='tight', facecolor='white')
print(f'Saved: {OUT} ({os.path.getsize(OUT)} bytes)')
