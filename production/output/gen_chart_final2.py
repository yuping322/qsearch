#!/usr/bin/env python3
"""三方案深度对比图 v2 - 修复池/周期子图独立 + 更丰富"""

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
with open(f'{QGPT}/v7_analysis_results.json') as f: v7 = json.load(f)
with open(f'{QGPT}/attribution.json') as f: attrib = json.load(f)
with open(f'{QGPT}/detail_records.json') as f: detail = json.load(f)
with open(f'{QGPT}/dsr_report.json') as f: dsr = json.load(f)
with open(f'{QGPT}/stress_tests.json') as f: stress = json.load(f)
with open(f'{QGPT}/all_metrics.json') as f: all_metrics = json.load(f)

OUT = '/Users/fengzhi/Downloads/git2/qsearch/production/output/three_schemes_deep_analysis.png'

shap = {}
for k, v in attrib.get('shapley', {}).items():
    if isinstance(v, dict): shap[k] = v.get('shapley_mean', v.get('mean', 0))
    elif isinstance(v, (int, float)): shap[k] = v
loo = {}
for k, v in attrib.get('leave_one_out', {}).items():
    if isinstance(v, dict): loo[k] = v.get('shapley_mean', v.get('mean', v.get('value', 0)))
    elif isinstance(v, (int, float)): loo[k] = v

h = hybrid['portfolio']
scheme_defs = [
    ('cluster_ew',   '等权聚类 (3核)',  '#E74C3C'),
    ('markowitz_l2', '马科维茨 L2',    '#2980B9'),
    ('regime_tilted','体制倾斜',       '#27AE60'),
]
schemes = []
for sid, slabel, scolor in scheme_defs:
    schemes.append({'id': sid, 'label': slabel, 'color': scolor, 'data': h[sid]})

years = sorted(hybrid.get('yearly', {}).keys())
v7_portfolio = v7.get('portfolio_summary', {})

pools = sorted(set(r['pool'] for r in detail))
horizons = sorted(set(r['horizon'] for r in detail))
pool_names = {'csi500':'中证500','hs300':'沪深300','csi1000':'中证1000','csi2000':'中证2000'}
horizon_names = {5:'5天(周)',20:'20天(月)',60:'60天(季)'}

style_names = {
    'amount_flow': '资金流', 'antimarket': '对抗市场', 'autocorr': '自相关',
    'bollinger': '布林带', 'cross_asset': '跨资产', 'growth_value': '增长价值',
    'lowvol': '低波防御', 'macd_trend': 'MACD趋势', 'margin_flow': '资金流质',
    'momentum': '动量', 'obv_flow': 'OBV能量', 'price_structure': '价格结构',
    'quality_combo': '质量组合', 'quality_defense': '质量防御', 'reversal': '反转',
    'rsi_reversal': 'RSI反转', 'skew_kurt': '偏度峰度', 'turnover_quality': '换手质量',
    'volprice': '量价换手', 'volume_dynamics': '量能动力', 'vwap_signals': '均价信号'
}

fig = plt.figure(figsize=(30, 40))
gs = fig.add_gridspec(16, 6, hspace=0.28, wspace=0.30,
                      height_ratios=[0.35,0.5,0.55,0.55,0.55,0.55,0.45,0.45,0.45,0.4,0.45,0.4,0.35,0.35,0.35,0.35])

# R0: Title
ax0 = fig.add_subplot(gs[0,:]); ax0.axis('off')
t(ax0, 0.5, 0.60, 'Hybrid v7 三方案深度对比分析', fs=22, c='#2C3E50', bold=True)
t(ax0, 0.5, 0.15, '回测: 2020.01-2026.06 | 252因子停用 → 35精选因子 | 4池 × 21风格 × 3周期 | 含压力测试+DSR排序+额外方案对比',
  fs=10, c='#7F8C8D')

# R1: Summary table
ax_t = fig.add_subplot(gs[1,:]); ax_t.axis('off')
mdef = [
    ('sharpe','夏普率','%.3f',True), ('ann_ret_pct','年化收益%','%.2f',True),
    ('ann_vol_pct','年化波动%','%.2f',False), ('mdd_pct','最大回撤%','%.2f',False),
    ('calmar','卡玛比','%.3f',True), ('sortino','索提诺','%.3f',True),
    ('win_rate','胜率','%.3f',True), ('total_return','总收益%','%.2f',True),
]
cw = [0.10, 0.20, 0.20, 0.20, 0.15]
headers = ['指标'] + [s['label'] for s in schemes] + ['v6最终版']
rows = []
for mk, ml, fmt, hb in mdef:
    vals = [s['data'].get(mk, 0) for s in schemes]
    v6_val = v7_portfolio.get('v6_final', {}).get(mk, 'N/A')
    if isinstance(v6_val, (int,float)): v6_val_str = fmt % v6_val
    else: v6_val_str = str(v6_val)
    rows.append([ml] + [fmt % v for v in vals] + [v6_val_str])

tbl = ax_t.table(cellText=rows, colLabels=headers, loc='center', cellLoc='center', colWidths=cw)
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.6)
for (row,col),cell in tbl.get_celld().items():
    cell.set_edgecolor('#BDC3C7'); cell.set_linewidth(0.5)
    if row == 0:
        cell.set_facecolor('#2C3E50'); cell.set_text_props(color='white', fontproperties=fp_bold)
    else:
        bg = '#F8F9FA' if row % 2 == 0 else 'white'
        cell.set_facecolor(bg); cell.set_text_props(fontproperties=fp)

# R2-R5: Per-scheme detail
for i, s in enumerate(schemes):
    ax = fig.add_subplot(gs[2+i, :])
    ax.axis('off')
    t(ax, 0.5, 0.88, '%s 性能详情' % s['label'], fs=12, c=s['color'], bold=True)

    ax1 = fig.add_subplot(gs[2+i, :3]); ax1.axis('off')
    mnames = ['夏普','年化%','波动%','回撤%','卡玛','索提诺','胜率']
    mkeys = ['sharpe','ann_ret_pct','ann_vol_pct','mdd_pct','calmar','sortino','win_rate']
    mvals = [s['data'].get(k,0) for k in mkeys]
    colors_bar = ['#3498DB' if v>=0 else '#E74C3C' for v in mvals]
    bars = ax1.barh(mnames, mvals, color=colors_bar, alpha=0.7)
    for b, v in zip(bars, mvals):
        ax1.text(b.get_width()+0.01 if v>=0 else -0.05, b.get_y()+b.get_height()/2,
                 '%.3f' % v, fontproperties=fp, fontsize=7, va='center')
    for label in ax1.get_yticklabels(): label.set_fontproperties(fp)
    ax1.axvline(0, color='gray', lw=0.5)
    t(ax1, 0.5, -0.15, '关键指标', fs=8, c='#666', ha='center')

    ax2 = fig.add_subplot(gs[2+i, 3:5]); ax2.axis('off')
    shap_items = sorted(shap.items(), key=lambda x: -abs(x[1]))[:8]
    if shap_items:
        names_s = [n for n,_ in shap_items]
        vals_s = [v for _,v in shap_items]
        colors_s = ['#27AE60' if v>0 else '#E74C3C' for v in vals_s]
        bars2 = ax2.barh(range(len(names_s)), vals_s, color=colors_s, alpha=0.7)
        for b, v, n in zip(bars2, vals_s, names_s):
            ax2.text(b.get_width()+0.001, b.get_y()+b.get_height()/2, n,
                     fontproperties=fp, fontsize=6, va='center')
        ax2.set_yticks([]); ax2.axvline(0, color='gray', lw=0.5)
    t(ax2, 0.5, -0.15, 'Shapley归因Top8', fs=8, c='#666', ha='center')

    ax3 = fig.add_subplot(gs[2+i, 5:]); ax3.axis('off')
    loo_items = sorted(loo.items(), key=lambda x: -abs(x[1]))[:8]
    if loo_items:
        names_l = [n for n,_ in loo_items]
        vals_l = [v for _,v in loo_items]
        colors_l = ['#27AE60' if v>0 else '#E74C3C' for v in vals_l]
        bars3 = ax3.barh(range(len(names_l)), vals_l, color=colors_l, alpha=0.7)
        for b, v, n in zip(bars3, vals_l, names_l):
            ax3.text(b.get_width()+0.001, b.get_y()+b.get_height()/2, n,
                     fontproperties=fp, fontsize=6, va='center')
        ax3.set_yticks([]); ax3.axvline(0, color='gray', lw=0.5)
    t(ax3, 0.5, -0.15, 'Leave-One-Out Top8', fs=8, c='#666', ha='center')

# R5: v6_final extra
ax_extra = fig.add_subplot(gs[5,:]); ax_extra.axis('off')
t(ax_extra, 0.5, 0.88, 'v6最终版 (参考)', fs=12, c='#9B59B6', bold=True)
v6_data = v7_portfolio.get('v6_final', {})
ax1x = fig.add_subplot(gs[5,:3]); ax1x.axis('off')
mnames = ['夏普','年化%','波动%','回撤%','卡玛','索提诺','胜率']
mkeys = ['sharpe','ann_ret_pct','ann_vol_pct','mdd_pct','calmar','sortino','win_rate']
mvals = [v6_data.get(k,0) for k in mkeys]
colors_bar = ['#3498DB' if v>=0 else '#E74C3C' for v in mvals]
bars = ax1x.barh(mnames, mvals, color=colors_bar, alpha=0.7)
for b, v in zip(bars, mvals):
    ax1x.text(b.get_width()+0.01 if v>=0 else -0.05, b.get_y()+b.get_height()/2,
             '%.3f' % v, fontproperties=fp, fontsize=7, va='center')
for label in ax1x.get_yticklabels(): label.set_fontproperties(fp)
ax1x.axvline(0, color='gray', lw=0.5)
t(ax1x, 0.5, -0.15, '关键指标', fs=8, c='#666', ha='center')

# R6: Yearly performance bar
ax_y = fig.add_subplot(gs[6,:])
t(ax_y, 0.5, 1.03, '逐年夏普率对比 (含更多方案)', fs=11, c='#2C3E50', bold=True, transform=ax_y.transAxes, ha='center')
x = np.arange(len(years)); w = 0.15
for i, s in enumerate(schemes):
    yv = [hybrid.get('yearly',{}).get(y,{}).get(s['id'],{}).get('sharpe',0) for y in years]
    ax_y.bar(x + (i-1)*w, yv, w, label=s['label'], color=s['color'], alpha=0.7)
yv6 = [hybrid.get('yearly',{}).get(y,{}).get('v6_final',{}).get('sharpe',0) for y in years]
ax_y.bar(x + 2*w, yv6, w, label='v6最终版', color='#9B59B6', alpha=0.5)
ymom = [hybrid.get('yearly',{}).get(y,{}).get('momentum_w',{}).get('sharpe',0) for y in years]
ax_y.bar(x + 3*w, ymom, w, label='动量加权', color='#E67E22', alpha=0.5)
ax_y.set_xticks(x); ax_y.set_xticklabels(years)
for label in ax_y.get_xticklabels(): label.set_fontsize(7)
ax_y.legend(prop=fp, fontsize=7, ncol=5); ax_y.grid(axis='y', alpha=0.3)
ax_y.axhline(0, color='gray', lw=0.5)
ax_y.set_ylabel('夏普率'); ax_y.yaxis.label.set_fontproperties(fp)

# R7: Stress test
ax_stress = fig.add_subplot(gs[7,:])
t(ax_stress, 0.5, 1.03, '压力测试场景对比', fs=11, c='#2C3E50', bold=True, transform=ax_stress.transAxes, ha='center')
stress_scenarios = sorted(stress.keys())
x2 = np.arange(len(stress_scenarios)); w2 = 0.22
for i, s in enumerate(schemes):
    sv = []
    for sc in stress_scenarios:
        scd = stress[sc]
        if isinstance(scd, dict):
            sv.append(scd.get(s['id'], {}).get('return', scd.get(s['id'], 0)))
        else:
            sv.append(0)
    ax_stress.bar(x2 + (i-1)*w2, sv, w2, label=s['label'], color=s['color'], alpha=0.7)
ax_stress.set_xticks(x2); ax_stress.set_xticklabels([s[:12] for s in stress_scenarios])
for label in ax_stress.get_xticklabels(): label.set_fontsize(7)
ax_stress.legend(prop=fp, fontsize=8); ax_stress.grid(axis='y', alpha=0.3)
ax_stress.axhline(0, color='gray', lw=0.5)
ax_stress.set_ylabel('收益%'); ax_stress.yaxis.label.set_fontproperties(fp)

# R8: Style distribution
ax_st = fig.add_subplot(gs[8,:])
t(ax_st, 0.5, 1.03, '因子风格分布 (按平均夏普率排序)', fs=11, c='#2C3E50', bold=True, transform=ax_st.transAxes, ha='center')
style_data = {}
for r in detail:
    st = r.get('style', r.get('group', 'unknown'))
    if st not in style_data: style_data[st] = []
    style_data[st].append(r['sharpe'])
style_avg = {k: np.mean(v) for k,v in style_data.items()}
style_avg_sorted = sorted(style_avg.items(), key=lambda x: -x[1])
sn = [style_names.get(s,s) for s,_ in style_avg_sorted[:12]]
sv = [v for _,v in style_avg_sorted[:12]]
cs = ['#27AE60' if v>0 else '#E74C3C' for v in sv]
ax_st.barh(range(len(sn)), sv, color=cs, alpha=0.7)
ax_st.set_yticks(range(len(sn))); ax_st.set_yticklabels(sn)
for label in ax_st.get_yticklabels(): label.set_fontsize(7)
ax_st.axvline(0, color='gray', lw=0.5); ax_st.grid(axis='x', alpha=0.3)
ax_st.set_xlabel('平均夏普率'); ax_st.xaxis.label.set_fontproperties(fp)

# R9: Pool distribution (独立子图)
ax_p = fig.add_subplot(gs[9,:])
t(ax_p, 0.5, 1.03, '不同因子池有效因子统计', fs=11, c='#2C3E50', bold=True, transform=ax_p.transAxes, ha='center')
pos_by_pool = {}
avg_sharpe_by_pool = {}
for p in pools:
    records = [r for r in detail if r['pool']==p]
    pos_by_pool[p] = sum(1 for r in records if r['sharpe']>0)/len(records) if records else 0
    avg_sharpe_by_pool[p] = np.mean([r['sharpe'] for r in records]) if records else 0
x_p = np.arange(len(pools)); w_p = 0.30
ax_p.bar(x_p - w_p/2, [pos_by_pool[p] for p in pools], w_p, label='正夏普占比', color='#3498DB', alpha=0.7)
ax_p.set_xticks(x_p); ax_p.set_xticklabels([pool_names[p] for p in pools])
for label in ax_p.get_xticklabels(): label.set_fontproperties(fp)
ax_p.set_ylabel('正夏普占比'); ax_p.yaxis.label.set_fontproperties(fp)
ax_p.legend(prop=fp, fontsize=8, loc='upper left'); ax_p.grid(axis='y', alpha=0.3)
ax_p2 = ax_p.twinx()
ax_p2.bar(x_p + w_p/2, [avg_sharpe_by_pool[p] for p in pools], w_p, label='平均夏普率', color='#E67E22', alpha=0.5)
ax_p2.set_ylabel('平均夏普率'); ax_p2.yaxis.label.set_fontproperties(fp)
ax_p2.legend(prop=fp, fontsize=8, loc='upper right')

# R10: Horizon distribution (独立子图)
ax_h = fig.add_subplot(gs[10,:])
t(ax_h, 0.5, 1.03, '不同持有周期因子表现', fs=11, c='#2C3E50', bold=True, transform=ax_h.transAxes, ha='center')
pos_by_hor = {}
avg_sharpe_by_hor = {}
for h in horizons:
    records = [r for r in detail if r['horizon']==h]
    pos_by_hor[h] = sum(1 for r in records if r['sharpe']>0)/len(records) if records else 0
    avg_sharpe_by_hor[h] = np.mean([r['sharpe'] for r in records]) if records else 0
x_h = np.arange(len(horizons)); w_h = 0.30
ax_h.bar(x_h - w_h/2, [pos_by_hor[h] for h in horizons], w_h, label='正夏普占比', color='#3498DB', alpha=0.7)
ax_h.set_xticks(x_h); ax_h.set_xticklabels([horizon_names[h] for h in horizons])
for label in ax_h.get_xticklabels(): label.set_fontproperties(fp)
ax_h.set_ylabel('正夏普占比'); ax_h.yaxis.label.set_fontproperties(fp)
ax_h.legend(prop=fp, fontsize=8, loc='upper left'); ax_h.grid(axis='y', alpha=0.3)
ax_h2 = ax_h.twinx()
ax_h2.bar(x_h + w_h/2, [avg_sharpe_by_hor[h] for h in horizons], w_h, label='平均夏普率', color='#2ECC71', alpha=0.5)
ax_h2.set_ylabel('平均夏普率'); ax_h2.yaxis.label.set_fontproperties(fp)
ax_h2.legend(prop=fp, fontsize=8, loc='upper right')

# R11: Pool × Horizon 交叉分析
ax_cross = fig.add_subplot(gs[11,:])
t(ax_cross, 0.5, 1.03, '池×周期 交叉分析 (平均夏普率)', fs=11, c='#2C3E50', bold=True, transform=ax_cross.transAxes, ha='center')
cross_matrix = np.zeros((len(pools), len(horizons)))
for pi, p in enumerate(pools):
    for hi, h in enumerate(horizons):
        records = [r for r in detail if r['pool']==p and r['horizon']==h]
        cross_matrix[pi][hi] = np.mean([r['sharpe'] for r in records]) if records else 0
im = ax_cross.imshow(cross_matrix, cmap='RdYlGn', aspect='auto', vmin=-0.3, vmax=0.3)
for pi in range(len(pools)):
    for hi in range(len(horizons)):
        val = cross_matrix[pi][hi]
        ax_cross.text(hi, pi, '%.3f'%val, ha='center', va='center', fontproperties=fp,
                     fontsize=8, color='white' if abs(val)>0.15 else 'black')
ax_cross.set_xticks(range(len(horizons)))
ax_cross.set_xticklabels([horizon_names[h] for h in horizons])
ax_cross.set_yticks(range(len(pools)))
ax_cross.set_yticklabels([pool_names[p] for p in pools])
for label in ax_cross.get_xticklabels(): label.set_fontproperties(fp)
for label in ax_cross.get_yticklabels(): label.set_fontproperties(fp)
fig.colorbar(im, ax=ax_cross, shrink=0.6)

# R12: Top/Bottom factors
ax_tb = fig.add_subplot(gs[12,:]); ax_tb.axis('off')
t(ax_tb, 0.5, 0.82, '最佳/最差因子明细', fs=11, c='#2C3E50', bold=True)
top5 = sorted(detail, key=lambda r: -r['sharpe'])[:5]
bot5 = sorted(detail, key=lambda r: r['sharpe'])[:5]
tb_lines = []
for rank, r in enumerate(top5):
    lbl = style_names.get(r.get('style',r.get('group','')), r.get('style',r.get('group','')))
    hzn = horizon_names.get(r['horizon'], r['horizon'])
    pl = pool_names.get(r['pool'], r['pool'])
    tb_lines.append('Top%d: %s | %s | %s | H%d(%s) | 夏普=%.3f | 单调=%.2f' %
                    (rank+1, r.get('name','?'), lbl, pl, r['horizon'], hzn, r['sharpe'], r.get('monotonicity',0)))
tb_lines.append('')
for rank, r in enumerate(bot5):
    lbl = style_names.get(r.get('style',r.get('group','')), r.get('style',r.get('group','')))
    hzn = horizon_names.get(r['horizon'], r['horizon'])
    pl = pool_names.get(r['pool'], r['pool'])
    tb_lines.append('Bot%d: %s | %s | %s | H%d(%s) | 夏普=%.3f' %
                    (rank+1, r.get('name','?'), lbl, pl, r['horizon'], hzn, r['sharpe']))
for li, line in enumerate(tb_lines):
    c = '#C0392B' if line.startswith('Bot') else '#27AE60' if line.startswith('Top') else '#333'
    t(ax_tb, 0.5, 0.65 - li*0.055, line, fs=7, c=c)

# R13: DSR
ax_dsr = fig.add_subplot(gs[13,:]); ax_dsr.axis('off')
t(ax_dsr, 0.5, 0.82, 'DSR(Deflated Sharpe Ratio)分析', fs=11, c='#2C3E50', bold=True)
dsr_ew = dsr.get('equal_weight_selected', {})
dsr_rand = dsr.get('random_distribution', {})
dsr_lines = []
if isinstance(dsr_ew, dict):
    for k,v in [('dsr','组合DSR'),('e_max_sr','最大随机期望夏普'),('std_max_sr','随机标准差'),('p_value','p值')]:
        dsr_lines.append('%s: %.4f' % (v, dsr_ew.get(k,0)))
if isinstance(dsr_rand, dict):
    for k,v in [('mean_random_sr','随机分布均值夏普'),('percentile_99','随机分布99%分位')]:
        dsr_lines.append('%s: %.4f' % (v, dsr_rand.get(k,0)))
full_sharpe = attrib.get('full_portfolio_sharpe', 'N/A')
if isinstance(full_sharpe, dict): full_sharpe = full_sharpe.get('sharpe','N/A')
dsr_lines.append('全组合夏普: %s' % str(full_sharpe))
all_sharpes = [r['sharpe'] for r in detail]
n_pos = sum(1 for v in all_sharpes if v>0)
best_r = max(detail, key=lambda r: r['sharpe'])
worst_r = min(detail, key=lambda r: r['sharpe'])
dsr_lines.append('正夏普因子数: %d/%d (%.1f%%)' % (n_pos, len(all_sharpes), n_pos/len(all_sharpes)*100))
dsr_lines.append('最佳: %s(%s,H%d) 夏普=%.3f' % (best_r['name'], best_r['pool'], best_r['horizon'], best_r['sharpe']))
dsr_lines.append('最差: %s(%s,H%d) 夏普=%.3f' % (worst_r['name'], worst_r['pool'], worst_r['horizon'], worst_r['sharpe']))
cew_s = schemes[0]['data'].get('sharpe',0)
ml2_s = schemes[1]['data'].get('sharpe',0)
rg_s  = schemes[2]['data'].get('sharpe',0)
best_s = max([('等权聚类',cew_s),('马科维茨L2',ml2_s),('体制倾斜',rg_s)], key=lambda x:x[1])
dsr_lines.append('最佳方案: %s (夏普=%.3f)' % (best_s[0], best_s[1]))
for li, line in enumerate(dsr_lines):
    t(ax_dsr, 0.5, 0.70 - li*0.065, line, fs=8, c='#333')

# R14: Top styles × Pool 交叉
ax_corr = fig.add_subplot(gs[14,:])
t(ax_corr, 0.5, 1.03, 'Top风格 × 因子池 有效性 (平均夏普)', fs=11, c='#2C3E50', bold=True, transform=ax_corr.transAxes, ha='center')
top_styles = [s for s,_ in style_avg_sorted[:8]]
corr_matrix = np.zeros((len(top_styles), len(pools)))
for si, st in enumerate(top_styles):
    for pi, p in enumerate(pools):
        recs = [r for r in detail if r.get('style',r.get('group',''))==st and r['pool']==p]
        corr_matrix[si][pi] = np.mean([r['sharpe'] for r in recs]) if recs else 0
im2 = ax_corr.imshow(corr_matrix, cmap='RdYlGn', aspect='auto', vmin=-0.3, vmax=0.3)
for si in range(len(top_styles)):
    for pi in range(len(pools)):
        val = corr_matrix[si][pi]
        ax_corr.text(pi, si, '%.3f'%val, ha='center', va='center', fontproperties=fp,
                     fontsize=7, color='white' if abs(val)>0.15 else 'black')
ax_corr.set_xticks(range(len(pools)))
ax_corr.set_xticklabels([pool_names[p] for p in pools])
ax_corr.set_yticks(range(len(top_styles)))
ax_corr.set_yticklabels([style_names.get(s,s) for s in top_styles])
for label in ax_corr.get_xticklabels(): label.set_fontsize(7)
for label in ax_corr.get_yticklabels(): label.set_fontsize(7)
fig.colorbar(im2, ax=ax_corr, shrink=0.6)

# R15: Strategy positioning
ax_ov = fig.add_subplot(gs[15,:]); ax_ov.axis('off')
t(ax_ov, 0.5, 0.80, '三方案策略定位对比', fs=11, c='#2C3E50', bold=True)
t(ax_ov, 0.5, 0.63, '三方案使用相同的35个精选因子，差异在于权重分配方式', fs=8, c='#666')
olines = [
    ('等权聚类','各因子等权 → 选股分散度最高,行业覆盖广,夏普=%.3f' % cew_s, '#E74C3C'),
    ('马科维茨L2','L2正则优化权重 → 稳健选股,风险收益最优,夏普=%.3f' % ml2_s, '#2980B9'),
    ('体制倾斜','动态适应市场体制 → 择时性强,防御突出,夏普=%.3f' % rg_s, '#27AE60'),
]
for li, (name, desc, clr) in enumerate(olines):
    yb = 0.48 - li*0.13
    t(ax_ov, 0.5, yb, name, fs=10, c=clr, bold=True)
    t(ax_ov, 0.5, yb-0.06, desc, fs=7, c='#555')
t(ax_ov, 0.5, 0.06, '另可选方案: v6最终版(%.3f) / 动量加权(%.3f) / 风险平价(%.3f)' %
  (v7_portfolio.get('v6_final',{}).get('sharpe',0),
   v7_portfolio.get('momentum_w',{}).get('sharpe',0),
   v7_portfolio.get('risk_parity',{}).get('sharpe',0)), fs=7, c='#999')

plt.tight_layout()
plt.savefig(OUT, dpi=180, bbox_inches='tight', facecolor='white')
print('Chart saved: ' + OUT)
print('Size: %d bytes' % os.path.getsize(OUT))
