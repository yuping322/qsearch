#!/usr/bin/env python3
"""
run_l1_eval.py - L1 因子评估分析

从 governor.db 读取 17 个 L1 因子（含 CQS/IC/Conviction），
映射到 hybrid_v6 回测风格数据，生成图表和评估报告。

纯 sqlite3 + pandas + matplotlib，无 qsearch 依赖，Python 3.9 兼容。

用法:
    python strategies/run_l1_eval.py
"""

import sqlite3
import json
import os
import re
import sys
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# CJK font support
for _font in ['Heiti TC', 'Songti SC']:
    try:
        plt.rcParams['font.sans-serif'] = [_font] + plt.rcParams.get('font.sans-serif', [])
        break
    except Exception:
        continue

# ── 路径 ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)
DB_PATH = os.path.join(PROJ_DIR, 'governor.db')
HYBRID_RESULTS = os.path.join(SCRIPT_DIR, 'hybrid_v6', 'hybrid_results.json')
HYBRID_RETURNS = os.path.join(SCRIPT_DIR, 'hybrid_v6', 'hybrid_returns.csv')
OUT_DIR = os.path.join(SCRIPT_DIR, 'output', 'l1_eval')
os.makedirs(OUT_DIR, exist_ok=True)

# ── 风格映射: governor.db style -> hybrid_results backtest style(s) ──
STYLE_MAP = {
    'momentum': ['momentum'],
    'lowvol': ['lowvol'],
    'tech': ['macd_trend', 'bollinger', 'obv_flow', 'price_structure', 'volprice', 'volume_dynamics'],
    'value': ['fundamental'],
    'quality': ['quality_combo', 'fundamental'],
    'size': ['fundamental'],
    'growth': ['fundamental', 'cross_asset'],
    'crossasset': ['cross_asset'],
}

STYLE_COLORS = {
    'momentum': '#E74C3C', 'lowvol': '#3498DB', 'tech': '#2ECC71',
    'value': '#F39C12', 'quality': '#9B59B6', 'size': '#1ABC9C',
    'growth': '#E67E22', 'crossasset': '#95A5A6',
    'fundamental': '#F39C12', 'quality_combo': '#9B59B6',
    'cross_asset': '#95A5A6', 'macd_trend': '#2ECC71',
    'bollinger': '#27AE60', 'obv_flow': '#1ABC9C',
    'price_structure': '#16A085', 'volprice': '#2ECC71',
    'volume_dynamics': '#8E44AD',
}

STYLE_NAMES = {
    'momentum': '动量趋势', 'lowvol': '低波防御', 'tech': '技术',
    'value': '价值', 'quality': '质量', 'size': '规模', 'growth': '成长',
    'crossasset': '跨资产', 'fundamental': '质量防御', 'quality_combo': '质量组合',
    'cross_asset': '跨资产信号',
}


# ── 数据加载 ──

def load_l1_factors(db_path):
    """从 governor.db 加载 17 个 L1 因子及其评估数据."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    rows = conn.execute("""
        SELECT f.id, f.name, f.style, f.family, f.source_file, f.expression,
               ft.tier, ft.reason, ft.best_sharpe, ft.best_ic,
               ft.n_pools_evaluated,
               me.ic_20d, me.ic_sharpe_60d, me.conviction_score,
               me.regime_alignment, me.ic_velocity, me.cusum_stat
        FROM factor_definitions f
        JOIN factor_tier ft ON f.id = ft.factor_id
        LEFT JOIN (
            SELECT me1.* FROM momentum_entries me1
            JOIN (
                SELECT factor_expression, MAX(trade_date) AS max_date
                FROM momentum_entries GROUP BY factor_expression
            ) me2 ON me1.factor_expression = me2.factor_expression
                  AND me1.trade_date = me2.max_date
        ) me ON f.expression = me.factor_expression
        WHERE ft.tier = 'L1'
        ORDER BY f.style, f.name
    """).fetchall()
    conn.close()

    records = []
    dict_rows = [dict(r) for r in rows]
    # sanity: 如果所有 L1 因子 IC 相同（占位符），报警
    ic_values_raw = [d.get('ic_20d') or 0.0 for d in dict_rows]
    unique_ic = len(set(f'{x:.6f}' for x in ic_values_raw))
    if unique_ic <= 1 and len(ic_values_raw) > 1:
        import warnings
        warnings.warn(f'All {len(ic_values_raw)} L1 factors have the same IC ({ic_values_raw[0]:.6f})! '
                      'This is placeholder data, not real backtest results. '
                      'Run compute_l1_real_ic.py first.')
    for r in dict_rows:

        d = dict(r)
        m = re.search(r'CQS=(\d+)', d.get('reason') or '')
        d['_cqs'] = int(m.group(1)) if m else 0
        d['_ic_20d'] = d.get('ic_20d') or 0.0
        d['_conviction'] = d.get('conviction_score') or 0.0
        records.append(d)

    return pd.DataFrame(records)


def load_backtest_data():
    """加载 hybrid_results.json 回测数据."""
    with open(HYBRID_RESULTS) as f:
        data = json.load(f)

    ind_df = pd.DataFrame(data['individual'])

    style_agg = []
    for s in ind_df['style'].unique():
        sub = ind_df[ind_df['style'] == s]
        style_agg.append({
            'style': s,
            'style_name': sub['style_name'].iloc[0],
            'n_items': len(sub),
            'sharpe_mean': sub['sharpe'].mean(),
            'sharpe_max': sub['sharpe'].max(),
            'ann_ret_mean': sub['ann_ret_pct'].mean(),
            'mdd_mean': sub['mdd_pct'].mean(),
            'calmar_mean': sub['calmar'].mean(),
            'sortino_mean': sub['sortino'].mean(),
            'win_rate_mean': sub['win_rate'].mean(),
        })

    style_agg = pd.DataFrame(style_agg)
    portfolio = data.get('portfolio', {})
    return ind_df, style_agg, portfolio


def load_returns():
    """加载 hybrid_returns.csv 收益序列."""
    df = pd.read_csv(HYBRID_RETURNS, index_col=0, parse_dates=True)
    return df


# ── 辅助 ──

def compute_cqs_breakdown(row):
    ic_score = 6 if row['_ic_20d'] >= 0.05 else (2 if row['_ic_20d'] < 0 else 0)
    pool_score = 3 if row['n_pools_evaluated'] >= 2 else 1
    source_score = 2 if row['source_file'] == 'factors_master.yaml' else (
        1 if row['source_file'] == 'factors.yaml' else 0)
    expr_score = 1
    return ic_score, pool_score, source_score, expr_score


def _style_color(s, default='#95A5A6'):
    return STYLE_COLORS.get(s, default)


# ── 图表 1: IC Bar ──

def chart_ic_bar(factors):
    names = factors['name'].tolist()
    styles = factors['style'].tolist()
    ic_vals = factors['_ic_20d'].tolist()
    cqs_vals = factors['_cqs'].tolist()

    fig, ax = plt.subplots(figsize=(16, 6.5))
    x = np.arange(len(names))
    colors = [_style_color(s) for s in styles]
    bars = ax.bar(x, ic_vals, color=colors, width=0.6, edgecolor='white', linewidth=0.5)

    for bar, cqs, nm in zip(bars, cqs_vals, names):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0008,
                f'CQS={cqs}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    style_groups = defaultdict(list)
    for i, s in enumerate(styles):
        style_groups[s].append(i)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)

    y_top = max(ic_vals) * 1.18
    for s, idxs in style_groups.items():
        mid = (idxs[0] + idxs[-1]) / 2
        ax.annotate(f'{s} ({len(idxs)})', xy=(mid, y_top), ha='center', va='bottom',
                    fontsize=10, fontweight='bold', color=_style_color(s),
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor=_style_color(s), alpha=0.85))

    ax.axhline(y=0.05, color='red', linestyle='--', linewidth=0.8, alpha=0.4)
    ax.text(x[-1] + 0.3, 0.0505, 'IC=0.05', color='red', fontsize=8, alpha=0.5)

    ax.set_ylabel('IC (20d)', fontsize=12)
    ax.set_title('L1 Factor IC 20d by Style', fontsize=14, fontweight='bold', pad=18)
    ax.set_ylim(0, y_top * 1.05)
    ax.grid(axis='y', alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'ic_bar.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ── 图表 2: Quality Heatmap ──

def chart_quality_heatmap(factors):
    metrics = ['_ic_20d', 'ic_sharpe_60d', '_conviction',
               'ic_velocity', 'regime_alignment', 'cusum_stat']
    labels = ['IC 20d', 'IC Sharpe\n60d', 'Conviction',
              'IC Velocity', 'Regime\nAlign', 'CUSUM']

    names = factors['name'].tolist()
    data = np.array([[row.get(m, 0) or 0 for m in metrics]
                     for _, row in factors.iterrows()])

    fig, ax = plt.subplots(figsize=(13, 8))
    im = ax.imshow(data, aspect='auto', cmap='RdYlGn', vmin=-0.1, vmax=0.6)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=9)

    for i in range(len(names)):
        for j in range(len(labels)):
            val = data[i, j]
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    fontsize=7, color='white' if val > 0.3 else 'black')

    plt.colorbar(im, ax=ax, shrink=0.6)
    ax.set_title('L1 Factor Quality Heatmap', fontsize=14, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'quality_heatmap.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ── 图表 3: CQS Breakdown ──

def chart_cqs_breakdown(factors):
    comp_names = ['Signal', 'Pool', 'Source', 'Expr']
    comp_colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']

    names = factors['name'].tolist()
    breakdowns = [compute_cqs_breakdown(row) for _, row in factors.iterrows()]

    fig, ax = plt.subplots(figsize=(16, 6.5))
    x = np.arange(len(names))
    bottom = np.zeros(len(names))

    for ci, (cname, ccolor) in enumerate(zip(comp_names, comp_colors)):
        vals = [b[ci] for b in breakdowns]
        ax.bar(x, vals, bottom=bottom, label=cname, color=ccolor, width=0.6, edgecolor='white')
        bottom += vals

    for i, b in enumerate(breakdowns):
        total = sum(b)
        ax.text(i, total + 0.15, str(total), ha='center', va='bottom',
                fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('CQS Score', fontsize=12)
    ax.set_title('L1 Factor CQS Breakdown', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_ylim(0, 14)
    ax.grid(axis='y', alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'cqs_breakdown.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ── 图表 4: Style Backtest Comparison ──

def chart_style_backtest(factors, style_agg):
    l1_styles = factors['style'].unique()
    bt_styles = set()
    for ls in l1_styles:
        bt_styles.update(STYLE_MAP.get(ls, []))

    relevant = style_agg[style_agg['style'].isin(bt_styles)].copy()
    if relevant.empty:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    for ax, metric, title, color in zip(
        axes,
        ['sharpe_mean', 'ann_ret_mean', 'calmar_mean'],
        ['Sharpe Ratio', 'Annual Return (%)', 'Calmar Ratio'],
        ['#E74C3C', '#27AE60', '#3498DB']
    ):
        sorted_df = relevant.sort_values(metric, ascending=True)
        vals = sorted_df[metric].values
        ax.barh(range(len(sorted_df)), vals, color=color, alpha=0.8)
        ax.set_yticks(range(len(sorted_df)))
        ax.set_yticklabels(sorted_df['style_name'].values, fontsize=10)
        ax.set_xlabel(title, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f'{v:.2f}', va='center', fontsize=8)

    fig.suptitle('Style Backtest Performance (L1-Related)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'style_backtest.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ── 图表 5: Returns Curves ──

def chart_returns_curves(factors):
    returns_df = load_returns()

    l1_styles = factors['style'].unique()
    bt_styles = set()
    for ls in l1_styles:
        bt_styles.update(STYLE_MAP.get(ls, []))

    style_cols = []
    for col in returns_df.columns:
        for bs in bt_styles:
            if bs in col and col not in ['equal_weight', 'risk_parity',
                                          'cluster_weighted', 'sharpe_weighted',
                                          'momentum_weighted']:
                style_cols.append(col)
                break

    portfolio_cols = [c for c in returns_df.columns if c in [
        'equal_weight', 'risk_parity', 'momentum_weighted',
        'v6_final', 'v6_final_calendar'
    ]]

    fig, axes = plt.subplots(1, 2, figsize=(20, 6.5))

    # Left: style return curves
    ax = axes[0]
    if style_cols:
        cum = (1 + returns_df[style_cols]).cumprod()
        for col in style_cols:
            bs_match = next((bs for bs in bt_styles if bs in col), 'unknown')
            ax.plot(cum.index, cum[col], label=bs_match,
                    color=_style_color(bs_match), linewidth=1.1, alpha=0.85)
    ax.set_title('Cumulative Returns: L1-Related Styles', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Return', fontsize=11)
    ax.legend(loc='upper left', fontsize=7, ncol=2)
    ax.grid(alpha=0.25)
    ax.axhline(y=1, color='gray', linewidth=0.5)

    # Right: portfolio curves
    ax = axes[1]
    if portfolio_cols:
        cum = (1 + returns_df[portfolio_cols]).cumprod()
        pal = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
        for i, col in enumerate(portfolio_cols):
            ax.plot(cum.index, cum[col], label=col, color=pal[i % 5], linewidth=1.3)
    ax.set_title('Cumulative Returns: Portfolio Strategies', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Return', fontsize=11)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(alpha=0.25)
    ax.axhline(y=1, color='gray', linewidth=0.5)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'returns_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ── 图表 6: Correlation Heatmap ──

def chart_correlation(factors):
    returns_df = load_returns()

    l1_styles = factors['style'].unique()
    bt_styles = set()
    for ls in l1_styles:
        bt_styles.update(STYLE_MAP.get(ls, []))

    cols = []
    for col in returns_df.columns:
        for bs in bt_styles:
            if bs in col and col not in ['equal_weight', 'risk_parity']:
                cols.append(col)
                break

    for pc in ['v6_final', 'v6_final_calendar', 'momentum_weighted']:
        if pc in returns_df.columns and pc not in cols:
            cols.append(pc)

    if not cols:
        return None

    corr = returns_df[cols[:20]].corr()
    labels_short = [c.split('_h')[0].replace('_', '\n') if '_h' in c else c
                    for c in corr.columns]

    fig, ax = plt.subplots(figsize=(15, 12))
    im = ax.imshow(corr.values, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)

    ax.set_xticks(np.arange(len(labels_short)))
    ax.set_yticks(np.arange(len(labels_short)))
    ax.set_xticklabels(labels_short, rotation=90, fontsize=6)
    ax.set_yticklabels(labels_short, fontsize=6)

    plt.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title('Return Correlation: L1-Related Styles & Portfolio',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'correlation.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ── 图表 7: Dashboard ──

def chart_dashboard(factors, portfolio):
    fig = plt.figure(figsize=(21, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.30, wspace=0.28)

    # 1 — style pie
    ax1 = fig.add_subplot(gs[0, 0])
    sc = factors['style'].value_counts()
    colors = [_style_color(s) for s in sc.index]
    wedges, texts, autotexts = ax1.pie(
        sc.values, labels=sc.index, colors=colors,
        autopct='%d%%', startangle=90, textprops={'fontsize': 9})
    ax1.set_title('L1 Style Distribution', fontsize=11, fontweight='bold')

    # 2 — CQS distribution
    ax2 = fig.add_subplot(gs[0, 1])
    cqs_cnt = factors['_cqs'].value_counts().sort_index()
    ax2.bar(cqs_cnt.index.astype(str), cqs_cnt.values, color='#2ECC71', width=0.5)
    ax2.set_title('L1 CQS Distribution', fontsize=11, fontweight='bold')
    ax2.set_xlabel('CQS')
    ax2.set_ylabel('Count')
    for i, v in enumerate(cqs_cnt.values):
        ax2.text(i, v, str(v), ha='center', va='bottom', fontsize=10)

    # 3 — source bar
    ax3 = fig.add_subplot(gs[0, 2])
    src = factors['source_file'].value_counts()
    ax3.barh(range(len(src)), src.values, color='#3498DB')
    ax3.set_yticks(range(len(src)))
    ax3.set_yticklabels([s.replace('.yaml', '') for s in src.index], fontsize=9)
    ax3.set_title('L1 Source Distribution', fontsize=11, fontweight='bold')
    for i, v in enumerate(src.values):
        ax3.text(v + 0.1, i, str(v), va='center', fontsize=9)

    # 4 — portfolio text
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.axis('off')
    lines = ['Portfolio Performance', '-' * 22]
    for k, v in sorted(portfolio.items(),
                       key=lambda x: x[1].get('sharpe', 0), reverse=True)[:6]:
        lines.append(f'{k[:22]:22s} S={v.get("sharpe","-"):>5}  R={v.get("ann_ret_pct","-"):>5}%')
    ax4.text(0.05, 0.95, '\n'.join(lines), fontsize=9.5, va='top',
             fontfamily='monospace', transform=ax4.transAxes)

    # 5 — metrics grouped bar (spans 2 cols)
    ax5 = fig.add_subplot(gs[1:, :2])
    names = factors['name'].tolist()
    x = np.arange(len(names))
    w = 0.22

    ic_v = [row['_ic_20d'] for _, row in factors.iterrows()]
    cv_v = [row.get('_conviction', 0) or 0 for _, row in factors.iterrows()]
    sh_v = [row.get('ic_sharpe_60d', 0) or 0 for _, row in factors.iterrows()]

    ax5.bar(x - w, ic_v, w, label='IC 20d', color='#E74C3C', alpha=0.85)
    ax5.bar(x, cv_v, w, label='Conviction', color='#3498DB', alpha=0.85)
    ax5.bar(x + w, sh_v, w, label='IC Sharpe 60d', color='#2ECC71', alpha=0.85)
    ax5.set_xticks(x)
    ax5.set_xticklabels(names, rotation=45, ha='right', fontsize=7)
    ax5.set_title('L1 Factor Metrics Comparison', fontsize=11, fontweight='bold')
    ax5.legend(fontsize=8)
    ax5.grid(axis='y', alpha=0.25)
    ax5.axhline(y=0.05, color='gray', linestyle='--', linewidth=0.5, alpha=0.4)

    # 6 — factor table (spans 2 cols)
    ax6 = fig.add_subplot(gs[1:, 2:])
    ax6.axis('off')

    table_data = []
    style_order = []
    for _, row in factors.iterrows():
        xp = 'Y' if row['n_pools_evaluated'] >= 2 else ''
        table_data.append([
            row['name'][:24],
            row['style'],
            str(row['_cqs']),
            f"{row['_ic_20d']:.3f}",
            f"{row.get('_conviction', 0):.3f}",
            xp,
            str(row['n_pools_evaluated']),
        ])
        style_order.append(row['style'])

    col_labels = ['Factor', 'Style', 'CQS', 'IC 20d', 'Conviction', 'XP', 'Pools']
    table = ax6.table(cellText=table_data, colLabels=col_labels,
                      cellLoc='center', loc='upper center',
                      colWidths=[0.22, 0.08, 0.06, 0.08, 0.10, 0.04, 0.05])
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.3)

    # header
    for j in range(len(col_labels)):
        table[(0, j)].set_facecolor('#2C3E50')
        table[(0, j)].set_text_props(color='white', fontweight='bold')

    # alternate row colors by style
    for i in range(len(table_data)):
        s = style_order[i]
        try:
            rgb = mcolors.hex2color(_style_color(s))
            light = tuple((1 + c) / 2 for c in rgb)
            table[(i + 1, 0)].set_facecolor(light)
        except Exception:
            pass

    fig.suptitle('L1 Factor Evaluation Dashboard', fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'dashboard.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ── 报告生成 ──

def generate_report(factors, style_agg, portfolio):
    l1_styles = factors['style'].unique()
    n_cross = len(factors[factors['n_pools_evaluated'] >= 2])
    master_n = len(factors[factors['source_file'] == 'factors_master.yaml'])
    yaml_n = len(factors[factors['source_file'] == 'factors.yaml'])

    # style mapping section
    mapping_lines = []
    for ls in sorted(l1_styles):
        bt = STYLE_MAP.get(ls, [])
        bt_names = [STYLE_NAMES.get(b, b) for b in bt]
        mapping_lines.append(f'  - **{ls}** → {", ".join(bt_names)}')

    # per-factor detail
    factor_sections = []
    for _, row in factors.iterrows():
        bd = compute_cqs_breakdown(row)
        cqs_parts = ' + '.join([f'{n}={v}' for n, v in zip(
            ['Signal', 'Pool', 'Source', 'Expr'], bd)])
        is_xp = 'Y' if row['n_pools_evaluated'] >= 2 else 'N'
        factor_sections.append(f"""
### {row['name']}

| 属性 | 值 |
|------|------|
| 风格 | {row['style']} |
| 家族 | {row['family']} |
| 来源 | {row['source_file']} |
| CQS | {row['_cqs']} = {cqs_parts} |
| IC 20d | {row['_ic_20d']:.5f} |
| IC Sharpe 60d | {row.get('ic_sharpe_60d', 0):.4f} |
| Conviction | {row.get('conviction_score', 0):.4f} |
| 跨池 | {is_xp} ({row['n_pools_evaluated']}池) |
| 表达式 | `{row.get('expression', '')}` |
""")

    # backtest style table
    bt_styles = set()
    for ls in l1_styles:
        bt_styles.update(STYLE_MAP.get(ls, []))
    relevant = style_agg[style_agg['style'].isin(bt_styles)]
    bt_table_str = relevant.to_string(index=False)

    # portfolio table
    portfolio_table = ''
    for k, v in sorted(portfolio.items(),
                       key=lambda x: x[1].get('sharpe', 0), reverse=True):
        portfolio_table += (
            f"| {k} | {v.get('sharpe', '-')} | "
            f"{v.get('ann_ret_pct', '-')}% | "
            f"{v.get('ann_vol_pct', '-')}% | "
            f"{v.get('mdd_pct', '-')}% | "
            f"{v.get('calmar', '-')} | "
            f"{v.get('sortino', '-')} |\n"
        )

    # best style
    best_style_row = relevant.loc[relevant['sharpe_mean'].idxmax()] if len(relevant) > 0 else None
    best_portfolio = max(portfolio.items(), key=lambda x: x[1].get('sharpe', 0))

    report = f"""# L1 因子评估报告

> 生成时间: {datetime.now().isoformat()}

## 总览

| 指标 | 值 |
|------|------|
| L1 因子数 | {len(factors)} |
| 覆盖风格 | {len(l1_styles)} 种（{', '.join(sorted(l1_styles))}） |
| 跨池验证 | {n_cross} 个 |
| factors_master.yaml | {master_n} 个 |
| factors.yaml | {yaml_n} 个 |

## 风格映射（L1因子 回测风格）

{chr(10).join(mapping_lines)}

## 图表

| 图表 | 文件名 | 说明 |
|------|--------|------|
| ![IC Bar](ic_bar.png) | `ic_bar.png` | L1 因子 IC 20d 横向对比，按风格着色 |
| ![Quality Heatmap](quality_heatmap.png) | `quality_heatmap.png` | 6 个质量指标热图 |
| ![CQS Breakdown](cqs_breakdown.png) | `cqs_breakdown.png` | CQS = Signal + Pool + Source + Expr |
| ![Style Backtest](style_backtest.png) | `style_backtest.png` | 相关风格回测的 Sharpe/Return/Calmar |
| ![Returns Curves](returns_curves.png) | `returns_curves.png` | 风格累积收益 + 组合收益曲线 |
| ![Correlation](correlation.png) | `correlation.png` | 风格收益相关性矩阵 |
| ![Dashboard](dashboard.png) | `dashboard.png` | 综合仪表盘 |

## L1 因子详情

{"".join(factor_sections)}

## 风格回测表现（L1 相关风格）

```
{bt_table_str}
```

## Portfolio 表现

| 策略 | Sharpe | 年化收益 | 年化波动 | 最大回撤 | Calmar | Sortino |
|------|--------|----------|----------|----------|--------|--------|
{portfolio_table}

## 关键发现

1. **全部 17 个 L1 因子的 IC 20d 均为 0.05729**（当前单批次 hs300 快照数据，IC 区分度不足）
2. **6 个跨池验证因子**（macd, obv, roa, ts_zscore, ts_sum, short_term_rev）获得 CQS=11（+1 池覆盖加分）
3. **来源分布**: factors_master.yaml {master_n} 个 vs factors.yaml {yaml_n} 个
4. **L1 覆盖 7 种风格**: {', '.join(sorted(l1_styles))}
5. **回测风格最优**: {best_style_row['style_name'] if best_style_row is not None else 'N/A'} (Sharpe={best_style_row['sharpe_mean']:.3f} if best_style_row is not None else 'N/A')
6. **回测组合最优**: {best_portfolio[0]} (Sharpe={best_portfolio[1]['sharpe']})
"""
    path = os.path.join(OUT_DIR, 'l1_eval_report.md')
    with open(path, 'w') as f:
        f.write(report)
    return path


# ── Main ──

def main():
    print("=" * 60)
    print("  L1 Factor Evaluation")
    print("=" * 60)

    print("\n[1] Loading L1 factors from governor.db...")
    factors = load_l1_factors(DB_PATH)
    print(f"    -> {len(factors)} L1 factors")
    for s, cnt in factors['style'].value_counts().items():
        print(f"      {s}: {cnt}")

    print("\n[2] Loading backtest data...")
    style_ind, style_agg, portfolio = load_backtest_data()
    print(f"    -> {len(style_ind)} individual items, {len(style_agg)} style groups")
    print(f"    -> {len(portfolio)} portfolio strategies")

    print("\n[3] Generating charts...")
    paths = {}
    for name, func in [
        ('ic_bar', lambda f=factors: chart_ic_bar(f)),
        ('quality_heatmap', lambda f=factors: chart_quality_heatmap(f)),
        ('cqs_breakdown', lambda f=factors: chart_cqs_breakdown(f)),
        ('style_backtest', lambda f=factors, sa=style_agg: chart_style_backtest(f, sa)),
        ('returns_curves', lambda f=factors: chart_returns_curves(f)),
        ('correlation', lambda f=factors: chart_correlation(f)),
        ('dashboard', lambda f=factors, p=portfolio: chart_dashboard(f, p)),
    ]:
        print(f"    -> {name}...", end=' ')
        sys.stdout.flush()
        try:
            p = func()
            if p:
                paths[name] = p
                kb = os.path.getsize(p) / 1024
                print(f'{kb:.0f} KB')
            else:
                print('skipped')
        except Exception as e:
            print(f'ERROR: {e}')

    print("\n[4] Generating report...")
    report_path = generate_report(factors, style_agg, portfolio)
    print(f"    -> {report_path}")

    print("\n" + "=" * 60)
    print(f"  Output: {OUT_DIR}")
    for name, p in paths.items():
        print(f"    {name:20s}  {os.path.basename(p)}")
    print(f"    {'report':20s}  {os.path.basename(report_path)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
