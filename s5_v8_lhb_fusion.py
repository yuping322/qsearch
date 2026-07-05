#!/usr/bin/env python3
"""
S5 + v8_best(S2) + LHB 三源融合策略 — v2（修正年化）
===================================
三层架构：
  第1层 S5 (低波动动量)：5因子等权 — OOS最稳健底仓
  第2层 v8_best (S2_多源Alpha)：IC加权价值+动量+资金流 — 最强Alpha引擎
  第3层 LHB (龙虎榜事件)：机构净买入事件驱动 — 完全独立信号

融合权重: S5(35%) + v8_best(40%) + LHB(25%)
每5个交易日再平衡, Top10%选股(~50只), 成本0.15%/边
"""
import pandas as pd, numpy as np, json, warnings, time, sys
from pathlib import Path
from datetime import datetime
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "s5_v8_lhb_fusion"
OUT.mkdir(exist_ok=True, parents=True)
t0 = time.time()

# ═══ 参数 ═══
COST = 0.0015
HOLDING = 5
TOP_PCT = 0.10
MIN_STOCKS = 20
N_PERIODS_PER_YEAR = 252 / HOLDING  # 50.4
W_S5, W_V8, W_LHB = 0.35, 0.40, 0.25

def print_h(t):
    print(f"\n{'='*60}\n  {t}\n{'='*60}")

def bt(signal_col, df, label=""):
    """回测引擎：非重叠5日持有期, Top10%做多, 含成本"""
    dates = sorted(df['trade_date'].unique())
    periods = [dates[i] for i in range(0, len(dates), HOLDING)]
    rets, logs = [], []
    prev_picks = set()
    
    for i, d in enumerate(periods):
        day = df[df['trade_date'] == d].dropna(subset=[signal_col, 'correct_fwd_ret_5'])
        if len(day) < MIN_STOCKS:
            continue
        n_top = max(3, int(len(day) * TOP_PCT))
        picks = day.nlargest(n_top, signal_col)
        fwd = picks['correct_fwd_ret_5'].values / 100.0
        # Filter NaN forward returns (last period may have no future data)
        fwd_clean = fwd[~np.isnan(fwd)]
        if len(fwd_clean) == 0:
            continue

        curr_picks = set(picks['stock_code'].values)
        new = curr_picks - prev_picks
        turnover = len(new) / max(len(curr_picks), 1)
        cost_adj = 1.0 - (COST * turnover * 2)
        mean_fwd = float(np.mean(fwd_clean))
        ret = mean_fwd * cost_adj

        rets.append(ret)
        logs.append({
            'entry': str(d.date()), 'exit': str(periods[min(i+1,len(periods)-1)].date()) if i+1<len(periods) else str(periods[-1].date()),
            'n_stocks': len(picks), 'turnover_pct': round(turnover*100, 1),
            'gross_ret_pct': round(mean_fwd*100, 3),
            'net_ret_pct': round(ret*100, 3),
        })
        prev_picks = curr_picks
    
    arr = np.array(rets)
    if len(arr) < 5:
        return {'n_periods': 0, 'ann_return_pct': 0, 'sharpe': 0, 'max_drawdown_pct': 0, 'calmar': 0, 'win_rate_pct': 0}, logs
    
    mean_ret = float(np.mean(arr))
    std_ret = float(np.std(arr, ddof=1))
    ann_ret = mean_ret * N_PERIODS_PER_YEAR
    ann_vol = std_ret * np.sqrt(N_PERIODS_PER_YEAR)
    sharpe = ann_ret / (ann_vol + 1e-10)
    win_rate = float(np.mean(arr > 0)) * 100
    
    cum = np.cumprod(1 + arr)
    peak = np.maximum.accumulate(cum)
    mdd = float((cum / peak - 1).min()) * 100
    calmar = ann_ret / (abs(mdd/100) + 1e-10)
    
    gross_mean = mean_ret * N_PERIODS_PER_YEAR * 100
    net_ann = ann_ret * 100
    
    return {
        'n_periods': len(arr),
        'ann_return_pct': round(net_ann, 2),
        'ann_volatility_pct': round(ann_vol * 100, 2),
        'sharpe': round(sharpe, 3),
        'max_drawdown_pct': round(mdd, 2),
        'calmar': round(calmar, 3),
        'win_rate_pct': round(win_rate, 1),
        'gross_ann_return_pct': round(gross_mean, 2),
        'avg_period_ret_pct': round(mean_ret * 100, 4),
        'avg_turnover_pct': round(float(np.mean([r['turnover_pct'] for r in logs])), 1),
        'positive_periods': int((arr>0).sum()),
    }, logs

def yearly_breakdown(logs):
    """逐年分解"""
    years = {}
    for r in logs:
        y = r['entry'][:4]
        if y not in years:
            years[y] = []
        years[y].append(r['net_ret_pct'] / 100.0)
    
    result = {}
    for y in sorted(years.keys()):
        rets = np.array(years[y])
        mean_r = float(np.mean(rets))
        std_r = float(np.std(rets, ddof=1))
        ann = mean_r * N_PERIODS_PER_YEAR * 100
        vol = std_r * np.sqrt(N_PERIODS_PER_YEAR) * 100
        sr = ann / (vol + 1e-10)
        wr = float(np.mean(rets > 0)) * 100
        cum = np.cumprod(1 + rets)
        peak = np.maximum.accumulate(cum)
        mdd = float((cum / peak - 1).min()) * 100
        result[y] = {'ann_ret_pct': round(ann, 1), 'sharpe': round(sr, 2), 'mdd_pct': round(mdd, 1), 'win_rate_pct': round(wr, 1), 'n_periods': len(rets)}
    return result

# ═══════════════════════════════════════════════════════════════
#  1. Load Data
# ═══════════════════════════════════════════════════════════════
print_h("S5 + v8_best + LHB 三源融合策略 — 修正回测报告")

print("[1/5] 加载因子数据...")
factor = pd.read_parquet(ROOT/"factor"/"releases"/"v7_20260623_因子全景评估与策略发布"/"daily_data"/"FACTOR_SIGNALS_CSI500.parquet")
panel = pd.read_parquet(ROOT/"data"/"panel_with_correct_returns_extended.parquet")
factor['trade_date'] = pd.to_datetime(factor['trade_date'])
panel['trade_date'] = pd.to_datetime(panel['trade_date'])

df = factor.merge(panel[['trade_date','stock_code','correct_fwd_ret_5','industry']], on=['trade_date','stock_code'], how='inner')
print(f"  合并: {len(df):,}行, {df['trade_date'].nunique()}日 ({df['trade_date'].min().date()}~{df['trade_date'].max().date()})")

# LHB
print("[2/5] 加载LHB龙虎榜...")
lhb = pd.read_parquet(ROOT/"data"/"tushare"/"lhb_detail"/"lhb_detail_full.parquet")
lhb['上榜日'] = pd.to_datetime(lhb['上榜日'])
lhb_pos = lhb[lhb['龙虎榜净买额']>0].copy()
lhb_pos['inst_buy'] = lhb_pos['解读'].str.contains('机构买入',na=False).astype(int)
lhb_pos['score'] = 0.6 + lhb_pos['inst_buy'] * 0.4

def ncode(c):
    c=str(c).strip()
    return f"sh.{c}" if c.startswith(('6','9')) else (f"bj.{c}" if c.startswith(('4','8')) else f"sz.{c}")

lhb_pos['stock_code'] = lhb_pos['代码'].astype(str).apply(ncode)

# Build LHB lookup: for each stock, list of event dates
lhb_by_stock = {}
for _,row in lhb_pos.iterrows():
    s=row['stock_code']; d=row['上榜日'].date()
    lhb_by_stock.setdefault(s, []).append(d)
print(f"  LHB: {len(lhb_pos):,}正向事件, {len(lhb_by_stock)}只股票")

# ═══════════════════════════════════════════════════════════════
#  2. Compute Signals
# ═══════════════════════════════════════════════════════════════
print_h("[3/5] 计算信号...")

S5_F = ['low_vol_20','low_vol_60','high_pct_52w','anti_beta','buy_ratio']
V8_F = {'pb_inv':0.30,'turnover_reverse':0.25,'high_pct_52w':0.25,'net_inflow_20':0.20}

all_dates = sorted(df['trade_date'].unique())
n_dates = len(all_dates)

# Pre-compute rank columns for date lookup
# Build date-indexed panels for faster computation
date_to_rows = {}
for d in all_dates:
    mask = df['trade_date']==d
    date_to_rows[d] = df.index[mask]

# Compute S5 and v8_best signals per date
s5_vals = np.zeros(len(df))
v8_vals = np.zeros(len(df))

print("  计算 S5 + v8_best 信号...", end=' ', flush=True)
for d in all_dates:
    idx = date_to_rows[d]
    sub = df.loc[idx]
    
    # S5
    s5 = 0.0
    for f in S5_F:
        if f in df.columns:
            r = sub[f].rank(pct=True)
            s5 += r.values / len(S5_F)
    s5_vals[idx] = s5
    
    # v8_best
    v8 = 0.0
    for f,w in V8_F.items():
        if f in df.columns:
            r = sub[f].rank(pct=True)
            v8 += r.values * w
    v8_vals[idx] = v8

df['s5_signal'] = s5_vals
df['v8_signal'] = v8_vals
print("OK")

# LHB signal: efficient approach using date-position lookback
print("  计算 LHB 事件信号...", end=' ', flush=True)
lhb_lookup = {s: set(dates) for s, dates in lhb_by_stock.items()}

# Build date-to-position lookup for the full timeline
date_pos_map = {d.date(): i for i, d in enumerate(all_dates)}
n_total_dates = len(all_dates)

lhb_vals = np.zeros(len(df))
for stock_code in list(lhb_lookup.keys()):
    mask_s = df['stock_code'] == stock_code
    if not mask_s.any():
        continue
    events = lhb_lookup[stock_code]
    # Build event flag: mark next 5 trading days after each event
    flag = np.zeros(n_total_dates, dtype=bool)
    for ed in events:
        p = date_pos_map.get(ed)
        if p is not None:
            end = min(p + 6, n_total_dates)
            if p + 1 < n_total_dates:
                flag[p+1:end] = True
    # Apply to this stock's rows
    sidx = df.index[mask_s]
    sdates = df.loc[sidx, 'trade_date'].dt.date
    for idx, d in zip(sidx, sdates):
        p = date_pos_map.get(d)
        if p is not None and flag[p]:
            lhb_vals[idx] = 1.0

df['lhb_signal'] = lhb_vals
print(f"\n  LHB非零: {(df['lhb_signal']>0).mean()*100:.2f}%")

# Fusion
def cs_rank_simple(arr):
    """Simple rank scaling: convert values to 0-1 rank"""
    n = len(arr)
    if n == 0:
        return arr
    arr_clean = np.where(np.isnan(arr), -np.inf, arr)
    ranks = np.argsort(np.argsort(arr_clean)) + 1
    return ranks / n

print("  融合信号...", end=' ', flush=True)
fusion_vals = np.zeros(len(df))
for d in all_dates:
    idx = date_to_rows[d]
    s5 = cs_rank_simple(s5_vals[idx])
    v8 = cs_rank_simple(v8_vals[idx])
    lhb_r = lhb_vals[idx]
    if lhb_r.max() > 0:
        lhb_r = lhb_r / lhb_r.max()
    fusion_vals[idx] = s5 * W_S5 + v8 * W_V8 + lhb_r * W_LHB

df['fusion_signal'] = fusion_vals
print("OK")

print(f"  信号计算完成: {time.time()-t0:.1f}s")

# ═══════════════════════════════════════════════════════════════
#  3. Backtest
# ═══════════════════════════════════════════════════════════════
print_h("[4/5] 回测各策略")

strategies = [
    ('S5_低波动动量', 's5_signal'),
    ('v8_best_S2_多源Alpha', 'v8_signal'),
    ('LHB_龙虎榜事件', 'lhb_signal'),
    ('Fusion_三源融合', 'fusion_signal'),
]

results = {}
all_logs = {}
for name, col in strategies:
    m, logs = bt(col, df, name)
    results[name] = m
    all_logs[name] = logs
    
    print(f"\n  {name}:")
    print(f"    Sharpe = {m['sharpe']:.3f} | Ann = {m['ann_return_pct']:.2f}% (毛{m['gross_ann_return_pct']:.2f}%)")
    print(f"    MDD = {m['max_drawdown_pct']:.1f}% | Calmar = {m['calmar']:.3f}")
    print(f"    胜率 = {m['win_rate_pct']:.1f}% | 期数 = {m['n_periods']} (+{m['positive_periods']})")
    print(f"    平均换手 = {m['avg_turnover_pct']:.1f}% | 均期收益 = {m['avg_period_ret_pct']:.4f}%")

# 融合策略逐年
print_h("融合策略逐年表现")
fy = yearly_breakdown(all_logs['Fusion_三源融合'])
for y in sorted(fy.keys()):
    v = fy[y]
    print(f"  {y}: 年化={v['ann_ret_pct']:.1f}% Sharpe={v['sharpe']:.2f} MDD={v['mdd_pct']:.1f}% 胜率={v['win_rate_pct']:.1f}% 期数={v['n_periods']}")

# Correlation
print_h("相关性分析")
print("  基于持有期收益:")
perf_data = {}
for name, *_ in strategies:
    perf_data[name] = [r['net_ret_pct'] for r in all_logs[name]]
perf_df = pd.DataFrame(perf_data)
corr = perf_df.corr().round(3)
print(corr.to_string())
print()

# ═══════════════════════════════════════════════════════════════
#  4. Summary
# ═══════════════════════════════════════════════════════════════
print_h("[5/5] 汇总")

print(f"{'策略':<25} {'Sharpe':<8}{'年化%':<8}{'MDD%':<8}{'Calmar':<8}{'胜率%':<8}{'换手%':<8}{'期数':<6}")
print("-"*80)
for name, *_ in strategies:
    m = results[name]
    print(f"{name:<25} {m['sharpe']:<8.3f}{m['ann_return_pct']:<8.2f}{m['max_drawdown_pct']:<8.1f}{m['calmar']:<8.3f}{m['win_rate_pct']:<8.1f}{m['avg_turnover_pct']:<8.1f}{m['n_periods']:<6}")

fusion = results['Fusion_三源融合']
best = max(results[s[0]]['sharpe'] for s in strategies[:3])
best_mdd = min(results[s[0]]['max_drawdown_pct'] for s in strategies[:3])

print(f"\n  融合提升:")
print(f"    Sharpe: {fusion['sharpe']:.3f} vs 最优单策略 {best:.3f} ({'+' if fusion['sharpe']>best else ''}{(fusion['sharpe']/best-1)*100:.0f}%)")
print(f"    MDD: {fusion['max_drawdown_pct']:.1f}% vs 最优单策略 {best_mdd:.1f}%")
print(f"    Calmar: {fusion['calmar']:.3f}")

# Save
output = {
    'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'runtime_s': round(time.time()-t0, 1),
    'params': {'cost':COST,'holding':HOLDING,'top_pct':TOP_PCT,'weights':{'S5':W_S5,'v8_best':W_V8,'LHB':W_LHB}},
    'strategies': results,
    'correlation': {k: corr[k].to_dict() for k in corr.columns},
}

with open(OUT/'fusion_results.json','w') as f:
    json.dump(output, f, indent=2, ensure_ascii=False, default=str)

for name, *_ in strategies:
    pd.DataFrame(all_logs[name]).to_csv(OUT/f'{name.replace("/","_")}_periods.csv', index=False)

print(f"\n  结果: {OUT}/")
print(f"  耗时: {time.time()-t0:.1f}s")
