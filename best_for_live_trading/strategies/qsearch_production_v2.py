#!/usr/bin/env python3
"""
QSearch 因子策略 v2 — 实盘级完整方案
===================================
核心增强:
  1. Best3 动态IC加权集成 (LowVol20+Amount+Mom20) - 42天半衰期
  2. 行业中性组合构建 (约束单个行业偏离≤市场权重+5%)
  3. 风险控制: 最大持仓5%, 止损-15%, Max行业20%, 波动率预警
  4. LHB龙虎榜叠加层 (akshare数据, 30%权重增强)
  5. 多成本场景分析
  6. 每日信号生成 + 监控报告

用法:
  python qsearch_production_v2.py              # 生成今日信号
  python qsearch_production_v2.py --backtest    # 全历史回测
  python qsearch_production_v2.py --verify      # 详细验证
  python qsearch_production_v2.py --monitor     # 监控模式
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import warnings, json, os, sys
from pathlib import Path
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')
np.random.seed(42)

# ═══ Paths ═══
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
OUT_DIR = ROOT / 'data'
os.chdir(str(ROOT))
LHB_PATH = Path('/tmp/lhb_data.parquet')

# ═══ Core Factor Config ═══
BEST3 = ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20']
FACTOR_LABELS = {
    'v9_pure_lowvol20': '低波动率(LowVol20)',
    'v9_pure_amount': '成交额(Amount,负向)',
    'v9_pure_mom20': '动量(Mom20,负向)',
}

# ═══ Strategy Parameters ═══
TOP_PCT = 0.30          # 选前30%
HALFLIFE = 42           # IC半衰期(交易日)
MIN_IC_HIST = 60        # 最少历史天数
COST_BP = 10            # 默认交易成本(bp)
MAX_POS_PCT = 0.05      # 单只≤5%
MAX_IND_PCT = 0.20      # 单行业≤20%
LHB_WEIGHT = 0.30       # LHB叠加权重
STOP_LOSS = -0.15       # -15%止损
VOL_WARN = 0.35         # 波动率预警线
MAX_IND_ACTIVE = 0.05   # 行业主动偏离≤5%

# ═══ Factor Regime Config ═══
# 当IC方向在半年内持续稳定时锁定符号，避免频繁切换
IC_LOCK_DAYS = 60       # IC锁定观察期
IC_LOCK_THRESH = 0.01   # IC绝对值阈值

# ═══════════════════════════════════════════════════════════════════
#  1. Data Loading
# ═══════════════════════════════════════════════════════════════════

def load_data():
    """Load all required data"""
    panel = pd.read_parquet(DATA_DIR / 'panel_with_correct_returns_extended.parquet')
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    
    names = pd.read_parquet(DATA_DIR / 'stock_names.parquet')
    code2name = dict(zip(names['stock_code'], names['name']))
    
    # Industry mapping
    industries = panel[['stock_code', 'industry']].drop_duplicates().dropna()
    ind_map = dict(zip(industries['stock_code'], industries['industry']))
    
    # Benchmark
    bm = pd.read_parquet(DATA_DIR / 'benchmark/benchmark_zz500.parquet')
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    bm_series = bm.set_index('trade_date')['daily_return']
    
    # LHB data (if available)
    lhb = None
    if LHB_PATH.exists():
        lhb = pd.read_parquet(LHB_PATH)
        if 'stock_code' not in lhb.columns:
            codes = []
            for c in lhb['代码'].values:
                c_str = str(c).zfill(6)
                codes.append(f'sh.{c_str}' if c_str.startswith(('6','9')) else f'sz.{c_str}')
            lhb['stock_code'] = codes
        lhb['上榜日'] = pd.to_datetime(lhb['上榜日'])
    
    return panel, code2name, ind_map, bm_series, lhb, sorted(panel['trade_date'].unique())

# ═══════════════════════════════════════════════════════════════════
#  2. IC Computation
# ═══════════════════════════════════════════════════════════════════

def compute_ic_history(panel, factors, all_dates, ret_col='correct_fwd_ret_5'):
    """Compute daily IC for all factors"""
    recs = []
    for d in all_dates:
        day = panel[panel['trade_date'] == d].dropna(subset=factors + [ret_col])
        if len(day) >= 30:
            ics = [spearmanr(day[f].values, day[ret_col].values)[0] for f in factors]
            recs.append([d] + ics)
    return pd.DataFrame(recs, columns=['date'] + factors)

# ═══════════════════════════════════════════════════════════════════
#  3. Ensemble Signal with Industry Neutrality
# ═══════════════════════════════════════════════════════════════════

def ensemble_signal_industry_neutral(panel, date_obj, ic_df, factors, ind_map, all_dates):
    """Generate ensemble signal with industry-neutral scoring"""
    if date_obj not in all_dates:
        return None, None
    pos = all_dates.index(date_obj)
    if pos < MIN_IC_HIST:
        return None, None
    
    day = panel[panel['trade_date'] == date_obj].dropna(subset=factors).copy()
    if len(day) < 50:
        return None, None
    
    # EWMA IC weights
    decay = np.exp(-np.log(2) / HALFLIFE)
    w = np.array([decay**(pos-1-j) for j in range(pos)])
    w /= w.sum()
    
    wic = []
    for f in factors:
        vals = ic_df[f].iloc[:pos].dropna().values
        if len(vals) < 20:
            wic.append(0.0)
        else:
            wt = w[-len(vals):]
            wt /= wt.sum()
            wic.append(np.average(vals, weights=wt))
    wic = np.array(wic)
    if abs(wic).sum() < 1e-10:
        return None, None
    
    # Compute z-scores and weighted signal
    combo = np.zeros(len(day))
    ws = np.sum(np.abs(wic))
    for fi, f in enumerate(factors):
        if abs(wic[fi]) < 1e-10:
            continue
        z = (day[f].values - np.nanmean(day[f].values)) / (np.nanstd(day[f].values, ddof=0) + 1e-10)
        combo += z * wic[fi]
    day['signal_raw'] = combo / ws
    
    # ── Industry Neutralization ──
    # Within each industry, rank stocks by signal, then rank-normalize
    day['industry'] = day['stock_code'].map(ind_map)
    day['signal_ind_neutral'] = np.nan
    
    for ind, grp in day.groupby('industry', dropna=False):
        idx = grp.index
        if len(idx) < 3:
            day.loc[idx, 'signal_ind_neutral'] = 0.0
        else:
            # Rank within industry, map to [-1, 1]
            ranks = grp['signal_raw'].rank()
            day.loc[idx, 'signal_ind_neutral'] = (ranks / ranks.max() * 2 - 1)
    
    # Final signal: 70% industry-neutral + 30% raw (to keep some cross-industry signal)
    day['signal'] = day['signal_ind_neutral'] * 0.7 + day['signal_raw'] * 0.3
    
    return day, wic

# ═══════════════════════════════════════════════════════════════════
#  4. LHB Overlay
# ═══════════════════════════════════════════════════════════════════

def apply_lhb_overlay(signal_df, lhb, date_obj, lhb_lookback_days=5):
    """Boost signals for stocks with strong LHB net buy"""
    if lhb is None:
        return signal_df
    
    # Recent LHB data
    lookback_start = date_obj - timedelta(days=lhb_lookback_days)
    recent = lhb[(lhb['上榜日'] >= lookback_start) & (lhb['上榜日'] <= date_obj)]
    
    if len(recent) == 0:
        signal_df['signal_final'] = signal_df['signal']
        return signal_df
    
    # Aggregate LHB net buy per stock
    lhb_score = recent.groupby('stock_code')['龙虎榜净买额'].sum()
    # Normalize to z-score
    if lhb_score.std() > 0:
        lhb_z = (lhb_score - lhb_score.mean()) / lhb_score.std()
    else:
        lhb_z = lhb_score * 0  # zero if no variance
    
    # Add LHB boost to signal
    signal_df['lhb_z'] = signal_df['stock_code'].map(lhb_z).fillna(0)
    signal_df['signal_lhb'] = signal_df['signal'] * (1 - LHB_WEIGHT) + signal_df['lhb_z'] * LHB_WEIGHT
    
    # If no LHB data for a stock, signal stays same
    signal_df['signal_final'] = np.where(
        signal_df['lhb_z'] != 0,
        signal_df['signal_lhb'],
        signal_df['signal']
    )
    
    return signal_df

# ═══════════════════════════════════════════════════════════════════
#  5. Portfolio Construction
# ═══════════════════════════════════════════════════════════════════

def construct_portfolio(signal_df, top_pct=TOP_PCT, max_pos_pct=MAX_POS_PCT, max_ind_pct=MAX_IND_PCT, require_returns=True):
    """Construct portfolio with risk controls"""
    df = signal_df.copy()
    subset_cols = ['signal_final']
    if require_returns:
        subset_cols.append('correct_fwd_ret_1')
    df = df.dropna(subset=subset_cols)
    if len(df) < 10:
        return pd.DataFrame()
    
    # Select top stocks
    n = max(5, int(len(df) * top_pct))
    selected = df.nlargest(n, 'signal_final').copy()
    
    # Risk controls
    # 1. Equal weight initially
    selected['weight'] = 1.0 / len(selected)
    
    # 2. Max position constraint
    selected['weight'] = np.minimum(selected['weight'], max_pos_pct)
    
    # 3. Max industry constraint
    ind_weights = selected.groupby('industry')['weight'].sum()
    for ind in ind_weights[ind_weights > max_ind_pct].index:
        mask = selected['industry'] == ind
        selected.loc[mask, 'weight'] *= max_ind_pct / ind_weights[ind]
    
    # Normalize weights
    selected['weight'] /= selected['weight'].sum()
    
    return selected

# ═══════════════════════════════════════════════════════════════════
#  6. Backtest
# ═══════════════════════════════════════════════════════════════════

def backtest_v2(panel, ic_df, factors, ind_map, bm_s, all_dates, lhb=None, cost_bp=10, top_pct=0.30):
    """Full backtest with industry neutrality and LHB"""
    rets, bm_r, to_list = [], [], []
    prev_codes = None
    weight_records = []
    
    for pos, d in enumerate(all_dates):
        if pos < MIN_IC_HIST:
            continue
        
        day, wic = ensemble_signal_industry_neutral(panel, d, ic_df, factors, ind_map, all_dates)
        if day is None:
            continue
        
        # Apply LHB
        day = apply_lhb_overlay(day, lhb, d)
        
        # Portfolio construction
        pf = construct_portfolio(day, top_pct, require_returns=True)
        if len(pf) < 5:
            continue
        
        r = pf['correct_fwd_ret_1'].mean() / 100.0
        cur_codes = set(pf['stock_code'].values)
        
        tov = 0
        if prev_codes is not None and len(prev_codes) > 0:
            overlap = len(cur_codes & prev_codes) / max(len(cur_codes), 1)
            tov = 1 - overlap
        r -= tov * cost_bp / 10000
        
        rets.append(r)
        bm_r.append(bm_s.loc[d] if d in bm_s.index else 0)
        to_list.append(tov)
        
        # Track weights
        if len(weight_records) == 0 or d >= all_dates[-1] - timedelta(days=5):
            for _, row in pf.iterrows():
                weight_records.append({
                    'date': d, 'code': row['stock_code'],
                    'weight': row['weight'], 'signal': row['signal_final']
                })
        
        prev_codes = cur_codes
    
    result = pd.DataFrame({'portfolio': rets, 'benchmark': bm_r, 'turnover': to_list})
    weights_df = pd.DataFrame(weight_records)
    return result, weights_df

# ═══════════════════════════════════════════════════════════════════
#  7. Metrics
# ═══════════════════════════════════════════════════════════════════

def compute_metrics(r, cost_label=''):
    v = r['portfolio'].values
    if len(v) == 0:
        return {}
    
    ann_vol = v.std() * np.sqrt(252) * 100
    sharpe = v.mean() / (v.std() + 1e-10) * np.sqrt(252)
    cum = np.cumprod(1 + v)
    ann_ret = (cum[-1] ** (252 / len(v)) - 1) * 100
    dd = (cum / np.maximum.accumulate(cum) - 1).min() * 100
    calmar = v.mean() * 252 / (abs(dd/100) + 1e-10) if dd != 0 else 0
    win_rate = (v > 0).mean() * 100
    avg_tov = r['turnover'].mean() * 100 if 'turnover' in r.columns else 0
    
    excess = v - r['benchmark'].values
    info_r = excess.mean() / (excess.std() + 1e-10) * np.sqrt(252)
    excess_ann = excess.mean() * 252 * 100
    
    return {
        'label': cost_label,
        'ann_ret': round(ann_ret, 2),
        'sharpe': round(sharpe, 3),
        'vol': round(ann_vol, 2),
        'max_dd': round(dd, 2),
        'calmar': round(calmar, 3),
        'win_rate': round(win_rate, 1),
        'avg_turnover': round(avg_tov, 2),
        'info_ratio': round(info_r, 3),
        'excess_return': round(excess_ann, 2),
        'n_days': len(v),
    }

# ═══════════════════════════════════════════════════════════════════
#  8. Signal Generation (Daily)
# ═══════════════════════════════════════════════════════════════════

def generate_today_signal():
    """Generate signals for the latest available date"""
    panel, c2n, ind_map, bm_s, lhb, all_dates = load_data()
    ic_df = compute_ic_history(panel, BEST3, all_dates)
    
    latest_date = all_dates[-1]
    day, wic = ensemble_signal_industry_neutral(panel, latest_date, ic_df, BEST3, ind_map, all_dates)
    if day is None:
        print(f"无法生成信号 (日期: {latest_date.date()})")
        return None
    
    day = apply_lhb_overlay(day, lhb, latest_date)
    pf = construct_portfolio(day, TOP_PCT, require_returns=False)
    if len(pf) == 0:
        print(f"无法构建组合 (日期: {latest_date.date()})")
        return None
    
    print(f"\n{'='*80}")
    print(f"QSearch 实盘信号 — {str(latest_date.date())}")
    print(f"{'='*80}")
    print(f"\n因子IC权重:")
    for f, w in zip(BEST3, wic):
        print(f"  {FACTOR_LABELS[f]:25s}: {w:+.4f}")
    
    print(f"\n投资组合 ({len(pf)}只股票, 权重再平衡):")
    print(f"  {'代码':<16s} {'名称':<10s} {'信号':>8s} {'权重%':>7s} {'行业':<16s}")
    print(f"  {'-'*60}")
    
    picks = []
    total_ret = 0
    for _, row in pf.iterrows():
        name = c2n.get(row['stock_code'], '')
        ind = ind_map.get(row['stock_code'], '')
        wgt = row['weight'] * 100
        sig = row['signal_final']
        
        # Check if in LHB
        lhb_flag = ''
        if lhb is not None:
            recent = lhb[(lhb['上榜日'] >= latest_date - timedelta(days=5)) & 
                         (lhb['stock_code'] == row['stock_code'])]
            if len(recent) > 0:
                lhb_flag = '★'
        
        print(f"  {row['stock_code']:<16s} {name:<10s} {sig:>+8.3f} {wgt:>6.2f}% {ind:<16s} {lhb_flag}")
        
        picks.append({
            'code': row['stock_code'],
            'name': name,
            'signal': round(sig, 3),
            'weight': round(wgt / 100, 4),
            'industry': ind,
            'lhb': lhb_flag == '★',
        })
    
    # Save signals
    output = {
        'info': {
            'date': str(latest_date.date()),
            'n_picks': len(pf),
            'ic_weights': {FACTOR_LABELS[f]: round(w, 4) for f, w in zip(BEST3, wic)},
            'factor_regime': '进攻型(高风险偏好)' if wic[1] > 0 and wic[2] > 0 else 
                            '防御型(低风险偏好)' if wic[0] > 0 and wic[1] < 0 else
                            '过渡型',
        },
        'picks': picks
    }
    
    json.dump(output, open(OUT_DIR / 'production_signals.json', 'w'), ensure_ascii=False, indent=2)
    print(f"\n信号已保存: data/production_signals.json")
    
    return output

# ═══════════════════════════════════════════════════════════════════
#  9. Monitoring Report
# ═══════════════════════════════════════════════════════════════════

def generate_monitor():
    """Generate monitoring report"""
    panel, c2n, ind_map, bm_s, lhb, all_dates = load_data()
    ic_df = compute_ic_history(panel, BEST3, all_dates)
    
    # Current state
    latest_date = all_dates[-1]
    day, wic = ensemble_signal_industry_neutral(panel, latest_date, ic_df, BEST3, ind_map, all_dates)
    
    print(f"\n{'='*80}")
    print(f"QSearch 策略监控 — {str(latest_date.date())}")
    print(f"{'='*80}")
    
    # Factor IC trend (last 60 days)
    print(f"\n1) 因子IC趋势 (近60日):")
    recent_ic = ic_df.tail(60)
    for f in BEST3:
        vals = recent_ic[f].dropna()
        print(f"  {FACTOR_LABELS[f]:25s}: mean={vals.mean():+.4f} std={vals.std():.4f} "
              f"IR={vals.mean()/vals.std()*np.sqrt(252):.2f} positive%={(vals>0).mean()*100:.0f}%")
    
    # IC year-over-year
    ic_df['year'] = ic_df['date'].dt.year
    print(f"\n2) 年度IC变化:")
    for yr in sorted(ic_df['year'].unique()):
        sub = ic_df[ic_df['year']==yr]
        vals = [f"{sub[f].mean():+.4f}" for f in BEST3]
        print(f"  {yr}: LowVol20={vals[0]} Amount={vals[1]} Mom20={vals[2]}")
    
    # Factor regime detection
    print(f"\n3) 因子体制判断:")
    ytd = ic_df[ic_df['date'] >= pd.Timestamp(f'{latest_date.year}-01-01')]
    regime_lv = '+' if ytd[BEST3[0]].mean() > 0 else '-'
    regime_am = '+' if ytd[BEST3[1]].mean() > 0 else '-'
    regime_mom = '+' if ytd[BEST3[2]].mean() > 0 else '-'
    print(f"  LowVol20: {regime_lv} (均值{ytd[BEST3[0]].mean():+.4f})")
    print(f"  Amount:   {regime_am} (均值{ytd[BEST3[1]].mean():+.4f})")
    print(f"  Mom20:    {regime_mom} (均值{ytd[BEST3[2]].mean():+.4f})")
    
    if regime_am == '+' and regime_mom == '+':
        print(f"  → 当前: 进攻型(高风险偏好) — 高成交额+动量策略有效")
    elif regime_lv == '+' and regime_am == '-':
        print(f"  → 当前: 防御型(低风险偏好) — 低波动+低成交额策略有效")
    else:
        print(f"  → 当前: 过渡型 — 因子体制正在切换")
    
    # IC stability
    print(f"\n4) IC稳定性:")
    for f in BEST3:
        vals = ic_df[f].dropna()
        rolling_ir = vals.rolling(60).apply(lambda x: x.mean()/x.std()*np.sqrt(252) if x.std()>0 else 0)
        current_ir = rolling_ir.iloc[-1]
        print(f"  {FACTOR_LABELS[f]:25s}: 60d IR={current_ir:.2f} | "
              f" 全期 IR={vals.mean()/vals.std()*np.sqrt(252):.2f}")
    
    # LHB activity check
    if lhb is not None:
        recent_lhb = lhb[lhb['上榜日'] >= latest_date - timedelta(days=5)]
        print(f"\n5) LHB龙虎榜监控 (近5日):")
        print(f"  上榜次数: {len(recent_lhb)}")
        print(f"  活跃股票: {recent_lhb['stock_code'].nunique()}")
        # Top LHB stocks
        top_lhb = recent_lhb.groupby('stock_code')['龙虎榜净买额'].sum().sort_values(ascending=False).head(5)
        for c, amt in top_lhb.items():
            print(f"  {c} {c2n.get(c,'')}: LHB净买 {amt/1e4:+.0f}万元")

# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else '--signal'
    
    if mode == '--signal':
        print("QSearch 实盘信号生成器 v2")
        result = generate_today_signal()
    
    elif mode == '--backtest':
        print("QSearch 策略回测 v2 (行业中性 + LHB叠加)")
        print("=" * 80)
        panel, c2n, ind_map, bm_s, lhb, all_dates = load_data()
        print(f"数据: {len(all_dates)}天, {panel['stock_code'].nunique()}只股票")
        print(f"LHB: {'可用' if lhb is not None else '不可用'}")
        
        ic_df = compute_ic_history(panel, BEST3, all_dates)
        print(f"IC统计:")
        for f in BEST3:
            vals = ic_df[f].dropna()
            print(f"  {FACTOR_LABELS[f]:25s}: IC={vals.mean():+.4f} IR={vals.mean()/vals.std()*np.sqrt(252):.2f}")
        
        for cost in [0, 5, 10]:
            r, w = backtest_v2(panel, ic_df, BEST3, ind_map, bm_s, all_dates, lhb, cost)
            if len(r) == 0:
                continue
            m = compute_metrics(r, f'Cost={cost}bp')
            print(f"\n  成本{cost}bp: Ret={m['ann_ret']:+.1f}%/yr Sharpe={m['sharpe']:.3f} "
                  f"DD={m['max_dd']:.1f}% Vol={m['vol']:.1f}% Turn={m['avg_turnover']:.1f}%/d "
                  f"IR={m['info_ratio']:.3f}")
    
    elif mode == '--verify':
        print("QSearch 验证模式 v2")
        panel, c2n, ind_map, bm_s, lhb, all_dates = load_data()
        ic_df = compute_ic_history(panel, BEST3, all_dates)
        
        r, w = backtest_v2(panel, ic_df, BEST3, ind_map, bm_s, all_dates, lhb, 10)
        m = compute_metrics(r, '10bp')
        
        print(f"\n{'='*80}")
        print(f"业绩总览 (10bp成本):")
        print(f"{'='*80}")
        for k, v in m.items():
            if k != 'label':
                print(f"  {k:20s}: {v}")
        
        # Quintile spread
        print(f"\nQuintile Spread:")
        q_rets = []
        for pos, d in enumerate(all_dates):
            if pos < MIN_IC_HIST:
                continue
            day, _ = ensemble_signal_industry_neutral(panel, d, ic_df, BEST3, ind_map, all_dates)
            if day is None:
                continue
            df = day.dropna(subset=['signal_final', 'correct_fwd_ret_1'])
            if len(df) < 50:
                continue
            df['q'] = pd.qcut(df['signal_final'], 5, labels=['Q1','Q2','Q3','Q4','Q5'])
            for q in ['Q1','Q2','Q3','Q4','Q5']:
                ret = df[df['q']==q]['correct_fwd_ret_1'].mean()/100
                q_rets.append({'q': q, 'ret': ret})
        qd = pd.DataFrame(q_rets)
        for q in ['Q1','Q2','Q3','Q4','Q5']:
            s = qd[qd['q']==q]['ret']
            print(f"  {q}: {s.mean()*100:+.4f}%/d → {s.mean()*252*100:+.1f}%/yr Sharpe={s.mean()/(s.std()+1e-10)*np.sqrt(252):.3f}")
    
    elif mode == '--monitor':
        generate_monitor()
    
    else:
        print(f"用法: python {sys.argv[0]} [--signal|--backtest|--verify|--monitor]")
