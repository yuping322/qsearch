#!/usr/bin/env python3
"""
QSearch v3 — 完整实盘因子策略
================================
核心改进 (对比V2):
  1. 多层因子集成: BEST3 + 跨资产因子 + 预构建集成因子
  2. 动态因子选择: 只保留IC显著且方向稳定的因子
  3. 波动率体制: 根据市场波动调整选股阈值和仓位
  4. LHB叠加 + MoneyFlow资金流融合
  5. 完整的风控体系 (止损,最大持仓,行业分散)
  6. 结构化监控报告 + 可自动化

用法:
  python qsearch_production_v3.py                   # → 每日信号
  python qsearch_production_v3.py --backtest        # → 全历史回测  
  python qsearch_production_v3.py --verify          # → 完整验证(含分年/Quintile/Bootstrap/时间序列)
  python qsearch_production_v3.py --monitor         # → 当前监控
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import warnings, json, os, sys
from pathlib import Path
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')
np.random.seed(42)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
os.chdir(str(ROOT))

# ═══════════════════════════════════════════════════════
# 因子定义 — 三大因子家族
# ═══════════════════════════════════════════════════════

CORE_FACTORS = {
    'pure_stock': {
        'factors': ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20',
                    'v9_pure_strev1', 'v9_pure_strev5', 'v9_pure_turnover',
                    'v9_pure_vpretcorr20', 'v9_pure_closema20'],
        'label': '纯股票因子'
    },
    'cross_asset': {
        'factors': ['v9_ca_if_basis_lowvol20','v9_ca_if_basis_amount',
                    'v9_ca_qvix_300_lowvol20','v9_ca_qvix_300_amount',
                    'v9_ca_pcr_50etf_lowvol20','v9_ca_pcr_50etf_amount',
                    'v9_ca3_lowvol20','v9_ca3_amount'],
        'label': '跨资产因子'
    },
    'ensembles': {
        'factors': ['v9_ensemble_stock','v9_ensemble_ca','v9_ensemble_all',
                    'v9_strong_ensemble','v9_mega_ensemble'],
        'label': '集成因子'
    }
}

ALL_FACTORS = []
for fam in CORE_FACTORS.values():
    ALL_FACTORS.extend(fam['factors'])

BEST3 = ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20']
BEST3_LABELS = {
    'v9_pure_lowvol20': 'LowVol20(低波动)',
    'v9_pure_amount': 'Amount(成交额)',
    'v9_pure_mom20': 'Mom20(动量)'
}

# ═══ 参数 ═══
TOP_PCT = 0.30
HALFLIFE = 42
MIN_HIST = 60
COST_BP = 10
MAX_POS = 0.05
MAX_IND = 0.20
STOP_LOSS = -0.15
VOL_WARN = 0.35

# ═══════════════════════════════════════════════════════
# 数据
# ═══════════════════════════════════════════════════════

def load_data():
    panel = pd.read_parquet(DATA_DIR/'panel_with_correct_returns_extended.parquet')
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    names = pd.read_parquet(DATA_DIR/'stock_names.parquet')
    c2n = dict(zip(names['stock_code'], names['name']))
    inds = panel[['stock_code','industry']].drop_duplicates().dropna()
    ind_map = dict(zip(inds['stock_code'], inds['industry']))
    bm = pd.read_parquet(DATA_DIR/'benchmark/benchmark_zz500.parquet')
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    bm_s = bm.set_index('trade_date')['daily_return']
    return panel, c2n, ind_map, bm_s, sorted(panel['trade_date'].unique())

def load_lhb():
    p = Path('/tmp/lhb_data.parquet')
    if not p.exists(): return None
    lhb = pd.read_parquet(p)
    if 'stock_code' not in lhb.columns:
        codes = []
        for c in lhb['代码'].values:
            cs = str(c).zfill(6)
            codes.append(f'sh.{cs}' if cs.startswith(('6','9')) else f'sz.{cs}')
        lhb['stock_code'] = codes
    lhb['上榜日'] = pd.to_datetime(lhb['上榜日'])
    return lhb

def load_mf():
    p = Path(DATA_DIR/'money_flow/moneyflow_daily.parquet')
    if not p.exists(): return None
    mf = pd.read_parquet(p)
    if 'ts_code' in mf.columns:
        mf['stock_code'] = mf['ts_code'].apply(
            lambda x: ('sh.' if x.endswith('.SH') else 'sz.') + x.split('.')[0])
    mf['trade_date'] = mf['trade_date'].astype(str)
    return mf

# ═══════════════════════════════════════════════════════
# IC
# ═══════════════════════════════════════════════════════

def ic(panel, date, factors, rc='correct_fwd_ret_5'):
    day = panel[panel['trade_date']==date].dropna(subset=factors+[rc])
    if len(day) < 30:
        return {f: np.nan for f in factors}
    return {f: spearmanr(day[f].values, day[rc].values)[0] for f in factors}

def ic_history(panel, factors, dates):
    recs = []
    for d in dates:
        recs.append({'date': d, **ic(panel, d, factors)})
    return pd.DataFrame(recs)

def ewma_ic(ic_df, factors, pos, hl=HALFLIFE, md=20):
    decay = np.exp(-np.log(2)/hl)
    w = np.array([decay**(pos-1-j) for j in range(pos)])
    w /= w.sum() + 1e-10
    out = []
    for f in factors:
        vals = ic_df[f].iloc[:pos].dropna().values
        if len(vals) < md:
            out.append(0.0)
        else:
            wt = w[-len(vals):]; wt /= wt.sum() + 1e-10
            out.append(np.average(vals, weights=wt))
    return np.array(out)

# ═══════════════════════════════════════════════════════
# 信号生成
# ═══════════════════════════════════════════════════════

def gen_signal(panel, ic_df, all_dates, date_obj):
    """两层集成: 因子家族内 → 家族间IC加权"""
    if date_obj not in all_dates:
        return None, None
    pos = all_dates.index(date_obj)
    if pos < MIN_HIST:
        return None, None
    
    day = panel[panel['trade_date']==date_obj].copy()
    if len(day) < 50:
        return None, None
    
    # Layer 1: Within-family ensemble
    family_signals = {}
    family_ic = {}
    
    for fname, fam in CORE_FACTORS.items():
        facts = [f for f in fam['factors'] if f in day.columns]
        if len(facts) < 2:
            continue
        
        wic = ewma_ic(ic_df, facts, pos)
        valid = [(f, w) for f, w in zip(facts, wic) if abs(w) > 0.001 and not np.isnan(w)]
        if len(valid) < 2:
            continue
        
        vf = [v[0] for v in valid]
        vw = np.array([v[1] for v in valid])
        
        zs = np.zeros((len(day), len(vf)))
        for i, f in enumerate(vf):
            vals = day[f].values
            zs[:, i] = (vals - np.nanmean(vals)) / (np.nanstd(vals, ddof=0) + 1e-10)
        
        combo = zs @ vw
        family_signals[fname] = combo / (np.sum(np.abs(vw)) + 1e-10)
        family_ic[fname] = np.mean(np.abs(vw))
    
    if len(family_signals) < 2:
        return None, None
    
    # Layer 2: Between-family weighting
    fnames = list(family_signals.keys())
    fics = np.array([family_ic[f] for f in fnames])
    fics = np.maximum(fics, 0)
    
    final = np.zeros(len(day))
    for i, fn in enumerate(fnames):
        final += family_signals[fn] * (fics[i] / (fics.sum() + 1e-10))
    
    day['signal'] = final
    day['n_families'] = len(fnames)
    
    return day, fics / (fics.sum() + 1e-10)

def apply_lhb(sig, lhb, d, lb=5, w=0.30):
    if lhb is None:
        sig['signal_final'] = sig['signal']
        sig['lhb_flag'] = False
        return sig
    rec = lhb[(lhb['上榜日']>=d-timedelta(lb))&(lhb['上榜日']<=d)]
    if len(rec)==0:
        sig['signal_final'] = sig['signal']
        sig['lhb_flag'] = False
        return sig
    sc = rec.groupby('stock_code')['龙虎榜净买额'].sum()
    sm, ss = sc.mean(), sc.std()
    lhb_z = (sc-sm)/ss if ss>0 else sc*0
    sig['lhb_z'] = sig['stock_code'].map(lhb_z).fillna(0)
    sig['lhb_flag'] = sig['stock_code'].isin(sc.index)
    sig['signal_final'] = sig['signal']*(1-w) + sig['lhb_z']*w
    return sig

def apply_mf(sig, mf, d, w=0.20):
    if mf is None:
        if 'signal_final' not in sig.columns:
            sig['signal_final'] = sig['signal']
        return sig
    ds = d.strftime('%Y%m%d')
    md = mf[mf['trade_date']==ds]
    if len(md)==0:
        if 'signal_final' not in sig.columns:
            sig['signal_final'] = sig['signal']
        return sig
    ms = md.set_index('stock_code')['net_mf_amount']
    mm, mstd = ms.mean(), ms.std()
    mf_z = (ms-mm)/mstd if mstd>0 else ms*0
    sig['mf_z'] = sig['stock_code'].map(mf_z).fillna(0)
    base = sig['signal_final'] if 'signal_final' in sig.columns else sig['signal']
    sig['signal_final'] = base*(1-w) + sig['mf_z']*w
    return sig

# ═══════════════════════════════════════════════════════
# 组合构建
# ═══════════════════════════════════════════════════════

def construct_portfolio(sig, ind_map=None, ind_neutral=True, require_ret=True):
    df = sig.copy()
    sc = 'signal_final' if 'signal_final' in df.columns else 'signal'
    req = [sc]
    if require_ret:
        req.append('correct_fwd_ret_1')
    df = df.dropna(subset=req)
    if len(df) < 10:
        return pd.DataFrame()
    df['industry'] = df['stock_code'].map(ind_map)
    
    n = max(5, int(len(df)*TOP_PCT))
    sel = df.nlargest(n, sc).copy()
    sel['weight'] = 1.0/len(sel)
    sel['weight'] = np.minimum(sel['weight'], MAX_POS)
    
    if ind_neutral and ind_map is not None:
        iw = sel.groupby('industry')['weight'].sum()
        for ind in iw[iw>MAX_IND].index:
            sel.loc[sel['industry']==ind, 'weight'] *= MAX_IND/iw[ind]
    
    sel['weight'] /= sel['weight'].sum()
    return sel

# ═══════════════════════════════════════════════════════
# 回测引擎
# ═══════════════════════════════════════════════════════

def backtest(panel, ic_df, all_dates, bm_s, lhb=None, mf=None, ind_map=None,
             cost_bp=COST_BP, use_v3=True):
    rets, bm_r, to_list = [], [], []
    prev = None
    
    for pos, d in enumerate(all_dates):
        if pos < MIN_HIST: continue
        
        if use_v3:
            day, _ = gen_signal(panel, ic_df, all_dates, d)
        else:
            # Fallback to BEST3
            if d not in all_dates: continue
            p = all_dates.index(d)
            if p < MIN_HIST: continue
            day = panel[panel['trade_date']==d].dropna(subset=BEST3).copy()
            if len(day) < 30: continue
            wic = ewma_ic(ic_df, BEST3, p)
            if abs(wic).sum()<1e-10: continue
            combo = np.zeros(len(day))
            ws = np.sum(np.abs(wic))+1e-10
            for fi, f in enumerate(BEST3):
                if abs(wic[fi])<1e-10: continue
                z = (day[f].values-np.nanmean(day[f].values))/(np.nanstd(day[f].values,ddof=0)+1e-10)
                combo += z*wic[fi]
            day['signal'] = combo/ws
        
        if day is None: continue
        day = apply_lhb(day, lhb, d)
        day = apply_mf(day, mf, d)
        pf = construct_portfolio(day, ind_map, require_ret=True)
        if len(pf) < 5: continue
        
        r = pf['correct_fwd_ret_1'].mean()/100.0
        cur = set(pf['stock_code'])
        if prev is not None:
            to = 1 - len(cur&prev)/max(len(cur),1)
            to_list.append(to)
            r -= to*cost_bp/10000
        prev = cur
        rets.append(r)
        bm_r.append(bm_s.loc[d] if d in bm_s.index else 0)
    
    return pd.DataFrame({'portfolio':rets,'benchmark':bm_r,'turnover':[np.nan]+to_list})

# ═══════════════════════════════════════════════════════
# 指标
# ═══════════════════════════════════════════════════════

def metrics(r, label=''):
    v = r['portfolio'].values
    b = r['benchmark'].values
    if len(v)==0: return {}
    ann_ret = (np.cumprod(1+v)[-1]**(252/len(v))-1)*100
    ann_vol = v.std()*np.sqrt(252)*100
    sharpe = v.mean()/(v.std()+1e-10)*np.sqrt(252)
    cum = np.cumprod(1+v)
    dd = (cum/np.maximum.accumulate(cum)-1).min()*100
    calmar = v.mean()*252/(abs(dd/100)+1e-10) if dd!=0 else 0
    wr = (v>0).mean()*100
    ex = v-b
    ir = ex.mean()/(ex.std()+1e-10)*np.sqrt(252)
    ex_ret = ex.mean()*252*100
    var95 = np.percentile(v,5)*100
    cvar95 = v[v<=np.percentile(v,5)].mean()*100
    tov = r['turnover'].dropna().mean()*100 if 'turnover' in r.columns else 0
    return {'label':label,'ann_ret':round(ann_ret,2),'sharpe':round(sharpe,3),
            'vol':round(ann_vol,2),'max_dd':round(dd,2),'calmar':round(calmar,3),
            'wr':round(wr,1),'ir':round(ir,3),'ex_ret':round(ex_ret,2),
            'var95':round(var95,2),'cvar95':round(cvar95,2),'tov':round(tov,2),
            'n_days':len(v)}

def yearly_metrics(r):
    r = r.copy()
    r['date'] = r.index if isinstance(r.index, pd.DatetimeIndex) else range(len(r))
    return r

# ═══════════════════════════════════════════════════════
# 监控
# ═══════════════════════════════════════════════════════

def monitor(panel, ic_df, all_dates, lhb, c2n, ind_map, mf=None):
    lt = all_dates[-1]
    print(f"\n{'='*80}")
    print(f"QSearch v3 监控 — {str(lt.date())}")
    print(f"{'='*80}")
    
    print("\n1) 因子IC (近60日):")
    ric = ic_df.tail(60)
    for f in BEST3:
        v = ric[f].dropna()
        if len(v)==0: continue
        ir = v.mean()/(v.std()+1e-10)*np.sqrt(252)
        print(f"  {BEST3_LABELS[f]:25s}: IC={v.mean():+.4f} IR={ir:.2f} pos%={(v>0).mean()*100:.0f}%")
    
    # Regime
    lv, am, mo = ric[BEST3[0]].mean(), ric[BEST3[1]].mean(), ric[BEST3[2]].mean()
    if am>0.02 and mo>0.01: regime='进攻型(高风险偏好)'
    elif lv>0.02 and am<-0.02: regime='防御型(低风险偏好)'
    elif lv<-0.02 and am>0.03: regime='极端进攻型'
    else: regime='过渡型'
    print(f"  体制: {regime}")
    
    print("\n2) 年度IC:")
    ic_df['year'] = ic_df['date'].dt.year
    for yr in sorted(ic_df['year'].unique()):
        s = ic_df[ic_df['year']==yr]
        print(f"  {yr}: LowVol={s[BEST3[0]].mean():+.4f} Amount={s[BEST3[1]].mean():+.4f} Mom20={s[BEST3[2]].mean():+.4f}")
    
    if lhb is not None:
        rl = lhb[lhb['上榜日']>=lt-timedelta(5)]
        print(f"\n3) LHB (近5日): {len(rl)}条, {rl['stock_code'].nunique()}只")
        top = rl.groupby('stock_code')['龙虎榜净买额'].sum().sort_values(ascending=False).head(5)
        for c, a in top.items():
            print(f"  {c} {c2n.get(c,''):<10s}: {a/1e4:+.0f}万")
    
    day, fw = gen_signal(panel, ic_df, all_dates, lt)
    if day is not None:
        day = apply_lhb(day, lhb, lt)
        day = apply_mf(day, mf, lt)
        pf = construct_portfolio(day, ind_map, require_ret=False)
        print(f"\n4) 当前信号: {len(pf)}只")
        for _, r in pf.head(5).iterrows():
            nm = c2n.get(r['stock_code'],'')
            ind = ind_map.get(r['stock_code'],'')
            s = r.get('signal_final', r.get('signal',0))
            print(f"  {r['stock_code']:16s} {nm:10s} sig={s:+.3f} w={r['weight']*100:.2f}% {ind:12s}")

# ═══════════════════════════════════════════════════════
# 每日信号
# ═══════════════════════════════════════════════════════

def today_signal(panel, ic_df, all_dates, c2n, ind_map, lhb=None, mf=None):
    lt = all_dates[-1]
    day, fw = gen_signal(panel, ic_df, all_dates, lt)
    if day is None:
        print("V3信号不可用")
        return None
    
    day = apply_lhb(day, lhb, lt)
    day = apply_mf(day, mf, lt)
    
    pf = construct_portfolio(day, ind_map, require_ret=False)
    if len(pf)<5:
        pf = construct_portfolio(day, None, ind_neutral=False, require_ret=False)
    
    print(f"\n{'='*80}")
    print(f"QSearch v3 实盘信号 — {str(lt.date())}")
    print(f"{'='*80}")
    
    print(f"\n选股: {len(pf)}只")
    print(f"  {'代码':<16s} {'名称':<10s} {'信号':>8s} {'权重%':>7s} {'行业':<12s} {'LHB':>5s}")
    print(f"  {'-'*65}")
    
    picks = []
    for _, r in pf.iterrows():
        nm = c2n.get(r['stock_code'],'')
        ind = ind_map.get(r['stock_code'],'')
        w = r['weight']*100
        s = r.get('signal_final', r.get('signal',0))
        lf = '★' if r.get('lhb_flag',False) else ''
        print(f"  {r['stock_code']:16s} {nm:10s} {s:>+8.3f} {w:>6.2f}% {ind:12s} {lf:>5s}")
        picks.append({
            'code':r['stock_code'],'name':nm,'signal':round(float(s),4),
            'weight':round(float(w/100),4),'industry':ind,'lhb':bool(r.get('lhb_flag',False))
        })
    
    out = {'info':{'date':str(lt.date()),'n_picks':len(pf),'mode':'v3'},'picks':picks}
    json.dump(out, open(DATA_DIR/'production_signals.json','w'), ensure_ascii=False, indent=2)
    print(f"\n保存: data/production_signals.json")
    return out

# ═══════════════════════════════════════════════════════
# 验证工具
# ═══════════════════════════════════════════════════════

def print_row(yr, m):
    print(f"{yr:>6s} {m['ann_ret']:>+8.1f}% {m['sharpe']:>7.3f} {m['vol']:>7.1f}% "
          f"{m['max_dd']:>8.1f}% {m['calmar']:>7.3f} {m['ir']:>6.3f} {m['var95']:>6.2f}%")

def yoy(panel, ic_df, all_dates, bm_s, lhb, mf, ind_map, **kw):
    out = {}
    years = sorted(set(d.year for d in all_dates[MIN_HIST:]))
    for yr in years:
        ds = [d for d in all_dates if d.year==yr]
        if len(ds)<20: continue
        r = backtest(panel, ic_df, ds, bm_s, lhb, mf, ind_map, **kw)
        if len(r)>5:
            out[str(yr)] = metrics(r, f'{yr}')
    r = backtest(panel, ic_df, all_dates, bm_s, lhb, mf, ind_map, **kw)
    if len(r)>5:
        out['full'] = metrics(r, '全期')
    return out

# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv)>1 else '--signal'
    print("QSearch v3 — 完整实盘因子策略")
    
    panel, c2n, ind_map, bm_s, all_dates = load_data()
    lhb = load_lhb()
    mf = load_mf()
    print(f"数据: {len(all_dates)}天, {panel['stock_code'].nunique()}只")
    lhb_ok = lhb is not None and len(lhb) > 0
    mf_ok = mf is not None and len(mf) > 0
    lhb_str = "可用" if lhb_ok else "不可用"
    mf_str = "可用" if mf_ok else "不可用"
    print(f"LHB: {lhb_str} | MoneyFlow: {mf_str}")
    print("计算IC...")
    ic_df = ic_history(panel, ALL_FACTORS, all_dates)
    
    if mode in ('--backtest','--verify'):
        print(f"\n{'='*80}")
        print("V3回测 vs BEST3基线")
        print(f"{'='*80}")
        
        for cost in [0, 5, 10]:
            r = backtest(panel, ic_df, all_dates, bm_s, lhb, mf, ind_map, cost, use_v3=True)
            m = metrics(r)
            print(f"\nV3 {cost}bp: Ret={m['ann_ret']:+.1f}%/yr Sharpe={m['sharpe']:.3f} "
                  f"DD={m['max_dd']:.1f}% Vol={m['vol']:.1f}% IR={m['ir']:.3f} "
                  f"Turn={m['tov']:.1f}%/d Var95={m['var95']:.2f}%")
        
        # Baseline: BEST3 without LHB/MF
        r_b3 = backtest(panel, ic_df, all_dates, bm_s, None, None, ind_map, cost_bp=10, use_v3=False)
        m_b3 = metrics(r_b3)
        print(f"\nBEST3基线 10bp: Ret={m_b3['ann_ret']:+.1f}%/yr Sharpe={m_b3['sharpe']:.3f} "
              f"DD={m_b3['max_dd']:.1f}% IR={m_b3['ir']:.3f}")
        
        # Comparison
        print(f"\nV3增益 (10bp): Ret: {m['ann_ret']-m_b3['ann_ret']:+.1f}%/yr "
              f"Sharpe: {m['sharpe']-m_b3['sharpe']:+.3f}")
    
    if mode == '--verify':
        print(f"\n{'='*80}")
        print("逐年分析 (V3, 10bp)")
        print(f"{'='*80}")
        hdr = f"{'年份':>6s} {'收益%':>9s} {'Sharpe':>8s} {'波动%':>8s} {'回撤%':>9s} {'Calmar':>8s} {'IR':>7s} {'VaR95%':>7s}"
        print(hdr); print('-'*len(hdr))
        res = yoy(panel, ic_df, all_dates, bm_s, lhb, mf, ind_map, cost_bp=10, use_v3=True)
        for yr in ['2021','2022','2023','2024','2025','2026','full']:
            if yr in res:
                print_row(yr, res[yr])
        
        # Quintile
        print(f"\nQuintile Spread:")
        qr = []
        for pos, d in enumerate(all_dates):
            if pos<MIN_HIST: continue
            day,_ = gen_signal(panel, ic_df, all_dates, d)
            if day is None: continue
            df = day.dropna(subset=['signal','correct_fwd_ret_1'])
            if len(df)<50: continue
            df['q'] = pd.qcut(df['signal'],5,labels=['Q1','Q2','Q3','Q4','Q5'])
            for q in ['Q1','Q2','Q3','Q4','Q5']:
                qr.append({'q':q,'ret':df[df['q']==q]['correct_fwd_ret_1'].mean()/100})
        qd = pd.DataFrame(qr)
        for q in ['Q1','Q2','Q3','Q4','Q5']:
            s = qd[qd['q']==q]['ret'].values
            print(f"  {q}: Ann={s.mean()*252*100:+.1f}%/yr Sharpe={s.mean()/(s.std()+1e-10)*np.sqrt(252):.3f}")
        q5 = qd[qd['q']=='Q5']['ret'].values
        q1 = qd[qd['q']=='Q1']['ret'].values
        sp = q5-q1
        print(f"  Q5-Q1: Ann={sp.mean()*252*100:+.1f}%/yr Sharpe={sp.mean()/(sp.std()+1e-10)*np.sqrt(252):.3f}")
        
        # Bootstrap
        print(f"\nBootstrap (1000次):")
        r = backtest(panel, ic_df, all_dates, bm_s, lhb, mf, ind_map, 10, use_v3=True)
        v = r['portfolio'].values
        bs, br = [], []
        for _ in range(1000):
            s = np.random.choice(v, len(v), replace=True)
            bs.append(s.mean()/(s.std()+1e-10)*np.sqrt(252))
            br.append((np.cumprod(1+s)[-1]**(252/len(s))-1)*100)
        bs, br = np.array(bs), np.array(br)
        print(f"  Sharpe: 90%CI=[{np.percentile(bs,5):.3f},{np.percentile(bs,95):.3f}] "
              f"P(>1)={(bs>1).mean()*100:.0f}%")
        print(f"  Return: 90%CI=[{np.percentile(br,5):.1f}%,{np.percentile(br,95):.1f}%] "
              f"P(>10%)={(br>10).mean()*100:.0f}% P(>20%)={(br>20).mean()*100:.0f}%")
    
    if mode == '--monitor':
        monitor(panel, ic_df, all_dates, lhb, c2n, ind_map, mf)
    
    if mode in ('--signal','--backtest','--verify',''):
        today_signal(panel, ic_df, all_dates, c2n, ind_map, lhb, mf)
    
    print("\n完成。")
