#!/usr/bin/env python3
"""
QSearch 因子策略 — 实盘级完整方案
核心逻辑: Best3集成 (LowVol20 + Amount + Mom20)
IC加权, 42天半衰期衰减, 每日选前30%股票
含修正成本计算 + 全面验证
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import warnings, json, os, sys
from pathlib import Path
warnings.filterwarnings('ignore')
np.random.seed(42)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
OUT_DIR = ROOT / 'data'
os.chdir(str(ROOT))

BEST3 = ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20']
ALL_FACTORS = BEST3 + ['v9_pure_strev1','v9_pure_strev5','v9_pure_turnover',
                       'v9_pure_vpretcorr20','v9_pure_closema20']
TOP_PCT, HALFLIFE, MIN_H = 0.30, 42, 60

def load_data():
    panel = pd.read_parquet(DATA_DIR/'panel_with_correct_returns_extended.parquet')
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    names = pd.read_parquet(DATA_DIR/'stock_names.parquet')
    code2name = dict(zip(names['stock_code'], names['name']))
    bm = pd.read_parquet(DATA_DIR/'benchmark/benchmark_zz500.parquet')
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    bm_series = bm.set_index('trade_date')['daily_return']
    return panel, code2name, bm_series, sorted(panel['trade_date'].unique())

def compute_ic(panel, date, factors, rc='correct_fwd_ret_5'):
    day = panel[panel['trade_date']==date].dropna(subset=factors+[rc])
    if len(day) < 30: return None
    return [spearmanr(day[f].values, day[rc].values)[0] for f in factors]

def ic_history(panel, factors, dates):
    recs = []
    for d in dates:
        v = compute_ic(panel, d, factors)
        if v: recs.append([d]+v)
    return pd.DataFrame(recs, columns=['date']+factors)

def ensemble_signal(panel, d, ic_df, factors, dates):
    pos = dates.index(d)
    if pos < MIN_H: return None, None
    decay = np.exp(-np.log(2)/HALFLIFE)
    w = np.array([decay**(pos-1-j) for j in range(pos)])
    w /= w.sum()+1e-10
    wic = []
    for f in factors:
        vals = ic_df[f].iloc[:pos].dropna().values
        if len(vals) < 20: wic.append(0.0)
        else:
            wt = w[-len(vals):]; wt /= wt.sum()
            wic.append(np.average(vals, weights=wt))
    wic = np.array(wic)
    if abs(wic).sum()<1e-10: return None, None
    day = panel[panel['trade_date']==d].dropna(subset=factors).copy()
    if len(day)<30: return None, None
    combo = np.zeros(len(day))
    ws = np.sum(np.abs(wic))+1e-10
    for fi,f in enumerate(factors):
        if abs(wic[fi])<1e-10: continue
        z = (day[f].values-np.nanmean(day[f].values))/(np.nanstd(day[f].values,ddof=0)+1e-10)
        combo += z*wic[fi]
    day['signal'] = combo/ws
    return day, wic

def backtest(panel, ic_df, factors, bm_s, dates, top_pct=0.3, cost_bp=5):
    """修正回测: 成本按实际换手率计算"""
    rets, bm_r, to_list = [], [], []
    prev = None
    for pos,d in enumerate(dates):
        if pos<MIN_H: continue
        day,_ = ensemble_signal(panel,d,ic_df,factors,dates)
        if day is None: continue
        df = day.dropna(subset=['correct_fwd_ret_1'])
        if len(df)<30: continue
        n = max(5,int(len(df)*top_pct))
        top = df.nlargest(n,'signal')
        r = top['correct_fwd_ret_1'].mean()/100.0
        cur = set(top['stock_code'].values)
        if prev is not None:
            to = 1-len(cur&prev)/len(cur)
            to_list.append(to)
            r -= to*cost_bp/10000
        prev = cur
        rets.append(r)
        bm_r.append(bm_s.loc[d] if d in bm_s.index else 0)
    return pd.DataFrame({'portfolio':rets,'benchmark':bm_r,'turnover':[np.nan]+to_list})

def metrics(r):
    v = r['portfolio'].values
    a = v.mean()*252*100
    vo = v.std()*np.sqrt(252)*100
    sh = v.mean()/(v.std()+1e-10)*np.sqrt(252)
    cum = (1+v).cumprod()
    dd = (cum/np.maximum.accumulate(cum)-1).min()*100
    wr = (v>0).mean()*100
    ex = r['portfolio'].values-r['benchmark'].values
    return {'ann_ret':round(a,2),'vol':round(vo,1),'sharpe':round(sh,3),
            'max_dd':round(dd,1),'wr':round(wr,0),'ex_ann':round(ex.mean()*252*100,2),
            'ex_sh':round(ex.mean()/(ex.std()+1e-10)*np.sqrt(252),3)}

def live_picks(panel,ic_df,factors,code2name,dates):
    d = dates[-1]
    day,wic = ensemble_signal(panel,d,ic_df,factors,dates)
    if day is None: return None,None
    n = max(5,int(len(day)*TOP_PCT))
    top = day.nlargest(n,'signal')
    picks = [{'code':r['stock_code'],'name':code2name.get(r['stock_code'],''),
              'signal':round(r['signal'],3)} for _,r in top.iterrows()]
    return picks,{'date':str(d.date()),'n_picks':len(picks)}

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv)>1 else '--signal'
    print("QSearch 因子策略 — 实盘级方案")
    panel,c2n,bm_s,all_dates = load_data()
    print(f"数据: {len(all_dates)}天, {panel['stock_code'].nunique()}只股票")

    ic_df = ic_history(panel,ALL_FACTORS,all_dates)
    for f in BEST3:
        vals = ic_df[f].dropna()
        print(f"  {f}: IC={vals.mean():+.4f} IR={vals.mean()/vals.std()*np.sqrt(252):.2f}")

    if mode in ('--backtest','--full','--verify'):
        print("\n修正回测 (成本按实际换手率计算):")
        for cost in [0,5,10]:
            r = backtest(panel,ic_df,BEST3,bm_s,all_dates,0.3,cost)
            m = metrics(r)
            to = r['turnover'].dropna().mean()*100
            print(f"  Cost={cost:2d}bp: Ret={m['ann_ret']:+6.1f}%/yr Sharpe={m['sharpe']:.3f} DD={m['max_dd']:.1f}% Turn={to:.1f}%/d")

    if mode in ('--verify','--full'):
        print("\n验证分析:")
        ls_r = []
        for pos,d in enumerate(all_dates):
            if pos<MIN_H: continue
            day,_ = ensemble_signal(panel,d,ic_df,BEST3,all_dates)
            if day is None: continue
            day = day.sort_values('signal')
            d10 = day.tail(max(1,len(day)//10))
            d1 = day.head(max(1,len(day)//10))
            ls_r.append((d10['correct_fwd_ret_1'].mean()-d1['correct_fwd_ret_1'].mean())/100.0)
        ls = np.array(ls_r)
        print(f"  L/S Top10%-Bot10%: {ls.mean()*252*100:+.1f}%/yr Sharpe={ls.mean()/(ls.std()+1e-10)*np.sqrt(252):.3f}")

    if mode in ('--signal','--full',''):
        print("\n最新选股信号:")
        picks,info = live_picks(panel,ic_df,BEST3,c2n,all_dates)
        if picks:
            json.dump({'info':info,'picks':picks[:30]},open(OUT_DIR/'latest_picks.json','w'),
                      ensure_ascii=False,indent=2)
            print(f"  日期: {info['date']}, 选股: {info['n_picks']}只")
            for p in picks[:10]:
                print(f"  {p['code']:12s} {p['name']:8s} signal={p['signal']:+.3f}")

    print("\n完成。输出: data/latest_picks.json")
