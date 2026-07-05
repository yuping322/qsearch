#!/usr/bin/env python3
"""综合实盘分析 v3"""
import numpy as np, pandas as pd, json, os, warnings, math
from datetime import datetime
warnings.filterwarnings('ignore')

OUT = "output/live_trading_v2"
os.makedirs(f"{OUT}/signals", exist_ok=True)

CONFIG = {
    'target': 'correct_fwd_ret_5', 'cost_pct': 0.3, 'top_pct': 0.10,
    'sector_cap': 0.25, 'rebalance_freq': 5, 'ic_window': 63,
}
ENSEMBLE_SIGNALS = {
    'v9_mega_ensemble':'Mega_Ensemble','v9_strong_ensemble':'Strong_Ensemble',
    'v9_ensemble_stock':'Ensemble_Stock','v9_ensemble_ca':'Ensemble_CA',
    'v9_ensemble_all':'Ensemble_All',
}

print("="*80)
print(f"  综合实盘分析 v3 | {datetime.now()}")
print("="*80)

# Load
print("\n[1] Loading data...")
panel = pd.read_parquet("data/panel_with_correct_returns_extended.parquet")
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
bm = pd.read_parquet("data/benchmark/benchmark_zz500.parquet")
bm.columns = ['trade_date','close','daily_return']
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
ind = pd.read_parquet("data/industry/industry_2026-06.parquet")
stock_names = pd.read_parquet("data/stock_names.parquet")
name_map = dict(zip(stock_names['stock_code'], stock_names['name']))
ind_map = dict(zip(ind['stock_code'], ind['industry']))
panel['industry'] = panel['stock_code'].map(ind_map).fillna('OTHER')
print(f"  {len(panel):,} rows, {panel['trade_date'].nunique()} days, {panel['stock_code'].nunique()} stocks")
print(f"  {panel['trade_date'].min().date()} -> {panel['trade_date'].max().date()}")

def process_day(day, sc):
    if len(day)<50: return None
    vals = day[sc].values.copy(); mask=~np.isnan(vals)
    if mask.sum()<30: return None
    vals[~mask]=np.nanmedian(vals)
    lo,hi=np.nanpercentile(vals[mask],[1,99]); vals=np.clip(vals,lo,hi)
    r=day[['trade_date','stock_code','industry',sc,'correct_fwd_ret_1','correct_fwd_ret_5','correct_fwd_ret_10']].copy()
    r['signal_raw']=vals
    im=r.groupby('industry')['signal_raw'].transform('mean'); istd=r.groupby('industry')['signal_raw'].transform('std').replace(0,np.nan)
    r['signal']=(r['signal_raw']-im)/istd; r['signal']=r['signal'].clip(-3,3).fillna(0)
    return r

def comp_ic(day, sc):
    v=day[[sc,CONFIG['target']]].dropna()
    if len(v)<30: return np.nan
    return v[sc].corr(v[CONFIG['target']],method='spearman')

def bt(panel,bm,sc,sn):
    dates=sorted(panel['trade_date'].unique())
    rebal=[dates[0]]
    for d in dates[1:]:
        if (d-rebal[-1]).days>=CONFIG['rebalance_freq']: rebal.append(d)
    print(f"  [{sn}] {len(rebal)} periods...",end=' ',flush=True)
    res=[]
    for i,d in enumerate(rebal):
        if i<2: continue
        day=panel[panel['trade_date']==d]
        if len(day)<50: continue
        proc=process_day(day,sc)
        if proc is None: continue
        pdates=[rebal[j] for j in range(max(0,i-2),i)]
        ics=[comp_ic(panel[panel['trade_date']==pd_],sc) for pd_ in pdates]
        ics=[x for x in ics if not np.isnan(x)]
        icw=np.mean(ics) if ics else np.nan
        npick=max(5,int(len(proc)*CONFIG['top_pct']))
        proc['rank']=proc['signal'].rank(ascending=False)
        picks=proc[proc['rank']<=npick].copy()
        mpi=int(npick*CONFIG['sector_cap'])
        for in_,cnt in picks['industry'].value_counts().items():
            if cnt<=mpi: continue
            exc=picks[picks['industry']==in_].sort_values('signal',ascending=False)
            picks=picks.drop(exc.iloc[mpi:].index)
            rem=proc[~proc.index.isin(picks.index)].sort_values('signal',ascending=False)
            picks=pd.concat([picks,rem.head(cnt-mpi)])
        a5d=picks['correct_fwd_ret_5'].mean()
        eq5d=day['correct_fwd_ret_5'].mean()
        bidx=np.searchsorted(bm['trade_date'].values,np.datetime64(d))
        if bidx>=len(bm)-5: continue
        bm5d=(np.prod(1+bm['daily_return'].iloc[bidx:bidx+5].values)-1)*100
        net5d=a5d-CONFIG['cost_pct']
        if np.isnan(a5d) or np.isnan(net5d): continue
        res.append({'date':str(d)[:10],'signal':sn,'n_picks':len(picks),
            'strategy_net':round(float(net5d),2),'equal_weight':round(float(eq5d),2),
            'benchmark':round(float(bm5d),2),'ex_bm':round(float(net5d-bm5d),2),
            'ex_eq':round(float(net5d-eq5d),2),'ic_weight':round(float(icw),4) if not np.isnan(icw) else 0,
            'signal_mean':round(float(picks['signal'].mean()),4)})
    print(f"done ({len(res)} periods)")
    return pd.DataFrame(res)

def cstats(df,label):
    if df is None or len(df)<3: return None
    net=df['strategy_net'].dropna().values/100
    bmv=df['benchmark'].dropna().values/100
    eq=df['equal_weight'].dropna().values/100
    if len(net)<3: return None
    nm,bm_m,eq_m=net.mean(),bmv.mean(),eq.mean()
    ns=net.std()
    if ns<=0: return None
    an=(1+nm)**52-1; ab=(1+bm_m)**52-1; ae=(1+eq_m)**52-1
    sp=nm/ns*math.sqrt(52)
    cum=np.cumprod(1+net); peak=np.maximum.accumulate(cum); mdd=(cum/peak-1).min()
    wb=(df['ex_bm'].dropna()>0).mean()*100
    we=(df['ex_eq'].dropna()>0).mean()*100
    return {'n':len(net),'ann_net':round(an*100,2),'ann_bm':round(ab*100,2),'ann_eq':round(ae*100,2),
            'ex_bm':round((an-ab)*100,2),'ex_eq':round((an-ae)*100,2),
            'sharpe':round(sp,2),'mdd':round(mdd*100,2),'win_bm':round(wb,1),'win_eq':round(we,1)}

print("\n[2] Backtesting...")
all_res={}
exist=[f.replace('bt_','').replace('.parquet','') for f in os.listdir(OUT) if f.startswith('bt_') and f.endswith('.parquet')]
for sc,sn in ENSEMBLE_SIGNALS.items():
    if sn in exist:
        all_res[sn]=pd.read_parquet(f"{OUT}/bt_{sn}.parquet")
        print(f"  Loaded: {sn} ({len(all_res[sn])} periods)")
        continue
    df=bt(panel,bm,sc,sn)
    if len(df)>0: all_res[sn]=df; df.to_parquet(f"{OUT}/bt_{sn}.parquet")

print("\n[3] Statistics:")
print("="*80)
ss={}
for sn,df in all_res.items():
    full=cstats(df,"全周期")
    y26=cstats(df[df['date']>='2026-01-01'],"2026")
    m3=cstats(df[df['date']>='2026-04-01'],"近3月")
    ss[sn]={'full':full,'y26':y26,'3m':m3}
    print(f"\n  {sn}")
    for lbl,s in [('全周期',full),('2026',y26),('近3月',m3)]:
        if s: print(f"    {lbl:<6} 年化={s['ann_net']:>+7.2f}% 基准={s['ann_bm']:>+7.2f}% 等权={s['ann_eq']:>+7.2f}%")
        if s: print(f"           Sharpe={s['sharpe']:.2f} MDD={s['mdd']:.1f}% 胜率vs基={s['win_bm']:.0f}% 胜率vs等权={s['win_eq']:.0f}% n={s['n']}")

print("\n[4] Equal-weight ensemble:")
print("="*80)
sn_list=['Mega_Ensemble','Strong_Ensemble','Ensemble_Stock','Ensemble_CA','Ensemble_All']
sd=[all_res[n] for n in sn_list if n in all_res]
if len(sd)>=3:
    cd=sorted(set.intersection(*[set(df['date']) for df in sd]))
    cr=[]
    for d in cd:
        nets=[df[df['date']==d]['strategy_net'].values[0] for df in sd if len(df[df['date']==d])>0]
        eqs=[df[df['date']==d]['equal_weight'].values[0] for df in sd if len(df[df['date']==d])>0]
        bmv=sd[0][sd[0]['date']==d]['benchmark'].values[0] if len(sd[0][sd[0]['date']==d])>0 else 0
        if len(nets)>=3:
            cr.append({'date':d,'strategy_net':round(np.mean(nets),2),'equal_weight':round(np.mean(eqs),2),
                      'benchmark':bmv,'ex_bm':round(np.mean(nets)-bmv,2),'ex_eq':round(np.mean(nets)-np.mean(eqs),2),'n_sig':len(nets)})
    cmb=pd.DataFrame(cr)
    cmb.to_parquet(f"{OUT}/ensemble_equal_weight.parquet")
    for p,l in [('2021-01-01','全周期'),('2026-01-01','2026年'),('2026-04-01','近3月')]:
        s=cstats(cmb[cmb['date']>=p],l)
        if s: print(f"  {l:<6} 年化={s['ann_net']:>+7.2f}% 基准={s['ann_bm']:>+7.2f}% Sharpe={s['sharpe']:.2f} MDD={s['mdd']:.1f}% n={s['n']}")

print("\n[5] Weekly detail (2026-04-01 to present):")
print("="*80)
best=max(ss.keys(),key=lambda k:(ss[k].get('y26') or {}).get('ex_eq',-999))
recent=all_res[best][all_res[best]['date']>='2026-04-01'].sort_values('date')
print(f"  Signal: {best} (best 2026 ex_eq)\n")
print(f"  {'Date':<14} {'Net':>7} {'Bench':>7} {'ExBm':>8} {'ExEq':>8} {'N':>4} {'IC':>7}")
print(f"  {'-'*57}")
for _,r in recent.iterrows():
    print(f"  {r['date']:<14} {r['strategy_net']:>+6.2f}% {r['benchmark']:>+6.2f}% {r['ex_bm']:>+7.2f}% {r['ex_eq']:>+7.2f}% {int(r['n_picks']):>4} {r['ic_weight']:.4f}")

print(f"\n[6] Latest picks ({panel['trade_date'].max().date()}):")
print("="*80)
latest=panel['trade_date'].max()
day=panel[panel['trade_date']==latest]
all_picks=[]
for sc,sn in ENSEMBLE_SIGNALS.items():
    proc=process_day(day,sc)
    if proc is None: continue
    hist=panel[panel['trade_date']<latest]
    rd=sorted(hist['trade_date'].unique())[-CONFIG['ic_window']:]
    ics=[comp_ic(hist[hist['trade_date']==rrd],sc) for rrd in rd]
    ics=[x for x in ics if not np.isnan(x)]
    mic=np.mean(ics) if ics else 0
    npick=max(5,int(len(proc)*CONFIG['top_pct']))
    proc['rank']=proc['signal'].rank(ascending=False)
    picks=proc[proc['rank']<=npick].copy()
    mpi=int(npick*CONFIG['sector_cap'])
    for in_,cnt in picks['industry'].value_counts().items():
        if cnt<=mpi: continue
        exc=picks[picks['industry']==in_].sort_values('signal',ascending=False)
        picks=picks.drop(exc.iloc[mpi:].index)
        rem=proc[~proc.index.isin(picks.index)].sort_values('signal',ascending=False)
        picks=pd.concat([picks,rem.head(cnt-mpi)])
    print(f"\n  [{sn}] IC(63d)={mic:.4f}")
    print(f"  {'Rk':>3} {'Code':<12} {'Name':<10} {'Ind':<10} {'Score':>7} {'fwd1':>7} {'fwd5':>7}")
    print(f"  {'-'*58}")
    for i,(_,r) in enumerate(picks.head(10).iterrows()):
        c=r['stock_code']; nm=name_map.get(c,'')[:8]
        f1=f"{float(r['correct_fwd_ret_1']):>+6.2f}%" if not np.isnan(r['correct_fwd_ret_1']) else '   NA'
        f5=f"{float(r['correct_fwd_ret_5']):>+6.2f}%" if not np.isnan(r['correct_fwd_ret_5']) else '   NA'
        print(f"  {i+1:>3} {c:<12} {nm:<10} {r.get('industry',''):<10} {r['signal']:>+7.4f} {f1:>7} {f5:>7}")
        all_picks.append({'signal':sn,'rank':i+1,'code':c,'name':name_map.get(c,''),'industry':r.get('industry',''),'score':round(float(r['signal']),4)})

with open(f"{OUT}/signals/live_signal_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",'w') as f:
    json.dump(all_picks,f,indent=2,ensure_ascii=False)

print(f"\n[7] June 22->23 return:")
print("="*80)
j22=panel[panel['trade_date']=='2026-06-22']
j23=panel[panel['trade_date']=='2026-06-23']
fwd5_last=panel[panel['correct_fwd_ret_5'].notna()]['trade_date'].max().date()
fwd1_last=panel[panel['correct_fwd_ret_1'].notna()]['trade_date'].max().date()
print(f"  June22: {len(j22)} stocks, June23: {len(j23)} stocks")
print(f"  fwd_ret_5 last: {fwd5_last}, fwd_ret_1 last: {fwd1_last}")

if len(j22)>0:
    for sc,sn in ENSEMBLE_SIGNALS.items():
        proc=process_day(j22,sc)
        if proc is None: continue
        npick=max(5,int(len(proc)*CONFIG['top_pct']))
        proc['rank']=proc['signal'].rank(ascending=False)
        picks=proc[proc['rank']<=npick].copy()
        f1m=picks['correct_fwd_ret_1'].mean()
        e1m=j22['correct_fwd_ret_1'].mean()
        f5m=picks['correct_fwd_ret_5'].mean()
        print(f"  [{sn}] 选股fwd1={float(f1m):+7.2f}% vs等权={float(e1m):+7.2f}% | fwd5={float(f5m):+7.2f}%")

# Verdicts
print(f"\n{'='*80}")
print(f"  ✅ Analysis saved to {OUT}/")
for sn,s in ss.items():
    f=s.get('full')
    if not f: continue
    if f['ex_eq']>0 and f['sharpe']>0.5:
        print(f"  [{sn}] 🟢 可谨慎实盘")
    elif f['sharpe']>0 and f['ex_eq']>-5:
        print(f"  [{sn}] 🟡 待观察 (ex_eq={f['ex_eq']:+.1f}%)")
    else:
        print(f"  [{sn}] 🔴 不能实盘 (ex_eq={f['ex_eq']:+.1f}%)")
print(f"{'='*80}")

with open(f"{OUT}/comprehensive_v3.json",'w') as f:
    json.dump({'ts':str(datetime.now()),'stats':ss,'config':CONFIG},f,indent=2,ensure_ascii=False,default=str)
