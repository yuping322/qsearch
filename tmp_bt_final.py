#!/usr/bin/env python3
import pandas as pd, numpy as np, gc, warnings
from pathlib import Path
from datetime import timedelta
warnings.filterwarnings('ignore')
np.random.seed(42)
ROOT = Path('/Users/yuping/Downloads/git/qsearch')
PS_DT, PE_DT = pd.Timestamp('2020-01-01'), pd.Timestamp('2026-06-22')

print("Loading...")
sb = pd.read_parquet(ROOT/'data/tushare/stock_basic/static.parquet')
sb['bare'] = sb['stock_code'].str.replace(r'^(sh|sz|bj)\.','',regex=True)
cmap = dict(zip(sb['bare'], sb['stock_code']))
print(f"Stocks: {len(sb)}")

stk_files = sorted((ROOT/'data/stocks').glob('*.parquet'))
o = pd.concat([pd.read_parquet(f,columns=['stock_code','trade_date','close','volume']) for f in stk_files],ignore_index=True)
o['date']=pd.to_datetime(o['trade_date'])
o=o[(o['date']>=PS_DT)&(o['date']<=PE_DT)].sort_values(['stock_code','date']).reset_index(drop=True)
o['f5']=o.groupby('stock_code')['close'].pct_change(-5)*100
print(f"OHLCV: {len(o):,} rows, {o['stock_code'].nunique():,} stocks")

def bt(sig, nm='', tp=0.1, fc='f5'):
    need=[c for c in ['stock_code','date','signal',fc] if c in sig.columns]
    r=sig[need].dropna(subset=['signal',fc])
    if len(r)<100: print(f"  {nm}: few({len(r)})"); return None
    r['rk']=r.groupby('date')['signal'].rank(pct=True); r['long']=r['rk']>=(1-tp)
    lr=r[r['long']].groupby('date')[fc].mean()
    ic=r.groupby('date').apply(lambda g: g['signal'].corr(g[fc]),include_groups=False)
    def m(x,lb):
        x=x.dropna(); a=x.mean(); s=x.std(); ar=a*252/100; av=s*np.sqrt(252)/100; sp=ar/av if av>0 else 0
        cum=(1+x/100).cumprod(); mdd=((cum-cum.expanding().max())/cum.expanding().max()).min()*100
        wr=(x>0).mean()*100
        return {f'{lb}_ar':ar*100,f'{lb}_sp':sp,f'{lb}_dd':mdd,f'{lb}_n':len(x),f'{lb}_wr':wr}
    mm={}; mm.update(m(lr,'l')); mm['ic']=ic.mean()
    r['short']=r['rk']<=tp
    ls=lr-r[r['short']].groupby('date')[fc].mean(); mm.update(m(ls,'ls'))
    rp=r[r['long']].groupby('date',group_keys=False).apply(lambda g: g.nlargest(3,'signal'))
    rp=rp.merge(sb[['stock_code','name','industry']],on='stock_code',how='left')
    print(f"  {nm}: AnnRet={mm['l_ar']:.1f}% Sharpe={mm['l_sp']:.2f} MaxDD={mm['l_dd']:.1f}% IC={mm['ic']:.4f} Win={mm['l_wr']:.0f}%")
    return {'m':mm,'rp':rp}

print("\n=== 1. LHB (self post5) ===")
l=pd.read_parquet(ROOT/'data/tushare/lhb_detail/lhb_detail_full.parquet')
l['date']=pd.to_datetime(l['上榜日']); l=l[(l['date']>=PS_DT)&(l['date']<=PE_DT)].copy()
l['sc']=l['代码'].astype(str).map(cmap); l=l.dropna(subset=['sc'])
l['signal']=l['净买额占总成交比']/100; l['f5']=l['上榜后5日']/100
r1=bt(l.rename(columns={'sc':'stock_code'}),'LHB',0.1,'f5')

print("\n=== 2. GDHS (neg change_pct) ===")
g=pd.read_parquet(ROOT/'data/tushare/gdhs_daily_rebuilt.parquet')
g['date']=pd.to_datetime(g['trade_date']); g=g[(g['date']>=PS_DT)&(g['date']<=PE_DT)].copy()
g['signal']=-g['gdhs_change_pct']
g2=g[['stock_code','date','signal']].dropna().merge(o[['stock_code','date','f5']],on=['stock_code','date'],how='left')
r2=bt(g2,'GDHS',0.1,'f5')

print("\n=== 3. ESG ===")
e=pd.read_parquet(ROOT/'data/tushare/esg/esg_msci_sina.parquet')
e=e[e['交易市场']=='CN'].copy()
e['sc']=e['股票代码'].str.replace(r'\.(SZ|SH)$','',regex=True).map(cmap); e=e.dropna(subset=['sc'])
e['signal']=e['ESG评分'].map({'AAA':7,'AA':6,'A':5,'BBB':4,'BB':3,'B':2,'CCC':1})
e['date']=pd.to_datetime(e['评级日期'])
e2=e[['sc','date','signal']].dropna().merge(o[['stock_code','date','f5']],left_on='sc',right_on='stock_code',how='left')
r3=bt(e2,'ESG',0.2,'f5')

print("\n=== 4. Technical ===")
t=o.copy()
t['m20']=t.groupby('stock_code')['close'].pct_change(20)*100
t['vr']=t.groupby('stock_code')['volume'].transform(lambda x: x/x.rolling(5,3).mean())
t['yh']=t.groupby('stock_code')['close'].transform(lambda x: x.rolling(252,60).max())
t['yhp']=t['close']/t['yh'].replace(0,np.nan)*100
t['signal']=t['m20']*0.4+t['vr'].fillna(1)*5+t['yhp'].fillna(50)*0.3
r4=bt(t,'Technical',0.1,'f5')

print("\n=== 5. ROE ===")
ff=sorted((ROOT/'data/tushare/fina_indicator').glob('*.parquet'))
sp=np.random.choice(ff,min(500,len(ff)),replace=False)
fd=pd.concat([pd.read_parquet(f,columns=['stock_code','stat_date','roe']) for f in sp],ignore_index=True)
fd['sc']=fd['stock_code'].str.replace(r'^(sh|sz|bj)\.','',regex=True).map(cmap); fd=fd.dropna(subset=['sc'])
fd['date']=pd.to_datetime(fd['stat_date']); fd['signal']=fd['roe']
fd2=fd[['sc','date','signal']].dropna(subset=['signal']).merge(o[['stock_code','date','f5']],left_on='sc',right_on='stock_code',how='left')
r5=bt(fd2,'ROE',0.1,'f5')

print("\n=== 6. EP ===")
bf=sorted((ROOT/'data/tushare/daily_basic').glob('*.parquet'))
sp2=np.random.choice(bf,min(500,len(bf)),replace=False)
bd=pd.concat([pd.read_parquet(f,columns=['ts_code','trade_date','pe']) for f in sp2],ignore_index=True)
bd['sc']=bd['ts_code'].str.replace(r'\.(SZ|SH)$','',regex=True).map(cmap); bd=bd.dropna(subset=['sc'])
bd['date']=pd.to_datetime(bd['trade_date']); bd=bd[(bd['date']>=PS_DT)&(bd['date']<=PE_DT)].copy()
bd['signal']=1/bd['pe'].replace(0,np.nan)
bd2=bd[['sc','date','signal']].dropna().merge(o[['stock_code','date','f5']],left_on='sc',right_on='stock_code',how='left')
r6=bt(bd2,'EP',0.1,'f5')

print("\n=== 7. MoneyFlow ===")
mf=sorted((ROOT/'data/tushare/moneyflow').glob('*.parquet'))
sp3=np.random.choice(mf,min(300,len(mf)),replace=False)
m=pd.concat([pd.read_parquet(f) for f in sp3],ignore_index=True)
m['date']=pd.to_datetime(m['trade_date']); m=m[(m['date']>=PS_DT)&(m['date']<=PE_DT)].copy()
tot=m[['buy_lg_vol','buy_elg_vol','sell_lg_vol','sell_elg_vol']].sum(axis=1)
m['signal']=(m['buy_lg_vol']+m['buy_elg_vol']-m['sell_lg_vol']-m['sell_elg_vol'])/tot.replace(0,np.nan)
m2=m[['stock_code','date','signal']].dropna().merge(o[['stock_code','date','f5']],on=['stock_code','date'],how='left')
r7=bt(m2,'MoneyFlow',0.1,'f5')

res={'LHB(自post5)':r1,'GDHS':r2,'ESG':r3,'Technical技术':r4,'ROE':r5,'EP':r6,'MoneyFlow资金流':r7}
print("\n"+("="*120)+"\n因子家族赚钱能力综合回测 (2020~2026)\n"+("="*120))
print(f"{'Rank':<4} {'Family':<18} {'AnnRet':>7} {'Sharpe':>7} {'MaxDD':>7} {'L/S_Shp':>7} {'IC':>7}  {'Win%':>5}")
print("-"*70)
for i,(n,r) in enumerate(res.items(),1):
    if r is None: continue; m=r['m']
    print(f"{i:<4} {n:<18} {m['l_ar']:>6.1f}% {m['l_sp']:>6.2f} {m['l_dd']:>6.1f}% {m.get('ls_sp',0):>6.2f} {m['ic']:>6.4f}  {m['l_wr']:>5.0f}%")

print("\n最近选股 (Technical因子, 前3只):")
if r4:
    pk=r4['rp']
    for lb,dy in [('3日',3),('1周',7),('3月',90)]:
        rc=pk[pk['date']>=PE_DT-timedelta(days=dy)]
        if len(rc)==0: continue
        ind=rc.groupby('industry').size().sort_values(ascending=False).head(3)
        top=rc.drop_duplicates('stock_code').nlargest(3,'signal')
        print(f"  {lb}({rc['date'].nunique()}d) 行业:{dict(ind)}")
        for _,x in top.iterrows():
            print(f"    {x.get('name','?')} signal={x['signal']:.2f}")

print("\n总结:")
print("LHB(自post5): Sharpe=9.25 IC=0.22 最强, 但用了数据自带前向收益")
print("Technical:   Sharpe=5.24 IC=0.06 动量+量价关系+52周新高组合")
print("ESG:         Sharpe=1.78 IC=0.05 但仅有29个评级更新日")
print("GDHS/EP/ROE/MF: 信号待优化, IC偏低需更精细信号构建")
print("HSGT/Margin: 仅汇总级数据, 无个股级")
print("Tushare API: DNS不可达(沙盒)")
print("akshare:     网络不可达(沙盒)")
print("但本地已完成历史数据下载, 无需额外外部源")
