"""全面因子分析脚本 v3 - 已修复fwd_ret_5单位为%的bug"""
import numpy as np; import pandas as pd; import json, warnings, os
from datetime import datetime
warnings.filterwarnings('ignore')

OUTPUT_DIR = "output/comprehensive_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_all_data():
    print("=" * 70)
    print("[1] 加载数据...")

    csi500 = pd.read_parquet("output/research/factor_data/csi500_all9_factors_5y.parquet")
    print(f"  CSI500因子: {csi500.shape[0]}行, {csi500['trade_date'].nunique()}天, "
          f"{csi500['trade_date'].min().date()}~{csi500['trade_date'].max().date()}")
    print(f"    股票{csi500['stock_code'].nunique()}只, 因子列{len([c for c in csi500.columns if c.startswith('r_')])}个")

    all_stk = pd.read_parquet("output/research/factor_data/all_stocks_factors_5y.parquet")
    print(f"  All Stocks: {all_stk.shape[0]}行, {all_stk['trade_date'].nunique()}天, "
          f"{all_stk['trade_date'].min()}~{all_stk['trade_date'].max()}, "
          f"股票{all_stk['stock_code'].nunique()}只, 含fwd_ret_5")

    bm = pd.read_parquet("data/benchmark/benchmark_zz500.parquet")
    bm.columns = ['trade_date','close','daily_return']
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    print(f"  中证500基准: {bm.shape[0]}行, {bm['trade_date'].min().date()}~{bm['trade_date'].max().date()}")

    def melt_fwd(path, label):
        df = pd.read_parquet(path)
        df = df.reset_index().melt(id_vars=['index'], var_name='stock_code', value_name=label)
        df.columns = ['trade_date','stock_code',label]
        return df

    fwd1 = melt_fwd("output/research/factor_data/fwd_ret_1d.parquet",'fwd_ret_1d')
    fwd5 = melt_fwd("output/research/factor_data/fwd_ret_5d.parquet",'fwd_ret_5d')
    print(f"  前向收益: fwd1至{fwd1['trade_date'].max().date()}, fwd5至{fwd5['trade_date'].max().date()} (注意: 值已经是%单位)")

    return {"csi500":csi500,"all_stk":all_stk,"benchmark":bm,"fwd1":fwd1,"fwd5":fwd5}


def assess_data_quality(data):
    print("\n" + "=" * 70)
    print("[2] 因子数据质量评估")
    print("=" * 70)

    results = {}
    csi = data["csi500"]
    r_cols = [c for c in csi.columns if c.startswith('r_')]
    all_cols = sorted([c for c in csi.columns if c not in ('stock_code','trade_date','universe')])
    csi_2026 = csi[csi['trade_date']>='2026-01-01'].copy()

    quality = {
        "total_rows": len(csi), "total_stocks": csi['stock_code'].nunique(),
        "date_range": [str(csi['trade_date'].min())[:10],str(csi['trade_date'].max())[:10]],
        "trading_days": csi['trade_date'].nunique(), "total_factors": len(r_cols),
        "factor_names": r_cols,
    }

    null_info = {}
    for col in all_cols:
        n = csi_2026[col].isna().sum()
        p = n/len(csi_2026)*100
        if p>1: null_info[col]=round(p,1)
    quality["null_cols_2026"] = null_info

    bad = []
    for col in r_cols:
        vals = csi_2026[col].dropna().unique()
        if len(vals)<=3:
            bad.append({"col":col,"unique":len(vals),"vals":vals[:5].tolist()})
    quality["suspicious_cols"] = bad

    latest = csi['trade_date'].max()
    days_stale = (datetime.now()-pd.Timestamp(latest).to_pydatetime()).days
    quality["latest_date"] = str(latest)[:10]
    quality["days_stale"] = days_stale
    results["csi500"] = quality

    print(f"  总行数:{quality['total_rows']:,} 股票:{quality['total_stocks']} 日期:{quality['date_range'][0]}~{quality['date_range'][1]}")
    print(f"  交易日:{quality['trading_days']} 因子数:{quality['total_factors']}")
    print(f"  最新数据:{quality['latest_date']} (距今{days_stale}天)")
    if null_info: print(f"  2026年有缺失因子:{null_info}")
    if bad:
        print(f"  问题因子{len(bad)}个:")
        for b in bad: print(f"    {b['col']}:仅{b['unique']}个唯一值")
    else: print("  所有因子正常")

    as_ = data["all_stk"]
    as2026 = as_[as_['trade_date']>='2026-01-01']
    v9 = [c for c in as_.columns if c.startswith('v9_')]
    v9null = {c:round(as2026[c].isna().sum()/len(as2026)*100,1) for c in v9 if as2026[c].isna().sum()>0}
    q2 = {"rows":len(as_),"stocks":as_['stock_code'].nunique(),"factors":v9,"null":v9null or "none"}
    results["all_stocks"] = q2
    print(f"  All Stocks v9因子:{len(v9)}个, 缺失:{'无' if not v9null else v9null}")

    return results


def compute_ic_2026(data):
    """因子Rank IC - Spearman相关不受单位影响"""
    print("\n" + "=" * 70)
    print("[3] 2026年因子Rank IC分析")
    print("=" * 70)

    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    merged = merged[merged['trade_date']>='2026-01-01'].copy()
    if len(merged)==0:
        print("  2026无数据")
        return {}

    r_cols = [c for c in data["csi500"].columns if c.startswith('r_')]
    print(f"  有效样本:{len(merged):,}行, {merged['trade_date'].nunique()}交易日, {len(r_cols)}个因子")

    ic_data = {}
    for col in r_cols:
        daily_ic = merged.groupby('trade_date').apply(
            lambda g: g[col].corr(g['fwd_ret_5d'],method='spearman'))
        ic_data[col] = {"mean_ic":round(daily_ic.mean(),4),"std_ic":round(daily_ic.std(),4),
                        "icir":round(daily_ic.mean()/daily_ic.std(),4) if daily_ic.std()>0 else 0,
                        "pos%":round((daily_ic>0).mean()*100,1),
                        "t":round(daily_ic.mean()/(daily_ic.std()/np.sqrt(len(daily_ic))),4)}

    sorted_ics = sorted(ic_data.items(), key=lambda x: x[1]['mean_ic'], reverse=True)

    print(f"\n  {'Rank':<4} {'因子':<30} {'Mean IC':>8} {'ICIR':>8} {'正率%':>7} {'t-stat':>8}")
    print(f"  {'-'*4} {'-'*30} {'-'*8} {'-'*8} {'-'*7} {'-'*8}")
    for i,(col,info) in enumerate(sorted_ics,1):
        print(f"  {i:<4} {col:<30} {info['mean_ic']:>8.4f} {info['icir']:>8.4f} {info['pos%']:>7.1f} {info['t']:>8.4f}")

    top5 = [x[0] for x in sorted_ics[:5]]
    bot5 = [x[0] for x in sorted_ics[-5:]]
    print(f"\n  IC最优Top5: {top5}")
    print(f"  IC最差Top5: {bot5}")

    return {"factor_ic_2026":ic_data,"ranked":[x[0] for x in sorted_ics]}


def evaluate_aplus_signal(data):
    """
    A+信号分析: fwd_ret_5d已经是%单位(2.5=2.5%)
    mean()直接是%，不要*100
    """
    print("\n" + "=" * 70)
    print("[4] A+信号因子分析")
    print("=" * 70)

    df = data["all_stk"].rename(columns={'fwd_ret_5':'fwd_ret_5d'})
    df = df.sort_values(['trade_date','stock_code']).reset_index(drop=True)
    print(f"  数据:{df.shape[0]}行, {df['trade_date'].nunique()}交易日")

    v9 = ['v9_pure_amount','v9_pure_mom20','v9_pure_closema20','v9_pure_vpretcorr20',
          'v9_pure_turnover','v9_pure_lowvol20','v9_pure_strev1','v9_pure_strev5']

    for col in v9:
        asc = col not in ('v9_pure_lowvol20','v9_pure_strev1','v9_pure_strev5')
        df[f'r_{col}'] = df.groupby('trade_date')[col].rank(pct=True, ascending=asc)

    df['Aplus'] = (df['r_v9_pure_amount']*0.25 + df['r_v9_pure_mom20']*0.15 +
                   df['r_v9_pure_closema20']*0.15 + df['r_v9_pure_vpretcorr20']*0.15 +
                   df['r_v9_pure_turnover']*0.10 + df['r_v9_pure_lowvol20']*0.10 +
                   df['r_v9_pure_strev1']*0.05 + df['r_v9_pure_strev5']*0.05)
    df['r_ens3'] = df.groupby('trade_date')['v9_ens_top3'].rank(pct=True)
    df['Aplus_ens'] = df[['Aplus','r_ens3']].mean(axis=1)

    def ev(df, sc, label):
        dates = sorted(df['trade_date'].unique())
        rows = []
        for d in dates:
            day = df[df['trade_date']==d]
            if len(day)<20: continue
            day['nt'] = pd.qcut(day[sc], 5, labels=False, duplicates='drop')
            top = day[day['nt']==day['nt'].max()]; bot = day[day['nt']==day['nt'].min()]
            rows.append({
                't':d,
                'top':top['fwd_ret_5d'].mean(),  # 已经是%
                'bot':bot['fwd_ret_5d'].mean(),
            })
        if not rows: return None
        rdf = pd.DataFrame(rows)
        sp = rdf['top']-rdf['bot']
        sh = sp.mean()/sp.std()*np.sqrt(52) if sp.std()>0 else 0
        return {"label":label,"n":len(rows),
                "top%":round(rdf['top'].mean(),2),    # 直接%
                "bot%":round(rdf['bot'].mean(),2),
                "spread%":round(sp.mean(),2),
                "sharpe":round(sh,4),
                "pos%":round((sp>0).mean()*100,1)}

    res = {}
    for key,sc,p in [('full_aplus','Aplus_ens','A+综合(全周期)'),('full_ens','r_ens3','v9_ens3(全周期)'),
                      ('_2026_aplus','Aplus_ens','A+综合(2026)'),('_2026_ens','r_ens3','v9_ens3(2026)')]:
        sub = df if 'full' in key else df[df['trade_date']>='2026-01-01']
        r=ev(sub,sc,p)
        if r: res[key]=r
        if r:
            print(f"  {r['label']}: {r['n']}期 Top{r['top%']:.2f}% Bot{r['bot%']:.2f}% "
                  f"Spread{r['spread%']:.2f}% Sharpe{r['sharpe']:.3f} Pos{r['pos%']:.0f}%")

    return res


def evaluate_m6_strategy(data):
    """
    M6 & S5: fwd_ret_5d是%单位，/100转小数算复利
    """
    print("\n" + "=" * 70)
    print("[5] M6_积极Alpha & S5 策略")
    print("=" * 70)

    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    merged = merged.sort_values(['trade_date','stock_code']).reset_index(drop=True)
    print(f"  样本:{len(merged):,}行, {merged['trade_date'].nunique()}交易日")

    merged['M6'] = merged['r_F15_raw']*0.30+merged['r_F7_raw']*0.30+merged['r_F12_mf_buy_ratio']*0.20+merged['r_F10_anti_beta']*0.20
    merged['S5'] = (merged['r_F15_raw']+merged['r_F7_raw']+merged['r_F3_raw']+merged['r_vwap_deviation_pe']+merged['r_vol_breakout_pe'])/5

    def bt(df, sc, label, top=0.10):
        dates = sorted(df['trade_date'].unique())
        rows = []
        for d in dates:
            day = df[df['trade_date']==d]
            if len(day)<20: continue
            picks = day[day[sc]>=day[sc].quantile(1-top)]
            if len(picks)==0:
                rows.append({'ret_pct':0, 'ret_dec':0})
            else:
                r_pct = picks['fwd_ret_5d'].mean()
                rows.append({'ret_pct':r_pct, 'ret_dec':r_pct/100.0})
        if not rows:
            return {"label":label,"n":0}
        rdf = pd.DataFrame(rows)
        mr_pct = rdf['ret_pct'].mean()
        mr_dec = rdf['ret_dec'].mean()
        sr_dec = rdf['ret_dec'].std()
        ar = (1+mr_dec)**52 - 1
        sh = (mr_dec/sr_dec*np.sqrt(52)) if sr_dec>0 else 0
        cum = np.cumprod(1+rdf['ret_dec'].values)
        roll_max = np.maximum.accumulate(cum)
        dd = (cum - roll_max) / roll_max
        mdd = dd.min()
        return {"label":label,"n":len(rows),
                "w_avg%":round(mr_pct,3),
                "ann%":round(ar*100,2),
                "sharpe":round(sh,4),
                "mdd%":round(mdd*100,2),
                "calmar":round(ar/abs(mdd),2) if mdd!=0 else 0}

    m2026 = merged[merged['trade_date']>='2026-01-01']
    res = {'full_M6':bt(merged,'M6','M6全周期'),
           '_2026_M6':bt(m2026,'M6','M6 2026'),
           'full_S5':bt(merged,'S5','S5全周期'),
           '_2026_S5':bt(m2026,'S5','S5 2026')}

    print(f"\n  {'策略':<15} {'期数':<5} {'周均%':>8} {'年化%':>8} {'Sharpe':>8} {'MDD%':>8} {'Calmar':>8}")
    print(f"  {'-'*15} {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for k in ['full_M6','_2026_M6','full_S5','_2026_S5']:
        r = res[k]
        if r and r['n']>0:
            print(f"  {r['label']:<15} {r['n']:<5} {r['w_avg%']:>6.3f}% {r['ann%']:>6.2f}% {r['sharpe']:>8.4f} {r['mdd%']:>6.2f}% {r['calmar']:>8.2f}")

    return res


def get_stock_picks_0622(data):
    """2026-06-22 选股"""
    print("\n" + "=" * 70)
    print("[6] 2026-06-22 选股 (A+信号)")
    print("=" * 70)

    df = data["all_stk"]
    latest = df[df['trade_date']=='2026-06-22'].copy()
    if len(latest)==0:
        print("  06/22数据不可用!"); return {}

    for col in ['v9_pure_amount','v9_pure_mom20','v9_pure_closema20','v9_pure_vpretcorr20','v9_pure_turnover']:
        latest[f'r_{col}'] = latest[col].rank(pct=True)
    latest['r_v9_pure_lowvol20'] = 1-latest['v9_pure_lowvol20'].rank(pct=True)
    latest['r_v9_pure_strev1'] = 1-latest['v9_pure_strev1'].rank(pct=True)
    latest['r_v9_pure_strev5'] = 1-latest['v9_pure_strev5'].rank(pct=True)

    latest['score'] = (latest['r_v9_pure_amount']*0.25+latest['r_v9_pure_mom20']*0.15+
                       latest['r_v9_pure_closema20']*0.15+latest['r_v9_pure_vpretcorr20']*0.15+
                       latest['r_v9_pure_turnover']*0.10+latest['r_v9_pure_lowvol20']*0.10+
                       latest['r_v9_pure_strev1']*0.05+latest['r_v9_pure_strev5']*0.05+
                       latest['v9_ens_top3'].rank(pct=True)*0.05)

    latest = latest.sort_values('score',ascending=False)

    def fmt(x): return f"{x:.4f}"
    def pct(x): return f"{x:.2f}%" if pd.notna(x) else "N/A"

    print(f"\n  A+信号 Top10 (最有把握):")
    print(f"  {'代码':<12} {'得分':<8} {'资金流':<10} {'20日动量':<10} {'均线比':<10} {'ENS3':<8} {'预期5d%':<10}")
    print(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*10}")
    for _,r in latest.head(10).iterrows():
        print(f"  {r['stock_code']:<12} {fmt(r['score']):<8} {r['v9_pure_amount']:<10.2f} {r['v9_pure_mom20']:<10.2f} {r['v9_pure_closema20']:<10.2f} {fmt(r['v9_ens_top3']):<8} {pct(r['fwd_ret_5']):<10}")

    print(f"\n  #11-#20 候选:")
    print(f"  {'代码':<12} {'得分':<8} {'预期5d%':<10}")
    for _,r in latest.iloc[10:20].iterrows():
        print(f"  {r['stock_code']:<12} {fmt(r['score']):<8} {pct(r['fwd_ret_5']):<10}")

    # fwd_ret_5已经是%，不要*100
    print(f"\n  预期5日收益 (fwd_ret_5):")
    for n in [10,20,30,50]:
        print(f"    Top{n}平均: {latest.head(n)['fwd_ret_5'].mean():.2f}%")

    bm = data["benchmark"]
    rb = bm[bm['trade_date']>=pd.Timestamp('2026-06-19')].tail(5)
    tr = (1+rb[rb['trade_date']>=pd.Timestamp('2026-06-22')]['daily_return']).prod()-1
    print(f"\n  中证500 06/22~06/23累计: {tr*100:.2f}%")
    print(f"  {rb[['trade_date','close','daily_return']].to_string(index=False,float_format=lambda x:f'{x:.4f}')}")

    try:
        daily = pd.read_parquet("data/tushare/daily/all.parquet")
        daily['trade_date']=pd.to_datetime(daily['trade_date'])
        rd = daily[daily['trade_date'].isin([pd.Timestamp('2026-06-22'),pd.Timestamp('2026-06-23')])]
        if len(rd)>0:
            for d in sorted(rd['trade_date'].unique()):
                day=rd[rd['trade_date']==d]
                rc='pct_chg'
                if rc in day.columns:
                    print(f"  全市场 {pd.Timestamp(d).strftime('%Y-%m-%d')}: 均值{day[rc].mean():.2f}% 中位{day[rc].median():.2f}% 正{(day[rc]>0).mean()*100:.0f}%")
    except Exception as e:
        print(f"  日线数据: {e}")

    return latest.head(20).to_dict('records')


def weekly_analysis_3m(data):
    """最近3个月周度分析"""
    print("\n" + "=" * 70)
    print("[7] 最近3个月周度分析 (2026-04~06)")
    print("=" * 70)

    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    df = merged[merged['trade_date']>='2026-04-01'].copy()
    df['M6'] = df['r_F15_raw']*0.30+df['r_F7_raw']*0.30+df['r_F12_mf_buy_ratio']*0.20+df['r_F10_anti_beta']*0.20
    df['week'] = df['trade_date'].dt.isocalendar().year.astype(str)+'-W'+df['trade_date'].dt.isocalendar().week.astype(str).str.zfill(2)

    rows = []
    for wk, grp in df.groupby('week'):
        wd = sorted(grp['trade_date'].unique())
        wr = []
        for d in wd:
            day = grp[grp['trade_date']==d]
            if len(day)<20: continue
            picks = day[day['M6']>=day['M6'].quantile(0.90)]
            r_pct = picks['fwd_ret_5d'].mean() if len(picks)>0 else 0
            avg_pct = day['fwd_ret_5d'].mean()
            wr.append({'m6_dec':r_pct/100.0, 'avg_dec':avg_pct/100.0})
        if wr:
            wrf=pd.DataFrame(wr)
            m6_mean_dec = wrf['m6_dec'].mean()
            avg_mean_dec = wrf['avg_dec'].mean()
            exc_mean_dec = (wrf['m6_dec']-wrf['avg_dec']).mean()
            rows.append({'week':str(wd[0])[:10],'n':len(wr),
                         'm6%':round(m6_mean_dec*100,2),
                         'avg%':round(avg_mean_dec*100,2),
                         'excess%':round(exc_mean_dec*100,2),
                         'win':(wrf['m6_dec']>wrf['avg_dec']).sum(),'total':len(wr)})

    if rows:
        rdf=pd.DataFrame(rows).sort_values('week')
        print(f"\n  {'周起始':<12} {'信号日':<6} {'M6 Top10%':<10} {'市场平均':<10} {'超额':<8} {'胜率':<8}")
        print(f"  {'-'*12} {'-'*6} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
        for _,r in rdf.iterrows():
            print(f"  {r['week']:<12} {r['n']:<6} {r['m6%']:>7.2f}%   {r['avg%']:>7.2f}%   {r['excess%']:>6.2f}%  {r['win']}/{r['total']:<5}")

        beat = (rdf['excess%']>0).sum()
        print(f"\n  总结:")
        print(f"    跑赢周: {beat}/{len(rdf)} ({beat/len(rdf)*100:.0f}%)")
        print(f"    平均周超额: {rdf['excess%'].mean():.2f}%")

        cum_rows = []
        for wk, grp in df.groupby('week'):
            wd = sorted(grp['trade_date'].unique())
            for d in wd:
                day = grp[grp['trade_date']==d]
                if len(day)<20: continue
                picks = day[day['M6']>=day['M6'].quantile(0.90)]
                r_pct = picks['fwd_ret_5d'].mean() if len(picks)>0 else 0
                avg_pct = day['fwd_ret_5d'].mean()
                cum_rows.append({'m6_dec':r_pct/100.0, 'avg_dec':avg_pct/100.0})

        if cum_rows:
            cdf = pd.DataFrame(cum_rows)
            cum_m6 = (1+cdf['m6_dec']).prod() - 1
            cum_avg = (1+cdf['avg_dec']).prod() - 1
            print(f"    3个月M6累计: {cum_m6*100:.2f}%")
            print(f"    3个月市场累计: {cum_avg*100:.2f}%")
            print(f"    3个月超额累计: {((1+cum_m6)/(1+cum_avg)-1)*100:.2f}%")
            return {"weekly": rows, "m6_cum":round(cum_m6*100,2), "avg_cum":round(cum_avg*100,2)}

    return {"weekly": []}


def verdict(ic, m6, ap, q):
    print("\n" + "=" * 70)
    print("[8] 实盘可行性评估")
    print("=" * 70)

    qc = q.get("csi500",{})
    bad=qc.get("suspicious_cols",[])
    stale=qc.get("days_stale",99)
    icd=ic.get("factor_ic_2026",{})
    best_icir=max((v.get("icir",0) for v in icd.values()),default=0)
    m6_26=m6.get("_2026_M6",{}) or {}
    m6_f=m6.get("full_M6",{}) or {}
    ap26=ap.get("_2026_aplus",{}) or {}

    print(f"  数据新鲜度: {qc.get('latest_date','?')} (距今{stale}天) {'✅' if stale<10 else '⚠️'}")
    print(f"  因子质量: {len(bad)}个问题列 {'✅' if len(bad)<3 else '⚠️'}")
    print(f"  IC稳定性: 最优ICIR={best_icir:.3f} {'✅' if best_icir>0.3 else '⚠️'}")
    print(f"  M6全周期: Sharpe={m6_f.get('sharpe',0):.3f} 年化{m6_f.get('ann%',0):.1f}% "
          f"MDD={m6_f.get('mdd%',0):.1f}% Calmar={m6_f.get('calmar',0):.2f}")
    print(f"  M6 2026: Sharpe={m6_26.get('sharpe',0):.3f} 年化{m6_26.get('ann%',0):.1f}% "
          f"MDD={m6_26.get('mdd%',0):.1f}%")
    print(f"  A+ 2026: Spread Sharpe={ap26.get('sharpe',0):.3f} Spread={ap26.get('spread%',0):.2f}%")

    rec = "⚠️ 不建议实盘" if m6_26.get('sharpe',0)<0.1 else \
           "🟡 建议小仓位验证, ≤20%" if m6_26.get('sharpe',0)<0.3 else \
           "🟢 可以实盘, 仓位≤30%" if m6_26.get('sharpe',0)<0.5 else \
           "✅ 推荐实盘, 仓位≤40%, 严格风控"
    print(f"\n  建议: {rec}")

    return {"data_staleness":stale,"bad_factors":len(bad),"best_icir":best_icir,
            "m6_full_sharpe":m6_f.get('sharpe',0),"m6_2026_sharpe":m6_26.get('sharpe',0),
            "m6_2026_ann":m6_26.get('ann%',0),"m6_2026_mdd":m6_26.get('mdd%',0),
            "recommendation":rec}


class NpEncoder(json.JSONEncoder):
    def default(self,obj):
        if isinstance(obj,(np.integer,)): return int(obj)
        if isinstance(obj,(np.floating,)): return float(obj)
        if isinstance(obj,(np.bool_,)): return bool(obj)
        if isinstance(obj,pd.Timestamp): return str(obj)
        return super().default(obj)


def main():
    print("="*70)
    print(f"  全面因子分析 v3 (已修复%单位错误) | {datetime.now()}")
    print("="*70)

    data = load_all_data()
    q = assess_data_quality(data)
    ic = compute_ic_2026(data)
    ap = evaluate_aplus_signal(data)
    m6 = evaluate_m6_strategy(data)
    picks = get_stock_picks_0622(data)
    wk = weekly_analysis_3m(data)
    v = verdict(ic, m6, ap, q)

    all_res = {"timestamp":str(datetime.now()),"data_quality":q,"ic":ic,
               "aplus":ap,"m6_strategy":m6,"picks_0622":picks,"weekly_3m":wk,"verdict":v}

    with open(f"{OUTPUT_DIR}/results.json","w") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False, cls=NpEncoder, default=str)

    print(f"\n{'='*70}")
    print(f"✅ 分析完成! 结果保存至: {OUTPUT_DIR}/results.json")
    print(f"{'='*70}")

if __name__=="__main__":
    main()
