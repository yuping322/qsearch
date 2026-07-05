"""全面因子分析脚本 v4 - 修复所有方法论问题"""
import numpy as np; import pandas as pd; import json, warnings, os
from datetime import datetime
from scipy import stats as sp_stats
warnings.filterwarnings('ignore')

OUTPUT_DIR = "output/comprehensive_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_all_data():
    print("="*70)
    print("[1] 加载数据...")

    csi500 = pd.read_parquet("output/research/factor_data/csi500_all9_factors_5y.parquet")
    print(f"  CSI500因子: {csi500.shape[0]}行, {csi500['trade_date'].nunique()}天, "
          f"{csi500['trade_date'].min().date()}~{csi500['trade_date'].max().date()}")
    r_cols = [c for c in csi500.columns if c.startswith('r_')]
    print(f"    股票{csi500['stock_code'].nunique()}只, 因子{len(r_cols)}个")

    all_stk = pd.read_parquet("output/research/factor_data/all_stocks_factors_5y.parquet")
    print(f"  All Stocks(v9): {all_stk.shape[0]}行, {all_stk['trade_date'].nunique()}天, "
          f"{all_stk['trade_date'].min()}~{all_stk['trade_date'].max()}")

    bm = pd.read_parquet("data/benchmark/benchmark_zz500.parquet")
    bm.columns = ['trade_date','close','daily_return']
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    print(f"  CSI500基准: {bm.shape[0]}行, {bm['trade_date'].min().date()}~{bm['trade_date'].max().date()}")

    def melt_fwd(path, label):
        df = pd.read_parquet(path)
        df = df.reset_index().melt(id_vars=['index'], var_name='stock_code', value_name=label)
        df.columns = ['trade_date','stock_code',label]
        return df

    fwd5 = melt_fwd("output/research/factor_data/fwd_ret_5d.parquet",'fwd_ret_5d')
    fwd1 = melt_fwd("output/research/factor_data/fwd_ret_1d.parquet",'fwd_ret_1d')
    print(f"  fwd_ret_5d: {len(fwd5)}行, {fwd5['trade_date'].nunique()}个交易日, 至{fwd5['trade_date'].max().date()}")
    print(f"  fwd_ret_1d: {len(fwd1)}行, {fwd1['trade_date'].nunique()}个交易日, 至{fwd1['trade_date'].max().date()}")

    return {"csi500":csi500,"all_stk":all_stk,"benchmark":bm,"fwd5":fwd5,"fwd1":fwd1,"r_cols":r_cols}


def assess_data_quality(data):
    print("\n"+"="*70)
    print("[2] 因子数据质量评估")
    print("="*70)

    csi = data["csi500"]
    r_cols = data["r_cols"]
    csi_2026 = csi[csi['trade_date']>='2026-01-01'].copy()

    quality = {
        "total_rows": len(csi), "total_stocks": csi['stock_code'].nunique(),
        "date_range": [str(csi['trade_date'].min())[:10],str(csi['trade_date'].max())[:10]],
        "trading_days": csi['trade_date'].nunique(), "total_factors": len(r_cols),
    }

    all_cols = sorted([c for c in csi.columns if c not in ('stock_code','trade_date','universe')])
    null_info = {}
    for col in all_cols:
        n = csi_2026[col].isna().sum()
        p = n/len(csi_2026)*100
        if p>1: null_info[col]=round(p,1)
    quality["null_cols_2026"] = null_info or "none"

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

    print(f"  总行数:{quality['total_rows']:,} 股票:{quality['total_stocks']} 日期:{quality['date_range'][0]}~{quality['date_range'][1]}")
    print(f"  交易日:{quality['trading_days']} 因子数:{quality['total_factors']}")
    print(f"  最新数据:{quality['latest_date']} (距今{days_stale}天)")
    if bad:
        print(f"  问题因子{len(bad)}个:")
        for b in bad: print(f"    {b['col']}:仅{b['unique']}个唯一值")
    else: print("  所有因子正常")

    as_ = data["all_stk"]
    as2026 = as_[as_['trade_date']>='2026-01-01']
    v9 = [c for c in as_.columns if c.startswith('v9_')]
    v9null = {c:round(as2026[c].isna().sum()/len(as2026)*100,1) for c in v9 if as2026[c].isna().sum()>0}
    quality["all_stocks"] = {"rows":len(as_),"stocks":as_['stock_code'].nunique(),"factors":v9,"null":v9null or "none"}
    print(f"  All Stocks v9因子:{len(v9)}个, 缺失:{'无' if not v9null else v9null}")

    return quality


def compute_ic_2026(data):
    """所有因子2026年Rank IC分析 + Bonferroni校正"""
    print("\n"+"="*70)
    print("[3] 所有因子2026年Rank IC分析 (Bonferroni校正)")
    print("="*70)

    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    merged = merged[merged['trade_date']>='2026-01-01'].copy()
    r_cols = data["r_cols"]

    print(f"  样本:{len(merged):,}行, {merged['trade_date'].nunique()}交易日, 因子数:{len(r_cols)}")
    print(f"  注意: fwd_ret_5d是%单位, Rank IC不受量纲影响")

    ic_data = {}
    for col in r_cols:
        daily_ic = merged.groupby('trade_date').apply(
            lambda g: g[col].corr(g['fwd_ret_5d'],method='spearman'))
        n_obs = len(daily_ic)
        mean_ic = daily_ic.mean()
        std_ic = daily_ic.std()
        se = std_ic/np.sqrt(n_obs) if n_obs>1 else 0
        t_stat = mean_ic/se if se>0 else 0
        ic_data[col] = {
            "mean_ic":round(mean_ic,4),"std_ic":round(std_ic,4),
            "icir":round(mean_ic/std_ic,4) if std_ic>0 else 0,
            "pos%":round((daily_ic>0).mean()*100,1),
            "t":round(t_stat,4),"n":n_obs
        }

    n_factors = len(r_cols)
    alpha_bonf = 0.05 / n_factors
    t_crit = sp_stats.t.ppf(1-alpha_bonf/2, max(20, n_factors-1))
    print(f"\n  Bonferroni校正: α_名义=0.05, n_factors={n_factors}, α_校正={alpha_bonf:.6f}, t_临界≈{t_crit:.3f}")

    sorted_ics = sorted(ic_data.items(), key=lambda x: abs(x[1]['t']), reverse=True)
    sig_factors = {k:v for k,v in ic_data.items() if abs(v['t'])>t_crit}

    print(f"\n  {'Rank':<4} {'因子':<30} {'Mean IC':>8} {'ICIR':>8} {'正率%':>7} {'t-stat':>8} {'sig?':>5}")
    print(f"  {'-'*4} {'-'*30} {'-'*8} {'-'*8} {'-'*7} {'-'*8} {'-'*5}")
    for i,(col,info) in enumerate(sorted_ics,1):
        sig = '***' if abs(info['t'])>t_crit else ('**' if abs(info['t'])>sp_stats.t.ppf(1-0.05/2,info['n']-1) else '')
        print(f"  {i:<4} {col:<30} {info['mean_ic']:>8.4f} {info['icir']:>8.4f} {info['pos%']:>7.1f} {info['t']:>8.4f} {sig:>5}")

    print(f"\n  经Bonferroni校正后显著因子({len(sig_factors)}个):")
    if sig_factors:
        for k,v in sorted(sig_factors.items(), key=lambda x: abs(x[1]['t']), reverse=True):
            print(f"    {k}: t={v['t']:.3f}, mean_IC={v['mean_ic']:.4f}")
    else:
        print(f"    无因子通过Bonferroni校正(t_临界={t_crit:.3f})")
        top_abs = sorted(ic_data.items(), key=lambda x: abs(x[1]['t']), reverse=True)[:5]
        print(f"    最接近的前5(按|t|排序):")
        for k,v in top_abs:
            print(f"      {k}: t={v['t']:.3f} (需要>{t_crit:.3f})")

    return {"factor_ic_2026_ranked":sorted_ics,"significant":list(sig_factors.keys()),
            "t_critical":round(t_crit,4),"alpha_bonferroni":round(alpha_bonf,6)}


def compute_full_ic(data):
    """全周期IC分析"""
    print("\n"+"="*70)
    print("[3b] 全周期因子Rank IC分析")
    print("="*70)

    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    r_cols = data["r_cols"]

    ic_data = {}
    for col in r_cols:
        daily_ic = merged.groupby('trade_date').apply(
            lambda g: g[col].corr(g['fwd_ret_5d'],method='spearman'))
        n_obs = len(daily_ic)
        mean_ic = daily_ic.mean()
        std_ic = daily_ic.std()
        se = std_ic/np.sqrt(n_obs) if n_obs>1 else 0
        t_stat = mean_ic/se if se>0 else 0
        ic_data[col] = {
            "mean_ic":round(mean_ic,4),"std_ic":round(std_ic,4),
            "icir":round(mean_ic/std_ic,4) if std_ic>0 else 0,
            "t":round(t_stat,4),"n":n_obs
        }

    sorted_ics = sorted(ic_data.items(), key=lambda x: abs(x[1]['t']), reverse=True)

    print(f"\n  {'Rank':<4} {'因子':<30} {'Mean IC':>8} {'ICIR':>8} {'t-stat':>8}")
    print(f"  {'-'*4} {'-'*30} {'-'*8} {'-'*8} {'-'*8}")
    for i,(col,info) in enumerate(sorted_ics,1):
        print(f"  {i:<4} {col:<30} {info['mean_ic']:>8.4f} {info['icir']:>8.4f} {info['t']:>8.4f}")

    return {"factor_ic_full":sorted_ics}


def _non_overlapping_backtest_single_factor(data, factor_col, top_pct=0.10):
    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    merged = merged.sort_values(['trade_date','stock_code']).reset_index(drop=True)
    dates = sorted(merged['trade_date'].unique())
    rebal_dates = dates[::5]
    rows=[]
    for d in rebal_dates:
        day = merged[merged['trade_date']==d]
        if len(day)<30: continue
        if factor_col not in day.columns: continue
        threshold = day[factor_col].quantile(1-top_pct)
        picks = day[day[factor_col]>=threshold]
        if len(picks)==0: continue
        r_pct = picks['fwd_ret_5d'].mean()
        avg_pct = day['fwd_ret_5d'].mean()
        rows.append({'date':d,'strategy_pct':r_pct,'avg_pct':avg_pct,'spread_pct':r_pct-avg_pct,'n':len(picks)})
    if not rows: return {"label":factor_col,"error":"no data","n":0}
    rdf=pd.DataFrame(rows)
    mr_dec = rdf['strategy_pct'].mean()/100.0
    sr_dec = rdf['strategy_pct'].std()/100.0
    ann = (1+mr_dec)**52-1
    sh = mr_dec/sr_dec*np.sqrt(52) if sr_dec>0 else 0
    cum = np.cumprod(1+rdf['strategy_pct']/100.0)
    roll_max = np.maximum.accumulate(cum)
    dd = (cum-roll_max)/roll_max
    mdd = dd.min()
    avg_dec = rdf['avg_pct'].mean()/100.0
    ann_avg = (1+avg_dec)**52-1
    wr = (rdf['spread_pct']>0).mean()*100
    return {"label":factor_col,"n":len(rdf),
            "ann%":round(ann*100,2),"ann_avg%":round(ann_avg*100,2),
            "sharpe":round(sh,4),"mdd%":round(mdd*100,2),
            "calmar":round(ann/abs(mdd),2) if mdd!=0 else 0,
            "win_rate%":round(wr,1)}


def backtest_all_factors_non_overlapping(data):
    print("\n"+"="*70)
    print("[4] 所有因子非重叠回测 (每5日rebalance)")
    print("="*70)

    r_cols = data["r_cols"]
    results = {}
    for col in r_cols:
        r = _non_overlapping_backtest_single_factor(data, col)
        results[col] = r

    sorted_res = sorted(results.items(), key=lambda x: x[1].get('ann%',0) if x[1].get('n',0)>0 else -999, reverse=True)

    print(f"\n  {'Rank':<4} {'因子':<30} {'期数':<5} {'年化%':>7} {'基准%':>7} {'Sharpe':>8} {'MDD%':>7} {'胜率%':>6}")
    print(f"  {'-'*4} {'-'*30} {'-'*5} {'-'*7} {'-'*7} {'-'*8} {'-'*7} {'-'*6}")
    for i,(col,info) in enumerate(sorted_res,1):
        n=info.get('n',0)
        if n>0:
            print(f"  {i:<4} {col:<30} {n:<5} {info['ann%']:>6.1f}% {info['ann_avg%']:>6.1f}% {info['sharpe']:>8.4f} {info['mdd%']:>6.1f}% {info['win_rate%']:>5.1f}%")

    print(f"\n  --- 2026年子集 ---")
    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    merged_26 = merged[merged['trade_date']>='2026-01-01']
    dates_26 = sorted(merged_26['trade_date'].unique())
    rebal_dates_26 = dates_26[::5]

    res26={}
    for col in r_cols:
        rows=[]
        for d in rebal_dates_26:
            day=merged_26[merged_26['trade_date']==d]
            if len(day)<30 or col not in day.columns: continue
            threshold=day[col].quantile(0.90)
            picks=day[day[col]>=threshold]
            if len(picks)==0: continue
            rows.append({'r%':picks['fwd_ret_5d'].mean()})
        if len(rows)<3: continue
        rdf=pd.DataFrame(rows)
        mr=rdf['r%'].mean()/100.0
        sr=rdf['r%'].std()/100.0
        ann=(1+mr)**52-1
        sh=mr/sr*np.sqrt(52) if sr>0 else 0
        res26[col]={"n":len(rows),"ann%":round(ann*100,2),"sharpe":round(sh,4)}
    s26=sorted(res26.items(), key=lambda x: x[1]['ann%'], reverse=True)
    print(f"  {'Rank':<4} {'因子':<30} {'期数':<5} {'年化%':>7} {'Sharpe':>8}")
    for i,(col,info) in enumerate(s26,1):
        print(f"  {i:<4} {col:<30} {info['n']:<5} {info['ann%']:>6.1f}% {info['sharpe']:>8.4f}")

    return {"full":sorted_res,"2026":s26}


def backtest_composite_non_overlapping(data, weights_dict, label, top_pct=0.10, cost_rate=0.003):
    print(f"\n  --- {label} 非重叠回测 ---")
    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    merged = merged.sort_values(['trade_date','stock_code']).reset_index(drop=True)

    merged['score']=0.0
    for f,w in weights_dict.items():
        if f in merged.columns:
            merged['score'] += merged[f]*w

    bm = data["benchmark"]
    bm = bm.sort_values('trade_date')
    bm_dates = bm['trade_date'].values
    bm_rets = bm['daily_return'].values

    def get_bm_5d(t):
        idx = np.searchsorted(bm_dates, np.datetime64(t))
        if idx>=len(bm_dates)-5: return None
        return np.prod(1+bm_rets[idx:idx+5])-1

    dates = sorted(merged['trade_date'].unique())
    rebal_dates = dates[::5]

    rows=[]
    for d in rebal_dates:
        day = merged[merged['trade_date']==d]
        if len(day)<30: continue
        threshold = day['score'].quantile(1-top_pct)
        picks = day[day['score']>=threshold]
        if len(picks)==0: continue
        r_pct = picks['fwd_ret_5d'].mean()
        r_net = r_pct - cost_rate*100
        bm_5d = get_bm_5d(d)
        if bm_5d is None: continue
        avg_pct = day['fwd_ret_5d'].mean()
        rows.append({
            'date':d,'gross_pct':r_pct,'net_pct':r_net,
            'bm_pct':bm_5d*100,'avg_pct':avg_pct,
            'excess_vs_avg':r_net-avg_pct,'excess_vs_bm':r_net-bm_5d*100,
            'n':len(picks)
        })

    if not rows: return {"label":label,"error":"no data"}
    rdf=pd.DataFrame(rows)

    def calc_stats(sub, period_label):
        if len(sub)<3: return None
        gross_dec=sub['gross_pct'].mean()/100.0
        gross_sd=sub['gross_pct'].std()/100.0
        net_dec=sub['net_pct'].mean()/100.0
        net_sd=sub['net_pct'].std()/100.0
        bm_dec=sub['bm_pct'].mean()/100.0
        ann_gross=(1+gross_dec)**52-1
        ann_net=(1+net_dec)**52-1
        ann_bm=(1+bm_dec)**52-1
        sh_gross=gross_dec/gross_sd*np.sqrt(52) if gross_sd>0 else 0
        sh_net=net_dec/net_sd*np.sqrt(52) if net_sd>0 else 0
        cum_net=np.cumprod(1+sub['net_pct']/100.0)
        roll_max=np.maximum.accumulate(cum_net)
        dd=(cum_net-roll_max)/roll_max
        mdd=dd.min()
        wr_net=(sub['net_pct']>sub['bm_pct']).mean()*100
        return {
            "period":period_label,"n":len(sub),
            "gross_ann%":round(ann_gross*100,2),"net_ann%":round(ann_net*100,2),
            "bm_ann%":round(ann_bm*100,2),"excess_ann%":round((ann_net-ann_bm)*100,2),
            "gross_sharpe":round(sh_gross,4),"net_sharpe":round(sh_net,4),
            "mdd%":round(mdd*100,2),
            "win_vs_bm%":round(wr_net,1),
        }

    stats_full = calc_stats(rdf, "全周期")
    if not stats_full: return {"label":label,"error":"no stats"}

    result = {"full":stats_full}

    rdf26 = rdf[rdf['date']>='2026-01-01']
    rdf3m = rdf[rdf['date']>='2026-04-01']

    print(f"  样本日:{stats_full['n']}期(非重叠)")
    print(f"  毛利年化:{stats_full['gross_ann%']}% | 净利年化:{stats_full['net_ann%']}%")
    print(f"  CSI500基准年化:{stats_full['bm_ann%']}% | 超额年化:{stats_full['excess_ann%']}%")
    print(f"  毛利Sharpe:{stats_full['gross_sharpe']} | 净利Sharpe:{stats_full['net_sharpe']}")
    print(f"  MDD:{stats_full['mdd%']}% | 胜率vs基准:{stats_full['win_vs_bm%']}%")

    if len(rdf26)>=3:
        s=calc_stats(rdf26,"2026年")
        if s: result["2026"]=s
        print(f"  2026: 年化{s['net_ann%']}% Sharpe:{s['net_sharpe']} MDD:{s['mdd%']}% 超额:{s['excess_ann%']}%")
    if len(rdf3m)>=3:
        s=calc_stats(rdf3m,"近3月")
        if s: result["近3月"]=s
        print(f"  近3月: 年化{s['net_ann%']}% Sharpe:{s['net_sharpe']} MDD:{s['mdd%']}% 超额:{s['excess_ann%']}%")
    return result


def evaluate_composite_strategies(data):
    print("\n"+"="*70)
    print("[5] M6 & S5 复合策略评估(非重叠回测)")
    print("="*70)

    w_m6 = {"r_F15_raw":0.30,"r_F7_raw":0.30,"r_F12_mf_buy_ratio":0.20,"r_F10_anti_beta":0.20}
    m6 = backtest_composite_non_overlapping(data, w_m6, "M6", top_pct=0.10, cost_rate=0.003)

    w_s5 = {"r_F15_raw":0.20,"r_F7_raw":0.20,"r_F3_raw":0.20,"r_vwap_deviation_pe":0.20,"r_vol_breakout_pe":0.20}
    s5 = backtest_composite_non_overlapping(data, w_s5, "S5", top_pct=0.10, cost_rate=0.003)

    return {"M6":m6,"S5":s5}


def evaluate_aplus(data):
    print("\n"+"="*70)
    print("[6] A+信号分析")
    print("="*70)

    df = data["all_stk"].rename(columns={'fwd_ret_5':'fwd_ret_5d'})
    df = df[df['fwd_ret_5d'].notna()].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(['trade_date','stock_code']).reset_index(drop=True)
    print(f"  有效数据:{df.shape[0]}行, {df['trade_date'].nunique()}交易日, 至{df['trade_date'].max().date()}")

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

    def eval_quintile(sub, label):
        dates=sorted(sub['trade_date'].unique())
        rows=[]
        for d in dates:
            day=sub[sub['trade_date']==d]
            if len(day)<20: continue
            day['nt']=pd.qcut(day['Aplus_ens'],5,labels=False,duplicates='drop')
            qtop=day[day['nt']==day['nt'].max()]; qbot=day[day['nt']==day['nt'].min()]
            rows.append({'top%':qtop['fwd_ret_5d'].mean(),'bot%':qbot['fwd_ret_5d'].mean()})
        if not rows: return None
        rdf=pd.DataFrame(rows)
        sp=rdf['top%']-rdf['bot%']
        sh=sp.mean()/sp.std()*np.sqrt(52) if sp.std()>0 else 0
        return {"label":label,"n":len(rows),
                "top%":round(rdf['top%'].mean(),2),"bot%":round(rdf['bot%'].mean(),2),
                "spread%":round(sp.mean(),2),"sharpe":round(sh,4),
                "pos%":round((sp>0).mean()*100,1)}

    full=eval_quintile(df,"A+综合(全周期)")
    df26=df[df['trade_date']>='2026-01-01']
    y26=eval_quintile(df26,"A+综合(2026)")

    for r in [full,y26]:
        if r: print(f"  {r['label']}: {r['n']}期 Top{r['top%']:.2f}% Bot{r['bot%']:.2f}% "
                    f"Spread{r['spread%']:.2f}% Sharpe{r['sharpe']:.3f} Pos{r['pos%']:.0f}%")

    return {"full":full,"2026":y26}


def stock_picks_latest(data):
    print("\n"+"="*70)
    print("[7] 最新选股分析")
    print("="*70)

    df = data["all_stk"]
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df_clean = df[df['trade_date']>='2026-06-15'].copy()

    for col in ['v9_pure_amount','v9_pure_mom20','v9_pure_closema20','v9_pure_vpretcorr20','v9_pure_turnover']:
        df_clean[f'r_{col}'] = df_clean.groupby('trade_date')[col].rank(pct=True)
    df_clean['r_v9_pure_lowvol20'] = 1-df_clean.groupby('trade_date')['v9_pure_lowvol20'].rank(pct=True)
    df_clean['r_v9_pure_strev1'] = 1-df_clean.groupby('trade_date')['v9_pure_strev1'].rank(pct=True)
    df_clean['r_v9_pure_strev5'] = 1-df_clean.groupby('trade_date')['v9_pure_strev5'].rank(pct=True)

    df_clean['score'] = (df_clean['r_v9_pure_amount']*0.25+df_clean['r_v9_pure_mom20']*0.15+
                         df_clean['r_v9_pure_closema20']*0.15+df_clean['r_v9_pure_vpretcorr20']*0.15+
                         df_clean['r_v9_pure_turnover']*0.10+df_clean['r_v9_pure_lowvol20']*0.10+
                         df_clean['r_v9_pure_strev1']*0.05+df_clean['r_v9_pure_strev5']*0.05+
                         df_clean.groupby('trade_date')['v9_ens_top3'].rank(pct=True)*0.05)

    latest_dates = sorted(df_clean['trade_date'].unique())
    print(f"  最近可用交易日: {latest_dates}")

    target_date = latest_dates[-1]
    latest = df_clean[df_clean['trade_date']==target_date].sort_values('score',ascending=False)
    print(f"  目标日期: {target_date}")
    print(f"  候选:{len(latest)}只股票")

    print(f"\n  Top20 选股 (A+信号):")
    print(f"  {'代码':<12} {'得分':<8} {'资金流':<10} {'20日动量':<10} {'均线比':<10} {'低波动':<10} {'反转发':<10}")
    print(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for _,r in latest.head(20).iterrows():
        print(f"  {r['stock_code']:<12} {r['score']:<8.4f} {r['v9_pure_amount']:<10.2f} "
              f"{r['v9_pure_mom20']:<10.2f} {r['v9_pure_closema20']:<10.2f} "
              f"{r['v9_pure_lowvol20']:<10.2f} {r['v9_pure_strev1']:<10.2f}")

    fwd_ok = latest.head(20)['fwd_ret_5'].notna().sum()
    print(f"\n  注意: fwd_ret_5(前向5日收益)仅在{target_date}之前可用, 当前{fwd_ok}/20有效")
    print(f"  近期A+信号选股得分分布: 最高{latest['score'].max():.4f}, 中位{latest['score'].median():.4f}")

    return {"latest_date":str(target_date)[:10],"picks":latest.head(20).to_dict('records')}


def weekly_analysis_3m(data):
    print("\n"+"="*70)
    print("[8] 最近3个月周度选股与收益 (非重叠5日窗口)")
    print("="*70)

    merged = data["csi500"].merge(data["fwd5"], on=['trade_date','stock_code'], how='inner')
    merged = merged[merged['trade_date']>='2026-04-01'].copy()
    merged['M6'] = merged['r_F15_raw']*0.30+merged['r_F7_raw']*0.30+merged['r_F12_mf_buy_ratio']*0.20+merged['r_F10_anti_beta']*0.20

    dates = sorted(merged['trade_date'].unique())
    rebal_dates = dates[::5]

    bm = data["benchmark"].sort_values('trade_date')
    bm_dates = bm['trade_date'].values
    bm_rets = bm['daily_return'].values

    rows=[]
    nth=0
    for d in rebal_dates:
        day=merged[merged['trade_date']==d]
        if len(day)<20: continue
        threshold=day['M6'].quantile(0.90)
        picks=day[day['M6']>=threshold]
        if len(picks)==0: continue
        m6_r=picks['fwd_ret_5d'].mean()
        avg_r=day['fwd_ret_5d'].mean()
        idx=np.searchsorted(bm_dates,np.datetime64(d))
        bm5d=np.nan
        if idx<len(bm_dates)-5:
            bm5d=(np.prod(1+bm_rets[idx:idx+5])-1)*100
        nth+=1
        rows.append({
            'week':nth,'date':str(d)[:10],'m6%':round(m6_r,2),'avg%':round(avg_r,2),
            'bm5d%':round(bm5d,2) if not np.isnan(bm5d) else 'N/A',
            'excess_vs_avg%':round(m6_r-avg_r,2),
            'excess_vs_bm%':round(m6_r-bm5d,2) if not np.isnan(bm5d) else 'N/A',
            'n_picks':len(picks)
        })

    if not rows: return {"error":"no data"}
    rdf=pd.DataFrame(rows)

    print(f"  {'期':<3} {'信号日':<12} {'M6 Top10%':<10} {'市场平均':<10} {'CSI500':<10} {'超平均':<8} {'超基准':<8} {'选股数':<6}")
    print(f"  {'-'*3} {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*6}")
    for _,r in rdf.iterrows():
        bm_str = r['bm5d%'] if isinstance(r['bm5d%'],str) else f"{r['bm5d%']:>5.2f}%"
        exc_bm_str = r['excess_vs_bm%'] if isinstance(r['excess_vs_bm%'],str) else f"{r['excess_vs_bm%']:>5.2f}%"
        print(f"  {r['week']:<3} {r['date']:<12} {r['m6%']:>6.2f}%   {r['avg%']:>6.2f}%   "
              f"{bm_str}   {r['excess_vs_avg%']:>5.2f}%   {exc_bm_str}   {r['n_picks']:<6}")

    rdf_v = rdf[rdf['bm5d%'].apply(lambda x: isinstance(x,(int,float)) and not np.isnan(x) if not isinstance(x,str) else False)].copy()
    if len(rdf_v)>0:
        for c in ['m6%','avg%','bm5d%','excess_vs_avg%','excess_vs_bm%']:
            rdf_v[c] = pd.to_numeric(rdf_v[c], errors='coerce')
        cum_m6=(rdf_v['m6%']/100+1).prod()
        cum_avg=(rdf_v['avg%']/100+1).prod()
        cum_bm=(rdf_v['bm5d%']/100+1).prod()
        beat_avg=(rdf_v['excess_vs_avg%']>0).sum()
        beat_bm=(rdf_v['excess_vs_bm%']>0).sum()
        n_len = len(rdf_v)
        print(f"\n  总结(有基准数据的{n_len}期):")
        print(f"    跑赢市场平均: {beat_avg}/{n_len} ({beat_avg/n_len*100:.0f}%)")
        print(f"    跑赢CSI500: {beat_bm}/{n_len} ({beat_bm/n_len*100:.0f}%)")
        print(f"    累计收益: M6={cum_m6*100-100:.2f}% 市场平均={cum_avg*100-100:.2f}% CSI500={cum_bm*100-100:.2f}%")
        print(f"    超额(复利): M6 vs 平均={(cum_m6/cum_avg-1)*100:.2f}%, M6 vs CSI500={(cum_m6/cum_bm-1)*100:.2f}%")
    return {"weekly":rows}


def performance_0622_0623(data):
    print("\n"+"="*70)
    print("[9] 2026-06-22 ~ 06-23 收益表现")
    print("="*70)

    bm = data["benchmark"]
    bm_2d = bm[bm['trade_date'].isin([pd.Timestamp('2026-06-22'),pd.Timestamp('2026-06-23')])]
    if len(bm_2d)==0:
        print("  06/22~06/23基准数据不可用")
        return {}
    print(f"  CSI500:")
    for _,r in bm_2d.iterrows():
        print(f"    {pd.Timestamp(r['trade_date']).strftime('%Y-%m-%d')}: 收盘{r['close']:.2f} 涨跌{r['daily_return']*100:+.2f}%")
    cum=(1+bm_2d['daily_return']).prod()-1
    print(f"  两日累计: {cum*100:+.2f}%")

    try:
        df = data["all_stk"]
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df_jun22 = df[df['trade_date']=='2026-06-22'].copy()
        for col in ['v9_pure_amount','v9_pure_mom20','v9_pure_closema20','v9_pure_vpretcorr20','v9_pure_turnover']:
            df_jun22[f'r_{col}'] = df_jun22[col].rank(pct=True)
        df_jun22['r_v9_pure_lowvol20'] = 1-df_jun22['v9_pure_lowvol20'].rank(pct=True)
        df_jun22['r_v9_pure_strev1'] = 1-df_jun22['v9_pure_strev1'].rank(pct=True)
        df_jun22['r_v9_pure_strev5'] = 1-df_jun22['v9_pure_strev5'].rank(pct=True)
        df_jun22['score'] = (df_jun22['r_v9_pure_amount']*0.25+df_jun22['r_v9_pure_mom20']*0.15+
                             df_jun22['r_v9_pure_closema20']*0.15+df_jun22['r_v9_pure_vpretcorr20']*0.15+
                             df_jun22['r_v9_pure_turnover']*0.10+df_jun22['r_v9_pure_lowvol20']*0.10+
                             df_jun22['r_v9_pure_strev1']*0.05+df_jun22['r_v9_pure_strev5']*0.05+
                             df_jun22['v9_ens_top3'].rank(pct=True)*0.05)
        top10 = df_jun22.sort_values('score',ascending=False).head(10)['stock_code'].tolist()
        print(f"\n  06-22 A+信号Top10: {top10}")

        fwd1 = data["fwd1"]
        jun22_fwd1 = fwd1[fwd1['trade_date']=='2026-06-22']
        if len(jun22_fwd1)>0:
            jun22_fwd1_map = jun22_fwd1.set_index('stock_code')['fwd_ret_1d']
            top10_fwd1 = [jun22_fwd1_map.get(s,np.nan) for s in top10]
            valid_fwd1 = [x for x in top10_fwd1 if not np.isnan(x)]
            if valid_fwd1:
                print(f"  06-22选股→06-23预期收益(fwd_ret_1d): 平均{np.mean(valid_fwd1):.2f}%")
    except Exception as e:
        print(f"  A+信号选股: {e}")

    return {"benchmark":bm_2d.to_dict('records')}


def verdict(quality, ic_2026, backtest_all, composites, aplus):
    print("\n"+"="*70)
    print("[10] 综合评估与实盘可行性")
    print("="*70)

    qc = quality
    stale = qc.get("days_stale",99)
    bad = len(qc.get("suspicious_cols",[]))
    ic_data = ic_2026.get("factor_ic_2026_ranked",[])
    best_t = max((abs(v.get('t',0)) for _,v in ic_data if isinstance(v,dict)), default=0)
    t_crit = ic_2026.get("t_critical",2.31)
    sig_factors = ic_2026.get("significant",[])

    m6_full = composites.get("M6",{}).get("full",{}) or {}
    m6_26 = composites.get("M6",{}).get("2026",{}) or {}

    print(f"  数据新鲜度: {qc.get('latest_date','?')} (距今{stale}天) {'✅' if stale<10 else '⚠️'}")
    print(f"  因子质量: {bad}个问题列 {'✅' if bad<3 else '⚠️'}")
    print(f"  Bonferroni校正: 显著因子{len(sig_factors)}/29 {'✅' if len(sig_factors)>0 else '⚠️无显著因子'}")
    print(f"  最大|t-stat|: {best_t:.3f} (临界{t_crit:.3f})")
    print(f"  M6全周期: 净Sharpe={m6_full.get('net_sharpe',0):.3f} 年化{m6_full.get('net_ann%',0):.1f}% "
          f"超额{m6_full.get('excess_ann%',0):.1f}% MDD={m6_full.get('mdd%',0):.1f}%")
    print(f"  M6 2026: 净Sharpe={m6_26.get('net_sharpe',0):.3f} 年化{m6_26.get('net_ann%',0):.1f}% "
          f"超额{m6_26.get('excess_ann%',0):.1f}%")

    ap26 = aplus.get("2026",{}) or {}
    print(f"  A+ 2026: Spread Sharpe={ap26.get('sharpe',0):.3f} Spread={ap26.get('spread%',0):.2f}%")

    scores=[]
    if stale<10: scores.append(1)
    if bad<3: scores.append(1)
    if len(sig_factors)>0: scores.append(2)
    if m6_full.get('net_sharpe',0)>0.2: scores.append(2)
    if m6_26.get('net_sharpe',0)>0.2: scores.append(1)
    total=sum(scores)

    if total>=6:
        rec="✅ 谨慎推荐实盘, 仓位≤20%+严格止损"
    elif total>=4:
        rec="🟡 有待观察, 建议模拟盘验证1-2个月"
    else:
        rec="🔴 不建议实盘, 因子显著性不足需持续跟踪"

    print(f"\n  综合评分: {total}/7")
    print(f"  建议: {rec}")

    return {"score":total,"recommendation":rec,
            "stale_days":stale,"bad_factors":bad,
            "best_abs_t":round(best_t,4),"t_critical":t_crit,
            "sig_factors":sig_factors,"sig_count":len(sig_factors),
            "m6_full_sharpe":m6_full.get('net_sharpe',0),
            "m6_2026_sharpe":m6_26.get('net_sharpe',0)}


class NpEncoder(json.JSONEncoder):
    def default(self,obj):
        if isinstance(obj,(np.integer,)): return int(obj)
        if isinstance(obj,(np.floating,)): return float(obj)
        if isinstance(obj,(np.bool_,)): return bool(obj)
        if isinstance(obj,pd.Timestamp): return str(obj)
        return super().default(obj)


def main():
    print("="*70)
    print(f"  全面因子分析 v4 (方法论修正版) | {datetime.now()}")
    print("="*70)

    data = load_all_data()
    quality = assess_data_quality(data)
    ic_2026 = compute_ic_2026(data)
    ic_full = compute_full_ic(data)
    all_factors_bt = backtest_all_factors_non_overlapping(data)
    composites = evaluate_composite_strategies(data)
    aplus = evaluate_aplus(data)
    picks = stock_picks_latest(data)
    weekly = weekly_analysis_3m(data)
    perf_0622 = performance_0622_0623(data)
    v = verdict(quality, ic_2026, all_factors_bt, composites, aplus)

    all_res = {
        "timestamp":str(datetime.now()),
        "data_quality":quality,
        "ic_2026":ic_2026,
        "ic_full":ic_full,
        "all_factors_backtest":all_factors_bt,
        "composite_strategies":composites,
        "aplus":aplus,
        "latest_picks":picks,
        "weekly_3m":weekly,
        "performance_0622_0623":perf_0622,
        "verdict":v
    }

    with open(f"{OUTPUT_DIR}/results_v4.json","w") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False, cls=NpEncoder, default=str)

    print(f"\n{'='*70}")
    print(f"✅ 分析完成! 结果保存至: {OUTPUT_DIR}/results_v4.json")
    print(f"{'='*70}")

if __name__=="__main__":
    main()
