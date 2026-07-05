#!/usr/bin/env python3
"""
Fusion v3 — 自适应因子方向 + 趋势风控
================================================================
核心改进: 动态检测因子IC方向, 自动翻转失效因子

策略:
  S3: F15资金流 (自动翻转: 若 trailing 60d IC<0 → 用 rank(-F15))
  S4: F7 52周新高 (自动翻转)
  融合: 50/50
  风控: 
    1. CSI500波动率 > 80pct → 仓位50%
    2. 策略NAV < 60日MA → 仓位50%
  持仓: Top 20 等权, 非重叠5日持有

用法:
  .venv/bin/python strategies/fusion_v3.py --backtest
  .venv/bin/python strategies/fusion_v3.py --picks
  .venv/bin/python strategies/fusion_v3.py --backtest --picks
"""

import sys, os, warnings, json, time, argparse
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output", "fusion_v3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 因子表达式
F7_EXPR  = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"

# 基权重 (IC自适应后不变,只是方向可能翻转)
W_S3 = 0.50; W_S4 = 0.50

# 风控
VOL_WINDOW, VOL_PCT, VOL_REDUCE = 20, 0.80, 0.50
IC_WINDOW = 60          # 检测IC的窗口
NAV_MA_WINDOW = 60      # NAV趋势窗口
NAV_REDUCE = 0.50       # NAV趋势差时仓位乘数

HOLDING, TOP_N, COST = 5, 20, 0.0015

def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)

def rank_norm(s):
    return pd.Series(s).rank(pct=True).fillna(0.5)

def load_data(pool="csi500", start="2023-10-01", end="2026-06-22"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    print(f"[数据] {pool} {start}~{end}", flush=True)
    t0=time.time()
    df=dp.load_price_data(universe=pool,start_date=start,end_date=end)
    if df is None or len(df)==0: return None
    df["trade_date"]=pd.to_datetime(df["trade_date"])
    codes=df["stock_code"].unique().tolist()
    print(f"  OHLCV: {len(df):,}行 {len(codes)}股 [{time.time()-t0:.1f}s]", flush=True)
    t1=time.time()
    try:
        mf=dp.load_tushare_data("moneyflow",codes,start,end)
        if mf is not None and len(mf)>0:
            mf["trade_date"]=pd.to_datetime(mf["trade_date"])
            cols=[c for c in ["stock_code","trade_date","buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"] if c in mf.columns]
            df=df.merge(mf[cols],on=["stock_code","trade_date"],how="left")
            print(f"  资金流: {len(mf):,}行 [{time.time()-t1:.1f}s]", flush=True)
        else: print("  资金流: 无", flush=True)
    except Exception as e: print(f"  资金流警告: {e}", flush=True)
    return df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)

def compute_factors(df):
    t0=time.time()
    df["F7_z"]=np.asarray(cf(df,F7_EXPR),dtype=float)
    df["F15_z"]=np.asarray(cf(df,F15_EXPR),dtype=float)
    dates=sorted(df["trade_date"].unique())
    # 前向收益
    for fwd in [1,5,10]:
        df[f"fwd{fwd}"]=df.groupby("stock_code")["close"].transform(lambda x,f=fwd: x.shift(-f)/x-1)
    print(f"  因子: {time.time()-t0:.1f}s | {dates[0]}~{dates[-1]} {len(dates)}交易日", flush=True)
    return df, dates

def compute_adaptive_fusion(df, dates):
    """
    核心: 动态因子方向自适应
    对每个调仓日, 用 trailing IC_WINDOW 天的截面IC决定因子方向
    """
    # 先算每日IC
    ic_records = {}
    for d in dates:
        sub = df[df["trade_date"]==d].dropna(subset=["F15_z","F7_z","fwd5"])
        if len(sub) < 30: continue
        ic_f15 = sub["F15_z"].corr(sub["fwd5"])
        ic_f7 = sub["F7_z"].corr(sub["fwd5"])
        if np.isfinite(ic_f15): ic_records[d] = {"ic_f15": ic_f15, "ic_f7": ic_f7}
    
    # 对每个调仓日, 计算trailing IC -> 决定方向
    ic_dates = sorted(ic_records.keys())
    
    fusion_scores = {}
    flip_stats = {"f15_flip_pct": 0, "f7_flip_pct": 0, "total": 0}
    
    for d in dates:
        sub = df[df["trade_date"]==d].copy()
        if len(sub) < 20:
            fusion_scores[d] = pd.Series(0.0, index=sub.index)
            continue
        
        # 计算trailing IC均值
        trailing = [ic_records[t] for t in ic_dates if t <= d and t >= pd.Timestamp(d) - pd.Timedelta(days=IC_WINDOW*1.5)]
        if len(trailing) >= 10:
            mean_ic_f15 = np.mean([t["ic_f15"] for t in trailing])
            mean_ic_f7 = np.mean([t["ic_f7"] for t in trailing])
        else:
            mean_ic_f15 = 0.0
            mean_ic_f7 = 0.0
        
        # 决定因子方向
        f15_sign = 1 if mean_ic_f15 >= -0.005 else -1
        f7_sign = 1 if mean_ic_f7 >= -0.005 else -1
        
        if mean_ic_f15 < -0.005: flip_stats["f15_flip_pct"] += 1
        if mean_ic_f7 < -0.005: flip_stats["f7_flip_pct"] += 1
        flip_stats["total"] += 1
        
        f15_contrib = rank_norm(f15_sign * sub["F15_z"])
        f7_contrib = rank_norm(f7_sign * sub["F7_z"])
        
        combined = W_S3 * f15_contrib + W_S4 * f7_contrib
        fusion_scores[d] = pd.Series(combined.values, index=sub.index)
    
    df["fusion_score"] = np.nan
    for d in dates:
        df.loc[fusion_scores[d].index, "fusion_score"] = fusion_scores[d].values
    
    if flip_stats["total"] > 0:
        print(f"  IC自适应: F15翻转{flip_stats['f15_flip_pct']/flip_stats['total']*100:.1f}% "
              f"F7翻转{flip_stats['f7_flip_pct']/flip_stats['total']*100:.1f}%", flush=True)
    
    return df, ic_records

def compute_csi500_vol_filter(dates, df):
    daily_ret=[]
    for d in dates:
        sub=df[df["trade_date"]==d]
        rets=sub["pct_change"].dropna()/100.0
        daily_ret.append(rets.mean() if len(rets)>0 else 0.0)
    rs=pd.Series(daily_ret,index=dates)
    vol=rs.rolling(20).std()*np.sqrt(252)
    vp=vol.expanding().rank(pct=True)
    filt={}
    for d in dates:
        v=vp.get(pd.Timestamp(d))
        filt[d]=VOL_REDUCE if (v is not None and not pd.isna(v) and v>VOL_PCT) else 1.0
    nr=sum(1 for m in filt.values() if m<1.0)
    print(f"  波动风控: {nr}/{len(filt)}日减仓({nr/len(filt)*100:.1f}%)", flush=True)
    return filt

def backtest(df, dates, vol_filter, ic_records, holding=5, top_n=20, cost=0.0015):
    rb_dates=dates[::holding]
    daily_rets,bm_rets=[],[]
    nav_series=[]  # (date, strat_nav, bm_nav, pos_pct, strat_ma_pct)
    trades=[]
    
    all_d={}
    for d in dates:
        sub=df[df["trade_date"]==d].dropna(subset=["fusion_score"])
        all_d[d]=sub
    
    cum_s,cum_b=1.0,1.0
    nav_series.append((rb_dates[0],cum_s,cum_b,1.0,1.0))
    
    # 缓存历史策略日收益用于趋势判断
    hist_strat_rets=[]  # daily returns
    
    for i in range(len(rb_dates)-1):
        rd,nd=rb_dates[i],rb_dates[i+1]
        dd=all_d.get(rd)
        if dd is None or len(dd)<top_n: continue
        
        # 波动率风控
        pm=vol_filter.get(rd,1.0)
        
        # NAV趋势风控: 用过去60天策略收益率判断
        nav_mult=1.0
        if len(hist_strat_rets)>=NAV_MA_WINDOW:
            hist_nav=np.cumprod(1+np.array(hist_strat_rets[-NAV_MA_WINDOW:]))
            current_nav=hist_nav[-1]
            ma_nav=np.mean(hist_nav)
            if current_nav<ma_nav:
                nav_mult=NAV_REDUCE
        
        pos_mult=pm*nav_mult
        
        dd=dd.sort_values("fusion_score", ascending=False)
        n_sel=max(3,int(top_n*pos_mult))
        sel=dd.head(n_sel)
        codes=sel["stock_code"].tolist()
        
        hd_list=[d for d in dates if rd<d<=nd]
        for hd in hd_list:
            hd_data=all_d.get(hd)
            if hd_data is None: continue
            rets=[]
            for sc in codes:
                row=hd_data[hd_data["stock_code"]==sc]
                if len(row)==0: continue
                r=row["pct_change"].iloc[0]/100.0
                if np.isfinite(r): rets.append(r)
            if rets:
                dr=np.mean(rets)-cost/holding
                daily_rets.append(dr)
                hist_strat_rets.append(dr)
                cum_s*=(1+dr)
            else:
                daily_rets.append(0.0)
                hist_strat_rets.append(0.0)
            bm_r=hd_data["pct_change"].dropna()/100.0
            bmr=bm_r.mean() if len(bmr:=bm_r[np.isfinite(bm_r)])>0 else 0.0
            bm_rets.append(bmr)
            cum_b*=(1+bmr)
            nav_series.append((hd,cum_s,cum_b,pos_mult,pm))
        
        # trade record
        pr=[]
        for sc in codes:
            row=dd[dd["stock_code"]==sc]
            if len(row)==0: continue
            ec=row["close"].iloc[0]
            if np.isnan(ec) or ec==0: continue
            ex=df[(df["stock_code"]==sc)&(df["trade_date"]==nd)]
            if len(ex)==0: continue
            r=ex["close"].iloc[0]/ec-1
            if np.isfinite(r): pr.append(r-cost*2)
        if pr:
            trades.append({"entry":str(rd)[:10],"exit":str(nd)[:10],
                          "n":len(codes),"pos_pct":pos_mult,"avg_ret":round(float(np.mean(pr)),4)})
    
    pd.DataFrame(nav_series,columns=["date","strat_nav","bm_nav","pos_pct","vol_pct"])\
      .to_csv(os.path.join(OUTPUT_DIR,"nav_series.csv"),index=False)
    return daily_rets,bm_rets,trades

def metrics(dr,br,name="Fusion v3"):
    dr=np.array(dr); br=np.array(br)
    if len(dr)==0: return {"error":"无交易"}
    ar=float(np.mean(dr)*252)
    ba=float(np.mean(br)*252) if len(br)>0 else 0
    sp=float(np.mean(dr)/np.std(dr)*np.sqrt(252)) if np.std(dr)>0 else 0
    bs=float(np.mean(br)/np.std(br)*np.sqrt(252)) if len(br)>0 and np.std(br)>0 else 0
    cum=np.cumprod(1+dr)
    rm=np.maximum.accumulate(cum)
    dd=cum/rm-1; mdd=float(np.min(dd))
    ca=ar/abs(mdd) if mdd<0 else 0
    wr=float(np.mean(dr>0)); vol=float(np.std(dr)*np.sqrt(252))
    di=pd.date_range(start="2023-10-01",periods=len(dr),freq="B")[:len(dr)]
    ds=pd.Series(dr,index=di)
    y={}
    for yr in sorted(set(ds.index.year)):
        yd=ds[ds.index.year==yr]
        if len(yd)>0:
            ya=float(yd.mean()*252)
            ys=float(yd.mean()/yd.std()*np.sqrt(252)) if yd.std()>0 else 0
            y[str(yr)]={"ann_ret":round(ya*100,2),"sharpe":round(ys,3)}
    ex=dr-br if len(br)==len(dr) else dr
    return {"strategy":"Fusion v3","period":f"{len(dr)}交易日",
            "ann_return_pct":round(ar*100,2),"benchmark_ann_return_pct":round(ba*100,2),
            "excess_ann_return_pct":round(float(np.mean(ex)*252)*100,2),
            "sharpe":round(sp,3),"benchmark_sharpe":round(bs,3),
            "max_drawdown_pct":round(mdd*100,2),"calmar":round(ca,3),
            "win_rate_pct":round(wr*100,2),"volatility_pct":round(vol*100,2),"yearly":y}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pool",default="csi500")
    p.add_argument("--start",default="2023-10-01"); p.add_argument("--end",default="2026-06-22")
    p.add_argument("--backtest",action="store_true"); p.add_argument("--picks",action="store_true")
    p.add_argument("--top",type=int,default=TOP_N); p.add_argument("--holding",type=int,default=HOLDING)
    args=p.parse_args()
    if not args.backtest and not args.picks: args.backtest=args.picks=True
    
    print("="*70)
    print("  Fusion v3: 自适应因子方向 + NAV趋势风控")
    print(f"  {args.pool} | {args.holding}日 | Top{args.top}")
    print(f"  IC检测窗口{IC_WINDOW}日 | NAV_MA{NAV_MA_WINDOW}日 | 波动{PCT:.0f}pct" if (PCT:=VOL_PCT*100) else "")
    print("="*70)
    
    df=load_data(args.pool,args.start,args.end)
    if df is None: return
    df,dates=compute_factors(df)
    
    # IC诊断
    print("\n[IC诊断] 按年截面IC:")
    for d in dates:
        sub=df[df["trade_date"]==d].dropna(subset=["F15_z","F7_z","fwd5"])
        if len(sub)<30: continue
    # 按年汇总
    for yr in sorted(set(d.year for d in dates)):
        yr_dates=[d for d in dates if d.year==yr]
        ics_f15,ics_f7=[],[]
        for d in yr_dates:
            sub=df[df["trade_date"]==d].dropna(subset=["F15_z","F7_z","fwd5"])
            if len(sub)>=30:
                ics_f15.append(sub["F15_z"].corr(sub["fwd5"]))
                ics_f7.append(sub["F7_z"].corr(sub["fwd5"]))
        if ics_f15:
            f15_m=np.nanmean(ics_f15); f15_p=np.mean([1 for x in ics_f15 if x>0]) if any(np.isfinite(x) for x in ics_f15) else 0
            f7_m=np.nanmean(ics_f7); f7_p=np.mean([1 for x in ics_f7 if x>0]) if any(np.isfinite(x) for x in ics_f7) else 0
            print(f"  {yr}: F15 IC={f15_m:.4f}(+{f15_p*100:.0f}%) F7 IC={f7_m:.4f}(+{f7_p*100:.0f}%)")
    
    # 自适应融合
    df,ic_records=compute_adaptive_fusion(df,dates)
    
    # 波动率
    vf=compute_csi500_vol_filter(dates,df)
    
    if args.backtest:
        print(f"\n[回测]",flush=True)
        t0=time.time()
        dr,br,tr=backtest(df,dates,vf,ic_records,holding=args.holding,top_n=args.top)
        print(f"  {time.time()-t0:.1f}s, {len(dr)}交易日",flush=True)
        m=metrics(dr,br)
        print(f"\n{'='*50}")
        print(f"  Fusion v3 绩效")
        print(f"{'='*50}")
        for k,v in [("年化收益",f"{m['ann_return_pct']:.2f}%"),("基准收益",f"{m['benchmark_ann_return_pct']:.2f}%"),
                     ("超额收益",f"{m['excess_ann_return_pct']:.2f}%"),("Sharpe",f"{m['sharpe']}"),
                     ("基准Sharpe",f"{m['benchmark_sharpe']}"),("最大回撤",f"{m['max_drawdown_pct']:.2f}%"),
                     ("Calmar",f"{m['calmar']}"),("胜率",f"{m['win_rate_pct']:.1f}%"),("波动率",f"{m['volatility_pct']:.2f}%")]:
            print(f"  {k+':':<12s} {v}")
        print(f"\n  逐年:")
        for yr,yd in m.get("yearly",{}).items():
            print(f"    {yr}: {yd['ann_ret']:.2f}% Sharpe={yd['sharpe']}")
        
        json.dump({"metrics":m,"config":{"weights":{"S3":W_S3,"S4":W_S4},"pool":args.pool,"holding":args.holding,"top_n":args.top,
                   "ic_window":IC_WINDOW,"nav_ma":NAV_MA_WINDOW,"vol_pct":VOL_PCT},"n_trades":len(tr)},
                  open(os.path.join(OUTPUT_DIR,"backtest_result.json"),"w"),indent=2)
        print(f"  保存: {OUTPUT_DIR}/")
    
    if args.picks:
        print(f"\n[选股]")
        recent=sorted(set(dates))[-15:]
        picks={}
        for d in recent:
            sub=df[df["trade_date"]==d].dropna(subset=["fusion_score"]).copy()
            if len(sub)==0: continue
            sub=sub.sort_values("fusion_score",ascending=False).head(args.top)
            picks[str(d)[:10]]=[{"code":r["stock_code"],"score":round(float(r["fusion_score"]),4),
                "F15_z":round(float(r["F15_z"]),3),"F7_z":round(float(r["F7_z"]),3),
                "close":round(float(r["close"]),2)} for _,r in sub.iterrows()]
        if picks:
            json.dump(picks,open(os.path.join(OUTPUT_DIR,"recent_picks.json"),"w"),indent=2,ensure_ascii=False)
            for dt in sorted(picks.keys(),reverse=True)[:3]:
                print(f"  {dt}: Top{args.top}")
    
    print(f"\n完成！{OUTPUT_DIR}/")

if __name__=="__main__":
    main()
