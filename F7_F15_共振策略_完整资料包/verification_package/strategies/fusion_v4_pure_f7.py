#!/usr/bin/env python3
"""
Fusion v4 — 纯F7(52周新高) + 风险风控
================================================================
核心修正: 去掉F15(2026年已翻转), 仅用F7 52周新高
2026年验证: F7 Top 50 年化+36.75% Sharpe=1.250

因子: F7 = close / ts_max(high, 252)  (zscore 截面标准化)
选股: Top 50 等权
持有: 5日非重叠
风控: CSI500 20d波动率>80pct → 仓位50%
     策略NAV<60日MA → 仓位50%
数据: 纯OHLCV (不需要资金流)

用法:
  .venv/bin/python strategies/fusion_v4_pure_f7.py --backtest
  .venv/bin/python strategies/fusion_v4_pure_f7.py --picks
"""

import sys, os, warnings, json, time, argparse
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output", "fusion_v4")
os.makedirs(OUTPUT_DIR, exist_ok=True)

F7_EXPR = "zscore(close / ts_max(high, 252))"
VOL_WINDOW, VOL_PCT, VOL_REDUCE = 20, 0.80, 0.50
NAV_MA_WINDOW = 60
NAV_REDUCE = 0.50
HOLDING, TOP_N, COST = 5, 50, 0.0015

def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)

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
    return df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)

def compute_factors(df):
    t0=time.time()
    df["F7_z"]=np.asarray(cf(df,F7_EXPR),dtype=float)
    df["score"]=df.groupby("trade_date")["F7_z"].transform(
        lambda x: x.rank(pct=True).fillna(0.5))
    dates=sorted(df["trade_date"].unique())
    for fwd in [1,5,10]:
        df[f"fwd{fwd}"]=df.groupby("stock_code")["close"].transform(
            lambda x,f=fwd: x.shift(-f)/x-1)
    print(f"  因子: {time.time()-t0:.1f}s | {dates[0]}~{dates[-1]} {len(dates)}交易日", flush=True)
    return df, dates

def compute_vol_filter(dates, df):
    dr=[df[df["trade_date"]==d]["pct_change"].dropna().mean()/100.0 if len(df[df["trade_date"]==d])>0 else 0.0 for d in dates]
    rs=pd.Series(dr,index=dates)
    vp=rs.rolling(20).std().mul(np.sqrt(252)).expanding().rank(pct=True)
    f={d:VOL_REDUCE if (x:=vp.get(pd.Timestamp(d))) is not None and not pd.isna(x) and x>VOL_PCT else 1.0 for d in dates}
    nr=sum(1 for m in f.values() if m<1.0)
    print(f"  波动风控: {nr}/{len(f)}日减仓({nr/len(f)*100:.1f}%)", flush=True)
    return f

def backtest(df, dates, vol_filter, holding=5, top_n=50, cost=0.0015):
    rb=dates[::holding]
    dr,bm=[],[]
    nav_s=[]; trades=[]
    all_d={d:df[df["trade_date"]==d].dropna(subset=["score"]) for d in dates}
    cs,cb=1.0,1.0; hist_r=[]
    nav_s.append((rb[0],cs,cb,1.0))
    for i in range(len(rb)-1):
        rd,nd=rb[i],rb[i+1]
        dd=all_d.get(rd)
        if dd is None or len(dd)<top_n: continue
        pm=vol_filter.get(rd,1.0)
        # NAV趋势
        nm=1.0
        if len(hist_r)>=NAV_MA_WINDOW:
            hn=np.cumprod(1+np.array(hist_r[-NAV_MA_WINDOW:]))
            if hn[-1]<np.mean(hn): nm=NAV_REDUCE
        pm*=nm
        sel=dd.sort_values("score",ascending=False).head(max(3,int(top_n*pm)))
        codes=sel["stock_code"].tolist()
        for hd in [d for d in dates if rd<d<=nd]:
            hdd=all_d.get(hd)
            if hdd is None: continue
            rets=[hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0]/100.0 for sc in codes
                  if len(hdd[hdd["stock_code"]==sc])>0 and np.isfinite(hdd[hdd["stock_code"]==sc]["pct_change"].iloc[0])]
            if rets:
                r_=np.mean(rets)-cost/holding; dr.append(r_); hist_r.append(r_); cs*=(1+r_)
            else: dr.append(0.0); hist_r.append(0.0)
            bmr=hdd["pct_change"].dropna()/100.0
            bmr=bmr[np.isfinite(bmr)]
            bm_r=bmr.mean() if len(bmr)>0 else 0.0
            bm.append(bm_r); cb*=(1+bm_r)
            nav_s.append((hd,cs,cb,pm))
        # trade
        pr=[]
        for sc in codes:
            row=dd[dd["stock_code"]==sc]
            if len(row)==0: continue
            ec=row["close"].iloc[0]
            if np.isnan(ec) or ec==0: continue
            ex=df[(df["stock_code"]==sc)&(df["trade_date"]==nd)]
            if len(ex)==0: continue
            r_=ex["close"].iloc[0]/ec-1
            if np.isfinite(r_): pr.append(r_-cost*2)
        if pr:
            trades.append({"entry":str(rd)[:10],"exit":str(nd)[:10],"n":len(codes),
                          "pos_pct":pm,"avg_ret":round(float(np.mean(pr)),4)})
    pd.DataFrame(nav_s,columns=["date","strat","bm","pos"]).to_csv(os.path.join(OUTPUT_DIR,"nav.csv"),index=False)
    return dr,bm,trades

def metrics(dr,bm):
    dr=np.array(dr); bm=np.array(bm)
    if len(dr)==0: return {"error":"无交易"}
    ar=float(np.mean(dr)*252); ba=float(np.mean(bm)*252) if len(bm)>0 else 0
    sp=float(np.mean(dr)/np.std(dr)*np.sqrt(252)) if np.std(dr)>0 else 0
    bs=float(np.mean(bm)/np.std(bm)*np.sqrt(252)) if len(bm)>0 and np.std(bm)>0 else 0
    cum=np.cumprod(1+dr); rm=np.maximum.accumulate(cum); dd=cum/rm-1; mdd=float(np.min(dd))
    ca=ar/abs(mdd) if mdd<0 else 0; wr=float(np.mean(dr>0)); vol=float(np.std(dr)*np.sqrt(252))
    di=pd.date_range(start="2023-10-01",periods=len(dr),freq="B")[:len(dr)]
    ds=pd.Series(dr,index=di); y={}
    for yr in sorted(set(ds.index.year)):
        yd=ds[ds.index.year==yr]
        if len(yd)>0:
            ya=float(yd.mean()*252); ys=float(yd.mean()/yd.std()*np.sqrt(252)) if yd.std()>0 else 0
            y[str(yr)]={"ann_ret":round(ya*100,2),"sharpe":round(ys,3)}
    ex=dr-bm if len(bm)==len(dr) else dr
    return {"strategy":"Fusion v4 纯F7","period":f"{len(dr)}交易日",
            "ann_return_pct":round(ar*100,2),"benchmark_ann_return_pct":round(ba*100,2),
            "excess_ann_return_pct":round(float(np.mean(ex)*252)*100,2),
            "sharpe":round(sp,3),"benchmark_sharpe":round(bs,3),
            "max_drawdown_pct":round(mdd*100,2),"calmar":round(ca,3),
            "win_rate_pct":round(wr*100,2),"volatility_pct":round(vol*100,2),"yearly":y}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pool",default="csi500"); p.add_argument("--start",default="2023-10-01"); p.add_argument("--end",default="2026-06-22")
    p.add_argument("--backtest",action="store_true"); p.add_argument("--picks",action="store_true")
    p.add_argument("--top",type=int,default=TOP_N); p.add_argument("--holding",type=int,default=HOLDING)
    args=p.parse_args()
    if not args.backtest and not args.picks: args.backtest=args.picks=True
    
    print("="*70)
    print("  Fusion v4: 纯F7(52周新高) + 风控")
    print(f"  {args.pool} | {args.holding}日 | Top{args.top} | 纯OHLCV(无需资金流)")
    print("="*70)
    
    df=load_data(args.pool,args.start,args.end)
    if df is None: return
    df,dates=compute_factors(df)
    vf=compute_vol_filter(dates,df)
    
    if args.backtest:
        print(f"\n[回测]",flush=True)
        t0=time.time()
        dr,bm,tr=backtest(df,dates,vf,holding=args.holding,top_n=args.top)
        print(f"  {time.time()-t0:.1f}s, {len(dr)}交易日",flush=True)
        m=metrics(dr,bm)
        print(f"\n{'='*50}")
        print(f"  Fusion v4 纯F7 绩效")
        print(f"{'='*50}")
        for k,v in [("年化收益",f"{m['ann_return_pct']:.2f}%"),("基准收益",f"{m['benchmark_ann_return_pct']:.2f}%"),
                     ("超额收益",f"{m['excess_ann_return_pct']:.2f}%"),("Sharpe",f"{m['sharpe']}"),
                     ("基准Sharpe",f"{m['benchmark_sharpe']}"),("最大回撤",f"{m['max_drawdown_pct']:.2f}%"),
                     ("Calmar",f"{m['calmar']}"),("胜率",f"{m['win_rate_pct']:.1f}%"),("波动率",f"{m['volatility_pct']:.2f}%")]:
            print(f"  {k+':':<12s} {v}")
        print(f"\n  逐年:")
        for yr,yd in m.get("yearly",{}).items():
            print(f"    {yr}: {yd['ann_ret']:.2f}% Sharpe={yd['sharpe']}")
        json.dump({"metrics":m,"config":{"pool":args.pool,"holding":args.holding,"top_n":args.top,
                   "vol_pct":VOL_PCT,"nav_ma":NAV_MA_WINDOW},"n_trades":len(tr)},
                  open(os.path.join(OUTPUT_DIR,"backtest_result.json"),"w"),indent=2)
        print(f"\n  保存: {OUTPUT_DIR}/")
    
    if args.picks:
        print(f"\n[选股] 最近选股...",flush=True)
        recent=sorted(set(dates))[-15:]
        picks={}
        for d in recent:
            sub=df[df["trade_date"]==d].dropna(subset=["score"]).copy()
            if len(sub)==0: continue
            sub=sub.sort_values("score",ascending=False).head(args.top)
            picks[str(d)[:10]]=[{"code":r["stock_code"],"score":round(float(r["score"]),4),
                "F7_z":round(float(r["F7_z"]),3),"close":round(float(r["close"]),2),
                "pct":round(float(r.get("pct_change",0)),2)} for _,r in sub.iterrows()]
        if picks:
            json.dump(picks,open(os.path.join(OUTPUT_DIR,"recent_picks.json"),"w"),indent=2,ensure_ascii=False)
            for dt in sorted(picks.keys(),reverse=True)[:3]:
                print(f"  {dt}: Top{args.top}")
    print(f"\n完成！{OUTPUT_DIR}/")

if __name__=="__main__":
    main()
