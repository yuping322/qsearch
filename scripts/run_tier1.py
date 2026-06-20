#!/usr/bin/env python3
"""
Tier 1 Strategy Execution Pipeline
===================================
本地运行已验证的 Tier 1 策略，输出回测验证 + 最新信号。
"""
import sys, os, json, math, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
RISK_FREE = 0.02

STRATEGIES = {
    "S5": {"name":"S5_低波动率动量","verified_sharpe":0.787,"verified_ann_ret_pct":14.44,"verified_mdd_pct":-28.12,"verified_calmar":0.51,"needs_moneyflow":True},
    "S8": {"name":"S8_OHLCVBest","verified_sharpe":0.712,"verified_ann_ret_pct":14.44,"verified_mdd_pct":-28.76,"verified_calmar":0.50,"needs_moneyflow":False},
    "S4": {"name":"S4_最优OHLCV","verified_sharpe":0.522,"verified_ann_ret_pct":8.50,"verified_mdd_pct":-29.10,"verified_calmar":0.29,"needs_moneyflow":False},
    "lowto":{"name":"低换手+窄幅复合因子","verified_ic":0.093,"needs_moneyflow":False},
}

def load_data(pool="csi500", start_date="2020-01-01", end_date=None, include_mf=True, include_db=True):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ohlcv = dp.load_price_data(pool, start_date, end_date)
    if ohlcv is None or len(ohlcv)==0: return None
    print(f"  OHLCV: {len(ohlcv):,} rows, {ohlcv['stock_code'].nunique()} stocks, {ohlcv['trade_date'].nunique()} days")
    has_mf = False
    if include_mf:
        try:
            mf = _load_parquet("moneyflow", ohlcv["stock_code"].unique(), ohlcv["trade_date"].min(), ohlcv["trade_date"].max())
            if mf is not None and len(mf)>0:
                mc = ["stock_code","trade_date","buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount","net_mf_vol"]
                mf = mf[mc].copy()
                for c in ["buy_lg_vol","sell_lg_vol"]: mf[c] = mf[c].fillna(0).astype(float)
                ohlcv = ohlcv.merge(mf, on=["stock_code","trade_date"], how="left")
                has_mf = True; print(f"  MoneyFlow: {len(mf):,} rows")
        except Exception as e: print(f"  MF skipped: {e}")
    has_db = False
    if include_db:
        try:
            db = _load_parquet("daily_basic", ohlcv["stock_code"].unique(), ohlcv["trade_date"].min(), ohlcv["trade_date"].max())
            if db is not None and len(db)>0:
                dc = ["stock_code","trade_date","turnover_rate_f","circ_mv"]
                db = db[[c for c in dc if c in db.columns]].copy()
                ohlcv = ohlcv.merge(db, on=["stock_code","trade_date"], how="left")
                has_db = True; print(f"  DailyBasic: {len(db):,} rows")
        except Exception as e: print(f"  DB skipped: {e}")
    ohlcv["returns"] = ohlcv["pct_change"]/100.0
    return ohlcv.sort_values(["stock_code","trade_date"]).reset_index(drop=True), has_mf, has_db

def _load_parquet(subdir, stock_codes, start_date, end_date):
    import glob
    base = PROJECT_ROOT / "data" / "tushare" / subdir
    if not base.exists(): return None
    parts = []; sc_set = set(stock_codes) if stock_codes is not None and len(stock_codes) > 0 else None
    for fp in sorted(glob.glob(str(base/"*.parquet"))):
        fn = os.path.basename(fp).replace(".parquet","")
        code = fn.replace("_",".",1) if "_" in fn else fn
        if sc_set and code not in sc_set: continue
        try:
            df = pd.read_parquet(fp)
            if df.empty: continue
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df = df[(df["trade_date"]>=pd.Timestamp(start_date))&(df["trade_date"]<=pd.Timestamp(end_date))]
            if len(df)>0: df["stock_code"]=code; parts.append(df)
        except: pass
    return pd.concat(parts, ignore_index=True) if parts else None

def signal_S5(df):
    g = df.groupby("stock_code", sort=False)
    mft = df["buy_lg_vol"].abs()+df["sell_lg_vol"].abs(); mft = mft.replace(0,np.nan)
    f15 = (df["buy_lg_vol"].abs()/mft).fillna(0.5)
    h252 = g["high"].transform(lambda x: x.rolling(252,60).max())
    f7 = (df["close"]/h252.clip(1e-8)).fillna(0)
    v20 = g["returns"].transform(lambda x: x.rolling(20,10).std())
    f3 = (-v20).fillna(0)
    f2 = df["returns"].rolling(10,5).sum().fillna(0)
    f1 = df["returns"].rolling(5,3).sum().fillna(0)
    df["signal"] = (f15.rank(pct=True)*0.2+f7.rank(pct=True)*0.2+f3.rank(pct=True)*0.2+f2.rank(pct=True)*0.2+f1.rank(pct=True)*0.2).rank(pct=True)
    return df

def signal_S8(df):
    g = df.groupby("stock_code", sort=False)
    h252 = g["high"].transform(lambda x: x.rolling(252,60).max())
    f1 = (df["close"]/h252.clip(1e-8)).fillna(0)
    f3 = (df["vwap"]/df["close"].replace(0,np.nan)).fillna(1.0)
    ma20 = g["close"].transform(lambda x: x.rolling(20,10).mean())
    s20 = g["close"].transform(lambda x: x.rolling(20,10).std())
    f2 = ((df["close"]-ma20)/s20.clip(1e-8)).fillna(0)
    f4 = df["returns"].rolling(5,3).sum().fillna(0)
    v20 = g["returns"].transform(lambda x: x.rolling(20,10).std())
    f5 = (-v20).fillna(0)
    df["signal"] = (f1.rank(pct=True)*0.2+f2.rank(pct=True)*0.2+f3.rank(pct=True)*0.2+f4.rank(pct=True)*0.2+f5.rank(pct=True)*0.2).rank(pct=True)
    return df

def signal_S4(df):
    g = df.groupby("stock_code", sort=False)
    h252 = g["high"].transform(lambda x: x.rolling(252,60).max())
    f1 = (df["close"]/h252.clip(1e-8)).fillna(0)
    bench = df.groupby("trade_date")["returns"].transform("mean")
    def _cov60(x):
        b = bench.loc[x.index]; return x.rolling(60,20).cov(b)
    cov60 = g["returns"].transform(_cov60)
    var60 = df.groupby("trade_date")["returns"].transform(lambda x: x.rolling(60,20).var())
    f2 = (-cov60/var60.clip(1e-8)).fillna(0)
    f3 = (df["vwap"]/df["close"].replace(0,np.nan)).fillna(1.0)
    v20 = g["returns"].transform(lambda x: x.rolling(20,10).std())
    f4 = (-v20).fillna(0)
    v5 = g["returns"].transform(lambda x: x.rolling(5,3).std())
    f5 = (-v5).fillna(0)
    df["signal"] = (f1.rank(pct=True)*0.2+f2.rank(pct=True)*0.2+f3.rank(pct=True)*0.2+f4.rank(pct=True)*0.2+f5.rank(pct=True)*0.2).rank(pct=True)
    return df

def signal_lowto(df):
    g = df.groupby("stock_code", sort=False)
    if "turnover_rate_f" in df.columns:
        lt = -g["turnover_rate_f"].transform(lambda x: x.rolling(5,3).mean())
    else:
        lt = -g["volume"].transform(lambda x: x/x.rolling(20,5).mean())
    lt = lt.fillna(0)
    hl = g["high"].transform(lambda x: x.rolling(5,3).mean())-g["low"].transform(lambda x: x.rolling(5,3).mean())
    cm5 = g["close"].transform(lambda x: x.rolling(5,3).mean())
    nr = (-hl/cm5.clip(1e-8)).fillna(0)
    df["signal"] = (lt.rank(pct=True)*0.5+nr.rank(pct=True)*0.5).rank(pct=True)
    return df

def run_backtest(df, hold=5, top_pct=0.10, cost=0.0015):
    df = df.sort_values(["trade_date","signal"],ascending=[True,False]).reset_index(drop=True)
    ad = sorted(df["trade_date"].unique()); rb = ad[::hold]; dr = {}
    ns = max(1,int(df["stock_code"].nunique()*top_pct))
    for i,d0 in enumerate(rb):
        if i+1>=len(rb): break
        d1 = rb[i+1]; hd = df[df["trade_date"]==d0].nlargest(ns,"signal")
        hl = set(hd["stock_code"].values)
        if len(hl)<3: continue
        dd = [d for d in ad if d0<d<=d1]
        for j,d in enumerate(dd):
            dm = df[df["trade_date"]==d].set_index("stock_code")
            rs = np.array([dm.loc[s,"returns"] for s in hl if s in dm.index])
            r = float(np.mean(rs)) if len(rs)>0 else 0.0
            if j==0: r-=cost
            dr[d]=r
    if not dr: return pd.Series(dtype=float), {}
    sr = pd.Series(dr).sort_index(); return sr, _metrics(sr)

def _metrics(sr):
    sr=sr.dropna()
    if len(sr)<20: return {"sharpe":0,"ann_ret_pct":0,"ann_vol_pct":0,"mdd_pct":0,"calmar":0,"win_rate":0,"n_days":len(sr)}
    ar=(1+sr).mean()**252-1; av=sr.std()*math.sqrt(252)
    sp=(ar-RISK_FREE)/av if av>1e-8 else 0
    cum=(1+sr).cumprod(); pk=cum.cummax(); mdd=float(((cum-pk)/pk).min())
    cal=ar/abs(mdd) if abs(mdd)>1e-8 else 0
    return {"sharpe":round(sp,3),"ann_ret_pct":round(ar*100,2),"ann_vol_pct":round(av*100,2),
            "mdd_pct":round(mdd*100,2),"calmar":round(cal,3),"win_rate":round((sr>0).mean(),3),"n_days":len(sr)}

def latest_signal(df, name, n=50):
    ld=df["trade_date"].max(); lat=df[df["trade_date"]==ld].copy().sort_values("signal",ascending=False)
    top=lat.head(n)
    res={"strategy":name,"date":str(ld.date()),"n_stocks":len(lat),"top":[]}
    for _,r in top.iterrows():
        e={"code":r["stock_code"]}
        for c in ["close","signal"]:
            if c in r.index and not pd.isna(r[c]): e[c]=round(float(r[c]),4)
        res["top"].append(e)
    return res

def run(sid, **kw):
    info=STRATEGIES.get(sid)
    if not info: return None
    pool=kw.get("pool","csi500"); sd=kw.get("start","2020-01-01"); ed=kw.get("end")
    print(f"\n{'='*70}\n  {info['name']}\n{'='*70}")
    t0=time.time()
    res=load_data(pool,sd,ed,include_mf=info["needs_moneyflow"],include_db=(sid=="lowto"))
    if res is None: return None
    df,has_mf,_=res
    if info["needs_moneyflow"] and not has_mf: print("  [WARN] No MF"); return None
    print("  Computing signal...")
    fn={"S5":signal_S5,"S8":signal_S8,"S4":signal_S4,"lowto":signal_lowto}[sid]
    df=fn(df)
    bt=not kw.get("latest_only"); metrics=None; ret=None
    if bt:
        print("  Backtesting...")
        ret,metrics=run_backtest(df)
    lat=latest_signal(df,info["name"])
    return {"name":info["name"],"metrics":metrics,"signal":lat,"elapsed":round(time.time()-t0,1),"df":df}

def print_results(rs):
    print(f"\n{'='*70}\n  Tier 1 策略执行报告\n  {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'='*70}")
    print(f"\n  {'策略':<24} {'Sharpe':>8} {'年化%':>8} {'Vol%':>8} {'MDD%':>8} {'Calmar':>8} {'胜率':>8} {'天数':>6}")
    print(f"  {'-'*24} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
    for r in rs:
        if r is None or r["metrics"] is None: continue
        m=r["metrics"]
        print(f"  {r['name']:<24} {m['sharpe']:>8.3f} {m['ann_ret_pct']:>8.2f} {m['ann_vol_pct']:>8.2f} {m['mdd_pct']:>8.2f} {m['calmar']:>8.3f} {m['win_rate']:>8.3f} {m['n_days']:>6}")
    print(f"\n  --- 验证对照 ---")
    for r in rs:
        if r is None or r["metrics"] is None: continue
        sid=_sid(r["name"])
        i=STRATEGIES.get(sid) if sid else None
        if i is None: continue
        vs=i.get("verified_sharpe",0); vr=i.get("verified_ann_ret_pct",0)
        m=r["metrics"]
        if vs: print(f"  {r['name']:<24} 本地: S={m['sharpe']:.3f} R={m['ann_ret_pct']:.1f}% 验证: S={vs:.3f} R={vr:.1f}% |dS|={abs(m['sharpe']-vs):.3f}")
    print(f"\n  --- 最新信号 Top 5 ---")
    for r in rs:
        if r is None: continue
        s=r["signal"]
        print(f"\n  {r['name']} @ {s['date']}:")
        for st in s["top"][:5]: print(f"    {st['code']:<12} close={st.get('close','?'):<8} sig={st.get('signal','?'):<8}")

def _sid(name):
    for k,v in STRATEGIES.items():
        if v["name"]==name: return k
    return "unknown"


def save(rs, out=None):
    if out is None: out=PROJECT_ROOT/"output"/"tier1"
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    ts=time.strftime("%Y%m%d_%H%M%S")
    sm=[{"strategy":r["name"],"metrics":r["metrics"],"signal_date":r["signal"]["date"],"elapsed":r["elapsed"]} for r in rs if r]
    with open(out/f"tier1_summary_{ts}.json","w",encoding="utf-8") as f: json.dump(sm,f,ensure_ascii=False,indent=2)
    for r in rs:
        if r is None: continue
        pd.DataFrame(r["signal"]["top"]).to_csv(out/f"signal_{_sid(r['name'])}_{ts}.csv",index=False)
    rows=[]
    for r in rs:
        if r is None or r["metrics"] is None: continue
        m=r["metrics"]; sid=_sid(r["name"])
        i=STRATEGIES.get(sid) if sid else None
        if i is None: continue
        rows.append({"strategy":r["name"],"sharpe":m["sharpe"],"ann_ret_pct":m["ann_ret_pct"],"mdd_pct":m["mdd_pct"],"calmar":m["calmar"],"verified_sharpe":i.get("verified_sharpe","")})
    if rows: pd.DataFrame(rows).to_csv(out/f"tier1_perf_{ts}.csv",index=False)
    print(f"\n  Saved to {out}")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--strategy",default="all",choices=["all","s5","s8","s4","lowto","S5","S8","S4","LOWTO"])
    p.add_argument("--pool",default="csi500")
    p.add_argument("--start",default="2020-01-01")
    p.add_argument("--end")
    p.add_argument("--latest-only",action="store_true")
    args=p.parse_args()
    raw=["s5","s8","s4","lowto"] if args.strategy=="all" else [args.strategy]
    sids=[s.upper() if s!="lowto" else "lowto" for s in raw]
    sd="2026-01-01" if args.latest_only else args.start
    rs=[run(sid,pool=args.pool,start=sd,end=args.end,latest_only=args.latest_only) for sid in sids]
    print_results(rs); save(rs)
    print("\n  ✔ 完成")
