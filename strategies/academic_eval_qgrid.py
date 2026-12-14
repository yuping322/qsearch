#!/usr/bin/env python3
"""
QuantGPT 学术因子综合验证引擎 (qgrid 版本)

使用新版 qgrid 代码路径运行全部 40+ 因子策略的回测验证。
覆盖七大类别：市场异象、因子投资、基本面量化、组合轮动、跨市场、另类数据、特殊情境。

用法:
    python strategies/academic_eval_qgrid.py
    python strategies/academic_eval_qgrid.py --pool csi500 --horizon 5
    python strategies/academic_eval_qgrid.py --skip-yaml
    python strategies/academic_eval_qgrid.py --skip-custom
"""

import json, math, os, sys, time, warnings
from datetime import datetime, timedelta
from typing import Any
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

from qsearch.data.provider import DataProvider
from qsearch.strategy import MiningConfig
from qsearch.strategy._runner import run_from_yaml
from qsearch.strategy._reporting import save_json

RESEARCH_YAML = os.path.join(os.path.dirname(__file__), "research_factors.yaml")
OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)
PROVIDER = DataProvider()

REFERENCE: dict[str, dict[str, Any]] = {
    "短期反转效应":      {"sharpe": 0.816, "vol": 21.4, "freq": "周度",     "cat": "市场异象类"},
    "财报发布期反转":    {"sharpe": 0.785, "vol": 25.7, "freq": "日度",     "cat": "市场异象类"},
    "月末效应":         {"sharpe": 0.305, "vol": 7.2,  "freq": "日度",     "cat": "市场异象类"},
    "发薪日异常":       {"sharpe": 0.269, "vol": 3.8,  "freq": "日度",     "cat": "市场异象类"},
    "期权到期周效应":    {"sharpe": 0.452, "vol": 5.0,  "freq": "周度",     "cat": "市场异象类"},
    "一月晴雨表":       {"sharpe": 0.365, "vol": 7.4,  "freq": "月度",     "cat": "市场异象类"},
    "小市值溢价":       {"sharpe": 0.747, "vol": 11.1, "freq": "年度",     "cat": "因子投资类"},
    "价值因子（账面市值比）": {"sharpe": 0.526, "vol": 11.9, "freq": "月度", "cat": "因子投资类"},
    "低波动因子":       {"sharpe": 0.717, "vol": 11.5, "freq": "月度",     "cat": "因子投资类"},
    "对抗Beta因子":     {"sharpe": 0.594, "vol": 18.9, "freq": "月度",     "cat": "因子投资类"},
    "动量因子（基础版）": {"sharpe": -0.008, "vol": 21.8, "freq": "月度",  "cat": "因子投资类", "note": "已失效"},
    "残差动量因子":     {"sharpe": 0.240, "vol": 9.7,  "freq": "月度",     "cat": "因子投资类"},
    "一致动量策略":     {"sharpe": 0.128, "vol": 28.8, "freq": "6个月",    "cat": "因子投资类"},
    "资产增长效应":     {"sharpe": 0.835, "vol": 10.2, "freq": "年度",     "cat": "基本面量化类"},
    "R&D支出与股票收益": {"sharpe": 0.354, "vol": 8.1,  "freq": "年度",    "cat": "基本面量化类", "note": "需外部数据"},
    "ROA效应":          {"sharpe": 0.155, "vol": 8.7,  "freq": "月度",     "cat": "基本面量化类"},
    "盈利公告溢价":     {"sharpe": 0.192, "vol": 3.7,  "freq": "月度",     "cat": "基本面量化类"},
    "盈利质量因子":     {"sharpe": -0.180, "vol": 28.7, "freq": "年度",    "cat": "基本面量化类", "note": "已失效"},
    "应计项目异常":     {"sharpe": -0.272, "vol": 13.7, "freq": "年度",    "cat": "基本面量化类", "note": "需外部数据"},
    "行业动量轮动系统":      {"sharpe": 0.401, "vol": 14.1, "freq": "月度",  "cat": "组合与轮动类"},
    "聪明因子动量+市场组合":  {"sharpe": 0.388, "vol": 8.2,  "freq": "月度",  "cat": "组合与轮动类"},
    "动量与反转+波动率组合":  {"sharpe": 0.375, "vol": 17.0, "freq": "月度",  "cat": "组合与轮动类"},
    "ESG因子动量策略":       {"sharpe": 0.559, "vol": 21.8, "freq": "月度",  "cat": "组合与轮动类", "note": "需外部数据"},
    "动量与风格轮动":        {"sharpe": -0.056, "vol": 10.0, "freq": "月度",  "cat": "组合与轮动类", "note": "已失效"},
    "原油预测股票收益":       {"sharpe": 0.599, "vol": 11.5, "freq": "月度", "cat": "跨市场与宏观类", "note": "需外部数据"},
    "合成借贷利率预测市场":   {"sharpe": 0.494, "vol": 13.7, "freq": "日度", "cat": "跨市场与宏观类"},
    "国家间价值因子（CAPE）": {"sharpe": 0.351, "vol": 20.2, "freq": "年度", "cat": "跨市场与宏观类", "note": "需外部数据"},
    "国家ETF配对交易":       {"sharpe": 0.257, "vol": 5.7,  "freq": "日度", "cat": "跨市场与宏观类", "note": "需外部数据"},
    "公司文件词汇密度":       {"sharpe": 0.688, "vol": 10.4, "freq": "月度", "cat": "另类数据类", "note": "需外部数据"},
    "公司文件正相似度":       {"sharpe": "N/A",  "vol": "N/A", "freq": "月度", "cat": "另类数据类", "note": "需外部数据"},
    "ESG+价格动量+随机优化": {"sharpe": "N/A",  "vol": "N/A", "freq": "月度", "cat": "另类数据类", "note": "需外部数据"},
    "股票配对交易":           {"sharpe": 0.634, "vol": 8.5,  "freq": "日度",   "cat": "特殊情境类"},
    "足球俱乐部股票套利":     {"sharpe": 0.515, "vol": 14.2, "freq": "日度",   "cat": "特殊情境类", "note": "需外部数据"},
    "分散度交易":             {"sharpe": 0.432, "vol": 8.1,  "freq": "月度",   "cat": "特殊情境类"},
    "波动率风险溢价":         {"sharpe": 0.637, "vol": 13.2, "freq": "月度",   "cat": "特殊情境类"},
    "趋势跟踪效应":           {"sharpe": 0.569, "vol": 15.2, "freq": "日度",   "cat": "特殊情境类"},
    "共同基金收益动量":       {"sharpe": 0.414, "vol": 13.6, "freq": "季度",   "cat": "特殊情境类"},
    "12月周期效应":           {"sharpe": 0.340, "vol": 43.7, "freq": "月度",   "cat": "特殊情境类"},
    "52周高点效应":           {"sharpe": 0.153, "vol": 19.0, "freq": "月度",   "cat": "特殊情境类"},
    "FSCORE+短期反转组合":    {"sharpe": 0.153, "vol": 17.6, "freq": "月度",   "cat": "特殊情境类"},
    "卖空兴趣效应（多空版）":  {"sharpe": 0.079, "vol": 6.6,  "freq": "月度",  "cat": "特殊情境类"},
    "资产增长+动量组合":      {"sharpe": 0.058, "vol": 25.1, "freq": "月度",   "cat": "特殊情境类"},
    "盈利公告+股票回购":      {"sharpe": -0.160, "vol": 0.1, "freq": "日度",   "cat": "特殊情境类", "note": "已失效"},
}

YAML_TO_REF = {
    "short_term_reversal_1w": "短期反转效应", "short_term_reversal_5d": "短期反转效应",
    "earnings_reversal_proxy": "财报发布期反转", "earnings_drift_reversal": "财报发布期反转",
    "small_cap_premium": "小市值溢价", "small_cap_market_cap": "小市值溢价", "small_cap_ind_neutral": "小市值溢价",
    "value_pb_low": "价值因子（账面市值比）", "value_ps_low": "价值因子（账面市值比）",
    "value_pe_low": "价值因子（账面市值比）", "value_pb_ind_neutral": "价值因子（账面市值比）", "value_combined": "价值因子（账面市值比）",
    "low_vol_returns_20": "低波动因子", "low_vol_pct_60": "低波动因子", "low_vol_hybrid": "低波动因子", "low_vol_ind_neutral": "低波动因子",
    "anti_beta_market_corr": "对抗Beta因子", "anti_beta_vol_adjusted": "对抗Beta因子",
    "basic_momentum_20d": "动量因子（基础版）", "basic_momentum_60d": "动量因子（基础版）", "basic_momentum_raw_20d": "动量因子（基础版）",
    "residual_momentum_ind_neut": "残差动量因子", "residual_momentum_demean": "残差动量因子",
    "consistent_momentum_6m": "一致动量策略", "consistent_momentum_filtered": "一致动量策略",
    "asset_growth_effect": "资产增长效应", "equity_growth_effect": "资产增长效应", "asset_growth_ind_neutral": "资产增长效应",
    "roa_effect_raw": "ROA效应", "roa_ind_neutral": "ROA效应", "roa_roe_combined": "ROA效应", "roa_roe_growth": "ROA效应",
    "earnings_premium_proxy": "盈利公告溢价", "earnings_surprise_momentum": "盈利公告溢价",
    "earnings_quality_ocf": "盈利质量因子", "earnings_quality_netprofit_margin": "盈利质量因子",
    "industry_momentum_60d": "行业动量轮动系统", "industry_momentum_20d": "行业动量轮动系统", "industry_momentum_risk_adj": "行业动量轮动系统",
    "smart_factor_momentum": "聪明因子动量+市场组合", "smart_factor_value_mom": "聪明因子动量+市场组合",
    "mom_rev_vol_combo": "动量与反转+波动率组合", "mom_rev_refined": "动量与反转+波动率组合",
    "style_rotation_simple": "动量与风格轮动",
    "synthetic_lending_rate": "合成借贷利率预测市场", "margin_sentiment": "合成借贷利率预测市场",
    "vol_risk_premium_proxy": "波动率风险溢价", "vol_risk_premium_stable": "波动率风险溢价",
    "trend_following_3m": "趋势跟踪效应", "trend_following_6m": "趋势跟踪效应", "trend_following_risk_adj": "趋势跟踪效应", "trend_following_ema_cross": "趋势跟踪效应",
    "high_52w_effect": "52周高点效应", "high_52w_risk_adj": "52周高点效应", "high_52w_momentum": "52周高点效应",
    "fscore_short_reversal": "FSCORE+短期反转组合", "fscore_simple": "FSCORE+短期反转组合", "fscore_reversal_combo": "FSCORE+短期反转组合",
    "sell_short_interest": "卖空兴趣效应（多空版）", "margin_change_momentum": "卖空兴趣效应（多空版）",
    "asset_growth_momentum": "资产增长+动量组合", "asset_growth_momentum_refined": "资产增长+动量组合",
    "dispersion_trade_proxy": "分散度交易", "fund_momentum_proxy": "共同基金收益动量",
    "december_effect_proxy": "12月周期效应",
    "month_end_proxy": "月末效应", "payday_proxy": "发薪日异常", "options_expiry_proxy": "期权到期周效应",
}

def _cat_of(n):
    return REFERENCE.get(n, {}).get("cat", "特殊情境类")

# ── helpers ──
from quant_core.evaluation import (
    annualized_volatility as _qc_ann_vol,
    sharpe_ratio as _qc_sharpe,
)


def compute_sharpe(s, af=252):
    if len(s) < 5 or s.std() == 0:
        return 0.0
    val = _qc_sharpe(s, periods_per_year=af)
    return 0.0 if np.isnan(val) else float(val)


def compute_vol(s, af=252):
    if len(s) < 5:
        return 0.0
    val = _qc_ann_vol(s, periods_per_year=af)
    return 0.0 if np.isnan(val) else float(val)

def fmt_custom(name, dr):
    return {"name":name,"sharpe":round(compute_sharpe(dr),3),"volatility":round(compute_vol(dr)*100,1),"annual_return":round(dr.mean()*252*100,2),"n_obs":len(dr)}

def load_data(start="2005-01-01", end="2026-06-08"):
    df = PROVIDER.load_price_data(universe="csi500", start_date=start, end_date=end)
    df = df.sort_values(["stock_code","trade_date"])
    df["returns"] = df.groupby("stock_code")["close"].pct_change()
    return df

# ═══════════════════════════════════════════════════════════════════
# Phase 1 — YAML 因子评估 (qgrid.strategy.run_from_yaml)
# ═══════════════════════════════════════════════════════════════════
def phase1_yaml(fast=True, pool="csi500", horizon=5):
    print(f"\n{'='*65}")
    print(f"  Phase 1: YAML 因子评估 (qgrid)  pool={pool} h={horizon} fast={fast}")
    print(f"{'='*65}")
    cfg = MiningConfig(name=f"academic_qgrid_{pool}_h{horizon}", pool=pool, horizon=horizon,
                       fast_mode=fast, force_oos=not fast, checkpoint=True, write_to_zoo=False,
                       output_dir=OUTPUT_DIR, verbose=True)
    results = run_from_yaml(RESEARCH_YAML, config=cfg)
    return [r.to_dict() if hasattr(r,'to_dict') else r for r in results]

# ═══════════════════════════════════════════════════════════════════
# Phase 2 — 日历策略
# ═══════════════════════════════════════════════════════════════════
def _month_end_effect(df):
    dates = sorted(df["trade_date"].unique()); td = set(pd.to_datetime(dates))
    dd = pd.DataFrame({"trade_date": list(td)}); dd["m"]=dd["trade_date"].dt.month; dd["y"]=dd["trade_date"].dt.year
    me, ms = set(), set()
    for (y,m), g in dd.groupby(["y","m"]):
        me.update(g.nlargest(3,"trade_date")["trade_date"].tolist())
        ms.update(g.nsmallest(3,"trade_date")["trade_date"].tolist())
    hd = me|ms; dr = []
    for d in sorted(td):
        dd2 = df[df["trade_date"]==d]
        if len(dd2)==0: continue
        dr.append(dd2["returns"].mean() if d in hd else 0.0)
    return pd.Series(dr, index=sorted(td)[-len(dr):])

def _payday_anomaly(df):
    dates = sorted(df["trade_date"].unique()); td = set(pd.to_datetime(dates))
    ps = set()
    for d in pd.to_datetime(dates):
        if d.day in (8,9,10,11,12) or d.day in (23,24,25,26,27): ps.add(d)
    dr = []
    for d in sorted(td):
        dd2 = df[df["trade_date"]==d]
        if len(dd2)==0: continue
        dr.append(dd2["returns"].mean() if d in ps else 0.0)
    return pd.Series(dr, index=sorted(td)[-len(dr):])

def _options_expiry_week(df):
    import calendar as cm
    dates = sorted(df["trade_date"].unique()); td = set(pd.to_datetime(dates))
    ew = set()
    for d in pd.to_datetime(dates):
        y,m = d.year, d.month; cal = cm.monthcalendar(y,m)
        if len(cal)<3: continue
        tf = None
        for wi, wk in enumerate(cal):
            if wi>=2 and wk[cm.FRIDAY]!=0: tf = pd.Timestamp(year=y, month=m, day=wk[cm.FRIDAY]); break
        if tf is None: continue
        for o in range(-3,4):
            c = tf+timedelta(days=o)
            if c in td: ew.add(c)
    dr = []
    for d in sorted(td):
        dd2 = df[df["trade_date"]==d]
        if len(dd2)==0: continue
        dr.append(dd2["returns"].mean() if d in ew else 0.0)
    return pd.Series(dr, index=sorted(td)[-len(dr):])

def _january_barometer(df):
    dates = sorted(df["trade_date"].unique()); td = set(pd.to_datetime(dates))
    dd = pd.DataFrame({"trade_date": list(td)}); dd["y"]=dd["trade_date"].dt.year; dd["m"]=dd["trade_date"].dt.month
    jr = {}
    for yr in range(2005,2027):
        jd = dd[(dd["y"]==yr)&(dd["m"]==1)]["trade_date"]
        if len(jd)==0: continue
        jd2 = df[df["trade_date"].isin(jd)]
        if len(jd2)==0: continue
        jr[yr] = (1+jd2.groupby("stock_code")["returns"].mean()).mean()-1
    sm = {yr:1 if r>0 else -1 for yr,r in jr.items()}
    dr = []
    for d in sorted(td):
        yr,m = d.year,d.month
        if m==1 or yr not in sm: continue
        dd2 = df[df["trade_date"]==d]
        if len(dd2)==0: continue
        dr.append(dd2["returns"].mean()*sm[yr])
    return pd.Series(dr, index=sorted(td)[-len(dr):])

def _december_cycle(df):
    dates = sorted(df["trade_date"].unique()); td = set(pd.to_datetime(dates))
    d1, d2 = set(), set()
    for d in pd.to_datetime(dates):
        if d.month!=12: continue
        if d.day<=15: d1.add(d)
        else: d2.add(d)
    dr = []
    for d in sorted(td):
        dd2 = df[df["trade_date"]==d]
        if len(dd2)==0: continue
        r = dd2["returns"].mean()
        if d in d1: dr.append(-r)
        elif d in d2: dr.append(r)
        else: dr.append(0.0)
    return pd.Series(dr, index=sorted(td)[-len(dr):])

def phase2_calendar(df):
    print(f"\n{'='*65}\n  Phase 2: 日历策略\n{'='*65}")
    r = []
    for name,func in [("月末效应",_month_end_effect),("发薪日异常",_payday_anomaly),
                       ("一月晴雨表",_january_barometer),("期权到期周效应",_options_expiry_week),
                       ("12月周期效应",_december_cycle)]:
        print(f"\n  ── {name} ──")
        try:
            dr = func(df); rr = fmt_custom(name, dr)
            print(f"    sharpe={rr['sharpe']:+.3f} vol={rr['volatility']:.1f}% ret={rr['annual_return']:.2f}% obs={rr['n_obs']}")
            r.append(rr)
        except Exception as e:
            print(f"    ✖ {e}")
    return r

# ═══════════════════════════════════════════════════════════════════
# Phase 3 — 复杂策略
# ═══════════════════════════════════════════════════════════════════
def _pairs_trading(df, lookback=60, z_entry=2.0):
    df = df.sort_values(["trade_date","stock_code"]).copy()
    dates = sorted(df["trade_date"].unique())
    if "industry" not in df.columns:
        try:
            ind = PROVIDER.load_industry_map(); df = df.merge(ind, on="stock_code", how="left")
        except: df["industry"]="ALL"
    dr = []; rd = [d for i,d in enumerate(dates) if i>=lookback and i%20==0][:15]
    for rebal in rd:
        hist = df[df["trade_date"]<rebal]
        if len(hist)<500: continue
        positions = {}
        for ind in (hist["industry"].unique() if "industry" in hist.columns else ["ALL"])[:8]:
            idf = hist[hist["industry"]==ind]; stocks = idf["stock_code"].unique()
            if len(stocks)<3: continue
            piv = idf.pivot_table(index="trade_date",columns="stock_code",values="close").dropna(axis=1, thresh=int(len(idf)*0.5))
            if piv.shape[1]<2: continue
            corr = piv.corr(); pf=0
            for i in range(corr.shape[1]):
                for j in range(i+1,corr.shape[1]):
                    if corr.iloc[i,j]<0.85 or pf>=3: continue
                    s1,s2=corr.columns[i],corr.columns[j]; s1d=piv[s1].dropna().values; s2d=piv[s2].dropna().values
                    ml=min(len(s1d),len(s2d))
                    if ml<lookback: continue
                    sp = s1d[-ml:]/s2d[-ml:]-1; sm,ss=sp.mean(),sp.std()
                    if ss==0: continue
                    z=(sp[-1]-sm)/ss
                    if z>z_entry: positions[s1],positions[s2]=-1,1; pf+=1
                    elif z<-z_entry: positions[s1],positions[s2]=1,-1; pf+=1
        if not positions: continue
        idx=dates.index(rebal); nd=[d for d in dates[idx+1:idx+21] if d in df["trade_date"].values]
        for d in nd:
            dd2=df[df["trade_date"]==d]; dd2=dd2[dd2["stock_code"].isin(positions.keys())]
            if len(dd2)==0: continue
            w=np.array([positions.get(s,0) for s in dd2["stock_code"]], dtype=float); ws=np.abs(w).sum()
            if ws>0: dr.append((dd2["returns"].values*(w/ws)).sum())
    return pd.Series(dr)

def _dispersion_trading(df):
    df=df.sort_values(["trade_date","stock_code"]).copy()
    dates=sorted(df["trade_date"].unique()); dr=[]
    for d in dates:
        dd2=df[df["trade_date"]==d]
        if len(dd2)<50: continue
        sv=dd2["returns"].std()
        hist=df[df["trade_date"]<=d]
        if len(hist)<252: continue
        du=sorted(hist["trade_date"].unique()); idx=du.index(d) if d in du else -1
        if idx<20: continue
        lb=hist[hist["trade_date"].isin(du[idx-20:idx+1])]
        mr=lb.groupby("trade_date").apply(lambda x:(x["close"]*x["volume"]).sum()/x["volume"].sum(),include_groups=False)
        mv=mr.std()
        if mv==0: continue
        sig=(sv-mv)/mv
        if sig>0.2: dr.append(abs(dd2["returns"].mean()))
        elif sig<-0.2: dr.append(-abs(dd2["returns"].mean()))
    return pd.Series(dr)

def _industry_momentum_rotation(df, top_k=5):
    dates=sorted(df["trade_date"].unique()); td=set(pd.to_datetime(dates))
    dd=pd.DataFrame({"trade_date":list(td)}); dd["ym"]=dd["trade_date"].dt.to_period("M")
    df=df.sort_values(["stock_code","trade_date"]).copy()
    if "industry" not in df.columns:
        try: ind=PROVIDER.load_industry_map(); df=df.merge(ind,on="stock_code",how="left")
        except: df["industry"]="unknown"
    dr=[]
    for ym,g in dd.groupby("ym"):
        md=sorted(g["trade_date"].tolist())
        if len(md)<3: continue
        rd=md[0]
        lbd2=df[(df["trade_date"]>=rd-timedelta(days=126))&(df["trade_date"]<rd)]
        if len(lbd2)<100: continue
        is2=lbd2.groupby(["industry","stock_code"]).agg(fc=("close","first"),lc=("close","last")).reset_index()
        is2["r"]=is2["lc"]/is2["fc"]-1
        im=is2.groupby("industry")["r"].mean().sort_values()
        if len(im)<top_k*2+1: continue
        li=set(im.index[-top_k:].tolist()); si=set(im.index[:top_k].tolist())
        sig={}; [sig.update({i:1}) for i in li]; [sig.update({i:-1}) for i in si]
        for d in md:
            dd2=df[df["trade_date"]==d].copy()
            if len(dd2)==0 or "industry" not in dd2.columns: continue
            dd2["w"]=dd2["industry"].map(sig).fillna(0); ws=dd2["w"].abs().sum()
            if ws>0: dr.append((dd2["returns"]*dd2["w"]/ws).sum())
    return pd.Series(dr)

def _mom_rev_vol_combo(df):
    df=df.sort_values(["trade_date","stock_code"]).copy()
    dates=sorted(df["trade_date"].unique()); dr=[]
    rd=[d for i,d in enumerate(dates) if i>=60 and i%20==0]
    for rebal in rd:
        hist=df[df["trade_date"]<rebal]
        if len(hist)<1000: continue
        sr=[]
        for code in hist["stock_code"].unique():
            sdf=hist[hist["stock_code"]==code].sort_values("trade_date")
            if len(sdf)<60: continue
            c=sdf["close"].dropna().values; r2=sdf["returns"].dropna().values
            if len(c)<22 or len(r2)<20: continue
            mom=c[-2]/c[-22]-1; rev=c[-2]/c[-7]-1 if len(c)>=7 else None; vol=r2[-20:].std()
            if rev is None: continue
            sr.append({"code":code,"mom":mom,"rev":rev,"vol":vol})
        if len(sr)<30: continue
        sdf=pd.DataFrame(sr).dropna()
        if len(sdf)<30: continue
        mh=ml=vt=rl=rh=None
        try:
            mh,ml=sdf["mom"].quantile(0.7),sdf["mom"].quantile(0.3)
            vt=sdf["vol"].quantile(0.5); rl=sdf["rev"].quantile(0.3); rh=sdf["rev"].quantile(0.7)
        except: continue
        lc=sdf[(sdf["mom"]>mh)&(sdf["rev"]<rl)&(sdf["vol"]<vt)]["code"].tolist()
        sc=sdf[(sdf["mom"]<ml)&(sdf["rev"]>rh)&(sdf["vol"]<vt)]["code"].tolist()
        sig={s:1 for s in lc}; [sig.update({s:-1}) for s in sc]
        idx=dates.index(rebal); nd=[d for d in dates[idx+1:idx+21] if d in df["trade_date"].values]
        for d in nd:
            dd2=df[df["trade_date"]==d]; dd2=dd2[dd2["stock_code"].isin(sig.keys())]
            if len(dd2)==0: continue
            w=dd2["stock_code"].map(sig).fillna(0).values.astype(float); ws=np.abs(w).sum()
            if ws>0: dr.append((dd2["returns"].values*(w/ws)).sum())
    return pd.Series(dr)

def phase3_complex(df):
    print(f"\n{'='*65}\n  Phase 3: 复杂策略\n{'='*65}")
    r=[]
    for name,func in [("股票配对交易",_pairs_trading),("分散度交易",_dispersion_trading),
                       ("行业动量轮动系统",_industry_momentum_rotation),("动量与反转+波动率组合",_mom_rev_vol_combo)]:
        print(f"\n  ── {name} ──")
        try:
            dr=func(df)
            if len(dr)>0: rr=fmt_custom(name,dr); print(f"    sharpe={rr['sharpe']:+.3f} vol={rr['volatility']:.1f}% ret={rr['annual_return']:.2f}% obs={rr['n_obs']}"); r.append(rr)
            else: print("    ✖ 无信号")
        except Exception as e:
            print(f"    ✖ {e}")
    return r

# ═══════════════════════════════════════════════════════════════════
# Phase 4 — 对比报告
# ═══════════════════════════════════════════════════════════════════
def build_comparison(yaml_res, cal_res, comp_res):
    ym={r["name"]:r for r in yaml_res}
    cm={r["name"]:r for r in cal_res+comp_res}
    f2s={}
    for yn,sn in YAML_TO_REF.items(): f2s.setdefault(sn,yn)
    comp=[]
    for cn,ref in REFERENCE.items():
        if ref.get("note")=="需外部数据":
            comp.append({"category":_cat_of(cn),"name":cn,"ref_sharpe":ref["sharpe"],"ref_vol":f'{ref["vol"]}%',"freq":ref["freq"],"actual_sharpe":"N/A","actual_vol":"N/A","status":"需外部数据","grade":"","verdict":"—"})
            continue
        act_s,act_v,status,grade,mp=None,None,"未评估","",""
        if cn in cm:
            s=cm[cn]; act_s=s.get("sharpe",0); act_v=s.get("volatility",0); status="回测完成"
        if cn in f2s:
            yn=f2s[cn]; m=ym.get(yn)
            if not m: # try all variants
                all_y=[k for k,v in YAML_TO_REF.items() if v==cn]; al=[ym.get(n) for n in all_y if n in ym]
                if al: m=max(al,key=lambda x:x.get("sharpe",-999))
            if m:
                act_s=act_s or m.get("sharpe",0)
                act_v=act_v or m.get("volatility",abs(m.get("max_drawdown",0)*100) or 15.0)
                grade=m.get("grade",""); mp=m.get("metric_path","") or m.get("source",""); status=f"YAML: {grade}"
        if act_s is None:
            comp.append({"category":_cat_of(cn),"name":cn,"ref_sharpe":ref["sharpe"],"ref_vol":f'{ref["vol"]}%',"freq":ref["freq"],"actual_sharpe":"—","actual_vol":"—","status":status,"grade":grade,"verdict":"—"})
            continue
        ref_s=ref["sharpe"]
        if isinstance(ref_s,(int,float)):
            if act_s>ref_s*0.7 and act_s<ref_s*1.3: v="✅ 符合预期"
            elif ref_s>0 and act_s>0: v="⚠️ 方向正确但偏弱" if act_s>ref_s*0.3 else "⚠️ 方向正确但很弱"
            elif ref_s<0 and act_s<0: v="✅ 符合失效预期"
            elif ref_s>0 and act_s<0: v="❌ 方向相反"
            elif ref_s<0 and act_s>0: v="❌ 预期失效但实际有效"
            else: v=f"Sharpe={act_s:+.3f}"
        else: v=f"Sharpe={act_s:+.3f}"
        if act_v is None: act_v=0.0
        comp.append({"category":_cat_of(cn),"name":cn,"ref_sharpe":ref_s,"ref_vol":f'{ref["vol"]}%',"freq":ref["freq"],"actual_sharpe":f"{act_s:+.3f}","actual_vol":f"{act_v:.1f}%","status":status,"grade":grade,"verdict":v})
    return comp

def print_report(comp):
    print(f"\n{'='*110}")
    print(f"  QuantGPT 学术因子验证报告 (qgrid)  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*110}")
    cc,matched,tot="",0,len(comp)
    for i in comp:
        if i["category"]!=cc:
            cc=i["category"]; print(f"\n  {'─'*100}\n  {cc}\n  {'─'*100}")
        if i["actual_sharpe"] not in ("N/A","—"): matched+=1
        print(f"    {i['name']:<22}  ref: S={str(i['ref_sharpe']):<6} V={i['ref_vol']:<6} 实测: S={i['actual_sharpe']:<8} V={i['actual_vol']:<6} {i['verdict']}")
    print(f"\n  {'='*50}\n  合计: {tot} 策略, 已评估: {matched}, 需外部数据: {tot-matched}\n  {'='*50}")

def save_md(path, comp, ts):
    cc=""; lines=[f"# QuantGPT 学术因子验证报告",f"",f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",f"**引擎**: qgrid (新版本代码路径)",f""]
    matched,tot=0,len(comp)
    for i in comp:
        if i["category"]!=cc: cc=i["category"]; lines.append(f"## {cc}"); lines.append(f""); lines.append(f"| 策略名称 | 参考 Sharpe | 参考 波动率 | 实测 Sharpe | 实测 波动率 | 裁定 |"); lines.append(f"|---------|-----------|-----------|------------|-----------|-----|")
        if i["actual_sharpe"] not in ("N/A","—"): matched+=1
        lines.append(f"| {i['name']} | {i['ref_sharpe']} | {i['ref_vol']} | {i['actual_sharpe']} | {i['actual_vol']} | {i['verdict']} |")
    lines.append(f""); lines.append(f"---"); lines.append(f"**统计**: {tot} 个策略中 {matched} 个已评估, {tot-matched} 个需外部数据")
    with open(path,"w") as f: f.write("\n".join(lines))

def main():
    import argparse
    p=argparse.ArgumentParser(description="QuantGPT 学术因子验证 (qgrid)")
    p.add_argument("--fast",action="store_true",default=True,help="快速模式")
    p.add_argument("--pool",default="csi500")
    p.add_argument("--horizon",type=int,default=5)
    p.add_argument("--skip-yaml",action="store_true")
    p.add_argument("--skip-custom",action="store_true")
    p.add_argument("--no-fast",action="store_true",help="关闭快速模式")
    a=p.parse_args()
    fast=a.fast and not a.no_fast
    print(f"{'#'*65}\n# QuantGPT 学术因子综合验证\n# pool={a.pool} h={a.horizon} fast={fast}\n# YAML: {'跳过' if a.skip_yaml else '评估'}\n# 自定义: {'跳过' if a.skip_custom else '评估'}\n{'#'*65}")
    print(f"\n  加载 CSI500 数据...")
    df=load_data()
    print(f"  已加载: {len(df):,} 行, {df['stock_code'].nunique()} 只股票")
    yr,cr,compr=[],[],[]
    if not a.skip_yaml: yr=phase1_yaml(fast=fast,pool=a.pool,horizon=a.horizon)
    if not a.skip_custom: cr=phase2_calendar(df)
    if not a.skip_custom: compr=phase3_complex(df)
    print(f"\n{'='*65}\n  Phase 4: 对比报告\n{'='*65}")
    comparison=build_comparison(yr,cr,compr)
    print_report(comparison)
    ts=datetime.now().strftime("%Y%m%d_%H%M%S")
    all_r=yr+cr+compr
    rp=os.path.join(OUTPUT_DIR,f"academic_qgrid_results_{ts}.json")
    save_json(all_r,rp,metadata={"generated_at":datetime.now().isoformat()})
    print(f"\n  ✅ 因子结果: {rp}")
    rp2=os.path.join(OUTPUT_DIR,f"academic_qgrid_report_{ts}.json")
    with open(rp2,"w") as f: json.dump({"generated_at":datetime.now().isoformat(),"pool":a.pool,"horizon":a.horizon,"fast_mode":fast,"total":len(REFERENCE),"evaluated":len([c for c in comparison if c["actual_sharpe"] not in ("N/A","—")]),"comparison":comparison},f,indent=2,ensure_ascii=False)
    print(f"  ✅ 报告 JSON: {rp2}")
    rp3=os.path.join(OUTPUT_DIR,f"academic_qgrid_report_{ts}.md")
    save_md(rp3,comparison,ts)
    print(f"  ✅ 报告 MD: {rp3}")
    print(f"\n{'='*65}\n  Done!\n{'='*65}")

if __name__=="__main__":
    main()
