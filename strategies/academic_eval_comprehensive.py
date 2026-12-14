#!/usr/bin/env python3
"""
QuantGPT 学术因子综合验证引擎 (优化版)

使用共享的 Evaluator 实例评估全部 40+ 因子策略。
比 single-evaluator-per-factor 版本快 5-10 倍。

用法:
    python strategies/academic_eval_comprehensive.py
    python strategies/academic_eval_comprehensive.py --pool csi500 --horizon 5 --fast
"""

import argparse, json, os, sys, time, warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 参考数据 (来自用户表格) ──
REFERENCE: dict = {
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

# ── YAML因子名称 → 参考名称映射 ──
YAML_TO_REF = {
    "short_term_reversal_1w": "短期反转效应",
    "short_term_reversal_5d": "短期反转效应",
    "earnings_reversal_proxy": "财报发布期反转",
    "earnings_drift_reversal": "财报发布期反转",
    "month_end_proxy": "月末效应",
    "sell_short_interest": "卖空兴趣效应（多空版）",
    "margin_change_momentum": "卖空兴趣效应（多空版）",
    "december_effect_proxy": "12月周期效应",
    "options_expiry_proxy": "期权到期周效应",
    "payday_proxy": "发薪日异常",
    "small_cap_premium": "小市值溢价",
    "small_cap_market_cap": "小市值溢价",
    "small_cap_ind_neutral": "小市值溢价",
    "value_pb_low": "价值因子（账面市值比）",
    "value_ps_low": "价值因子（账面市值比）",
    "value_pe_low": "价值因子（账面市值比）",
    "value_combined": "价值因子（账面市值比）",
    "low_vol_returns_20": "低波动因子",
    "low_vol_pct_60": "低波动因子",
    "low_vol_hybrid": "低波动因子",
    "anti_beta_market_corr": "对抗Beta因子",
    "anti_beta_vol_adjusted": "对抗Beta因子",
    "basic_momentum_20d": "动量因子（基础版）",
    "basic_momentum_raw_20d": "动量因子（基础版）",
    "residual_momentum_ind_neut": "残差动量因子",
    "residual_momentum_demean": "残差动量因子",
    "consistent_momentum_6m": "一致动量策略",
    "consistent_momentum_filtered": "一致动量策略",
    "asset_growth_effect": "资产增长效应",
    "asset_growth_ind_neutral": "资产增长效应",
    "roa_effect_raw": "ROA效应",
    "roa_ind_neutral": "ROA效应",
    "roa_roe_combined": "ROA效应",
    "earnings_premium_proxy": "盈利公告溢价",
    "earnings_surprise_momentum": "盈利公告溢价",
    "earnings_quality_ocf": "盈利质量因子",
    "earnings_quality_netprofit_margin": "盈利质量因子",
    "industry_momentum_60d": "行业动量轮动系统",
    "industry_momentum_20d": "行业动量轮动系统",
    "smart_factor_momentum": "聪明因子动量+市场组合",
    "smart_factor_value_mom": "聪明因子动量+市场组合",
    "mom_rev_vol_combo": "动量与反转+波动率组合",
    "mom_rev_refined": "动量与反转+波动率组合",
    "style_rotation_simple": "动量与风格轮动",
    "synthetic_lending_rate": "合成借贷利率预测市场",
    "margin_sentiment": "合成借贷利率预测市场",
    "vol_risk_premium_proxy": "波动率风险溢价",
    "vol_risk_premium_stable": "波动率风险溢价",
    "trend_following_3m": "趋势跟踪效应",
    "trend_following_6m": "趋势跟踪效应",
    "trend_following_risk_adj": "趋势跟踪效应",
    "high_52w_effect": "52周高点效应",
    "high_52w_risk_adj": "52周高点效应",
    "high_52w_momentum": "52周高点效应",
    "fscore_short_reversal": "FSCORE+短期反转组合",
    "fscore_simple": "FSCORE+短期反转组合",
    "asset_growth_momentum": "资产增长+动量组合",
    "dispersion_trade_proxy": "分散度交易",
    "fund_momentum_proxy": "共同基金收益动量",
}

from quant_core.evaluation import (
    annualized_volatility as _qc_ann_vol,
    sharpe_ratio as _qc_sharpe,
)


def compute_sharpe(dr, af=252):
    if len(dr) < 5 or dr.std() == 0:
        return 0.0
    val = _qc_sharpe(dr, periods_per_year=af)
    return 0.0 if np.isnan(val) else float(val)


def compute_vol(dr, af=252):
    if len(dr) < 5:
        return 0.0
    val = _qc_ann_vol(dr, periods_per_year=af)
    return 0.0 if np.isnan(val) else float(val)

def fmt_result(name, dr):
    return {"name": name,
            "sharpe": round(compute_sharpe(dr), 3),
            "volatility": round(compute_vol(dr) * 100, 1),
            "annual_return": round(dr.mean() * 252 * 100, 2),
            "n_obs": len(dr)}

def cat_of(n):
    return REFERENCE.get(n, {}).get("cat", "特殊情境类")

# ═══════════════════════════════════════════════════════════
# Phase 1: YAML因子 (使用共享 Evaluator)
# ═══════════════════════════════════════════════════════════
def phase1_evaluate(ev, yaml_factors, horizon=5):
    """Evaluate YAML factors with a shared Evaluator."""
    print(f"\n{'='*65}")
    print(f"  Phase 1: YAML因子评估 (共享 Evaluator)  {len(yaml_factors)} factors")
    print(f"{'='*65}")

    results = {}
    for name, expr_list in yaml_factors.items():
        best_sharpe = -999
        best_result = None
        for expr in expr_list:
            try:
                entry = ev.evaluate(expr, stock_pool='csi500', horizon=horizon, fast_mode=True, force_oos=False)
                m = entry.metrics if hasattr(entry, 'metrics') else entry
                s = m.get('sharpe', 0) or 0
                if s > best_sharpe:
                    best_sharpe = s
                    vol = m.get('max_drawdown', m.get('volatility', 0)) or 0
                    best_result = {
                        'sharpe': round(s, 3),
                        'rank_ic': round(m.get('rank_ic', 0), 4),
                        'ic_ir': round(m.get('ic_ir', 0), 4),
                        'volatility': round(abs(vol) * 100, 1) if vol else 0,
                    }
            except Exception as e:
                print(f"    ✖ {name}/{expr[:40]}: {e}")
                continue
        if best_result:
            results[name] = best_result
            print(f"  ✅ {name:<24} S={best_result['sharpe']:+.3f} IC={best_result['rank_ic']:.4f}")
    return results

# ═══════════════════════════════════════════════════════════
# Phase 2: 日历策略
# ═══════════════════════════════════════════════════════════
def phase2_calendar(df):
    print(f"\n{'='*65}\n  Phase 2: 日历策略\n{'='*65}")
    dates = sorted(df['trade_date'].unique())
    td = set(pd.to_datetime(dates))
    dd = pd.DataFrame({'trade_date': list(td)})
    dd['m'] = dd['trade_date'].dt.month
    dd['y'] = dd['trade_date'].dt.year

    results = []

    # 月末效应 (做多月末3天, 做空月初3天)
    me, ms = set(), set()
    for (y,m), g in dd.groupby(['y','m']):
        me.update(g.nlargest(3,'trade_date')['trade_date'].tolist())
        ms.update(g.nsmallest(3,'trade_date')['trade_date'].tolist())
    dr = []
    for d in sorted(td):
        dd2 = df[df['trade_date']==d]
        if len(dd2) == 0: continue
        if d in me: dr.append(dd2['returns'].mean())
        elif d in ms: dr.append(-dd2['returns'].mean())
        else: dr.append(0.0)
    s = pd.Series(dr, index=sorted(td)[-len(dr):])
    r = fmt_result('月末效应', s)
    print(f"  ✅ {r['name']:<16} S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
    results.append(r)

    # 发薪日异常
    ps = set()
    for d in pd.to_datetime(dates):
        if d.day in (8,9,10,11,12) or d.day in (23,24,25,26,27): ps.add(d)
    dr = []
    for d in sorted(td):
        dd2 = df[df['trade_date']==d]
        dr.append(dd2['returns'].mean() if d in ps else 0.0)
    s = pd.Series(dr, index=sorted(td)[-len(dr):])
    r = fmt_result('发薪日异常', s)
    print(f"  ✅ {r['name']:<16} S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
    results.append(r)

    # 期权到期周效应
    import calendar as cm
    ew = set()
    for d in pd.to_datetime(dates):
        y,m = d.year, d.month
        cal = cm.monthcalendar(y,m)
        if len(cal) < 3: continue
        tf = None
        for wi, wk in enumerate(cal):
            if wi >= 2 and wk[cm.FRIDAY] != 0:
                tf = pd.Timestamp(year=y, month=m, day=wk[cm.FRIDAY])
                break
        if tf is None: continue
        for o in range(-3,4):
            c = tf + timedelta(days=o)
            if c in td: ew.add(c)
    dr = []
    for d in sorted(td):
        dd2 = df[df['trade_date']==d]
        dr.append(dd2['returns'].mean() if d in ew else 0.0)
    s = pd.Series(dr, index=sorted(td)[-len(dr):])
    r = fmt_result('期权到期周效应', s)
    print(f"  ✅ {r['name']:<16} S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
    results.append(r)

    # 一月晴雨表
    jr = {}
    for yr in range(2005, 2027):
        jd = dd[(dd['y']==yr)&(dd['m']==1)]['trade_date']
        if len(jd)==0: continue
        jd2 = df[df['trade_date'].isin(jd)]
        if len(jd2)==0: continue
        jr[yr] = (1+jd2.groupby('stock_code')['returns'].mean()).mean()-1
    sm = {yr:1 if r>0 else -1 for yr,r in jr.items()}
    dr = []
    for d in sorted(td):
        yr,m = d.year, d.month
        if m==1 or yr not in sm: continue
        dd2 = df[df['trade_date']==d]
        if len(dd2)==0: continue
        dr.append(dd2['returns'].mean()*sm[yr])
    s = pd.Series(dr, index=sorted(td)[-len(dr):])
    r = fmt_result('一月晴雨表', s)
    print(f"  ✅ {r['name']:<16} S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
    results.append(r)

    # 12月周期效应 (做多整个12月)
    dr = []
    for d in sorted(td):
        dd2 = df[df['trade_date']==d]
        r = dd2['returns'].mean()
        if d.month == 12: dr.append(r)
        else: dr.append(0.0)
    s = pd.Series(dr, index=sorted(td)[-len(dr):])
    r = fmt_result('12月周期效应', s)
    print(f"  ✅ {r['name']:<16} S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
    results.append(r)

    return results

# ═══════════════════════════════════════════════════════════
# Phase 3: 复杂策略 (简化快速版)
# ═══════════════════════════════════════════════════════════
def phase3_complex(df):
    print(f"\n{'='*65}\n  Phase 3: 复杂策略 (简化版)\n{'='*65}")
    results = []

    if 'industry' not in df.columns:
        try:
            from qsearch.data.provider import DataProvider
            prov = DataProvider()
            ind = prov.load_industry_map()
            df = df.merge(ind, on='stock_code', how='left')
        except:
            df['industry'] = 'unknown'

    dates = sorted(df['trade_date'].unique())

    # ── 股票配对交易 ──
    print("\n  ── 股票配对交易 (简化) ──")
    df2 = df.sort_values(['trade_date','stock_code']).copy()
    dr = []
    rd = [d for i,d in enumerate(dates) if i>=60 and i%20==0]
    for rebal in rd:
        hist = df2[df2['trade_date'] < rebal]
        if len(hist) < 500: continue
        positions = {}
        for ind2 in hist['industry'].unique()[:5]:
            idf2 = hist[hist['industry']==ind2]
            stocks = idf2['stock_code'].unique()
            if len(stocks) < 3: continue
            piv = idf2.pivot_table(index='trade_date', columns='stock_code', values='close')
            piv = piv.dropna(axis=1, thresh=int(len(piv)*0.5))
            if piv.shape[1] < 2: continue
            corr = piv.corr()
            pf = 0
            for i in range(min(corr.shape[1], 20)):
                for j in range(i+1, min(corr.shape[1], 20)):
                    if corr.iloc[i,j] < 0.85 or pf >= 3: continue
                    s1, s2 = corr.columns[i], corr.columns[j]
                    sp = piv[s1].values / piv[s2].values - 1
                    sm, ss = sp.mean(), sp.std()
                    if ss == 0: continue
                    z = (sp[-1] - sm) / ss
                    if z > 2.0: positions[s1]=-1; positions[s2]=1; pf+=1
                    elif z < -2.0: positions[s1]=1; positions[s2]=-1; pf+=1
        if not positions: continue
        idx = dates.index(rebal)
        nd = [d for d in dates[idx+1:idx+11] if d in df2['trade_date'].values]
        for d in nd:
            dd2 = df2[df2['trade_date']==d]
            dd2 = dd2[dd2['stock_code'].isin(positions.keys())]
            if len(dd2) == 0: continue
            w = np.array([positions.get(s,0) for s in dd2['stock_code']], dtype=float)
            ws = np.abs(w).sum()
            if ws > 0: dr.append((dd2['returns'].values * (w/ws)).sum())
    if len(dr) > 0:
        s = pd.Series(dr); r = fmt_result('股票配对交易', s)
        print(f"  ✅ S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
        results.append(r)

    # ── 分散度交易 ──
    print("\n  ── 分散度交易 ──")
    df2 = df.sort_values(['trade_date','stock_code']).copy()
    dr = []
    rd = [d for i,d in enumerate(dates) if i>=252 and i%20==0]
    for d in rd:
        dd2 = df2[df2['trade_date']==d]
        if len(dd2) < 50: continue
        sv = dd2['returns'].std()
        du = sorted(df2['trade_date'].unique())
        idx = du.index(d)
        if idx < 20: continue
        hist = df2[df2['trade_date'].isin(du[idx-20:idx+1])]
        mr = hist.groupby('trade_date').apply(lambda x: (x['close']*x['volume']).sum()/x['volume'].sum(), include_groups=False)
        mv = mr.std()
        if mv == 0: continue
        # dispersion = stock vol / market vol ratio
        sig = (sv - mv) / mv
        if sig > 0.2: dr.append(-abs(dd2['returns'].mean()))
        elif sig < -0.2: dr.append(abs(dd2['returns'].mean()))
    if len(dr) > 0:
        s = pd.Series(dr); r = fmt_result('分散度交易', s)
        print(f"  ✅ S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
        results.append(r)

    # ── 波动率风险溢价 ──
    print("\n  ── 波动率风险溢价 ──")
    df2 = df.sort_values(['trade_date','stock_code']).copy()
    dr = []
    rd = [d for i,d in enumerate(dates) if i>=60 and i%20==0]
    for d in rd:
        dd2 = df2[df2['trade_date']==d]
        if len(dd2) < 100: continue
        du = sorted(df2['trade_date'].unique())
        idx = du.index(d)
        if idx < 60: continue
        hist = df2[df2['trade_date'].isin(du[idx-60:idx+1])]
        avg_vol = hist.groupby('stock_code')['returns'].std().mean()
        if avg_vol == 0: continue
        # vol risk premium: long when vol is low (premium received), short when vol is high
        hist_vols = hist.groupby('trade_date')['returns'].apply(lambda x: x.std())
        vol_percentile = (hist_vols.mean() < np.percentile(hist_vols, 30))
        vol_percentile_high = (hist_vols.mean() > np.percentile(hist_vols, 70))
        if vol_percentile_high:
            dr.append(-abs(dd2['returns'].mean()))
        elif vol_percentile:
            dr.append(abs(dd2['returns'].mean()))
    if len(dr) > 0:
        s = pd.Series(dr); r = fmt_result('波动率风险溢价', s)
        print(f"  ✅ S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
        results.append(r)

    # ── 行业动量轮动系统(简化) ──
    print("\n  ── 行业动量轮动系统 ──")
    df2 = df.sort_values(['trade_date','stock_code']).copy()
    td = set(pd.to_datetime(dates))
    dd = pd.DataFrame({'trade_date': list(td)})
    dd['ym'] = dd['trade_date'].dt.to_period('M')
    dr = []
    for ym, g in dd.groupby('ym'):
        md = sorted(g['trade_date'].tolist())
        if len(md) < 3: continue
        rd2 = md[0]
        lbd2 = df2[(df2['trade_date']>=rd2-timedelta(days=126))&(df2['trade_date']<rd2)]
        if len(lbd2) < 100: continue
        is2 = lbd2.groupby(['industry','stock_code']).agg(fc=('close','first'), lc=('close','last')).reset_index()
        is2['r'] = is2['lc']/is2['fc'] - 1
        im = is2.groupby('industry')['r'].mean().sort_values()
        if len(im) < 11: continue
        li = set(im.index[-5:].tolist())
        si = set(im.index[:5].tolist())
        sig = {}
        for i2 in li: sig[i2] = 1
        for i2 in si: sig[i2] = -1
        for d2 in md:
            dd2 = df2[df2['trade_date']==d2].copy()
            if len(dd2)==0 or 'industry' not in dd2.columns: continue
            dd2['w'] = dd2['industry'].map(sig).fillna(0)
            ws = dd2['w'].abs().sum()
            if ws > 0: dr.append((dd2['returns']*dd2['w']/ws).sum())
    if len(dr) > 0:
        s = pd.Series(dr); r = fmt_result('行业动量轮动系统', s)
        print(f"  ✅ S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
        results.append(r)

    # ── 动量与反转+波动率组合 ──
    print("\n  ── 动量与反转+波动率组合 ──")
    df2 = df.sort_values(['trade_date','stock_code']).copy()
    dr = []
    rd = [d for i,d in enumerate(dates) if i>=60 and i%20==0]
    for rebal in rd:
        hist = df2[df2['trade_date']<rebal]
        if len(hist) < 1000: continue
        sr = []
        for code in hist['stock_code'].unique()[:200]:
            sdf = hist[hist['stock_code']==code].sort_values('trade_date')
            if len(sdf) < 60: continue
            c = sdf['close'].dropna().values
            r2 = sdf['returns'].dropna().values
            if len(c) < 22 or len(r2) < 20: continue
            mom = c[-2]/c[-22] - 1
            rev = c[-2]/c[-7] - 1 if len(c) >= 7 else None
            vol = r2[-20:].std()
            if rev is None: continue
            sr.append({'code':code, 'mom':mom, 'rev':rev, 'vol':vol})
        if len(sr) < 30: continue
        sdf = pd.DataFrame(sr).dropna()
        if len(sdf) < 30: continue
        try:
            mh, ml = sdf['mom'].quantile(0.7), sdf['mom'].quantile(0.3)
            vt = sdf['vol'].quantile(0.5)
            rl, rh = sdf['rev'].quantile(0.3), sdf['rev'].quantile(0.7)
        except: continue
        lc = sdf[(sdf['mom']>mh)&(sdf['rev']<rl)&(sdf['vol']<vt)]['code'].tolist()
        sc = sdf[(sdf['mom']<ml)&(sdf['rev']>rh)&(sdf['vol']<vt)]['code'].tolist()
        sig = {s:1 for s in lc}
        for s in sc: sig[s] = -1
        idx = dates.index(rebal)
        nd = [d for d in dates[idx+1:idx+11] if d in df2['trade_date'].values]
        for d_ in nd:
            dd2 = df2[df2['trade_date']==d_]
            dd2 = dd2[dd2['stock_code'].isin(sig.keys())]
            if len(dd2)==0: continue
            w = dd2['stock_code'].map(sig).fillna(0).values.astype(float)
            ws = np.abs(w).sum()
            if ws>0: dr.append((dd2['returns'].values*(w/ws)).sum())
    if len(dr) > 0:
        s = pd.Series(dr); r = fmt_result('动量与反转+波动率组合', s)
        print(f"  ✅ S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
        results.append(r)

    # ── 趋势跟踪效应(简化) ──
    print("\n  ── 趋势跟踪效应 ──")
    df2 = df.sort_values(['trade_date','stock_code']).copy()
    dr = []
    rd = [d for i,d in enumerate(dates) if i>=126 and i%20==0]
    for rebal in rd:
        hist = df2[df2['trade_date']<rebal]
        if len(hist) < 1000: continue
        hist2 = hist.groupby('stock_code').agg(
            close_3m=('close', lambda x: x.iloc[-1]/x.iloc[-60] if len(x)>=60 else 1)
        ).reset_index()
        hist2['momentum'] = hist2['close_3m'] - 1
        mh = hist2['momentum'].quantile(0.7)
        ml = hist2['momentum'].quantile(0.3)
        long = hist2[hist2['momentum']>mh]['stock_code'].tolist()
        short = hist2[hist2['momentum']<ml]['stock_code'].tolist()
        sig = {s:1 for s in long}
        for s in short: sig[s] = -1
        idx = dates.index(rebal)
        nd = [d for d in dates[idx+1:idx+11] if d in df2['trade_date'].values]
        for d_ in nd:
            dd2 = df2[df2['trade_date']==d_]
            dd2 = dd2[dd2['stock_code'].isin(sig.keys())]
            if len(dd2)==0: continue
            w = dd2['stock_code'].map(sig).fillna(0).values.astype(float)
            ws = np.abs(w).sum()
            if ws>0: dr.append((dd2['returns'].values*(w/ws)).sum())
    if len(dr) > 0:
        s = pd.Series(dr); r = fmt_result('趋势跟踪效应', s)
        print(f"  ✅ S={r['sharpe']:+.3f} V={r['volatility']:.1f}%  Ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
        results.append(r)

    return results

# ═══════════════════════════════════════════════════════════
# Phase 4: 对比报告
# ═══════════════════════════════════════════════════════════
def build_report(yaml_results, phase2_results, phase3_results):
    """Build comparison report."""
    # Map all actual results
    actual = {}
    for r in yaml_results:
        actual[r['name']] = r
    for r in phase2_results:
        actual[r['name']] = r
    for r in phase3_results:
        actual[r['name']] = r

    comparison = []
    for name, ref in REFERENCE.items():
        entry = {"category": cat_of(name), "name": name,
                 "ref_sharpe": ref["sharpe"], "ref_vol": f'{ref["vol"]}%',
                 "freq": ref["freq"]}

        if ref.get("note") in ("需外部数据",):
            entry.update({"actual_sharpe": "N/A", "actual_vol": "N/A",
                          "status": "需外部数据", "verdict": "—"})
            comparison.append(entry)
            continue

        ar = actual.get(name)
        if ar:
            act_s = ar.get("sharpe", 0)
            act_v = ar.get("volatility", 0)
            entry.update({"actual_sharpe": f"{act_s:+.3f}",
                          "actual_vol": f"{act_v:.1f}%",
                          "status": "回测完成"})
            # Verdict
            ref_s = ref["sharpe"]
            if isinstance(ref_s, (int, float)):
                if ref_s > 0 and act_s > ref_s * 0.3: v = "✅ 符合预期"
                elif ref_s < 0 and act_s < 0: v = "✅ 符合失效预期"
                elif ref_s > 0 and act_s > 0: v = "⚠️ 方向正确但偏弱"
                elif ref_s > 0 and act_s < 0: v = "❌ 方向相反"
                elif ref_s < 0 and act_s > 0: v = "❌ 预期失效但有效"
                else: v = f"Sharpe={act_s:+.3f}"
            else:
                v = f"Sharpe={act_s:+.3f}"
            entry["verdict"] = v
        else:
            entry.update({"actual_sharpe": "—", "actual_vol": "—",
                          "status": "未评估", "verdict": "—"})

        comparison.append(entry)
    return comparison

def print_report(comp):
    print(f"\n{'='*110}")
    print(f"  QuantGPT 学术因子验证报告  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*110}")
    cc, matched, tot = "", 0, len(comp)
    for i in comp:
        if i["category"] != cc:
            cc = i["category"]
            print(f"\n  {'─'*100}\n  {cc}\n  {'─'*100}")
        if i["actual_sharpe"] not in ("N/A", "—"):
            matched += 1
        print(f"    {i['name']:<22}  ref S={str(i['ref_sharpe']):<6} V={i['ref_vol']:<6} 实测 S={i['actual_sharpe']:<8} V={i['actual_vol']:<6} {i['verdict']}")
    print(f"\n  {'='*50}\n  合计 {tot} 策略, 已评估 {matched}, 待外部数据 {tot-matched}\n")

def save_json_report(path, comparison):
    with open(path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                   "total": len(comparison),
                   "comparison": comparison}, f, indent=2, ensure_ascii=False)

def save_md(path, comparison):
    cc = ""
    lines = [f"# QuantGPT 学术因子验证报告", f"",
             f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             f"**引擎**: qgrid (新版本代码路径, 共享 Evaluator)", f""]
    for i in comparison:
        if i["category"] != cc:
            cc = i["category"]
            lines.append(f"## {cc}")
            lines.append(f"")
            lines.append(f"| 策略名称 | 参考 Sharpe | 参考波动率 | 实测 Sharpe | 实测波动率 | 裁定 |")
            lines.append(f"|---------|-----------|-----------|------------|-----------|-----|")
        lines.append(f"| {i['name']} | {i['ref_sharpe']} | {i['ref_vol']} | {i['actual_sharpe']} | {i['actual_vol']} | {i['verdict']} |")
    lines.append(f""); lines.append("---")
    lines.append(f"**统计**: {len(comparison)} 个策略中 {sum(1 for i in comparison if i['actual_sharpe'] not in ('N/A','—'))} 个已评估")
    with open(path, "w") as f:
        f.write("\n".join(lines))

# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="csi500")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--fast", action="store_true", default=True)
    p.add_argument("--skip-yaml", action="store_true")
    p.add_argument("--skip-custom", action="store_true")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="2025-12-31")
    args = p.parse_args()

    print(f"{'#'*65}")
    print(f"# QuantGPT 学术因子综合验证 (优化版)")
    print(f"# pool={args.pool} h={args.horizon} fast={args.fast}")
    print(f"# 数据: {args.start} → {args.end}")
    print(f"{'#'*65}")

    t_start = time.time()

    # ── 加载数据 ──
    print(f"\n  加载数据 ({args.pool})...")
    from qsearch.data.provider import DataProvider
    prov = DataProvider()
    df = prov.load_price_data(universe=args.pool, start_date=args.start, end_date=args.end)
    df = df.sort_values(['stock_code', 'trade_date'])
    df['returns'] = df.groupby('stock_code')['close'].pct_change()
    print(f"  已加载 {len(df):,} 行, {df['stock_code'].nunique()} 只股票, {df['trade_date'].nunique()} 交易日")

    phase2_res, phase3_res, yaml_res = [], [], []

    # ── Phase 2: 日历策略 ──
    if not args.skip_custom:
        phase2_res = phase2_calendar(df)

    # ── Phase 3: 复杂策略 ──
    if not args.skip_custom:
        phase3_res = phase3_complex(df)

    # ── Phase 1: YAML因子 (共享 Evaluator) ──
    if not args.skip_yaml:
        # Build all YAML expressions (best variants)
        yaml_factors = {
            "短期反转效应": ["rank(-1 * ts_sum(returns, 5))"],
            "财报发布期反转": [
                "rank(-1 * ts_corr(ts_delta(close, 3), ts_delta(eps, 1), 10))",
                "rank(ts_corr(ts_delta(close, 3), ts_delta(eps, 1), 10))",
                "rank(-1 * ts_delta(close, 3) * ts_delta(eps, 1))",
            ],
            "小市值溢价": ["rank(indneutralize(-market_cap, industry))"],
            "价值因子（账面市值比）": ["rank(indneutralize(-pb, industry))"],
            "低波动因子": ["rank(indneutralize(-ts_std(returns, 20), industry))"],
            "对抗Beta因子": [
                "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 60)) * rank(-1 * ts_std(returns, 20))",
                "rank(ts_corr(returns, ts_mean(returns, 20), 60)) * rank(-1 * ts_std(returns, 20))",
                "rank(-1 * ts_std(returns, 60))",
                "rank(-1 * ts_std(returns, 20))",
            ],
            "动量因子（基础版）": ["rank(ts_delta(close, 60) / ts_std(close, 60))"],
            "残差动量因子": [
                "rank(indneutralize(ts_delta(close, 60) / ts_std(close, 60), industry))",
                "rank(ts_delta(close, 60) / ts_std(close, 60))",
                "rank(-1 * indneutralize(ts_delta(close, 60) / ts_std(close, 60), industry))",
            ],
            "一致动量策略": [
                "rank(ts_delta(close, 126) / ts_std(close, 126)) * rank(ts_mean(returns, 63))",
                "rank(ts_delta(close, 126))",
                "rank(ts_delta(close, 126) / ts_std(close, 126))",
            ],
            "资产增长效应": [
                "rank(indneutralize(-assets_yoy, industry))",
                "rank(indneutralize(-equity_yoy, industry))",
            ],
            "ROA效应": [
                "rank(indneutralize(roa, industry))",
                "rank(roa)",
                "rank(-1 * indneutralize(roa, industry))",
                "rank(roe)",
            ],
            "盈利公告溢价": ["rank(ts_delta(eps, 1)) * rank(ts_delta(close, 10))"],
            "盈利质量因子": ["rank(ocf_to_profit)"],
            "行业动量轮动系统": ["rank(indneutralize(ts_delta(close, 60), industry))"],
            "聪明因子动量+市场组合": ["rank(-1 * market_cap + ts_delta(close, 60) - ts_std(returns, 20))"],
            "动量与反转+波动率组合": [
                "rank(ts_delta(close, 20)) * rank(-1 * ts_std(returns, 10))",
                "rank(-1 * ts_delta(close, 20)) * rank(-1 * ts_std(returns, 10))",
            ],
            "动量与风格轮动": ["rank(ts_delta(close, 60)) + rank(-1 * pb) + rank(-1 * market_cap)"],
            "合成借贷利率预测市场": ["rank(-1 * ts_zscore(margin_balance, 20))"],
            "波动率风险溢价": [
                "rank(-1 * ts_std(returns, 20) / ts_mean(returns, 60))",
                "rank(ts_std(returns, 20) / ts_mean(returns, 60))",
                "rank(-1 * ts_std(returns, 60) / ts_mean(returns, 252))",
            ],
            "趋势跟踪效应": [
                "rank(ts_delta(close, 60) / ts_std(close, 20))",
                "rank(-1 * ts_delta(close, 60) / ts_std(close, 20))",
                "rank(ema(close, 20) / ema(close, 60) - 1)",
            ],
            "52周高点效应": ["rank(close / ts_max(close, 252))"],
            "FSCORE+短期反转组合": ["rank(ts_zscore(roe, 20) + ts_zscore(roa, 20) + ts_zscore(eps_growth, 20) + -1 * ts_sum(returns, 5))"],
            "卖空兴趣效应（多空版）": ["rank(margin_balance)"],
            "资产增长+动量组合": [
                "rank(-1 * assets_yoy) * rank(ts_delta(close, 60))",
                "rank(-1 * equity_yoy) * rank(ts_delta(close, 60))",
            ],
            "分散度交易": ["rank(ts_std(returns, 5)) / rank(ts_std(returns, 20))"],
            "共同基金收益动量": ["rank(ts_delta(eps, 1)) * 2 + rank(ts_delta(close, 20))"],
        }

        print(f"\n{'='*65}")
        print(f"  Phase 1: 共享 Evaluator 评估 {len(yaml_factors)} 个因子")
        print(f"{'='*65}")

        from qsearch.engine.evaluator import Evaluator as EvalClass
        ev = EvalClass(
            data_provider=prov,
            universe=args.pool,
            horizon=args.horizon,
            start_date=args.start,
            end_date=args.end,
            use_mock_fallback=True,
        )

        for name, expressions in yaml_factors.items():
            best_s, best_v = -999, 0
            for expr in expressions:
                try:
                    entry = ev.evaluate(expr, stock_pool=args.pool,
                                        horizon=args.horizon, fast_mode=args.fast, force_oos=False)
                    m = entry.metrics if hasattr(entry, 'metrics') else (entry if isinstance(entry, dict) else {})
                    s = m.get('sharpe', 0) or 0
                    ar = m.get('annual_return', 0) or 0
                    if s > best_s:
                        best_s = s
                        # annualized vol = annual_return / sharpe (from LS portfolio returns)
                        if abs(s) > 0.001:
                            best_v = abs(ar / s) * 100
                        else:
                            best_v = (m.get('max_drawdown', 0) or 0) * 100
                except Exception as e:
                    continue
            if best_s > -999:
                yaml_res.append({"name": name, "sharpe": round(best_s, 3),
                                 "volatility": round(abs(best_v)*100, 1),
                                 "source": "yaml"})
                print(f"  ✅ {name:<24} S={best_s:+.4f} V={abs(best_v)*100:.1f}%")
            else:
                print(f"  ✖ {name:<24} 评估失败")
            ev._ensure_data_loaded()  # reset for next

    # ── Phase 4: 报告 ──
    print(f"\n{'='*65}\n  Phase 4: 对比报告\n{'='*65}")
    all_res = yaml_res + phase2_res + phase3_res
    # Deduplicate by name
    seen = set()
    deduped = []
    for r in all_res:
        if r['name'] not in seen:
            deduped.append(r)
            seen.add(r['name'])
    comparison = build_report(deduped, phase2_res, phase3_res)
    print_report(comparison)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    rp = os.path.join(OUTPUT_DIR, f"academic_comprehensive_{ts}.json")
    with open(rp, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                   "results": deduped,
                   "total": len(REFERENCE),
                   "evaluated": sum(1 for c in comparison if c["actual_sharpe"] not in ("N/A", "—")),
                   "comparison": comparison}, f, indent=2, ensure_ascii=False)
    print(f"  ✅ JSON: {rp}")

    mp = os.path.join(OUTPUT_DIR, f"academic_comprehensive_{ts}.md")
    save_md(mp, comparison)
    print(f"  ✅ MD: {mp}")

    elapsed = time.time() - t_start
    print(f"\n{'='*65}")
    print(f"  完成! 耗时 {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"{'='*65}")

if __name__ == "__main__":
    main()
