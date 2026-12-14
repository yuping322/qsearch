#!/usr/bin/env python3
"""
QuantGPT 研究因子综合测试引擎

评估 research_factors.yaml 中按七大类别分类的所有因子，
运行 academic_backtest.py 的日历策略，
实现复杂策略（配对交易、分散度等），
输出与用户参考表对比的结构化报告。

用法:
    python strategies/run_research.py                    # 默认全量评估 (CSI500 h=5)
    python strategies/run_research.py --fast             # 快速模式 (跳过 OOS)
    python strategies/run_research.py --pool csi800      # 改用 CSI800
    python strategies/run_research.py --report-only      # 只看已有结果
"""

import json
import os
import sys
import time
import math
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

from qsearch.data.provider import DataProvider
from qsearch.strategy._config import MiningConfig, FactorSpec
from qsearch.strategy._runner import MiningResult, run_mining
from qsearch.strategy._loader import load_yaml

# ──── Config ──────────────────────────────────────────────────────
RESEARCH_YAML = os.path.join(os.path.dirname(__file__), "research_factors.yaml")
OUTPUT_DIR = "output"
PROVIDER = DataProvider()

# 用户参考表: {策略名: {sharpe, vol, freq}}
REFERENCE = {
    # 类别一
    "短期反转效应": {"sharpe": 0.816, "vol": 21.4, "freq": "周度"},
    "财报发布期反转": {"sharpe": 0.785, "vol": 25.7, "freq": "日度"},
    "月末效应": {"sharpe": 0.305, "vol": 7.2, "freq": "日度"},
    "发薪日异常": {"sharpe": 0.269, "vol": 3.8, "freq": "日度"},
    "期权到期周效应": {"sharpe": 0.452, "vol": 5.0, "freq": "周度"},
    "一月晴雨表": {"sharpe": 0.365, "vol": 7.4, "freq": "月度"},
    # 类别二
    "小市值溢价": {"sharpe": 0.747, "vol": 11.1, "freq": "年度"},
    "价值因子（账面市值比）": {"sharpe": 0.526, "vol": 11.9, "freq": "月度"},
    "低波动因子": {"sharpe": 0.717, "vol": 11.5, "freq": "月度"},
    "对抗Beta因子": {"sharpe": 0.594, "vol": 18.9, "freq": "月度"},
    "动量因子（基础版）": {"sharpe": -0.008, "vol": 21.8, "freq": "月度"},
    "残差动量因子": {"sharpe": 0.240, "vol": 9.7, "freq": "月度"},
    "一致动量策略": {"sharpe": 0.128, "vol": 28.8, "freq": "6个月"},
    # 类别三
    "资产增长效应": {"sharpe": 0.835, "vol": 10.2, "freq": "年度"},
    "R&D支出与股票收益": {"sharpe": 0.354, "vol": 8.1, "freq": "年度"},
    "ROA效应": {"sharpe": 0.155, "vol": 8.7, "freq": "月度"},
    "盈利公告溢价": {"sharpe": 0.192, "vol": 3.7, "freq": "月度"},
    "盈利质量因子": {"sharpe": -0.180, "vol": 28.7, "freq": "年度"},
    "应计项目异常": {"sharpe": -0.272, "vol": 13.7, "freq": "年度"},
    # 类别四
    "行业动量轮动系统": {"sharpe": 0.401, "vol": 14.1, "freq": "月度"},
    "聪明因子动量+市场组合": {"sharpe": 0.388, "vol": 8.2, "freq": "月度"},
    "动量与反转+波动率组合": {"sharpe": 0.375, "vol": 17.0, "freq": "月度"},
    "ESG因子动量策略": {"sharpe": 0.559, "vol": 21.8, "freq": "月度"},
    "动量与风格轮动": {"sharpe": -0.056, "vol": 10.0, "freq": "月度"},
    # 类别五
    "原油预测股票收益": {"sharpe": 0.599, "vol": 11.5, "freq": "月度"},
    "合成借贷利率预测市场": {"sharpe": 0.494, "vol": 13.7, "freq": "日度"},
    "国家间价值因子（CAPE）": {"sharpe": 0.351, "vol": 20.2, "freq": "年度"},
    "国家ETF配对交易": {"sharpe": 0.257, "vol": 5.7, "freq": "日度"},
    # 类别六
    "公司文件词汇密度": {"sharpe": 0.688, "vol": 10.4, "freq": "月度"},
    "公司文件正相似度": {"sharpe": "N/A", "vol": "N/A", "freq": "月度"},
    "ESG+价格动量+随机优化": {"sharpe": "N/A", "vol": "N/A", "freq": "月度"},
    # 类别七
    "股票配对交易": {"sharpe": 0.634, "vol": 8.5, "freq": "日度"},
    "足球俱乐部股票套利": {"sharpe": 0.515, "vol": 14.2, "freq": "日度"},
    "分散度交易": {"sharpe": 0.432, "vol": 8.1, "freq": "月度"},
    "波动率风险溢价": {"sharpe": 0.637, "vol": 13.2, "freq": "月度"},
    "趋势跟踪效应": {"sharpe": 0.569, "vol": 15.2, "freq": "日度"},
    "共同基金收益动量": {"sharpe": 0.414, "vol": 13.6, "freq": "季度"},
    "12月周期效应": {"sharpe": 0.340, "vol": 43.7, "freq": "月度"},
    "52周高点效应": {"sharpe": 0.153, "vol": 19.0, "freq": "月度"},
    "FSCORE+短期反转组合": {"sharpe": 0.153, "vol": 17.6, "freq": "月度"},
    "卖空兴趣效应（多空版）": {"sharpe": 0.079, "vol": 6.6, "freq": "月度"},
    "资产增长+动量组合": {"sharpe": 0.058, "vol": 25.1, "freq": "月度"},
    "盈利公告+股票回购": {"sharpe": -0.160, "vol": 0.1, "freq": "日度"},
}

# 策略名 → research_factors.yaml 中的因子名
STRAT_TO_FACTOR = {
    "短期反转效应": "short_term_reversal_1w",
    "财报发布期反转": "earnings_reversal_proxy",
    "小市值溢价": "small_cap_premium",
    "价值因子（账面市值比）": "value_bm",
    "低波动因子": "low_vol_returns_20",
    "对抗Beta因子": "anti_beta_market_corr",
    "动量因子（基础版）": "basic_momentum_20d",
    "残差动量因子": "residual_momentum_ind_neut",
    "一致动量策略": "consistent_momentum_6m",
    "资产增长效应": "asset_growth_effect",
    "ROA效应": "roa_effect_raw",
    "盈利公告溢价": "earnings_premium_proxy",
    "盈利质量因子": "earnings_quality_ocf",
    "趋势跟踪效应": "trend_following_3m",
    "52周高点效应": "high_52w_effect",
    "FSCORE+短期反转组合": "fscore_short_reversal",
    "资产增长+动量组合": "asset_growth_momentum",
    "波动率风险溢价": "vol_risk_premium_proxy",
    "动量与风格轮动": "style_rotation_simple",
    "聪明因子动量+市场组合": "smart_factor_momentum",
    "动量与反转+波动率组合": "mom_rev_vol_combo",
    "卖空兴趣效应（多空版）": "sell_short_interest",
    "分散度交易": "dispersion_trade_proxy",
    "共同基金收益动量": "fund_momentum_proxy",
}


def load_csi500(start="2005-01-01", end="2026-06-08"):
    df = PROVIDER.load_price_data(universe="csi500", start_date=start, end_date=end)
    df = df.sort_values(["stock_code", "trade_date"])
    df["returns"] = df.groupby("stock_code")["close"].pct_change()
    return df


from quant_core.evaluation import (
    annualized_volatility as _qc_ann_vol,
    sharpe_ratio as _qc_sharpe,
)


def compute_sharpe(series, annual_factor=252):
    if len(series) < 5 or series.std() == 0:
        return 0.0
    val = _qc_sharpe(series, periods_per_year=annual_factor)
    return 0.0 if np.isnan(val) else float(val)


def compute_volatility(series, annual_factor=252):
    if len(series) < 5:
        return 0.0
    val = _qc_ann_vol(series, periods_per_year=annual_factor)
    return 0.0 if np.isnan(val) else float(val)


def format_result(name: str, daily_ret: pd.Series) -> dict:
    sharpe = compute_sharpe(daily_ret)
    vol = compute_volatility(daily_ret)
    ann_ret = daily_ret.mean() * 252
    return {
        "name": name,
        "sharpe": round(sharpe, 3),
        "volatility": round(vol * 100, 1),
        "annual_return": round(ann_ret * 100, 2),
        "n_obs": len(daily_ret),
    }


# ═══════════════════════════════════════════════════════════════════
# Phase 1: YAML 因子评估
# ═══════════════════════════════════════════════════════════════════
def evaluate_yaml_factors(fast_mode=False, pool="csi500", horizon=5):
    print(f"\n{'='*65}")
    print(f"  Phase 1: 评估 research_factors.yaml (pool={pool} h={horizon})")
    print(f"{'='*65}")

    config = MiningConfig(
        name=f"research_{pool}_h{horizon}",
        pool=pool, horizon=horizon,
        fast_mode=fast_mode, force_oos=not fast_mode,
        checkpoint=True, write_to_zoo=False,
        output_dir=OUTPUT_DIR, verbose=True,
    )

    from qsearch.strategy._runner import run_from_yaml
    results = run_from_yaml(RESEARCH_YAML, config=config)
    return [r.to_dict() for r in results]


# ═══════════════════════════════════════════════════════════════════
# Phase 2: 日历策略回测
# ═══════════════════════════════════════════════════════════════════
def run_calendar_strategies(df):
    print(f"\n{'='*65}")
    print(f"  Phase 2: 日历策略回测")
    print(f"{'='*65}")
    results = []

    def month_end_effect(df):
        dates = sorted(df["trade_date"].unique())
        trading_days = set(pd.to_datetime(dates))
        date_df = pd.DataFrame({"trade_date": list(trading_days)})
        date_df["month"] = date_df["trade_date"].dt.month
        date_df["year"] = date_df["trade_date"].dt.year
        month_ends, month_starts = set(), set()
        for (yr, mon), grp in date_df.groupby(["year", "month"]):
            month_ends.update(grp.nlargest(3, "trade_date")["trade_date"].tolist())
            month_starts.update(grp.nsmallest(3, "trade_date")["trade_date"].tolist())
        hold_days = month_ends | month_starts
        daily_rets = []
        for d in sorted(trading_days):
            day_data = df[df["trade_date"] == d]
            if len(day_data) == 0: continue
            daily_rets.append(day_data["returns"].mean() if d in hold_days else 0.0)
        return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])

    def payday_anomaly(df):
        dates = sorted(df["trade_date"].unique())
        trading_days = set(pd.to_datetime(dates))
        payday_signals = set()
        for d in pd.to_datetime(dates):
            if d.day in (8,9,10,11,12) or d.day in (23,24,25,26,27):
                payday_signals.add(d)
        daily_rets = []
        for d in sorted(trading_days):
            day_data = df[df["trade_date"] == d]
            if len(day_data) == 0: continue
            daily_rets.append(day_data["returns"].mean() if d in payday_signals else 0.0)
        return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])

    def january_barometer(df):
        dates = sorted(df["trade_date"].unique())
        trading_days = set(pd.to_datetime(dates))
        df_dates = pd.DataFrame({"trade_date": list(trading_days)})
        df_dates["year"] = df_dates["trade_date"].dt.year
        df_dates["month"] = df_dates["trade_date"].dt.month
        jan_rets = {}
        for yr in range(2005, 2027):
            jan_days = df_dates[(df_dates["year"]==yr) & (df_dates["month"]==1)]["trade_date"]
            if len(jan_days)==0: continue
            jan_data = df[df["trade_date"].isin(jan_days)]
            if len(jan_data)==0: continue
            jan_cumul = (1 + jan_data.groupby("stock_code")["returns"].mean()).mean() - 1
            jan_rets[yr] = jan_cumul
        signal_map = {yr: 1 if ret>0 else -1 for yr,ret in jan_rets.items()}
        daily_rets = []
        for d in sorted(trading_days):
            yr, month = d.year, d.month
            if month==1 or yr not in signal_map: continue
            day_data = df[df["trade_date"]==d]
            if len(day_data)==0: continue
            daily_rets.append(day_data["returns"].mean() * signal_map[yr])
        return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])

    def options_expiry_week(df):
        import calendar
        dates = sorted(df["trade_date"].unique())
        trading_days = set(pd.to_datetime(dates))
        expiry_weeks = set()
        for d in pd.to_datetime(dates):
            yr, mon = d.year, d.month
            cal = calendar.monthcalendar(yr, mon)
            if len(cal)<3: continue
            third_fri = None
            for wi, wk in enumerate(cal):
                if wi>=2 and wk[calendar.FRIDAY]!=0:
                    third_fri = pd.Timestamp(year=yr, month=mon, day=wk[calendar.FRIDAY])
                    break
            if third_fri is None: continue
            for offset in range(-3, 4):
                c = third_fri + timedelta(days=offset)
                if c in trading_days: expiry_weeks.add(c)
        daily_rets = []
        for d in sorted(trading_days):
            day_data = df[df["trade_date"]==d]
            if len(day_data)==0: continue
            daily_rets.append(day_data["returns"].mean() if d in expiry_weeks else 0.0)
        return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])

    def december_cycle(df):
        dates = sorted(df["trade_date"].unique())
        trading_days = set(pd.to_datetime(dates))
        dec_first, dec_second = set(), set()
        for d in pd.to_datetime(dates):
            if d.month!=12: continue
            if d.day<=15: dec_first.add(d)
            else: dec_second.add(d)
        daily_rets = []
        for d in sorted(trading_days):
            day_data = df[df["trade_date"]==d]
            if len(day_data)==0: continue
            ret = day_data["returns"].mean()
            if d in dec_first: daily_rets.append(-ret)
            elif d in dec_second: daily_rets.append(ret)
            else: daily_rets.append(0.0)
        return pd.Series(daily_rets, index=sorted(trading_days)[-len(daily_rets):])

    strategies = [
        ("月末效应", month_end_effect),
        ("发薪日异常", payday_anomaly),
        ("一月晴雨表", january_barometer),
        ("期权到期周效应", options_expiry_week),
        ("12月周期效应", december_cycle),
    ]
    for name, func in strategies:
        print(f"\n  ── {name} ──")
        try:
            daily_ret = func(df)
            r = format_result(name, daily_ret)
            print(f"    sharpe={r['sharpe']:+.3f}  vol={r['volatility']:.1f}%  "
                  f"ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
            results.append(r)
        except Exception as e:
            print(f"    ✖ {name}: {e}")
    return results


# ═══════════════════════════════════════════════════════════════════
# Phase 3: 复杂策略
# ═══════════════════════════════════════════════════════════════════

def pairs_trading(df, lookback=60, z_entry=2.0, top_k=20):
    df = df.sort_values(["trade_date","stock_code"]).copy()
    dates = sorted(df["trade_date"].unique())
    if "industry" not in df.columns:
        try:
            ind_df = PROVIDER.load_industry_map()
            df = df.merge(ind_df, on="stock_code", how="left")
        except:
            df["industry"] = "ALL"
    daily_rets = []
    rebal_dates = [d for i,d in enumerate(dates) if i>=lookback and i%20==0]

    for rebal_date in rebal_dates[:10]:
        hist = df[df["trade_date"]<rebal_date]
        if len(hist)<500: continue
        inds = hist["industry"].unique() if "industry" in hist.columns else ["ALL"]
        positions = {}
        for ind in inds[:5]:
            ind_data = hist[hist["industry"]==ind]
            stocks = ind_data["stock_code"].unique()
            if len(stocks)<3: continue
            piv = ind_data.pivot_table(index="trade_date", columns="stock_code", values="close")
            piv = piv.dropna(axis=1, thresh=int(len(piv)*0.5))
            if piv.shape[1]<2: continue
            corr = piv.corr()
            pairs_found = 0
            for i in range(corr.shape[1]):
                for j in range(i+1, corr.shape[1]):
                    if corr.iloc[i,j] < 0.85 or pairs_found>=top_k//5: continue
                    s1, s2 = corr.columns[i], corr.columns[j]
                    s1d, s2d = piv[s1].dropna().values, piv[s2].dropna().values
                    ml = min(len(s1d), len(s2d))
                    if ml<lookback: continue
                    spread = s1d[-ml:]/s2d[-ml:] - 1
                    sm, ss = spread.mean(), spread.std()
                    if ss==0: continue
                    z = (spread[-1]-sm)/ss
                    if z>z_entry: positions[s1],positions[s2] = -1, 1; pairs_found+=1
                    elif z<-z_entry: positions[s1],positions[s2] = 1, -1; pairs_found+=1
        if not positions: continue
        idx = dates.index(rebal_date)
        nd = [d for d in dates[idx+1:idx+21] if d in df["trade_date"].values]
        for d in nd:
            day_data = df[df["trade_date"]==d]
            day_data = day_data[day_data["stock_code"].isin(positions.keys())]
            if len(day_data)==0: continue
            w = np.array([positions.get(s,0) for s in day_data["stock_code"]], dtype=float)
            ws = np.abs(w).sum()
            if ws>0: daily_rets.append((day_data["returns"].values * (w/ws)).sum())
    return pd.Series(daily_rets)


def dispersion_trading(df):
    df = df.sort_values(["trade_date","stock_code"]).copy()
    dates = sorted(df["trade_date"].unique())
    daily_rets = []
    for d in dates:
        day_data = df[df["trade_date"]==d]
        if len(day_data)<50: continue
        stock_vol = day_data["returns"].std()
        hist = df[df["trade_date"]<=d]
        if len(hist)<252: continue
        dates_u = sorted(hist["trade_date"].unique())
        idx = dates_u.index(d) if d in dates_u else -1
        if idx<20: continue
        lb_dates = dates_u[idx-20:idx+1]
        lookback = hist[hist["trade_date"].isin(lb_dates)]
        mkt_rets = lookback.groupby("trade_date").apply(
            lambda x: (x["close"]*x["volume"]).sum()/x["volume"].sum(), include_groups=False)
        mkt_vol = mkt_rets.std()
        if mkt_vol==0: continue
        signal = (stock_vol-mkt_vol)/mkt_vol
        if signal>0.2: daily_rets.append(abs(day_data["returns"].mean()))
        elif signal<-0.2: daily_rets.append(-abs(day_data["returns"].mean()))
    return pd.Series(daily_rets)


def buyback_earnings(df):
    df = df.sort_values(["trade_date","stock_code"]).copy()
    dates = sorted(df["trade_date"].unique())
    daily_rets = []
    rebal_dates = [d for i,d in enumerate(dates) if i>=60 and i%20==0]
    for rebal_date in rebal_dates[:20]:
        hist = df[df["trade_date"]<rebal_date]
        if len(hist)<500: continue
        stocks = hist["stock_code"].unique()
        sig = {}
        for code in stocks:
            sdf = hist[hist["stock_code"]==code].sort_values("trade_date")
            if len(sdf)<60: continue
            ed = sdf["eps"].dropna().values if "eps" in sdf.columns else None
            dv = sdf["dividend_yield"].dropna().values if "dividend_yield" in sdf.columns else None
            ret = sdf["returns"].dropna().values
            score = 0.0
            if ed is not None and len(ed)>=2: score += ed[-1]-ed[-2]
            if dv is not None and len(dv)>0: score += float(dv[-1])*10
            sig[code] = score
        if not sig: continue
        sig_s = pd.Series(sig)
        top, bot = sig_s.nlargest(len(sig_s)//5), sig_s.nsmallest(len(sig_s)//5)
        signal = {s:1 for s in top.index}
        for s in bot.index: signal[s] = -1
        idx = dates.index(rebal_date)
        nd = [d for d in dates[idx+1:idx+21] if d in df["trade_date"].values]
        for d in nd:
            day_data = df[df["trade_date"]==d]
            day_data = day_data[day_data["stock_code"].isin(signal.keys())]
            if len(day_data)==0: continue
            w = np.array([signal.get(s,0) for s in day_data["stock_code"]], dtype=float)
            ws = np.abs(w).sum()
            if ws>0: daily_rets.append((day_data["returns"].values * (w/ws)).sum())
    return pd.Series(daily_rets)


def run_complex_strategies(df):
    print(f"\n{'='*65}")
    print(f"  Phase 3: 复杂 Python 策略回测")
    print(f"{'='*65}")
    results = []

    print(f"\n  ── 股票配对交易 ──")
    try:
        dr = pairs_trading(df)
        if len(dr)>0:
            r = format_result("股票配对交易", dr)
            print(f"    sharpe={r['sharpe']:+.3f}  vol={r['volatility']:.1f}%  "
                  f"ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
            results.append(r)
        else:
            print("    ✖ 无有效信号")
    except Exception as e:
        print(f"    ✖ {e}")

    print(f"\n  ── 分散度交易 ──")
    try:
        dr = dispersion_trading(df)
        if len(dr)>0:
            r = format_result("分散度交易", dr)
            print(f"    sharpe={r['sharpe']:+.3f}  vol={r['volatility']:.1f}%  "
                  f"ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
            results.append(r)
    except Exception as e:
        print(f"    ✖ {e}")

    print(f"\n  ── 盈利公告+股票回购 ──")
    try:
        dr = buyback_earnings(df)
        if len(dr)>0:
            r = format_result("盈利公告+股票回购", dr)
            print(f"    sharpe={r['sharpe']:+.3f}  vol={r['volatility']:.1f}%  "
                  f"ret={r['annual_return']:.2f}%  obs={r['n_obs']}")
            results.append(r)
    except Exception as e:
        print(f"    ✖ {e}")

    return results


# ═══════════════════════════════════════════════════════════════════
# Phase 4: 报告生成
# ═══════════════════════════════════════════════════════════════════
def build_comparison(yaml_results, calendar_results, complex_results):
    factor_to_strat = {v:k for k,v in STRAT_TO_FACTOR.items()}
    factor_map = {r.get("name",""): r for r in yaml_results}
    strategy_map = {r["name"]: r for r in calendar_results+complex_results}

    # 加载已有的 academic 结果
    existing = {}
    for fn in os.listdir(OUTPUT_DIR):
        if fn.endswith("_results.json") and "academic" in fn:
            try:
                with open(os.path.join(OUTPUT_DIR, fn)) as f:
                    data = json.load(f)
                for r in (data.get("results",[]) if isinstance(data,dict) else data):
                    existing[r.get("name","")] = r
            except: pass

    comparison = []
    for cn_name, ref in REFERENCE.items():
        # 需要外部数据无法测试的
        if cn_name in ("原油预测股票收益","国家间价值因子（CAPE）","国家ETF配对交易",
                        "公司文件词汇密度","公司文件正相似度","ESG+价格动量+随机优化",
                        "足球俱乐部股票套利","R&D支出与股票收益"):
            comparison.append({
                "category": _get_category(cn_name),
                "name": cn_name,
                "ref_sharpe": ref["sharpe"],
                "ref_vol": f'{ref["vol"]}%' if ref["vol"]!="N/A" else "N/A",
                "freq": ref["freq"],
                "actual_sharpe": "N/A", "actual_vol": "N/A",
                "status": "需要外部数据", "verdict": "—",
            })
            continue

        factor_name = STRAT_TO_FACTOR.get(cn_name, "")
        matched = factor_map.get(factor_name, {})
        if not matched and factor_name in existing:
            matched = existing[factor_name]

        sharpe_actual = None
        if matched:
            sharpe_actual = matched.get("sharpe", 0)
            vol_actual = matched.get("volatility")
            if vol_actual is None: vol_actual = abs(matched.get("max_drawdown", 0)*100) or 15.0
            if vol_actual>100: vol_actual=15.0
            status = matched.get("metric_path","mock")
            grade = matched.get("grade","")
            verdict = grade
            if status=="mock": verdict+=" (mock)"
        elif cn_name in strategy_map:
            s = strategy_map[cn_name]
            sharpe_actual = s.get("sharpe",0)
            vol_actual = s.get("volatility",0)
            status = "回测完成"
            verdict = f"Sharpe={sharpe_actual:+.3f}"
        else:
            status = "未评估"; verdict = "—"; vol_actual=0

        comparison.append({
            "category": _get_category(cn_name),
            "name": cn_name,
            "ref_sharpe": ref["sharpe"],
            "ref_vol": f'{ref["vol"]}%',
            "freq": ref["freq"],
            "actual_sharpe": f"{sharpe_actual:+.3f}" if sharpe_actual is not None else "—",
            "actual_vol": f"{vol_actual:.1f}%",
            "status": status,
            "verdict": verdict,
        })

    return comparison

def _get_category(cn_name):
    if cn_name in ("短期反转效应","财报发布期反转","月末效应","发薪日异常",
                   "期权到期周效应","一月晴雨表"):
        return "类别一：市场异象类"
    if cn_name in ("小市值溢价","价值因子（账面市值比）","低波动因子",
                   "对抗Beta因子","动量因子（基础版）","残差动量因子","一致动量策略"):
        return "类别二：因子投资类"
    if cn_name in ("资产增长效应","R&D支出与股票收益","ROA效应",
                   "盈利公告溢价","盈利质量因子","应计项目异常"):
        return "类别三：基本面量化类"
    if cn_name in ("行业动量轮动系统","聪明因子动量+市场组合",
                   "动量与反转+波动率组合","ESG因子动量策略","动量与风格轮动"):
        return "类别四：组合与轮动类"
    if cn_name in ("原油预测股票收益","合成借贷利率预测市场",
                   "国家间价值因子（CAPE）","国家ETF配对交易"):
        return "类别五：跨市场与宏观类"
    if cn_name in ("公司文件词汇密度","公司文件正相似度","ESG+价格动量+随机优化"):
        return "类别六：另类数据类"
    return "类别七：特殊情境类"

def print_report(comparison):
    print(f"\n{'='*110}")
    print(f"  QuantGPT 学术因子综合验证报告")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*110}")

    current_cat = ""
    for item in comparison:
        cat = item["category"]
        if cat and cat!=current_cat:
            current_cat = cat
            print(f"\n  {'─'*100}")
            print(f"  {cat}")
            print(f"  {'─'*100}")

        ref_s = item["ref_sharpe"]
        ref_v = item["ref_vol"]
        act_s = item["actual_sharpe"]
        act_v = item["actual_vol"]
        ver = item["verdict"]

        match = ""
        if isinstance(ref_s, (int,float)) and act_s not in ("N/A","—"):
            try:
                a_s = float(act_s)
                if a_s>ref_s*0.7 and a_s<ref_s*1.3: match="✅"
                elif a_s>0 and ref_s>0: match="⚠️" if a_s>ref_s*0.3 else "❌"
                elif a_s<0 and ref_s<0: match="✅"
                else: match="❌"
            except: match="—"

        print(f"    {item['name']:<20}  ref: S={ref_s} V={ref_v:<6}  "
              f"实测: S={act_s} V={act_v:<6}  {match}  [{ver}]")


# ═══════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser(description="QuantGPT 研究因子综合测试引擎")
    parser.add_argument("--fast", action="store_true", help="快速模式")
    parser.add_argument("--pool", default="csi500", help="股票池")
    parser.add_argument("--horizon", type=int, default=5, help="预测周期")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-calendar", action="store_true")
    parser.add_argument("--no-complex", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    print("  Loading CSI500 data (2005-2026)...")
    df = load_csi500()
    print(f"  Loaded: {len(df):,} rows, {df['stock_code'].nunique()} stocks")

    yaml_res, cal_res, comp_res = [], [], []

    if not args.no_eval and not args.report_only:
        yaml_res = evaluate_yaml_factors(fast_mode=args.fast, pool=args.pool, horizon=args.horizon)

    if not args.no_calendar and not args.report_only:
        cal_res = run_calendar_strategies(df)

    if not args.no_complex and not args.report_only:
        comp_res = run_complex_strategies(df)

    # 保存结果
    all_results = yaml_res + cal_res + comp_res
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rp = os.path.join(OUTPUT_DIR, f"research_full_{ts}.json")
    with open(rp, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  ✅ 完整结果: {rp}")

    comparison = build_comparison(yaml_res, cal_res, comp_res)
    print_report(comparison)

    rp2 = os.path.join(OUTPUT_DIR, f"research_report_{ts}.json")
    with open(rp2, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "total": len(REFERENCE),
            "evaluated": len([c for c in comparison if c["actual_sharpe"] not in ("N/A","—")]),
            "comparison": comparison,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ 报告: {rp2}")

if __name__ == "__main__":
    main()
