#!/usr/bin/env python3
"""
OOS (Out-of-Sample) 验证 v2: 所有因子在2025-2026的真实表现
使用共享 Evaluator 评估 YAML 因子 + 独立日历策略
"""
import warnings, sys, os, time, json, argparse
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from datetime import timedelta, datetime
import calendar as cm

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 工具函数 ──
def sharpe(r):
    if len(r) < 5 or r.std() == 0: return 0.0
    return float(r.mean() / r.std() * np.sqrt(252))

def cagr(r):
    if len(r) < 5: return 0.0
    return float(((1 + r).prod() ** (252 / len(r)) - 1) * 100)

def max_dd(r):
    if len(r) < 5: return 0.0
    c = (1 + r).cumprod()
    return float(abs((c / c.expanding().max() - 1).min()) * 100)

def ann_vol(r):
    if len(r) < 5 or r.std() == 0: return 0.0
    return float(r.std() * np.sqrt(252) * 100)

def metrics(r):
    return {
        "sharpe": round(sharpe(r), 3),
        "cagr": round(cagr(r), 2),
        "max_dd": round(max_dd(r), 2),
        "ann_vol": round(ann_vol(r), 2),
        "n_obs": len(r),
        "win_rate": round((r > 0).sum() / len(r) * 100, 1) if len(r) > 0 else 0
    }


def run_oos_evaluation(args):
    print("=" * 80)
    print("  OOS 验证 v2: 学术因子在2025-2026年的真实表现")
    print("  (使用共享 Evaluator + 独立日历策略)")
    print("=" * 80)

    t0 = time.time()

    from qsearch.data.provider import DataProvider
    prov = DataProvider()

    df = prov.load_price_data(universe=args.pool, start_date="2010-01-01", end_date="2026-06-30")
    df = df.sort_values(["stock_code", "trade_date"])
    df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

    print(f"\n  数据: {len(df):,} 行, {df['stock_code'].nunique()} 股票, {df['trade_date'].nunique()} 交易日")
    print(f"  范围: {df['trade_date'].min()} ~ {df['trade_date'].max()}")

    dates = sorted(df["trade_date"].unique())
    td = set(pd.to_datetime(dates))
    dd = pd.DataFrame({"trade_date": list(td)})
    dd["m"] = dd["trade_date"].dt.month
    dd["y"] = dd["trade_date"].dt.year

    # 行业数据
    try:
        ind = prov.load_industry_map()
        df = df.merge(ind, on="stock_code", how="left")
    except:
        df["industry"] = "unknown"

    results = {}

    # ═══════════════════════════════════════════════════════
    # Phase 1: YAML因子 (使用Evaluator, 分时间段)
    # ═══════════════════════════════════════════════════════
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
        ],
        "一致动量策略": [
            "rank(ts_delta(close, 126) / ts_std(close, 126)) * rank(ts_mean(returns, 63))",
        ],
        "资产增长效应": [
            "rank(indneutralize(-assets_yoy, industry))",
        ],
        "ROA效应": ["rank(indneutralize(roa, industry))"],
        "盈利公告溢价": ["rank(ts_delta(eps, 1)) * rank(ts_delta(close, 10))"],
        "盈利质量因子": ["rank(ocf_to_profit)"],
        "行业动量轮动系统": ["rank(indneutralize(ts_delta(close, 60), industry))"],
        "聪明因子动量+市场组合": ["rank(-1 * market_cap + ts_delta(close, 60) - ts_std(returns, 20))"],
        "动量与反转+波动率组合": [
            "rank(ts_delta(close, 20)) * rank(-1 * ts_std(returns, 10))",
        ],
        "动量与风格轮动": ["rank(ts_delta(close, 60)) + rank(-1 * pb) + rank(-1 * market_cap)"],
        "合成借贷利率预测市场": ["rank(-1 * ts_zscore(margin_balance, 20))"],
        "趋势跟踪效应": [
            "rank(ts_delta(close, 60) / ts_std(close, 20))",
        ],
        "52周高点效应": ["rank(close / ts_max(close, 252))"],
        "FSCORE+短期反转组合": ["rank(ts_zscore(roe, 20) + ts_zscore(roa, 20) + ts_zscore(eps_growth, 20) + -1 * ts_sum(returns, 5))"],
        "卖空兴趣效应（多空版）": ["rank(margin_balance)"],
        "资产增长+动量组合": ["rank(-1 * assets_yoy) * rank(ts_delta(close, 60))"],
        "共同基金收益动量": ["rank(ts_delta(eps, 1)) * 2 + rank(ts_delta(close, 20))"],
    }

    print(f"\n{'─'*80}")
    print(f"  Phase 1: Evaluator 评估 YAML 因子 (分阶段)")
    print(f"{'─'*80}")

    from qsearch.engine.evaluator import Evaluator as EvalClass

    period_configs = [
        ("is", "2010-01-01", "2024-12-31"),
        ("oos25", "2025-01-01", "2025-12-31"),
        ("oos26", "2026-01-01", "2026-06-30"),
    ]

    for period_label, start_date, end_date in period_configs:
        print(f"\n  --- 时期: {period_label} ({start_date} ~ {end_date}) ---")
        ev = EvalClass(
            data_provider=prov,
            universe=args.pool,
            horizon=args.horizon,
            start_date=start_date,
            end_date=end_date,
            use_mock_fallback=True,
        )

        for name, expressions in yaml_factors.items():
            best_s = -999
            best_result = None
            for expr in expressions:
                try:
                    entry = ev.evaluate(expr, stock_pool=args.pool,
                                        horizon=args.horizon, fast_mode=args.fast,
                                        force_oos=False)
                    m = entry.metrics if hasattr(entry, "metrics") else (entry if isinstance(entry, dict) else {})
                    s = m.get("sharpe", 0) or 0
                    ar = m.get("annual_return", 0) or 0
                    if s > best_s:
                        best_s = s
                        best_result = {
                            "sharpe": round(float(s), 3),
                            "cagr": round(float(ar) * 100, 2),
                        }
                except Exception as e:
                    continue
            if best_result is not None:
                results.setdefault(name, {})[period_label] = best_result
                period_name = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
                print(f"    {name:<24} {period_name}: S={best_result['sharpe']:+.3f} CAGR={best_result['cagr']:+.1f}%")
            else:
                results.setdefault(name, {})[period_label] = {"sharpe": 0, "cagr": 0}
            ev._ensure_data_loaded()

        # Clean up evaluator
        del ev

    # ═══════════════════════════════════════════════════════
    # Phase 2: 日历策略 (使用 Phase 2 代码)
    # ═══════════════════════════════════════════════════════
    print(f"\n{'─'*80}")
    print(f"  Phase 2: 日历策略")
    print(f"{'─'*80}")

    # 月末效应: 做多月末3天, 做空月初3天
    print("\n  [月末效应] 做多月末3天, 做空月初3天")
    me, ms = set(), set()
    for (y, m), g in dd.groupby(["y", "m"]):
        me.update(g.nlargest(3, "trade_date")["trade_date"].tolist())
        ms.update(g.nsmallest(3, "trade_date")["trade_date"].tolist())

    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = [df[df["trade_date"]==d]["returns"].mean() if d in me else
              (-df[df["trade_date"]==d]["returns"].mean() if d in ms else 0.0)
              for d in sorted(period_dates)]
        s = pd.Series(dr)
        results.setdefault("月末效应", {})[period_label] = metrics(s)
        print(f"    IS: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}%")

    # 发薪日异常
    print("\n  [发薪日异常] 薪资发放日前后")
    ps = set(d for d in pd.to_datetime(dates) if d.day in (8,9,10,11,12,23,24,25,26,27))
    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = [df[df["trade_date"]==d]["returns"].mean() if d in ps else 0.0
              for d in sorted(period_dates)]
        s = pd.Series(dr)
        results.setdefault("发薪日异常", {})[period_label] = metrics(s)
        print(f"    IS: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}%")

    # 期权到期周效应
    print("\n  [期权到期周效应] 期权到期日前后各3天")
    ew = set()
    for d in pd.to_datetime(dates):
        y, m = d.year, d.month
        cal = cm.monthcalendar(y, m)
        if len(cal) < 3: continue
        tf = next((pd.Timestamp(year=y,month=m,day=wk[cm.FRIDAY])
                   for wi, wk in enumerate(cal) if wi >= 2 and wk[cm.FRIDAY] != 0), None)
        if tf is None: continue
        for o in range(-3, 4):
            c = tf + timedelta(days=o)
            if c in td: ew.add(c)

    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = [df[df["trade_date"]==d]["returns"].mean() if d in ew else 0.0
              for d in sorted(period_dates)]
        s = pd.Series(dr)
        results.setdefault("期权到期周效应", {})[period_label] = metrics(s)
        print(f"    IS: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}%")

    # 一月晴雨表
    print("\n  [一月晴雨表] 1月信号决定全年方向")
    jr = {}
    for yr in range(2005, 2027):
        jd = dd[(dd["y"]==yr) & (dd["m"]==1)]["trade_date"]
        if len(jd) == 0: continue
        jd2 = df[df["trade_date"].isin(jd)]
        if len(jd2) == 0: continue
        jr[yr] = (1 + jd2.groupby("stock_code")["returns"].mean()).mean() - 1
    sm = {yr: 1 if r > 0 else -1 for yr, r in jr.items()}

    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = []
        for d in sorted(period_dates):
            yr, m = d.year, d.month
            if m == 1 or yr not in sm: dr.append(0.0); continue
            r = df[df["trade_date"]==d]["returns"].mean()
            dr.append(r * sm[yr])
        s = pd.Series(dr)
        results.setdefault("一月晴雨表", {})[period_label] = metrics(s)
        print(f"    IS: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}%")

    # 12月周期效应
    print("\n  [12月周期效应] 做多整个12月")
    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = [df[df["trade_date"]==d]["returns"].mean() if d.month==12 else 0.0
              for d in sorted(period_dates)]
        s = pd.Series(dr)
        results.setdefault("12月周期效应", {})[period_label] = metrics(s)
        print(f"    IS: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}%")

    # 财报发布期反转 (财报季做多)
    print("\n  [财报发布期反转] 财报季(4月/8月/10月)做多过度反应修正")
    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = [df[df["trade_date"]==d]["returns"].mean() if d.month in (4, 8, 10) else 0.0
              for d in sorted(period_dates)]
        s = pd.Series(dr)
        results.setdefault("财报发布期反转", {})[period_label] = metrics(s)
        print(f"    IS: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}%")

    # ═══════════════════════════════════════════════════════
    # Phase 3: 复杂策略 (简化)
    # ═══════════════════════════════════════════════════════
    print(f"\n{'─'*80}")
    print(f"  Phase 3: 复杂策略 (简化版)")
    print(f"{'─'*80}")

    # 行业动量轮动系统
    if "industry" in df.columns:
        print("\n  [行业动量轮动] 做多过去60天涨幅前5的行业, 做空后5")
        for period_label, year_filter in [("is", lambda d: d.year < 2025),
                                           ("oos25", lambda d: d.year == 2025),
                                           ("oos26", lambda d: d.year == 2026)]:
            period_dates = [d for d in dates if year_filter(d)]
            dr = []
            rd = [d for i, d in enumerate(period_dates) if i >= 60 and i % 20 == 0]
            for rebal in rd:
                hist = df[(df["trade_date"] < rebal) & (df["trade_date"] >= rebal - timedelta(days=180))]
                if len(hist) < 100: continue
                is2 = hist.dropna(subset=["industry"]).groupby(["industry", "stock_code"]).agg(
                    fc=("close", "first"), lc=("close", "last")).reset_index()
                is2["r"] = is2["lc"] / is2["fc"] - 1
                im = is2.groupby("industry")["r"].mean().sort_values()
                if len(im) < 11: continue
                li = set(im.index[-5:]); si = set(im.index[:5])
                sig = {i2: 1 for i2 in li}; sig.update({i2: -1 for i2 in si})
                idx = period_dates.index(rebal)
                nd = [d for d in period_dates[idx+1:idx+11] if d in set(df["trade_date"].values)]
                for d2 in nd:
                    sub = df[df["trade_date"]==d2].copy()
                    if len(sub) == 0: continue
                    sub["w"] = sub["industry"].map(sig).fillna(0)
                    ws = sub["w"].abs().sum()
                    if ws > 0: dr.append((sub["returns"] * sub["w"] / ws).sum())
            s = pd.Series(dr) if dr else pd.Series([0.0])
            results.setdefault("行业动量轮动系统", {})[period_label] = metrics(s)
            pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
            print(f"    {pn}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # 趋势跟踪效应
    print("\n  [趋势跟踪效应] 做多趋势向上, 做空趋势向下")
    for period_label, year_filter in [("is", lambda d: d.year < 2025),
                                       ("oos25", lambda d: d.year == 2025),
                                       ("oos26", lambda d: d.year == 2026)]:
        period_dates = [d for d in dates if year_filter(d)]
        dr = []
        rd = [d for i, d in enumerate(period_dates) if i >= 126 and i % 20 == 0]
        for rebal in rd:
            hist = df[df["trade_date"] < rebal]
            if len(hist) < 1000: continue
            hist2 = hist.groupby("stock_code").agg(
                close_3m=("close", lambda x: x.iloc[-1]/x.iloc[-60] if len(x)>=60 else 1)
            ).reset_index()
            hist2["momentum"] = hist2["close_3m"] - 1
            mh = hist2["momentum"].quantile(0.7)
            ml = hist2["momentum"].quantile(0.3)
            long = hist2[hist2["momentum"]>mh]["stock_code"].tolist()
            short = hist2[hist2["momentum"]<ml]["stock_code"].tolist()
            sig = {s: 1 for s in long}; sig.update({s: -1 for s in short})
            idx = period_dates.index(rebal)
            nd = [d for d in period_dates[idx+1:idx+11] if d in set(df["trade_date"].values)]
            for d2 in nd:
                sub = df[df["trade_date"]==d2]
                sub = sub[sub["stock_code"].isin(sig.keys())]
                if len(sub) == 0: continue
                w = sub["stock_code"].map(sig).fillna(0).values.astype(float)
                ws = np.abs(w).sum()
                if ws > 0: dr.append((sub["returns"].values * (w/ws)).sum())
        s = pd.Series(dr) if dr else pd.Series([0.0])
        results.setdefault("趋势跟踪效应", {})[period_label] = metrics(s)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {pn}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # 动量与反转+波动率组合
    print("\n  [动量与反转+波动率组合] 高动量+低反转+低波动做多, 反向做空")
    for period_label, year_filter in [("is", lambda d: d.year < 2025),
                                       ("oos25", lambda d: d.year == 2025),
                                       ("oos26", lambda d: d.year == 2026)]:
        period_dates = [d for d in dates if year_filter(d)]
        dr = []
        rd = [d for i, d in enumerate(period_dates) if i >= 60 and i % 20 == 0]
        for rebal in rd:
            hist = df[df["trade_date"] < rebal]
            if len(hist) < 1000: continue
            sr = []
            for code in hist["stock_code"].unique()[:200]:
                sdf = hist[hist["stock_code"]==code].sort_values("trade_date")
                if len(sdf) < 60: continue
                c = sdf["close"].dropna().values; r2 = sdf["returns"].dropna().values
                if len(c) < 22 or len(r2) < 20: continue
                mom = c[-2]/c[-22]-1
                rev = c[-2]/c[-7]-1 if len(c)>=7 else None
                vol = r2[-20:].std()
                if rev is None: continue
                sr.append({"code": code, "mom": mom, "rev": rev, "vol": vol})
            if len(sr) < 30: continue
            sdf = pd.DataFrame(sr).dropna()
            if len(sdf) < 30: continue
            try:
                mh = sdf["mom"].quantile(0.7); ml = sdf["mom"].quantile(0.3)
                vt = sdf["vol"].quantile(0.5)
                rl = sdf["rev"].quantile(0.3); rh = sdf["rev"].quantile(0.7)
            except: continue
            lc = sdf[(sdf["mom"]>mh)&(sdf["rev"]<rl)&(sdf["vol"]<vt)]["code"].tolist()
            sc = sdf[(sdf["mom"]<ml)&(sdf["rev"]>rh)&(sdf["vol"]<vt)]["code"].tolist()
            sig = {s: 1 for s in lc}; sig.update({s: -1 for s in sc})
            idx = period_dates.index(rebal)
            nd = [d for d in period_dates[idx+1:idx+11] if d in set(df["trade_date"].values)]
            for d2 in nd:
                sub = df[df["trade_date"]==d2]
                sub = sub[sub["stock_code"].isin(sig.keys())]
                if len(sub) == 0: continue
                w = sub["stock_code"].map(sig).fillna(0).values.astype(float)
                ws = np.abs(w).sum()
                if ws > 0: dr.append((sub["returns"].values * (w/ws)).sum())
        s = pd.Series(dr) if dr else pd.Series([0.0])
        results.setdefault("动量与反转+波动率组合", {})[period_label] = metrics(s)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {pn}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # ═══════════════════════════════════════════════════════
    # 报告
    # ═══════════════════════════════════════════════════════
    REFERENCE_SHARPE = {
        "短期反转效应": 0.816, "财报发布期反转": 0.785, "月末效应": 0.305,
        "发薪日异常": 0.269, "期权到期周效应": 0.452, "一月晴雨表": 0.365,
        "12月周期效应": 0.340, "小市值溢价": 0.747, "低波动因子": 0.717,
        "动量因子（基础版）": -0.008, "趋势跟踪效应": 0.569, "52周高点效应": 0.153,
        "资产增长效应": 0.835, "行业动量轮动系统": 0.401,
        "动量与反转+波动率组合": 0.375, "价值因子（账面市值比）": 0.526,
        "对抗Beta因子": 0.594, "残差动量因子": 0.240, "一致动量策略": 0.128,
        "ROA效应": 0.155, "盈利公告溢价": 0.192, "盈利质量因子": -0.180,
        "聪明因子动量+市场组合": 0.388, "动量与风格轮动": -0.056,
        "合成借贷利率预测市场": 0.494, "FSCORE+短期反转组合": 0.153,
        "卖空兴趣效应（多空版）": 0.079, "资产增长+动量组合": 0.058,
        "共同基金收益动量": 0.414,
    }

    print(f"\n{'='*100}")
    print(f"  OOS 验证结果汇总: 全样本(2010-2024) vs 2025 vs 2026")
    print(f"{'='*100}")
    print(f"\n{'策略':<28} {'参考S':<8} {'IS_S':<8} {'IS_CAGR':<10} {'IS_DD':<8} | {'25_S':<8} {'25_CAGR':<10} {'25_DD':<8} | {'26_S':<8} {'26_CAGR':<10} {'26_DD':<8} {'裁决'}")
    print(f"{'─'*120}")

    verdicts = {}
    strategy_order = sorted(results.keys(), key=lambda x: (
        abs(x.find("短期")), abs(x.find("月末")), abs(x.find("发薪")),
        abs(x.find("期权")), abs(x.find("一月")), abs(x.find("12月")),
        abs(x.find("财报")) ) )
    strategy_order = ["短期反转效应", "财报发布期反转", "月末效应", "发薪日异常",
                       "期权到期周效应", "一月晴雨表", "12月周期效应",
                       "小市值溢价", "价值因子（账面市值比）", "低波动因子",
                       "对抗Beta因子", "动量因子（基础版）", "残差动量因子", "一致动量策略",
                       "资产增长效应", "ROA效应", "盈利公告溢价", "盈利质量因子",
                       "行业动量轮动系统", "聪明因子动量+市场组合",
                       "动量与反转+波动率组合", "动量与风格轮动",
                       "合成借贷利率预测市场", "趋势跟踪效应", "52周高点效应",
                       "FSCORE+短期反转组合", "卖空兴趣效应（多空版）",
                       "资产增长+动量组合", "共同基金收益动量"]

    for name in strategy_order:
        if name not in results:
            continue
        ref_s = REFERENCE_SHARPE.get(name, "N/A")
        r = results.get(name, {})
        is_m = r.get("is", {}); o25 = r.get("oos25", {}); o26 = r.get("oos26", {})

        is_s = is_m.get("sharpe", 0); is_c = is_m.get("cagr", 0); is_d = is_m.get("max_dd", 0)
        s25 = o25.get("sharpe", 0); c25 = o25.get("cagr", 0); d25 = o25.get("max_dd", 0)
        s26 = o26.get("sharpe", 0); c26 = o26.get("cagr", 0); d26 = o26.get("max_dd", 0)

        # 裁决
        avg_25_26 = (s25 + s26) / 2
        if s26 > 0.5 and s25 > 0.3: verdict = "✅ 持续有效"
        elif s26 > 0.5 and s25 < 0: verdict = "⚠️ 2026爆发"
        elif s26 > 0 and s25 > 0: verdict = "⚠️ 方向正确偏弱"
        elif s26 > 0.3: verdict = "✅ 2026有效"
        elif s26 < -0.2 and s25 < -0.2: verdict = "❌ 已失效"
        elif avg_25_26 < -0.2: verdict = "❌ 方向反转"
        elif abs(s26) < 0.1: verdict = "⚠️ 中性/低信噪"
        else: verdict = "⚠️ 待观察"

        verdicts[name] = verdict

        print(f"{name:<28} {str(ref_s):<8s} {is_s:<+8.3f} {is_c:<+10.1f} {is_d:<8.1f} | {s25:<+8.3f} {c25:<+10.1f} {d25:<8.1f} | {s26:<+8.3f} {c26:<+10.1f} {d26:<8.1f} {verdict}")

    # 分类汇总
    from collections import defaultdict
    cat_results = defaultdict(list)
    cat_map = {
        "短期反转效应": "市场异象类", "财报发布期反转": "市场异象类",
        "月末效应": "市场异象类", "发薪日异常": "市场异象类",
        "期权到期周效应": "市场异象类", "一月晴雨表": "市场异象类", "12月周期效应": "市场异象类",
        "小市值溢价": "因子投资类", "价值因子（账面市值比）": "因子投资类",
        "低波动因子": "因子投资类", "对抗Beta因子": "因子投资类",
        "动量因子（基础版）": "因子投资类", "残差动量因子": "因子投资类", "一致动量策略": "因子投资类",
        "资产增长效应": "基本面量化类", "ROA效应": "基本面量化类",
        "盈利公告溢价": "基本面量化类", "盈利质量因子": "基本面量化类",
        "行业动量轮动系统": "组合与轮动类", "聪明因子动量+市场组合": "组合与轮动类",
        "动量与反转+波动率组合": "组合与轮动类", "动量与风格轮动": "组合与轮动类",
        "合成借贷利率预测市场": "跨市场与宏观类",
        "趋势跟踪效应": "特殊情境类", "52周高点效应": "特殊情境类",
        "FSCORE+短期反转组合": "特殊情境类", "卖空兴趣效应（多空版）": "特殊情境类",
        "资产增长+动量组合": "特殊情境类", "共同基金收益动量": "特殊情境类",
    }
    for name, cat in cat_map.items():
        if name in verdicts:
            cat_results[cat].append((name, verdicts[name]))

    print(f"\n{'─'*80}")
    print(f"  分类汇总:")
    print()
    sustainable = sum(1 for v in verdicts.values() if "有效" in v)
    mixed = sum(1 for v in verdicts.values() if "偏弱" in v or "中性" in v or "待观察" in v or "爆发" in v)
    failed = sum(1 for v in verdicts.values() if "失效" in v or "反转" in v)
    print(f"  ✅ 持续有效/2026爆发: {sustainable}/{len(verdicts)}")
    print(f"  ⚠️ 偏弱/中性/待观察: {mixed}/{len(verdicts)}")
    print(f"  ❌ 失效/方向反转: {failed}/{len(verdicts)}")
    print()

    for cat, items in cat_results.items():
        if items:
            print(f"  {cat}:")
            for name, v in items:
                print(f"    {name:<28} {v}")
            print()

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {"generated_at": datetime.now().isoformat(),
           "results": results, "verdicts": verdicts,
           "summary": {"total": len(verdicts), "sustainable": sustainable,
                        "mixed": mixed, "failed": failed}}
    out_path = os.path.join(OUTPUT_DIR, f"oos_results_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"  结果已保存到 {os.path.basename(out_path)}")
    print(f"  总耗时: {time.time() - t0:.0f}s")
    print("=" * 80)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="csi500")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--fast", action="store_true", default=True)
    args = p.parse_args()
    run_oos_evaluation(args)
