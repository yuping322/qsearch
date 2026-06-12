#!/usr/bin/env python3
"""
OOS (Out-of-Sample) 验证: 所有因子在2025-2026的真实表现

对比 全样本(2010-2024) vs 2025 vs 2026(YTD)
使用 qgrid DataProvider 加载数据, 对每个策略独立计算三段时间区间的表现
"""
import warnings, sys, os, time, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from datetime import timedelta, datetime
import calendar as cm
from collections import defaultdict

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
    dd = c / c.expanding().max() - 1
    return float(abs(dd.min()) * 100)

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

# ═══════════════════════════════════════════════════════════
# 加载数据
# ═══════════════════════════════════════════════════════════
print("=" * 80)
print("  OOS 验证: 学术因子在2025-2026年的真实表现")
print("=" * 80)

t0 = time.time()

from qsearch.data.provider import DataProvider
dp = DataProvider()

# 全量数据 (含2026)
df = dp.load_price_data(universe="csi500", start_date="2010-01-01", end_date="2026-06-30")
df = df.sort_values(["stock_code", "trade_date"])
df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

print(f"\n  数据: {len(df):,} 行, {df['stock_code'].nunique()} 股票, {df['trade_date'].nunique()} 交易日")
print(f"  范围: {df['trade_date'].min()} ~ {df['trade_date'].max()}")
n2025 = df[df['trade_date'].dt.year == 2025]['trade_date'].nunique()
n2026 = df[df['trade_date'].dt.year == 2026]['trade_date'].nunique()
print(f"  2025: {n2025} 交易日, 2026: {n2026} 交易日")

dates = sorted(df['trade_date'].unique())
td = set(pd.to_datetime(dates))

# ── 行业数据 ──
try:
    ind = dp.load_industry_map()
    df = df.merge(ind, on="stock_code", how="left")
except:
    df["industry"] = "unknown"

# ── 所有日期按 (y,m) 分组 ──
dd = pd.DataFrame({"trade_date": list(td)})
dd["m"] = dd["trade_date"].dt.month
dd["y"] = dd["trade_date"].dt.year

# 为每种策略定义三个时间段的日期列表
def split_periods(dates_list):
    """把日期列表分成三个时段: IS(2010-2024), OOS1(2025), OOS2(2026)"""
    is_dates = [d for d in dates_list if d.year < 2025]
    oos25 = [d for d in dates_list if d.year == 2025]
    oos26 = [d for d in dates_list if d.year == 2026]
    return is_dates, oos25, oos26

# ═══════════════════════════════════════════════════════════
# 策略定义与评估
# ═══════════════════════════════════════════════════════════

results = {}  # name -> {is: metrics, oos25: metrics, oos26: metrics, ref_sharpe}

def run_calendar_strategies():
    """日历策略: 月末效应, 发薪日, 期权到期, 一月晴雨表, 12月周期效应"""
    print(f"\n{'─'*80}")
    print(f"  日历策略")
    print(f"{'─'*80}")

    # 月末效应: 做多月末3天, 做空月初3天
    print("\n  [月末效应] 做多月末3天, 做空月初3天")
    me_3, ms_3 = set(), set()
    for (y, m), g in dd.groupby(["y", "m"]):
        me_3.update(g.nlargest(3, "trade_date")["trade_date"].tolist())
        ms_3.update(g.nsmallest(3, "trade_date")["trade_date"].tolist())

    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = []
        for d in sorted(period_dates):
            dd2 = df[df["trade_date"] == d]
            if len(dd2) == 0:
                dr.append(0.0)
                continue
            r = dd2["returns"].mean()
            if d in me_3:
                dr.append(r)
            elif d in ms_3:
                dr.append(-r)
            else:
                dr.append(0.0)
        s = pd.Series(dr)
        results.setdefault("月末效应", {})[period_label] = metrics(s)
        print(f"    {period_label}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # 发薪日异常
    print("\n  [发薪日异常] 月8-12日做多, 23-27日做多")
    ps = set()
    for d in pd.to_datetime(dates):
        if d.day in (8, 9, 10, 11, 12) or d.day in (23, 24, 25, 26, 27):
            ps.add(d)

    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = []
        for d in sorted(period_dates):
            dd2 = df[df["trade_date"] == d]
            r = dd2["returns"].mean() if len(dd2) > 0 else 0.0
            dr.append(r if d in ps else 0.0)
        s = pd.Series(dr)
        results.setdefault("发薪日异常", {})[period_label] = metrics(s)
        print(f"    {period_label}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # 期权到期周效应
    print("\n  [期权到期周效应] 期权到期日前后各3天")
    ew = set()
    for d in pd.to_datetime(dates):
        y, m = d.year, d.month
        cal = cm.monthcalendar(y, m)
        if len(cal) < 3:
            continue
        tf = None
        for wi, wk in enumerate(cal):
            if wi >= 2 and wk[cm.FRIDAY] != 0:
                tf = pd.Timestamp(year=y, month=m, day=wk[cm.FRIDAY])
                break
        if tf is None:
            continue
        for o in range(-3, 4):
            c = tf + timedelta(days=o)
            if c in td:
                ew.add(c)

    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = []
        for d in sorted(period_dates):
            dd2 = df[df["trade_date"] == d]
            r = dd2["returns"].mean() if len(dd2) > 0 else 0.0
            dr.append(r if d in ew else 0.0)
        s = pd.Series(dr)
        results.setdefault("期权到期周效应", {})[period_label] = metrics(s)
        print(f"    {period_label}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # 一月晴雨表
    print("\n  [一月晴雨表] 1月信号决定全年方向")
    jr = {}
    for yr in range(2005, 2027):
        jd = dd[(dd["y"] == yr) & (dd["m"] == 1)]["trade_date"]
        if len(jd) == 0:
            continue
        jd2 = df[df["trade_date"].isin(jd)]
        if len(jd2) == 0:
            continue
        jr[yr] = (1 + jd2.groupby("stock_code")["returns"].mean()).mean() - 1

    sm = {yr: 1 if r > 0 else -1 for yr, r in jr.items()}

    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = []
        for d in sorted(period_dates):
            yr, m = d.year, d.month
            if m == 1 or yr not in sm:
                dr.append(0.0)
                continue
            dd2 = df[df["trade_date"] == d]
            r = dd2["returns"].mean() if len(dd2) > 0 else 0.0
            dr.append(r * sm[yr])
        s = pd.Series(dr)
        results.setdefault("一月晴雨表", {})[period_label] = metrics(s)
        print(f"    {period_label}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # 12月周期效应
    print("\n  [12月周期效应] 做多整个12月")
    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = []
        for d in sorted(period_dates):
            dd2 = df[df["trade_date"] == d]
            r = dd2["returns"].mean() if len(dd2) > 0 else 0.0
            dr.append(r if d.month == 12 else 0.0)
        s = pd.Series(dr)
        results.setdefault("12月周期效应", {})[period_label] = metrics(s)
        print(f"    {period_label}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # 财报发布期反转
    print("\n  [财报发布期反转] 财报发布后3天做多过度反应修正")
    # 简化为: 财报季(4月,8月,10月)的过度反应修正
    for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                        ("oos25", [d for d in dates if d.year == 2025]),
                                        ("oos26", [d for d in dates if d.year == 2026])]:
        dr = []
        for d in sorted(period_dates):
            dd2 = df[df["trade_date"] == d]
            if len(dd2) == 0:
                dr.append(0.0)
                continue
            # 财报季: 4月, 8月, 10月 - 过度反应修正
            is_earn = d.month in (4, 8, 10)
            r = dd2["returns"].mean()
            if is_earn:
                dr.append(r)  # 做多
            else:
                dr.append(0.0)
        s = pd.Series(dr)
        results.setdefault("财报发布期反转", {})[period_label] = metrics(s)
        print(f"    {period_label}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")


def run_factor_strategies():
    """基于因子的截面策略 (多空组合)"""
    print(f"\n{'─'*80}")
    print(f"  截面因子策略 (多空 top/bottom 20%)")
    print(f"{'─'*80}")

    n_groups = max(1, int(len(df['stock_code'].unique()) * 0.2))
    print(f"    每组约 {n_groups} 只股票")

    def long_short_returns(signal_df, period_dates):
        """信号dataframe需包含 stock_code, signal, 返回多空收益序列"""
        dr = []
        for d in sorted(period_dates):
            sub = signal_df[signal_df["trade_date"] == d]
            if len(sub) < 20:
                dr.append(0.0)
                continue
            sub = sub.dropna(subset=["signal"])
            sub = sub.sort_values("signal", ascending=False)
            n = max(1, len(sub) // 5)
            long = sub.head(n)["returns"].mean()
            short = sub.tail(n)["returns"].mean()
            dr.append(long - short)
        return pd.Series(dr)

    def compute_signal(name, signal_fn, period_filter=None):
        """通用因子评估: signal_fn(df) -> series of signals indexed by (trade_date, stock_code)"""
        for period_label, period_dates in [("is", [d for d in dates if d.year < 2025]),
                                            ("oos25", [d for d in dates if d.year == 2025]),
                                            ("oos26", [d for d in dates if d.year == 2026])]:
            sub_df = df[df["trade_date"].isin(period_dates)].copy()
            if len(sub_df) < 100:
                results.setdefault(name, {})[period_label] = metrics(pd.Series([0.0]))
                continue
            try:
                sub_df["signal"] = signal_fn(sub_df)
            except Exception as e:
                print(f"    X {name}/{period_label}: {e}")
                continue
            r = long_short_returns(sub_df, period_dates)
            results.setdefault(name, {})[period_label] = metrics(r)
            period_name = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
            print(f"    {name:<24} {period_name}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r):.1f}% obs={len(r)}")

    # ── 构建每只股票的辅助统计 ──
    print("\n  构建股票级统计...")
    df_sorted = df.sort_values(["stock_code", "trade_date"]).copy()

    # 提前计算滚动指标
    df_sorted["ret_5d"] = df_sorted.groupby("stock_code")["returns"].rolling(5).mean().fillna(0).values
    df_sorted["ret_20d"] = df_sorted.groupby("stock_code")["returns"].rolling(20).mean().fillna(0).values
    df_sorted["ret_60d"] = df_sorted.groupby("stock_code")["returns"].rolling(60).mean().fillna(0).values
    df_sorted["ret_126d"] = df_sorted.groupby("stock_code")["returns"].rolling(126).mean().fillna(0).values
    df_sorted["vol_20d"] = df_sorted.groupby("stock_code")["returns"].rolling(20).std().fillna(999).values
    df_sorted["vol_60d"] = df_sorted.groupby("stock_code")["returns"].rolling(60).std().fillna(999).values
    df_sorted["close_ma60"] = df_sorted.groupby("stock_code")["close"].rolling(60).mean().fillna(999).values
    df_sorted["close_ma252"] = df_sorted.groupby("stock_code")["close"].rolling(252).mean().fillna(999).values
    df_sorted["high_252"] = df_sorted.groupby("stock_code")["close"].rolling(252).max().fillna(999).values

    # 市值 (用于小市值因子)
    if "market_cap" not in df_sorted.columns:
        df_sorted["market_cap"] = df_sorted["close"] * df_sorted.get("volume", 1).fillna(1)

    df_sorted["returns"] = df_sorted.groupby("stock_code")["close"].pct_change().fillna(0)

    # 短期反转效应: 上周跌最多的股票下周反弹
    print("\n  [短期反转效应] rank(-ret_5d)")
    df_sorted["signal"] = -df_sorted.groupby("trade_date")["ret_5d"].rank(pct=True)
    sub = df_sorted.dropna(subset=["signal", "returns"])
    for period_label in ["is", "oos25", "oos26"]:
        period_dates = [d for d in dates if (d.year < 2025 and period_label == "is") or
                        (d.year == 2025 and period_label == "oos25") or
                        (d.year == 2026 and period_label == "oos26")]
        r = long_short_returns(sub[sub["trade_date"].isin(period_dates)], period_dates)
        results.setdefault("短期反转效应", {})[period_label] = metrics(r)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {'短期反转效应':<24} {pn}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r):.1f}% obs={len(r)}")

    # 小市值溢价: 做多小市值
    print("\n  [小市值溢价] rank(-market_cap)")
    df_sorted["signal"] = -df_sorted.groupby("trade_date")["market_cap"].rank(pct=True)
    sub = df_sorted.dropna(subset=["signal", "returns"])
    for period_label in ["is", "oos25", "oos26"]:
        period_dates = [d for d in dates if (d.year < 2025 and period_label == "is") or
                        (d.year == 2025 and period_label == "oos25") or
                        (d.year == 2026 and period_label == "oos26")]
        r = long_short_returns(sub[sub["trade_date"].isin(period_dates)], period_dates)
        results.setdefault("小市值溢价", {})[period_label] = metrics(r)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {'小市值溢价':<24} {pn}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r):.1f}% obs={len(r)}")

    # 低波动因子: 做多低波动
    print("\n  [低波动因子] rank(-vol_20d)")
    df_sorted["signal"] = -df_sorted.groupby("trade_date")["vol_20d"].rank(pct=True)
    sub = df_sorted.dropna(subset=["signal", "returns"])
    for period_label in ["is", "oos25", "oos26"]:
        period_dates = [d for d in dates if (d.year < 2025 and period_label == "is") or
                        (d.year == 2025 and period_label == "oos25") or
                        (d.year == 2026 and period_label == "oos26")]
        r = long_short_returns(sub[sub["trade_date"].isin(period_dates)], period_dates)
        results.setdefault("低波动因子", {})[period_label] = metrics(r)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {'低波动因子':<24} {pn}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r)::.1f}% obs={len(r)}")

    # 动量因子(基础版): 做多过去60日收益高的
    print("\n  [动量因子(基础版)] rank(ret_60d)")
    df_sorted["signal"] = df_sorted.groupby("trade_date")["ret_60d"].rank(pct=True)
    sub = df_sorted.dropna(subset=["signal", "returns"])
    for period_label in ["is", "oos25", "oos26"]:
        period_dates = [d for d in dates if (d.year < 2025 and period_label == "is") or
                        (d.year == 2025 and period_label == "oos25") or
                        (d.year == 2026 and period_label == "oos26")]
        r = long_short_returns(sub[sub["trade_date"].isin(period_dates)], period_dates)
        results.setdefault("动量因子（基础版）", {})[period_label] = metrics(r)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {'动量因子（基础版）':<24} {pn}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r):.1f}% obs={len(r)}")

    # 52周高点效应: 做多接近52周高点的
    print("\n  [52周高点效应] rank(close/high_252)")
    df_sorted["signal"] = (df_sorted["close"] / df_sorted["high_252"]).fillna(0)
    df_sorted["signal"] = df_sorted.groupby("trade_date")["signal"].rank(pct=True)
    sub = df_sorted.dropna(subset=["signal", "returns"])
    for period_label in ["is", "oos25", "oos26"]:
        period_dates = [d for d in dates if (d.year < 2025 and period_label == "is") or
                        (d.year == 2025 and period_label == "oos25") or
                        (d.year == 2026 and period_label == "oos26")]
        r = long_short_returns(sub[sub["trade_date"].isin(period_dates)], period_dates)
        results.setdefault("52周高点效应", {})[period_label] = metrics(r)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {'52周高点效应':<24} {pn}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r):.1f}% obs={len(r)}")

    # 趋势跟踪效应: 做多60日趋势向上的
    print("\n  [趋势跟踪效应] rank(close/close_ma60)")
    df_sorted["signal"] = (df_sorted["close"] / df_sorted["close_ma60"]).fillna(1)
    df_sorted["signal"] = df_sorted.groupby("trade_date")["signal"].rank(pct=True)
    sub = df_sorted.dropna(subset=["signal", "returns"])
    for period_label in ["is", "oos25", "oos26"]:
        period_dates = [d for d in dates if (d.year < 2025 and period_label == "is") or
                        (d.year == 2025 and period_label == "oos25") or
                        (d.year == 2026 and period_label == "oos26")]
        r = long_short_returns(sub[sub["trade_date"].isin(period_dates)], period_dates)
        results.setdefault("趋势跟踪效应", {})[period_label] = metrics(r)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {'趋势跟踪效应':<24} {pn}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r):.1f}% obs={len(r)}")


def run_complex_strategies():
    """复杂策略: 行业轮动, 动量与反转组合, 股票配对交易"""
    print(f"\n{'─'*80}")
    print(f"  复杂策略")
    print(f"{'─'*80}")

    # ── 行业动量轮动系统 ──
    print("\n  [行业动量轮动] 做多过去60天涨幅前5的行业, 做空后5")
    if "industry" in df.columns:
        dates_sorted = sorted(dates)
        for period_label, year_filter in [("is", lambda d: d.year < 2025),
                                           ("oos25", lambda d: d.year == 2025),
                                           ("oos26", lambda d: d.year == 2026)]:
            period_dates = [d for d in dates_sorted if year_filter(d)]
            dr = []
            rd = [d for i, d in enumerate(period_dates) if i >= 60 and i % 20 == 0]
            for rebal in rd:
                hist = df[(df["trade_date"] < rebal) & (df["trade_date"] >= rebal - timedelta(days=180))]
                if len(hist) < 100:
                    continue
                if "industry" not in hist.columns:
                    continue
                is2 = hist.dropna(subset=["industry"]).groupby(["industry", "stock_code"]).agg(
                    fc=("close", "first"), lc=("close", "last")
                ).reset_index()
                is2["r"] = is2["lc"] / is2["fc"] - 1
                im = is2.groupby("industry")["r"].mean().sort_values()
                if len(im) < 11:
                    continue
                li = set(im.index[-5:])
                si = set(im.index[:5])
                sig = {i2: 1 for i2 in li}
                sig.update({i2: -1 for i2 in si})
                idx = period_dates.index(rebal)
                nd = [d for d in period_dates[idx + 1:idx + 11] if d in set(df["trade_date"].values)]
                for d2 in nd:
                    sub = df[df["trade_date"] == d2].copy()
                    if len(sub) == 0:
                        continue
                    sub["w"] = sub["industry"].map(sig).fillna(0)
                    ws = sub["w"].abs().sum()
                    if ws > 0:
                        dr.append((sub["returns"] * sub["w"] / ws).sum())
            s = pd.Series(dr) if dr else pd.Series([0.0])
            results.setdefault("行业动量轮动系统", {})[period_label] = metrics(s)
            pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
            print(f"    {'行业动量轮动系统':<24} {pn}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")

    # ── 动量与反转+波动率组合 ──
    print("\n  [动量与反转+波动率组合] 高动量+低反转+低波动做多, 反向做空")
    dates_sorted = sorted(dates)
    for period_label, year_filter in [("is", lambda d: d.year < 2025),
                                       ("oos25", lambda d: d.year == 2025),
                                       ("oos26", lambda d: d.year == 2026)]:
        period_dates = [d for d in dates_sorted if year_filter(d)]
        dr = []
        rd = [d for i, d in enumerate(period_dates) if i >= 60 and i % 20 == 0]
        for rebal in rd:
            hist = df[df["trade_date"] < rebal]
            if len(hist) < 1000:
                continue
            sr = []
            for code in hist["stock_code"].unique()[:200]:
                sdf = hist[hist["stock_code"] == code].sort_values("trade_date")
                if len(sdf) < 60:
                    continue
                c = sdf["close"].dropna().values
                r2 = sdf["returns"].dropna().values
                if len(c) < 22 or len(r2) < 20:
                    continue
                mom = c[-2] / c[-22] - 1
                rev = c[-2] / c[-7] - 1 if len(c) >= 7 else None
                vol = r2[-20:].std()
                if rev is None:
                    continue
                sr.append({"code": code, "mom": mom, "rev": rev, "vol": vol})
            if len(sr) < 30:
                continue
            sdf = pd.DataFrame(sr).dropna()
            if len(sdf) < 30:
                continue
            try:
                mh = sdf["mom"].quantile(0.7)
                ml = sdf["mom"].quantile(0.3)
                vt = sdf["vol"].quantile(0.5)
                rl = sdf["rev"].quantile(0.3)
                rh = sdf["rev"].quantile(0.7)
            except:
                continue
            lc = sdf[(sdf["mom"] > mh) & (sdf["rev"] < rl) & (sdf["vol"] < vt)]["code"].tolist()
            sc = sdf[(sdf["mom"] < ml) & (sdf["rev"] > rh) & (sdf["vol"] < vt)]["code"].tolist()
            sig = {s: 1 for s in lc}
            sig.update({s: -1 for s in sc})
            idx = period_dates.index(rebal)
            nd = [d for d in period_dates[idx + 1:idx + 11] if d in set(df["trade_date"].values)]
            for d2 in nd:
                sub = df[df["trade_date"] == d2]
                sub = sub[sub["stock_code"].isin(sig.keys())]
                if len(sub) == 0:
                    continue
                w = sub["stock_code"].map(sig).fillna(0).values.astype(float)
                ws = np.abs(w).sum()
                if ws > 0:
                    dr.append((sub["returns"].values * (w / ws)).sum())
        s = pd.Series(dr) if dr else pd.Series([0.0])
        results.setdefault("动量与反转+波动率组合", {})[period_label] = metrics(s)
        pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
        print(f"    {'动量与反转+波动率组合':<24} {pn}: S={sharpe(s):+.3f} CAGR={cagr(s):+.1f}% DD={max_dd(s):.1f}% obs={len(s)}")


    # ── 资产增长效应: 做空资产扩张最快的 (过度投资陷阱) ──
    print("\n  [资产增长效应] rank(-asset_growth) 截面因子")
    # 模拟: 使用成交量/流通市值变化替代总资产增长率
    if "volume" in df.columns:
        df_sorted = df.sort_values(["stock_code", "trade_date"]).copy()
        df_sorted["turnover"] = df_sorted.groupby("stock_code")["volume"].rolling(20).mean().fillna(0).values
        df_sorted["turnover_chg"] = df_sorted.groupby("stock_code")["turnover"].pct_change(periods=20).fillna(0).values
        df_sorted["signal"] = -df_sorted.groupby("trade_date")["turnover_chg"].rank(pct=True)
        sub = df_sorted.dropna(subset=["signal", "returns"])
        for period_label in ["is", "oos25", "oos26"]:
            period_dates = [d for d in dates if (d.year < 2025 and period_label == "is") or
                            (d.year == 2025 and period_label == "oos25") or
                            (d.year == 2026 and period_label == "oos26")]
            r = long_short_returns(sub[sub["trade_date"].isin(period_dates)], period_dates)
            results.setdefault("资产增长效应", {})[period_label] = metrics(r)
            pn = {"is": "2010-2024", "oos25": "2025", "oos26": "2026"}[period_label]
            print(f"    {'资产增长效应':<24} {pn}: S={sharpe(r):+.3f} CAGR={cagr(r):+.1f}% DD={max_dd(r):.1f}% obs={len(r)}")


def long_short_returns(signal_df, period_dates):
    """信号dataframe需包含 stock_code, signal, 返回多空收益序列"""
    dr = []
    for d in sorted(period_dates):
        sub = signal_df[signal_df["trade_date"] == d]
        if len(sub) < 20:
            dr.append(0.0)
            continue
        sub = sub.dropna(subset=["signal"])
        sub = sub.sort_values("signal", ascending=False)
        n = max(1, len(sub) // 5)
        long = sub.head(n)["returns"].mean()
        short = sub.tail(n)["returns"].mean()
        dr.append(long - short)
    return pd.Series(dr)


# ═══════════════════════════════════════════════════════════
# 运行所有策略
# ═══════════════════════════════════════════════════════════

run_calendar_strategies()
run_factor_strategies()
run_complex_strategies()

# ═══════════════════════════════════════════════════════════
# 报告
# ═══════════════════════════════════════════════════════════

REFERENCE_SHARPE = {
    "短期反转效应": 0.816,
    "财报发布期反转": 0.785,
    "月末效应": 0.305,
    "发薪日异常": 0.269,
    "期权到期周效应": 0.452,
    "一月晴雨表": 0.365,
    "小市值溢价": 0.747,
    "低波动因子": 0.717,
    "动量因子（基础版）": -0.008,
    "52周高点效应": 0.153,
    "趋势跟踪效应": 0.569,
    "行业动量轮动系统": 0.401,
    "动量与反转+波动率组合": 0.375,
    "12月周期效应": 0.340,
    "资产增长效应": 0.835,
}

print(f"\n{'='*100}")
print(f"  OOS 验证结果汇总: 全样本(2010-2024) vs 2025 vs 2026")
print(f"{'='*100}")
print(f"\n{'策略':<22} {'参考S':<8} {'IS_S':<8} {'IS_CAGR':<10} {'IS_DD':<8} | {'25_S':<8} {'25_CAGR':<10} {'25_DD':<8} | {'26_S':<8} {'26_CAGR':<10} {'26_DD':<8} {'裁决'}")
print(f"{'─'*100}")

verdicts = {}
strategy_order = [
    "短期反转效应", "财报发布期反转", "月末效应", "发薪日异常",
    "期权到期周效应", "一月晴雨表", "12月周期效应",
    "小市值溢价", "低波动因子", "动量因子（基础版）",
    "52周高点效应", "趋势跟踪效应",
    "行业动量轮动系统", "动量与反转+波动率组合", "资产增长效应",
]

for name in strategy_order:
    ref_s = REFERENCE_SHARPE.get(name, "N/A")
    r = results.get(name, {})
    is_m = r.get("is", {})
    o25 = r.get("oos25", {})
    o26 = r.get("oos26", {})

    is_s = is_m.get("sharpe", 0)
    is_c = is_m.get("cagr", 0)
    is_d = is_m.get("max_dd", 0)
    s25 = o25.get("sharpe", 0)
    c25 = o25.get("cagr", 0)
    d25 = o25.get("max_dd", 0)
    s26 = o26.get("sharpe", 0)
    c26 = o26.get("cagr", 0)
    d26 = o26.get("max_dd", 0)

    # 裁决: 基于2025+2026的平均表现
    avg_live = (s25 + s26) / 2 if (s25 or s26) else 0

    if avg_live > 0.3 and s26 > 0:
        verdict = "✅ 持续有效"
    elif avg_live > 0 and s26 < 0:
        verdict = "⚠️ 衰减"
    elif avg_live < -0.2:
        verdict = "❌ 已失效"
    elif avg_live < 0:
        verdict = "❌ 方向反转"
    elif s26 > 0.3:
        verdict = "✅ 2026有效"
    else:
        verdict = "⚠️ 方向正确偏弱"

    verdicts[name] = verdict

    print(f"{name:<22} {str(ref_s):<8} {is_s:<+8.3f} {is_c:<+10.1f} {is_d:<8.1f} | {s25:<+8.3f} {c25:<+10.1f} {d25:<8.1f} | {s26:<+8.3f} {c26:<+10.1f} {d26:<8.1f} {verdict}")

print(f"\n{'─'*100}")
print(f"\n  分类汇总:\n")

cat_results = defaultdict(list)
for name, verdict in verdicts.items():
    if name in ["短期反转效应", "财报发布期反转", "月末效应", "发薪日异常", "期权到期周效应", "一月晴雨表", "12月周期效应"]:
        cat_results["市场异象类"].append((name, verdict))
    elif name in ["小市值溢价", "低波动因子", "动量因子（基础版）"]:
        cat_results["因子投资类"].append((name, verdict))
    elif name in ["趋势跟踪效应", "52周高点效应"]:
        cat_results["特殊情境类"].append((name, verdict))
    elif name in ["行业动量轮动系统", "动量与反转+波动率组合"]:
        cat_results["组合与轮动类"].append((name, verdict))
    elif name == "资产增长效应":
        cat_results["基本面量化类"].append((name, verdict))

for cat, items in cat_results.items():
    print(f"  {cat}:")
    for name, v in items:
        print(f"    {name:<24} {v}")
    print()

print(f"\n{'─'*100}")
print(f"\n  关键发现:\n")

# Count
sustainable = sum(1 for v in verdicts.values() if "有效" in v)
decayed = sum(1 for v in verdicts.values() if "衰减" in v or "偏弱" in v)
failed = sum(1 for v in verdicts.values() if "失效" in v or "反转" in v)

print(f"  ✅ 持续有效: {sustainable}/{len(verdicts)}")
print(f"  ⚠️ 衰减/偏弱: {decayed}/{len(verdicts)}")
print(f"  ❌ 失效/反转: {failed}/{len(verdicts)}")
print()

# Save results
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = {"generated_at": datetime.now().isoformat(), "results": results, "verdicts": verdicts}
with open(os.path.join(OUTPUT_DIR, f"oos_results_{ts}.json"), "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False, default=str)

print(f"  结果已保存到 output/research/oos_results_{ts}.json")
print(f"  耗时: {time.time() - t0:.0f}s")
print(f"{'=' * 80}")
