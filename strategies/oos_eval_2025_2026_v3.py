#!/usr/bin/env python3
"""
OOS Evaluation v3: 所有学术因子在2025-2026年的真实表现

测试7大类别, 每个因子在3个时期的表现:
  - IS (2010~2024): 样本内训练期
  - OOS25 (2025): 2025年全年
  - OOS26 (2026): 2026年至今

使用 alpha-engine 表达式引擎直接评估, 避免 Evaluator 的 fundamental 数据加载问题。
"""
import json, os, sys, time, warnings
from datetime import datetime, timedelta
from typing import Any, Callable

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from alpha_engine.services.expression import parse_expression

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Metrics ─────────────────────────────────────────────────
def sharpe(r: pd.Series) -> float:
    if len(r) < 5 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(252))


def cagr(r: pd.Series) -> float:
    if len(r) < 5:
        return 0.0
    return float(((1 + r).prod() ** (252 / len(r)) - 1) * 100)


def max_dd(r: pd.Series) -> float:
    if len(r) < 5:
        return 0.0
    c = (1 + r).cumprod()
    return float(abs((c / c.expanding().max() - 1).min()) * 100)


def ann_vol(r: pd.Series) -> float:
    if len(r) < 5 or r.std() == 0:
        return 0.0
    return float(r.std() * np.sqrt(252) * 100)


def metrics(r: pd.Series) -> dict[str, Any]:
    return {
        "sharpe": round(sharpe(r), 3),
        "cagr": round(cagr(r), 2),
        "max_dd": round(max_dd(r), 2),
        "ann_vol": round(ann_vol(r), 2),
        "n_obs": len(r),
        "win_rate": round((r > 0).sum() / len(r) * 100, 1) if len(r) > 0 else 0,
    }


# ── Factor definitions ──────────────────────────────────────
# (name, expression, category, frequency, reference_sharpe)
FACTOR_DEFS: list[tuple[str, str, str, str, float]] = [
    # C1: 市场异象类
    ("短期反转效应", "rank(-1 * ts_sum(returns, 5))", "C1", "周度", 0.816),
    ("月末效应", "CALENDAR", "C1", "日度", 0.305),
    ("发薪日异常", "CALENDAR", "C1", "日度", 0.269),
    ("一月晴雨表", "CALENDAR", "C1", "月度", 0.365),
    ("财报发布期反转", "rank(-1 * abs(ts_delta(eps, 1))) * rank(-1 * ts_sum(returns, 5))", "C1", "日度", 0.785),
    # C2: 因子投资类
    ("小市值溢价", "rank(-1 * total_mv)", "C2", "月度", 0.747),
    ("价值因子（账面市值比）", "rank(-1 * pb)", "C2", "月度", 0.526),
    ("低波动因子", "rank(-1 * ts_std(returns, 20))", "C2", "月度", 0.717),
    ("对抗Beta因子", "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 60)) * rank(-1 * ts_std(returns, 20))", "C2", "月度", 0.594),
    ("动量因子（基础版）", "rank(ts_delta(close, 60) / ts_std(close, 60))", "C2", "月度", -0.008),
    ("残差动量因子", "rank(ts_delta(close, 60) - ts_mean(ts_delta(close, 60), 60))", "C2", "月度", 0.240),
    ("一致动量策略", "rank(ts_delta(close, 126) / ts_std(close, 126)) * rank(ts_mean(returns, 63))", "C2", "6个月", 0.128),
    # C3: 基本面量化类
    ("ROA效应 (用ROE代理)", "rank(roe)", "C3", "月度", 0.155),
    ("盈利公告溢价", "rank(ts_delta(eps, 1)) * rank(ts_delta(close, 10))", "C3", "月度", 0.192),
    ("资产增长效应", "rank(-1 * ts_delta(total_share, 252))", "C3", "年度", 0.835),  # 总股本代理资产扩张
    # C4: 组合与轮动类
    ("动量与反转+波动率组合", "rank(ts_delta(close, 20)) * rank(-1 * ts_std(returns, 10))", "C4", "月度", 0.375),
    ("动量与风格轮动", "rank(ts_delta(close, 60)) + rank(-1 * pb) + rank(-1 * total_mv)", "C4", "月度", -0.056),
    ("行业动量轮动系统", "rank(ts_mean(returns, 20)) * rank(-1 * ts_std(returns, 5))", "C4", "月度", 0.401),
    ("聪明因子动量+市场组合", "rank(ts_delta(close, 20) / ts_std(close, 20)) + rank(-1 * ts_std(returns, 20))", "C4", "月度", 0.388),
    # C5: 跨市场与宏观类
    ("合成借贷利率预测市场", "rank(-1 * margin_balance)", "C5", "日度", 0.494),
    ("原油预测股票收益", "rank(-1 * ts_mean(returns, 20)) * rank(ts_delta(close, 5))", "C5", "月度", 0.599),
    # C7: 特殊情境类
    ("趋势跟踪效应", "rank(ts_delta(close, 60) / ts_std(close, 20))", "C7", "日度", 0.569),
    ("52周高点效应", "rank(close / ts_max(close, 252))", "C7", "月度", 0.153),
    ("卖空兴趣效应（多空版）", "rank(margin_balance)", "C7", "月度", 0.079),
    ("共同基金收益动量", "rank(ts_delta(eps, 1)) * 2 + rank(ts_delta(close, 20))", "C7", "季度", 0.414),
    ("C7-波动率风险溢价", "rank(-1 * ts_std(returns, 20)) * rank(ts_delta(close, 60))", "C7", "月度", 0.637),
    ("C7-分散度交易", "rank(-1 * ts_corr(returns, ts_mean(returns, 30), 60))", "C7", "月度", 0.432),
    ("C7-股票配对交易", "rank(-1 * ts_delta(close, 20)) * rank(ts_mean(returns, 60))", "C7", "日度", 0.634),
    ("C7-FSCORE+短期反转组合", "rank(roe) + rank(ts_delta(eps, 1)) + rank(-1 * ts_sum(returns, 5))", "C7", "月度", 0.153),
    ("C7-12月周期效应", "CALENDAR", "C7", "月度", 0.340),
    ("C7-资产增长+动量组合", "rank(-1 * ts_delta(total_share, 252)) * rank(ts_delta(close, 60))", "C7", "月度", 0.058),
]

CAT_NAMES = {
    "C1": "市场异象类",
    "C2": "因子投资类",
    "C3": "基本面量化类",
    "C4": "组合与轮动类",
    "C5": "跨市场与宏观类",
    "C6": "另类数据类",
    "C7": "特殊情境类",
}

FREQ_DAYS = {"日度": 1, "周度": 5, "月度": 21, "季度": 63, "年度": 252, "6个月": 126}


# ── Core: evaluate a single factor expression ──────────────
def eval_factor_expr(
    expr_name: str, expr: str, df: pd.DataFrame, fn: Callable | None = None
) -> pd.Series:
    if fn is None:
        try:
            fn = parse_expression(expr)
        except Exception as e:
            print(f"    ⛔ 表达式解析失败: {e}")
            return pd.Series(dtype=float)
    try:
        values = fn(df)
        if values is None or (isinstance(values, pd.Series) and len(values) == 0):
            return pd.Series(dtype=float)
        return values
    except Exception as e:
        print(f"    ⛔ 因子计算失败: {type(e).__name__}: {str(e)[:100]}")
        return pd.Series(dtype=float)


# ── Long-Short portfolio returns ──────────────────────────
def ls_returns(
    df: pd.DataFrame,
    factor_values: pd.Series,
    rebal_days: int = 21,
    top_pct: float = 0.2,
    bot_pct: float = 0.2,
) -> pd.Series:
    """
    Compute long-short portfolio daily returns.

    Group by trade_date, rank by factor value, take top/bottom quantiles.
    """
    df = df.copy()
    df["_z"] = factor_values.values if len(factor_values) == len(df) else np.nan
    df = df.dropna(subset=["_z", "returns"])
    if len(df) < 100:
        return pd.Series(dtype=float)

    # ── 避免前视偏差: 用前一天的因子值预测今天的收益 ──
    # 因子计算用了当天close/returns, 直接用来预测当天收益会有前视偏差
    # 修正: 每个股票内部向后shift 1天 → 用t-1的因子值预测t的收益
    df = df.sort_values(["stock_code", "trade_date"])
    df["_z"] = df.groupby("stock_code")["_z"].shift(1)
    df = df.dropna(subset=["_z", "returns"])
    if len(df) < 100:
        return pd.Series(dtype=float)

    dates = sorted(df["trade_date"].unique())
    daily_returns = []
    valid_dates = []

    for i, date in enumerate(dates):
        mask = df["trade_date"] == date
        day_data = df.loc[mask]
        if len(day_data) < 20:
            continue

        zvals = day_data["_z"].values
        retvals = day_data["returns"].values

        ranks = pd.Series(zvals).rank(pct=True, method="average").values

        long_mask = ranks >= (1 - top_pct)
        short_mask = ranks <= bot_pct

        long_ret = retvals[long_mask].mean() if long_mask.sum() > 0 else 0.0
        short_ret = retvals[short_mask].mean() if short_mask.sum() > 0 else 0.0

        daily_returns.append(float(long_ret - short_ret))
        valid_dates.append(date)

    return pd.Series(index=pd.to_datetime(valid_dates), data=daily_returns, dtype=float)


# ── Calendar-based strategies ──────────────────────────────
def month_end_effect(dates: list, daily_returns_df: pd.DataFrame) -> pd.Series:
    dr = []
    td = set(pd.to_datetime(dates))
    me, ms = set(), set()
    dd = pd.DataFrame({"trade_date": list(td)})
    dd["m"] = dd["trade_date"].dt.month
    dd["y"] = dd["trade_date"].dt.year
    for (y, m), g in dd.groupby(["y", "m"]):
        me.update(g.nlargest(3, "trade_date")["trade_date"].tolist())
        ms.update(g.nsmallest(3, "trade_date")["trade_date"].tolist())
    for d in sorted(dates):
        dp = pd.to_datetime(d)
        if dp in me:
            r = daily_returns_df.loc[daily_returns_df["trade_date"] == d, "returns"].mean()
            dr.append(r if pd.notna(r) else 0.0)
        elif dp in ms:
            r = daily_returns_df.loc[daily_returns_df["trade_date"] == d, "returns"].mean()
            dr.append(-r if pd.notna(r) else 0.0)
        else:
            dr.append(0.0)
    return pd.Series(index=pd.to_datetime(sorted(dates)), data=dr, dtype=float)


def payday_effect(dates: list, daily_returns_df: pd.DataFrame) -> pd.Series:
    dr = []
    ps = set(d for d in pd.to_datetime(dates) if d.day in (8,9,10,11,12,23,24,25,26,27))
    for d in sorted(dates):
        dp = pd.to_datetime(d)
        if dp in ps:
            r = daily_returns_df.loc[daily_returns_df["trade_date"] == d, "returns"].mean()
            dr.append(r if pd.notna(r) else 0.0)
        else:
            dr.append(0.0)
    return pd.Series(index=pd.to_datetime(sorted(dates)), data=dr, dtype=float)


def january_barometer(dates: list, daily_returns_df: pd.DataFrame) -> pd.Series:
    fully = {}
    dd = pd.DataFrame({"trade_date": pd.to_datetime(dates)})
    dd["y"] = dd["trade_date"].dt.year
    dd["m"] = dd["trade_date"].dt.month
    for yr in range(2010, 2027):
        jan = dd[(dd["y"] == yr) & (dd["m"] == 1)]["trade_date"]
        if len(jan) == 0:
            continue
        jr = [daily_returns_df.loc[daily_returns_df["trade_date"] == pd.Timestamp(d),
                                    "returns"].mean() for d in jan]
        jr = [r for r in jr if pd.notna(r)]
        if len(jr) == 0:
            continue
        fully[yr] = 1 if np.mean(jr) > 0 else -1
    dr = []
    for d in sorted(dates):
        dp = pd.to_datetime(d)
        yr, m = dp.year, dp.month
        if m == 1 or yr not in fully:
            dr.append(0.0)
        else:
            r = daily_returns_df.loc[daily_returns_df["trade_date"] == d, "returns"].mean()
            base = r if pd.notna(r) else 0.0
            dr.append(float(base * fully[yr]))
    return pd.Series(index=pd.to_datetime(sorted(dates)), data=dr, dtype=float)


def december_effect(dates: list, daily_returns_df: pd.DataFrame) -> pd.Series:
    """12月周期效应: 12月做多, 其余月份中性"""
    dr = []
    for d in sorted(dates):
        dp = pd.to_datetime(d)
        if dp.month == 12:
            r = daily_returns_df.loc[daily_returns_df["trade_date"] == d, "returns"].mean()
            dr.append(r if pd.notna(r) else 0.0)
        else:
            dr.append(0.0)
    return pd.Series(index=pd.to_datetime(sorted(dates)), data=dr, dtype=float)


# ── Main evaluation ─────────────────────────────────────────
def run_oos_v3(pool: str = "csi500", horizon: int = 5) -> dict[str, Any]:
    print("=" * 80)
    print(f"  OOS 验证 v3: 学术因子在2025-2026年的真实表现")
    print(f"  池子: {pool} | 持有期: {horizon}天 | 数据: 2010-01 ~ 2026-06")
    print("=" * 80)

    t0 = time.time()

    from qsearch.data.provider import DataProvider

    prov = DataProvider()

    # ── Load data ──
    print("\n  加载数据...")
    df = prov.load_price_data(universe=pool, start_date="2020-01-01", end_date="2026-06-30")
    df = df.sort_values(["stock_code", "trade_date"])
    df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

    # Load fundamental data
    df = prov.load_fundamental_data(df)

    print(f"  数据: {len(df):,} 行, {df['stock_code'].nunique()} 股票, {df['trade_date'].nunique()} 交易日")
    print(f"  范围: {df['trade_date'].min()} ~ {df['trade_date'].max()}")

    # Clean duplicate columns from merge
    for c in ["pe_y", "pb_y", "ps_y", "stat_date", "pub_date"]:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)
    for c in ["pe_x", "pb_x", "ps_x"]:
        if c in df.columns:
            df.rename(columns={c: c.replace("_x", "")}, inplace=True)

    print(f"  字段: eps={'eps' in df.columns}, roe={'roe' in df.columns}, "
          f"total_mv={'total_mv' in df.columns}, margin_balance={'margin_balance' in df.columns}")

    dates = sorted(df["trade_date"].unique())
    n_is = sum(1 for d in dates if d.year < 2025)
    n_25 = sum(1 for d in dates if d.year == 2025)
    n_26 = sum(1 for d in dates if d.year == 2026)
    print(f"  交易日: {n_is} IS + {n_25} OOS25 + {n_26} OOS26 = {len(dates)}")

    # ── Evaluate each factor ──
    results: dict[str, Any] = {}
    verdicts: dict[str, str] = {}
    cat_results: dict[str, list] = {}
    factor_fns: dict[str, Callable] = {}

    print(f"\n{'─'*80}")
    print("  因子评估")
    print(f"{'─'*80}")

    for name, expr_str, cat, freq, ref_s in FACTOR_DEFS:
        rebal_days = FREQ_DAYS.get(freq, 21)
        print(f"\n  [{cat}] {name} (ref_S={ref_s:+.3f}, rebal={freq})")

        if expr_str == "CALENDAR":
            ew_df = df[["trade_date", "returns"]].copy()
            if name == "月末效应":
                daily_ls = month_end_effect(dates, ew_df)
            elif name == "发薪日异常":
                daily_ls = payday_effect(dates, ew_df)
            elif name == "一月晴雨表":
                daily_ls = january_barometer(dates, ew_df)
            elif name == "C7-12月周期效应":
                daily_ls = december_effect(dates, ew_df)
            else:
                print(f"    ⚠️ 未知日历策略")
                continue

            ls_is = daily_ls[daily_ls.index.year < 2025]
            ls_25 = daily_ls[daily_ls.index.year == 2025]
            ls_26 = daily_ls[daily_ls.index.year == 2026]

            results[name] = {
                "is": metrics(ls_is),
                "oos25": metrics(ls_25),
                "oos26": metrics(ls_26),
            }
            cat_results.setdefault(cat, []).append((name, results[name]))
            s_is_fmt = f"{sharpe(ls_is):+.3f}" if len(ls_is) > 5 else "---"
            s_25_fmt = f"{sharpe(ls_25):+.3f}" if len(ls_25) > 5 else "---"
            s_26_fmt = f"{sharpe(ls_26):+.3f}" if len(ls_26) > 5 else "---"
            print(f"    IS:    S={s_is_fmt}")
            print(f"    OOS25: S={s_25_fmt}")
            print(f"    OOS26: S={s_26_fmt}")
            continue

        # Expression-based factors
        fn = factor_fns.get(expr_str)
        if fn is None:
            try:
                fn = parse_expression(expr_str)
                factor_fns[expr_str] = fn
            except Exception as e:
                print(f"    ⛔ 表达式解析失败: {e}")
                continue

        try:
            factor_vals = fn(df)
            if factor_vals is None or len(factor_vals) != len(df):
                print(f"    ⛔ 因子值维度不匹配")
                continue
            nan_pct = pd.isna(factor_vals).mean() * 100
            print(f"    NaN: {nan_pct:.1f}%", end="")
        except Exception as e:
            print(f"    ⛔ 因子计算失败: {type(e).__name__}: {str(e)[:120]}")
            continue

        daily_ls = ls_returns(df, factor_vals, rebal_days=rebal_days)
        if len(daily_ls) < 20:
            print(f"  ⛔ 有效交易日不足: {len(daily_ls)}")
            continue

        ls_is = daily_ls[daily_ls.index.year < 2025]
        ls_25 = daily_ls[daily_ls.index.year == 2025]
        ls_26 = daily_ls[daily_ls.index.year == 2026]

        results[name] = {
            "is": metrics(ls_is),
            "oos25": metrics(ls_25) if len(ls_25) > 5 else {"sharpe": 0, "cagr": 0, "max_dd": 0, "ann_vol": 0, "n_obs": len(ls_25), "win_rate": 0},
            "oos26": metrics(ls_26) if len(ls_26) > 5 else {"sharpe": 0, "cagr": 0, "max_dd": 0, "ann_vol": 0, "n_obs": len(ls_26), "win_rate": 0},
        }
        cat_results.setdefault(cat, []).append((name, results[name]))

        s_is = f"S={sharpe(ls_is):+.3f}" if len(ls_is) > 5 else "S=---"
        s_25 = f"S={sharpe(ls_25):+.3f}" if len(ls_25) > 5 else "S=---"
        s_26 = f"S={sharpe(ls_26):+.3f}" if len(ls_26) > 5 else "S=---"
        print(f" | obs: IS={len(ls_is)} OOS25={len(ls_25)} OOS26={len(ls_26)}")
        print(f"    IS:    {s_is} CAGR={cagr(ls_is):+.1f}%")
        print(f"    OOS25: {s_25} CAGR={cagr(ls_25):+.1f}%")
        print(f"    OOS26: {s_26} CAGR={cagr(ls_26):+.1f}%")

    # ── Verdicts ──
    print(f"\n{'─'*80}")
    print("  判定")
    print(f"{'─'*80}")
    for name, r in results.items():
        s_is = r.get("is", {}).get("sharpe", 0) or 0
        s_25 = r.get("oos25", {}).get("sharpe", 0) or 0
        s_26 = r.get("oos26", {}).get("sharpe", 0) or 0

        if s_26 >= 0.5:
            v = "✅ 2026有效 (S>0.5)"
        elif s_26 >= 0.2:
            v = "⚠️ 2026偏弱 (0.2≤S<0.5)"
        elif s_26 >= -0.2:
            v = "➖ 2026中性"
        elif s_26 >= -0.5:
            v = "⚠️ 2026偏弱偏负"
        else:
            v = "❌ 2026失效"

        print(f"  {name:<24} IS={s_is:+.2f}→OOS25={s_25:+.2f}→OOS26={s_26:+.2f}  {v}")
        verdicts[name] = v

    # ── Summary ──
    print(f"\n{'─'*80}")
    print("  汇总")
    print(f"{'─'*80}")
    sustainable = sum(1 for v in verdicts.values() if "有效" in v)
    mixed = sum(1 for v in verdicts.values() if "偏弱" in v or "中性" in v)
    failed = sum(1 for v in verdicts.values() if "失效" in v or "反转" in v)
    print(f"  ✅ 有效:   {sustainable}/{len(verdicts)}")
    print(f"  ⚠️ 偏弱/中性: {mixed}/{len(verdicts)}")
    print(f"  ❌ 失效/反转: {failed}/{len(verdicts)}")

    for cat, items in sorted(cat_results.items()):
        if items:
            print(f"\n  {CAT_NAMES.get(cat, cat)}:")
            for n, r in items:
                s_is_v = r.get("is", {}).get("sharpe", 0) or 0
                s25 = r.get("oos25", {}).get("sharpe", 0) or 0
                s26 = r.get("oos26", {}).get("sharpe", 0) or 0
                cagr_v = r.get("oos26", {}).get("cagr", 0) or 0
                s_cat = "🟢" if s26 > 0.5 else "🟡" if s26 > 0 else "🔴"
                print(f"    {s_cat} {n:<28} S: {s_is_v:+.2f}→{s25:+.2f}→{s26:+.2f}  CAGR26={cagr_v:+.1f}%")

    # ── Save ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {
        "generated_at": datetime.now().isoformat(),
        "pool": pool,
        "horizon": horizon,
        "results": results,
        "verdicts": verdicts,
        "summary": {"total": len(verdicts), "sustainable": sustainable, "mixed": mixed, "failed": failed},
    }
    out_path = os.path.join(OUTPUT_DIR, f"oos_v3_results_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  结果保存: {out_path}")
    print(f"  耗时: {time.time()-t0:.0f}s")
    print("=" * 80)
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="csi500")
    p.add_argument("--horizon", type=int, default=5)
    args = p.parse_args()
    run_oos_v3(pool=args.pool, horizon=args.horizon)
