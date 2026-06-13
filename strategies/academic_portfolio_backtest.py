#!/usr/bin/env python3
"""
学术因子组合回测 — 对 research_factors.yaml 所有可评估因子做组合回测
评估七大类 44+ 因子在 A 股不同池子里的实际组合表现:
  策略: 周度调仓, 做多因子打分最高的一组股票
  池子: CSI500 (主力), CSI300, CSI1000
  输出: 年化收益率, Sharpe, 波动率, MaxDD, 周度Sharpe, 持股数估算

用法:
    nohup python strategies/academic_portfolio_backtest.py > logs/backtest_academic.log 2>&1 &
"""

import json, os, sys, math, time, warnings, traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

OUTPUT_DIR = "output/academic_portfolio"
os.makedirs(OUTPUT_DIR, exist_ok=True)
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

POOLS = ["csi500", "hs300", "csi1000"]
PERIOD = "2018-01-01"
END = "2025-12-31"

enable_api_context()

# 因子定义: (类别, 策略名, 因子表达式, 是否需要基本面数据)
FACTORS_TO_TEST = [
    # ===== 类别一：市场异象类 =====
    ("市场异象", "短期反转(周)",       "rank(-1 * ts_sum(returns, 5))", False),
    ("市场异象", "短期反转(日)",       "rank(-1 * ts_sum(returns, 3))", False),
    ("市场异象", "财报发布期反转",     "rank(-1 * ts_corr(ts_delta(close, 3), ts_delta(eps, 1), 10))", True),
    ("市场异象", "期权到期周代理",     "rank(-1 * ts_delta(ts_std(returns, 5), 3))", False),
    ("市场异象", "发薪日效应代理",     "rank(ts_delta(amount, 1) / ts_mean(amount, 10))", False),
    ("市场异象", "月末效应代理",       "rank(consecutive_up_days * -1 * ts_delta(close, 2))", False),
    ("市场异象", "卖空兴趣(融资余额)", "rank(margin_balance)", False),

    # ===== 类别二：因子投资类 =====
    ("因子投资", "小市值(行业中性)",   "rank(indneutralize(-market_cap, industry))", False),
    ("因子投资", "小市值(原始)",       "rank(-1 * market_cap)", False),
    ("因子投资", "价值PB(行业中性)",   "rank(indneutralize(-pb, industry))", True),
    ("因子投资", "价值PS(低)",         "rank(-1 * ps)", True),
    ("因子投资", "价值PE(低)",         "rank(-1 * pe)", True),
    ("因子投资", "价值组合",           "rank(-pb - pe - ps)", True),
    ("因子投资", "低波动(收益20d)",    "rank(-1 * ts_std(returns, 20))", False),
    ("因子投资", "低波动(行业中性)",   "rank(indneutralize(-ts_std(returns, 20), industry))", False),
    ("因子投资", "对抗Beta",           "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 60))", False),
    ("因子投资", "动量基础(20d)",      "rank(ts_delta(close, 20) / ts_std(close, 20))", False),
    ("因子投资", "残差动量(行业中性)", "rank(indneutralize(ts_delta(close, 60) / ts_std(close, 60), industry))", False),
    ("因子投资", "一致动量(6m)",       "rank(ts_delta(close, 126) / ts_std(close, 126))", False),

    # ===== 类别三：基本面量化类 =====
    ("基本面量化", "资产增长(原始)",   "rank(-1 * assets_yoy)", True),
    ("基本面量化", "资产增长(行业中性)", "rank(indneutralize(-assets_yoy, industry))", True),
    ("基本面量化", "净资产增长",       "rank(-1 * equity_yoy)", True),
    ("基本面量化", "ROA效应",          "rank(roa)", True),
    ("基本面量化", "ROA+ROE组合",      "rank(roa + roe)", True),
    ("基本面量化", "盈利公告溢价",     "rank(ts_delta(eps, 1) / ts_std(eps, 10))", True),
    ("基本面量化", "盈利意外动量",     "rank(ts_delta(eps, 1)) * rank(ts_delta(close, 10))", True),
    ("基本面量化", "盈利质量(OCF)",    "rank(ocf_to_profit)", True),

    # ===== 类别四：组合与轮动类 =====
    ("组合轮动", "行业动量(风险调整)", "rank(indneutralize(ts_delta(close, 60) / ts_std(close, 60), industry))", False),
    ("组合轮动", "动量反转+波动率过滤", "rank(ts_delta(close, 20)) * rank(-1 * ts_std(returns, 10))", False),
    ("组合轮动", "聪明因子(价值+动量)", "rank(-pb + ts_delta(close, 60) / ts_std(close, 60))", True),

    # ===== 类别五：跨市场与宏观类 =====
    ("跨市场宏观", "融资情绪趋势",        "rank(ts_corr(close, margin_balance, 20))", False),
    ("跨市场宏观", "截面分散度",          "rank(ts_std(returns, 5)) * rank(ts_std(returns, 20))", False),
    ("跨市场宏观", "北向资金趋势",        "rank(ts_corr(close, north_avg_inflow_5d, 20))", False),
    ("跨市场宏观", "融资余额变化",        "rank(ts_delta(margin_balance, 5) / ts_mean(margin_balance, 20))", False),

    # ===== 类别六：另类数据类 =====
    ("另类数据", "聪明钱(北向+融资)", "rank(north_net_inflow) + rank(-1 * margin_balance)", False),
    ("另类数据", "融资价格收敛",      "rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 10))", False),
    ("另类数据", "融资买入动量",      "rank(ts_zscore(margin_buy_amount, 20)) * rank(ts_delta(close, 20))", False),
    ("另类数据", "限价压力组合",      "rank(limit_up_flag - limit_down_flag)", False),
    ("另类数据", "换手率成交量比",    "rank(turnover_rate / ts_std(volume, 20))", False),

    # ===== 类别七：特殊情境类 =====
    ("特殊情境", "趋势跟踪(6m)",       "rank(ts_delta(close, 120))", False),
    ("特殊情境", "52周高点效应",      "rank(close / ts_max(close, 252))", False),
    ("特殊情境", "52周低点效应",      "rank(close / ts_min(close, 252))", False),
    ("特殊情境", "波动率风险溢价",    "rank(-1 * ts_std(returns, 20) / ts_mean(returns, 60))", False),
    ("特殊情境", "共同基金动量(代理)", "rank(ts_delta(eps, 1)) * 2 + rank(ts_delta(close, 20))", True),
    ("特殊情境", "极端事件动量",      "rank(ts_sum(limit_up_flag, 5) - ts_sum(limit_down_flag, 5))", False),
    ("特殊情境", "资产增长+动量",     "rank(-1 * assets_yoy) * rank(ts_delta(close, 60))", True),
]


def compute_sharpe(daily_ret, annual_factor=252):
    if len(daily_ret) < 5 or daily_ret.std() == 0:
        return 0.0, 0.0, 0.0
    ann_ret = (1 + daily_ret.mean()) ** annual_factor - 1
    ann_vol = daily_ret.std() * math.sqrt(annual_factor)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    return ann_ret, ann_vol, sharpe


def compute_max_dd(returns):
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return float(dd.min())


def compute_weekly_sharpe(daily_ret, dates):
    sr = pd.Series(daily_ret.values, index=pd.to_datetime(dates[-len(daily_ret):]))
    weekly = sr.resample('W').apply(lambda x: (1 + x).prod() - 1)
    if len(weekly) < 5 or weekly.std() == 0:
        return 0.0
    wk_sharpe = (weekly.mean() / weekly.std()) * math.sqrt(52)
    return wk_sharpe


def backtest_factor(pool, cat, name, expr, needs_funda, provider, period, end):
    """Run portfolio backtest for one factor on one pool."""
    t0 = time.time()
    try:
        df = provider.load_price_data(pool, period, end)
        if df is None or len(df) < 100:
            return None, f"数据不足: {len(df) if df is not None else 0}"

        # Check if fundamental data exists (skip factors that need it if data missing)
        if needs_funda:
            has_funda = any(col in df.columns for col in
                ['assets_yoy', 'eps', 'roe', 'roa', 'pb', 'pe', 'ps', 'ocf_to_profit', 'equity_yoy'])
            if not has_funda:
                return None, "无基本面数据"

        n_stocks_total = df["stock_code"].nunique()

        with api_context():
            try:
                result = run_factor_backtest(
                    df, expression=expr,
                    n_groups=10, holding_period=5,
                    cost_rate=0.0015,
                    neutralize_industry=True, neutralize_cap=True,
                )
            except Exception as e:
                return None, f"回测失败: {str(e)[:80]}"

        if result.get("_insufficient_data", False):
            return None, "数据不足"

        strategy_returns = result.get("strategy_returns", pd.Series(dtype=float))
        if len(strategy_returns) < 20:
            return None, f"有效收益天数不足: {len(strategy_returns)}"

        ann_ret, ann_vol, sharpe = compute_sharpe(strategy_returns)
        mdd = compute_max_dd(strategy_returns)

        df_dates = sorted(df["trade_date"].unique())
        wk_sharpe = compute_weekly_sharpe(strategy_returns, df_dates)

        rank_ic = result.get("rank_ic_mean", 0)
        ic_ir = result.get("ic_ir", 0)
        turnover = result.get("turnover", 0)
        est_stocks = max(n_stocks_total // 10, 1)

        if sharpe > 0.7: grade = "A"
        elif sharpe > 0.5: grade = "B"
        elif sharpe > 0.3: grade = "C"
        elif sharpe > 0: grade = "D"
        else: grade = "F"

        return {
            "category": cat, "name": name, "pool": pool,
            "expression": expr, "needs_funda": needs_funda,
            "sharpe": round(sharpe, 3),
            "annual_return_pct": round(ann_ret * 100, 2),
            "annual_vol_pct": round(ann_vol * 100, 1),
            "max_dd_pct": round(mdd * 100, 2),
            "weekly_sharpe": round(wk_sharpe, 3),
            "rank_ic": round(rank_ic, 4),
            "ic_ir": round(ic_ir, 3),
            "turnover": round(turnover, 4),
            "est_stocks_held": est_stocks,
            "n_obs": len(strategy_returns),
            "grade": grade,
            "time_sec": round(time.time() - t0, 1),
        }, None

    except Exception as e:
        return None, f"异常: {traceback.format_exc()[:200]}"


def run_all():
    print(f"\n{'='*80}")
    print(f"  学术因子组合回测")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  池子: {', '.join(POOLS)}")
    print(f"  期间: {PERIOD} ~ {END}")
    print(f"  调仓: 周度 (holding_period=5), 成本: 0.15%")
    print(f"  分组: 十分位 (top 10%)")
    print(f"{'='*80}")

    provider = DataProvider()
    all_results = []
    errors = []

    for pool in POOLS:
        print(f"\n{'─'*80}")
        print(f"  [Pool] {pool}")

        t0 = time.time()
        df = provider.load_price_data(pool, PERIOD, END)
        if df is None or len(df) < 100:
            print(f"   Cannot load {pool}")
            continue
        n_stocks = df["stock_code"].nunique()
        print(f"   Loaded {len(df):,} rows, {n_stocks} stocks [{time.time()-t0:.1f}s]\n")

        pool_results = []
        total = len(FACTORS_TO_TEST)

        for idx, (cat, name, expr, needs_funda) in enumerate(FACTORS_TO_TEST, 1):
            t_start = time.time()
            result, err = backtest_factor(
                pool, cat, name, expr, needs_funda, provider, PERIOD, END
            )
            elapsed = time.time() - t_start

            if result:
                grade_mark = {"A": "A", "B": "B", "C": "C", "D": "D", "F": "F"}.get(result["grade"], "?")
                print(f"  [{pool}] [{idx:2d}/{total}] {name:<24} "
                      f"S={result['sharpe']:+.3f}  "
                      f"ann_ret={result['annual_return_pct']:>+6.2f}%  "
                      f"stocks~{result['est_stocks_held']:>3d}  "
                      f"[{grade_mark}] [{elapsed:.0f}s]")
                pool_results.append(result)
            else:
                print(f"  [{pool}] [{idx:2d}/{total}] {name:<24} X {err[:50]}  [{elapsed:.0f}s]")
                errors.append({"pool": pool, "name": name, "error": err})

        all_results.extend(pool_results)

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rp = os.path.join(OUTPUT_DIR, f"all_results_{ts}.json")
    with open(rp, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    if errors:
        ep = os.path.join(OUTPUT_DIR, f"errors_{ts}.json")
        with open(ep, "w") as f:
            json.dump(errors, f, indent=2, ensure_ascii=False)

    # Summary report
    print(f"\n{'#'*80}")
    print(f"#  Summary Report")
    print(f"{'#'*80}")

    # Per-category
    print(f"\n{'='*100}")
    print(f"  Per-Category Summary (all pools)")
    print(f"{'='*100}")

    categories = {}
    for r in all_results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"n": 0, "sharpe": [], "ret": [], "vol": []}
        categories[cat]["n"] += 1
        categories[cat]["sharpe"].append(r["sharpe"])
        categories[cat]["ret"].append(r["annual_return_pct"])
        categories[cat]["vol"].append(r["annual_vol_pct"])

    for cat, s in sorted(categories.items()):
        n = s["n"]
        print(f"  {cat} ({n} evals):")
        print(f"    Avg Sharpe: {np.mean(s['sharpe']):+.3f}  |  Avg Ann Ret: {np.mean(s['ret']):+.2f}%  |  Avg Vol: {np.mean(s['vol']):.1f}%")
        print(f"    Sharpe>0: {sum(1 for x in s['sharpe'] if x>0)}/{n}  |  Sharpe>0.5: {sum(1 for x in s['sharpe'] if x>0.5)}/{n}")

    # Pool comparison
    print(f"\n{'='*100}")
    print(f"  Pool Comparison")
    print(f"{'='*100}")

    pool_stats = {}
    for r in all_results:
        p = r["pool"]
        if p not in pool_stats:
            pool_stats[p] = {"n": 0, "sharpe": [], "ret": [], "vol": [], "grade": []}
        pool_stats[p]["n"] += 1
        pool_stats[p]["sharpe"].append(r["sharpe"])
        pool_stats[p]["ret"].append(r["annual_return_pct"])
        pool_stats[p]["vol"].append(r["annual_vol_pct"])
        pool_stats[p]["grade"].append(r["grade"])

    for p, s in sorted(pool_stats.items()):
        n = s["n"]
        a_count = sum(1 for g in s["grade"] if g == "A")
        b_count = sum(1 for g in s["grade"] if g == "B")
        print(f"  {p:<8}: n={n:<3}  avg_S={np.mean(s['sharpe']):+.3f}  "
              f"avg_ret={np.mean(s['ret']):+.2f}%  "
              f"A={a_count}  B={b_count}  "
              f"pos_rate={sum(1 for x in s['sharpe'] if x>0)/n*100:.0f}%")

    # Top factors
    print(f"\n{'='*100}")
    print(f"  Effective Factors Leaderboard (Sharpe > 0.3)")
    print(f"{'='*100}")

    good_factors = sorted(
        [r for r in all_results if r["sharpe"] > 0.3],
        key=lambda x: x["sharpe"], reverse=True
    )
    print(f"\n  {'Category':<16} {'Factor':<24} {'Pool':<8} {'Sharpe':<8} {'Ann%':<8} {'Vol%':<8} {'MaxDD%':<8} {'WkS':<8} {'Stocks'}")
    print(f"  {'-'*96}")
    for r in good_factors:
        print(f"  {r['category']:<16} {r['name']:<24} {r['pool']:<8} "
              f"{r['sharpe']:>+.3f}  {r['annual_return_pct']:>+6.2f}%  {r['annual_vol_pct']:.1f}%  "
              f"{r['max_dd_pct']:>+.1f}%  {r['weekly_sharpe']:>+.3f}  {r['est_stocks_held']}")

    print(f"\n  Done: {rp}")
    print(f"  Effective (Sharpe>0.3): {len(good_factors)}/{len(all_results)}")
    print(f"  Errors: {len(errors)}")


if __name__ == "__main__":
    run_all()
