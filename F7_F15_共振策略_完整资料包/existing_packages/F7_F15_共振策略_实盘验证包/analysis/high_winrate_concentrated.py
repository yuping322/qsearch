#!/usr/bin/env python3
"""
高胜率集中持仓策略回测
=========================
目标：只在信号最强时开仓，集中持仓，追求高胜率而非高换手。

核心思路：
  1. 使用多个独立因子打分（动量、资金流、低波）
  2. 只在信号极强时开仓（Top N 只股票，N=3/5/10/20）
  3. 持有期5天，到期无论盈亏平仓
  4. 无信号时空仓（持有现金）
  5. 核心指标是胜率（Win Rate），而非夏普

对比基准：标准 Top 10% 分组策略（传统策略）

测试维度：
  - 不同阈值：Top3, Top5, Top10, Top20, Top50 (=10%)
  - 不同因子组合：单因子 vs 多因子合成
  - 持有期：5天
  - 池子：csi500

数据源：DataProvider (真实A股数据)
"""

import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── 因子表达式 ──────────────────────────────────────────────

F7_EXPR = "zscore(close / ts_max(high, 252))"               # 52周新高
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"  # 资金流强度
F15B_EXPR = "zscore(buy_lg_amount / (buy_lg_amount + sell_lg_amount + 1))"
F15C_EXPR = "zscore(net_mf_amount / (buy_lg_amount + sell_lg_amount + 1))"
F3_EXPR = "zscore(negate(ts_std(returns, 20)))"              # 20日低波动
F2_EXPR = "zscore(ts_delta(close, 10) / ts_mean(close, 10))" # 10日动量
F1_EXPR = "zscore(ts_delta(close, 5) / ts_mean(close, 5))"  # 5日动量
F5_EXPR = "zscore(negate(ts_corr(returns, volume, 20)))"     # 量价背离

# 组合策略
S5_EQUAL_EXPR = ("rank(0.20*zscore(close/ts_max(high,252))"
    " + 0.20*zscore(buy_lg_vol/(buy_lg_vol+sell_lg_vol+1))"
    " + 0.20*zscore(negate(ts_std(returns,20)))"
    " + 0.20*zscore(ts_delta(close,10)/ts_mean(close,10))"
    " + 0.20*zscore(ts_delta(close,5)/ts_mean(close,5)))")

HC1_EXPR = ("rank(0.35*zscore(close/ts_max(high,252))"
    " + 0.35*zscore(buy_lg_vol/(buy_lg_vol+sell_lg_vol+1))"
    " + 0.30*zscore(negate(ts_std(returns,20))))")

HC2_EXPR = ("rank(0.25*zscore(close/ts_max(high,252))"
    " + 0.25*zscore(buy_lg_vol/(buy_lg_vol+sell_lg_vol+1))"
    " + 0.30*zscore(negate(ts_std(returns,20)))"
    " + 0.20*zscore(ts_delta(close,10)/ts_mean(close,10)))")

HC3_EXPR = ("rank(0.35*zscore(buy_lg_vol/(buy_lg_vol+sell_lg_vol+1))"
    " + 0.35*zscore(negate(ts_std(returns,20)))"
    " + 0.30*zscore(close/ts_mean(close,20)))")

HC4_EXPR = ("rank(0.35*zscore(close/ts_max(high,252))"
    " + 0.35*zscore(negate(ts_std(returns,20)))"
    " + 0.30*zscore(ts_delta(close,10)/ts_mean(close,10)))")

HCF_EXPR = ("rank(0.25*zscore(close/ts_max(high,252))"   # 资金流组合优先
    " + 0.25*zscore(buy_lg_vol/(buy_lg_vol+sell_lg_vol+1))"
    " + 0.20*zscore(buy_lg_amount/(buy_lg_amount+sell_lg_amount+1))"
    " + 0.15*zscore(net_mf_amount/(buy_lg_amount+sell_lg_amount+1))"
    " + 0.15*zscore(negate(ts_std(returns,20))))")

FACTOR_DEFS = {
    "F7_52wHigh": {"expr": F7_EXPR, "desc": "52周新高", "needs_mf": False},
    "F15_MFVol": {"expr": F15_EXPR, "desc": "资金流强度-量", "needs_mf": True},
    "F15B_MFAmt": {"expr": F15B_EXPR, "desc": "资金流强度-额", "needs_mf": True},
    "F15C_NetMF": {"expr": F15C_EXPR, "desc": "净资金流强度", "needs_mf": True},
    "F5_VolPrice": {"expr": F5_EXPR, "desc": "量价背离", "needs_mf": False},
    "F3_LowVol20": {"expr": F3_EXPR, "desc": "20日低波动", "needs_mf": False},
    "F2_Mom10": {"expr": F2_EXPR, "desc": "10日动量", "needs_mf": False},
}

COMBO_DEFS = {
    "S5_等权": {"expr": S5_EQUAL_EXPR, "desc": "5因子等权", "needs_mf": True},
    "HC1_MF_Trend": {"expr": HC1_EXPR, "desc": "趋势+资金", "needs_mf": True},
    "HC2_MF_LowVol": {"expr": HC2_EXPR, "desc": "动量资金低波", "needs_mf": True},
    "HC3_MF_Defense": {"expr": HC3_EXPR, "desc": "资金+低波", "needs_mf": True},
    "HC4_PureOHLCV": {"expr": HC4_EXPR, "desc": "纯量价", "needs_mf": False},
    "HCF_MF_Focused": {"expr": HCF_EXPR, "desc": "资金流优先", "needs_mf": True},
}


# ─── 核心函数 ──────────────────────────────────────────────

def compute_factor_values(price_df, expr_str):
    from qsearch.lib.expression import parse_expression
    fn = parse_expression(expr_str)
    return fn(price_df)


def _calc_metrics(returns_arr):
    if len(returns_arr) == 0:
        return {"n_trades": 0, "win_rate": 0, "avg_return": 0, "total_return": 0}

    arr = np.asarray(returns_arr, dtype=float)
    n_trades = len(arr)
    wins = arr > 0
    losses = arr < 0
    n_wins = wins.sum()
    n_losses = losses.sum()
    win_rate = n_wins / n_trades if n_trades > 0 else 0
    avg_win = arr[wins].mean() if n_wins > 0 else 0
    avg_loss = arr[losses].mean() if n_losses > 0 else 0
    profit_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 999
    total_ret = (1 + arr).prod() - 1
    avg_ret = arr.mean()
    std_ret = arr.std()
    cum = (1 + arr).cumprod()
    max_dd = (cum / np.maximum.accumulate(cum) - 1).min()

    # 连续胜/负 (纯numpy实现)
    signs = (arr > 0).astype(int)
    max_consec_wins = 0
    cur = 0
    for s in signs:
        if s:
            cur += 1
            max_consec_wins = max(max_consec_wins, cur)
        else:
            cur = 0

    loss_signs = (arr < 0).astype(int)
    max_consec_losses = 0
    cur = 0
    for s in loss_signs:
        if s:
            cur += 1
            max_consec_losses = max(max_consec_losses, cur)
        else:
            cur = 0

    return {
        "n_trades": n_trades, "win_rate": round(float(win_rate), 4),
        "n_wins": int(n_wins), "n_losses": int(n_losses),
        "avg_return": round(float(avg_ret), 6),
        "total_return": round(float(total_ret), 4),
        "avg_win": round(float(avg_win), 6) if n_wins > 0 else 0,
        "avg_loss": round(float(avg_loss), 6),
        "profit_ratio": round(float(profit_ratio), 4),
        "max_drawdown": round(float(max_dd), 6),
        "ann_return": round(float((1 + avg_ret)**(252/5) - 1), 4),
        "max_consecutive_wins": int(max_consec_wins),
        "max_consecutive_losses": int(max_consec_losses),
        "median_return": round(float(np.median(returns_arr)), 6),
    }
def backtest_concentrated_strategy(
    price_df, factor_expr, top_n=10, holding_period=5,
    cost_rate=0.0015, name="strategy"
):
    """
    集中持仓策略回测。
    核心逻辑：
      - 每 holding_period 交易日调仓
      - 选出信号最强的 top_n 只股票等权买入
      - 持有至下次调仓，到期平仓
      - 基准：等权持有全市场
    """
    df = price_df.copy()
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    try:
        fv = compute_factor_values(df, factor_expr)
    except Exception as e:
        print(f"    [{name}] 因子计算失败: {str(e)[:80]}")
        return None

    if fv is None or len(fv) == 0:
        return None

    df = df.copy()
    df["_factor"] = fv.values if hasattr(fv, "values") else fv

    dates = sorted(df["trade_date"].unique())
    rebalance_dates = dates[::holding_period]

    trade_returns = []
    trade_details = []
    daily_returns = []
    daily_dates = []
    daily_positions = []

    for i, rb_date in enumerate(rebalance_dates):
        if i + 1 >= len(rebalance_dates):
            break
        next_rb = rebalance_dates[i + 1]

        rb_slice = df[df["trade_date"] == rb_date].copy()
        if len(rb_slice) < top_n:
            continue

        rb_slice = rb_slice.sort_values("_factor", ascending=False)
        selected = rb_slice.head(top_n).dropna(subset=["close"])
        if len(selected) == 0:
            continue
        selected_codes = selected["stock_code"].unique()

        # 每日持仓期内收益率
        hold_dates = [d for d in dates if rb_date < d <= next_rb]
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in selected_codes:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                ret = row.iloc[0].get("pct_change", 0)
                if isinstance(ret, str):
                    ret = float(ret)
                else:
                    ret = float(ret or 0)
                day_rets.append(ret / 100)
            if day_rets:
                daily_returns.append(np.mean(day_rets))
                daily_dates.append(hd)
                daily_positions.append(len(day_rets))

        # 整段持有期收益（含成本）
        period_ret = 0
        n_traded = 0
        for sc in selected_codes:
            entry_row = selected[selected["stock_code"] == sc]
            entry_close = entry_row["close"].values[0]
            if np.isnan(entry_close) or entry_close == 0:
                continue
            hold_df = df[(df["stock_code"] == sc) & (df["trade_date"] > rb_date) & (df["trade_date"] <= next_rb)]
            if len(hold_df) == 0:
                continue
            exit_close = hold_df["close"].values[-1]
            if np.isnan(exit_close):
                continue
            single_ret = (exit_close / entry_close - 1) - cost_rate * 2
            n_traded += 1
            period_ret += single_ret

        if n_traded > 0:
            trade_returns.append(period_ret / n_traded)

    if len(trade_returns) == 0:
        return None

    # 基准
    benchmark_returns = []
    for hd in daily_dates:
        hd_slice = df[df["trade_date"] == hd]
        avg_ret = pd.to_numeric(hd_slice["pct_change"], errors="coerce").mean() / 100
        if pd.notna(avg_ret):
            benchmark_returns.append(avg_ret)

    strat_metrics = _calc_metrics(np.array(trade_returns))
    daily_arr = np.array(daily_returns)
    bm_arr = np.array(benchmark_returns[:len(daily_arr)])

    daily_sharpe = (daily_arr.mean() / daily_arr.std() * np.sqrt(252)
                    if daily_arr.std() > 1e-10 else 0)
    bm_sharpe = (bm_arr.mean() / bm_arr.std() * np.sqrt(252)
                 if bm_arr.std() > 1e-10 else 0)

    cumprod_daily = (1 + daily_arr).cumprod()
    daily_max_dd = (cumprod_daily / np.maximum.accumulate(cumprod_daily) - 1).min()
    outperf_rate = ((daily_arr - bm_arr) > 0).mean()

    return {
        "name": name, "top_n": top_n, "holding_period": holding_period,
        "trade_metrics": strat_metrics,
        "daily_metrics": {
            "n_days": len(daily_arr),
            "daily_sharpe": round(float(daily_sharpe), 4),
            "daily_mean_ret": round(float(daily_arr.mean()), 6),
            "daily_total_ret": round(float((1 + daily_arr).prod() - 1), 4),
            "daily_max_dd": round(float(daily_max_dd), 6),
        },
        "benchmark": {
            "sharpe": round(float(bm_sharpe), 4),
            "mean_daily_ret": round(float(bm_arr.mean()), 6),
            "total_ret": round(float((1 + bm_arr).prod() - 1), 4),
        },
        "outperformance_rate": round(float(outperf_rate), 4),
        "avg_positions": round(float(np.mean(daily_positions)), 1) if daily_positions else 0,
        "n_rebalances": len(rebalance_dates),
    }


def load_data(pool="csi500", start="2020-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()

    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        print(f"  [错误] 无法加载 {pool} 数据")
        return None

    print(f"  OHLCV: {len(df)} 行, {df['stock_code'].nunique()} 只股票")
    print(f"  日期: {df['trade_date'].min()} ~ {df['trade_date'].max()}")

    codes = df["stock_code"].unique().tolist()

    # MoneyFlow
    try:
        mf_df = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf_df is not None and len(mf_df) > 0:
            known = ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount",
                     "buy_elg_vol","sell_elg_vol","net_mf_vol","net_mf_amount",
                     "buy_sm_vol","sell_sm_vol","buy_md_vol","sell_md_vol","trade_count"]
            has = [c for c in known if c in mf_df.columns]
            df = df.merge(mf_df[["stock_code","trade_date"]+has],
                         on=["stock_code","trade_date"], how="left")
            print(f"  MoneyFlow: +{len(has)}列, {len(mf_df)}行")
    except Exception as e:
        print(f"  [警告] MoneyFlow: {e}")

    return df


# ─── 主函数 ──────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  高胜率集中持仓策略回测")
    print("  Focus: 高胜率 × 集中持仓 × 择时空仓")
    print("=" * 70)

    POOL = "csi500"
    START = "2021-01-01"
    END = "2025-12-31"
    HOLDING = 5
    COST = 0.0015
    TOP_N_VALUES = [3, 5, 10, 20, 50]

    print(f"\n配置: {POOL}, {START}~{END}, hold={HOLDING}d, cost={COST}")

    print("\n[1] 加载数据...")
    t0 = time.time()
    df = load_data(POOL, START, END)
    if df is None:
        return
    print(f"  耗时: {time.time()-t0:.1f}s")
    has_mf = "buy_lg_vol" in df.columns
    print(f"  MoneyFlow可用: {has_mf}")

    # 单因子
    print("\n[2] 单因子 (Top10, 持5天)...")
    t0 = time.time()
    factor_results = {}
    for fname, fdef in FACTOR_DEFS.items():
        if fdef["needs_mf"] and not has_mf:
            print(f"  [跳过] {fname} - 需资金流")
            continue
        print(f"  {fname} ({fdef['desc']})...", end=" ", flush=True)
        try:
            res = backtest_concentrated_strategy(df, fdef["expr"], top_n=10,
                                                   holding_period=HOLDING, cost_rate=COST,
                                                   name=fname)
            if res and res["trade_metrics"]["n_trades"] > 0:
                tm = res["trade_metrics"]
                dm = res["daily_metrics"]
                print(f"胜率={tm['win_rate']:.1%} 交易={tm['n_trades']} "
                      f"总收={dm['daily_total_ret']:.1%} Sharpe={dm['daily_sharpe']:.3f}")
                factor_results[fname] = res
            else:
                print("无结果")
        except Exception as e:
            print(f"失败: {str(e)[:70]}")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # 组合策略
    print("\n[3] 组合策略 × 不同集中度...")
    t0 = time.time()
    combo_results = {}
    for cname, cdef in COMBO_DEFS.items():
        if cdef["needs_mf"] and not has_mf:
            continue
        print(f"\n  {cname} ({cdef['desc']}):")
        for top_n in TOP_N_VALUES:
            print(f"    Top{top_n:>2}...", end=" ", flush=True)
            try:
                res = backtest_concentrated_strategy(df, cdef["expr"], top_n=top_n,
                                                       holding_period=HOLDING, cost_rate=COST,
                                                       name=f"{cname}_Top{top_n}")
                if res and res["trade_metrics"]["n_trades"] > 0:
                    tm = res["trade_metrics"]
                    dm = res["daily_metrics"]
                    print(f"胜率={tm['win_rate']:.1%} n={tm['n_trades']:>3} "
                          f"总收={dm['daily_total_ret']:>7.1%} "
                          f"S={dm['daily_sharpe']:.3f} "
                          f"持仓={res['avg_positions']:>4.0f}", flush=True)
                    combo_results[f"{cname}_Top{top_n}"] = res
                else:
                    print("无结果")
            except Exception as e:
                print(f"失败: {str(e)[:60]}")
    print(f"  耗时: {time.time()-t0:.1f}s")

    # 报告
    print("\n[4] 排名报告...")

    all_r = list(combo_results.items()) + list(factor_results.items())
    all_r = [(k, v) for k, v in all_r if v and v["trade_metrics"]["n_trades"] > 10]

    by_winrate = sorted(all_r, key=lambda x: x[1]["trade_metrics"]["win_rate"], reverse=True)
    by_totalret = sorted(all_r, key=lambda x: x[1]["daily_metrics"]["daily_total_ret"], reverse=True)
    by_sharpe = sorted(all_r, key=lambda x: x[1]["daily_metrics"]["daily_sharpe"], reverse=True)

    def print_rank(title, items, fields):
        print(f"\n  ┌─ {title}")
        print(f"  │ {'排名':>3}  {'名称':<30} {'胜率':>6} {'交易数':>5} {'总收益':>8} {'Sharpe':>7} {'MDD':>7} {'年均%':>6} {'持仓':>4}")
        print(f"  │ {'─'*78}")
        for i, (k, v) in enumerate(items[:15], 1):
            tm = v["trade_metrics"]
            dm = v["daily_metrics"]
            ann = dm["daily_mean_ret"] * 252 * 100
            vals = {"w": f"{tm['win_rate']:.1%}", "n": f"{tm['n_trades']:>4}",
                    "r": f"{dm['daily_total_ret']:>7.1%}", "s": f"{dm['daily_sharpe']:.3f}",
                    "m": f"{dm['daily_max_dd']:>6.1%}", "a": f"{ann:>5.1f}%",
                    "p": f"{v['avg_positions']:>4.0f}"}
            print(f"  │ {i:>3}  {k:<30} {vals['w']:>6} {vals['n']:>5} "
                  f"{vals['r']:>8} {vals['s']:>7} {vals['m']:>7} {vals['a']:>6} {vals['p']:>4}")

    print_rank("按胜率 (Win Rate)", by_winrate, "win_rate")
    print_rank("按总收益 (Total Return)", by_totalret, "total_ret")
    print_rank("按Sharpe", by_sharpe, "sharpe")

    # 保存
    output = {
        "config": {"pool": POOL, "start": START, "end": END,
                    "holding_period": HOLDING, "cost_rate": COST},
        "single_factors": factor_results,
        "combo_strategies": combo_results,
        "rankings": {
            "by_winrate": [{"name": k, **v["trade_metrics"], **v["daily_metrics"]}
                          for k, v in by_winrate],
            "by_total_return": [{"name": k, **v["trade_metrics"], **v["daily_metrics"]}
                               for k, v in by_totalret],
            "by_sharpe": [{"name": k, **v["trade_metrics"], **v["daily_metrics"]}
                         for k, v in by_sharpe],
        }
    }
    out_path = os.path.join(OUTPUT_DIR, "high_winrate_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  结果保存: {out_path}")
    print("\n  完成!")


if __name__ == "__main__":
    main()
