#!/usr/bin/env python3
"""
极端信号集中持仓策略 — 真实回测版
====================================
核心逻辑：
  1. 多因子打分全市场（F7+F15+F3+F2+F1）
  2. 只在信号极强时开仓（Top N 只 or Top P% 阈值）
  3. 无信号时空仓（持有现金 0% 收益）
  4. 非重叠持有期回测

测试维度：
  - 因子组合：HC1(F7+F15), HC3(F7+F15+F3), S5(5因子), 单因子
  - 集中度：Top 3, 5, 10, Top 1%, 2%, 3%, 5%
  - 持有期：5, 10, 20 天
  - 池子：csi500, csi1000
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

FACTOR_EXPRS = {
    "F7":     "zscore(close / ts_max(high, 252))",
    "F15":    "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))",
    "F15B":   "zscore(buy_lg_amount / (buy_lg_amount + sell_lg_amount + 1))",
    "F3":     "zscore(negate(ts_std(returns, 20)))",
    "F2":     "zscore(ts_delta(close, 10) / ts_mean(close, 10))",
    "F1":     "zscore(ts_delta(close, 5) / ts_mean(close, 5))",
}

def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def load_data(pool="csi500", start="2020-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            mf_cols = ["buy_lg_vol", "sell_lg_vol", "buy_lg_amount",
                       "sell_lg_amount", "net_mf_vol", "net_mf_amount"]
            avail = [c for c in mf_cols if c in mf.columns]
            df = df.merge(mf[["stock_code", "trade_date"] + avail],
                         on=["stock_code", "trade_date"], how="left")
    except Exception:
        pass
    return df


def trade_metrics(arr):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n_trades": 0}
    wins = arr > 0
    n_wins = int(wins.sum())
    n_losses = n - n_wins
    wr = n_wins / n
    cum = (1 + arr).cumprod()
    mdd = float((cum / np.maximum.accumulate(cum) - 1).min())
    return {
        "n_trades": n, "n_wins": n_wins, "n_losses": n_losses,
        "win_rate": round(wr, 4),
        "avg_return": round(float(arr.mean()), 6),
        "total_return": round(float(cum[-1] - 1), 4) if n > 0 else 0,
        "avg_win": round(float(arr[wins].mean()), 6) if n_wins > 0 else 0,
        "avg_loss": round(float(arr[~wins].mean()), 6) if n_losses > 0 else 0,
        "profit_ratio": round(abs(float(arr[wins].mean()) / float(arr[~wins].mean())), 4)
            if n_wins > 0 and n_losses > 0 and arr[~wins].mean() != 0 else 999,
        "max_drawdown": round(mdd, 6),
        "median_return": round(float(np.median(arr)), 6),
    }


def bt_concentrated(df, score_col, dates, holding=5, top_n=None, top_pct=None,
                    cost=0.0015):
    """
    集中持仓回测 — 非重叠持有期，支持现金空仓。
    用当日因子得分在当日收盘选股，持到下次调仓日收盘卖出。
    """
    rb_dates = dates[::holding]
    trades = []
    daily_rets = []
    daily_cash_flags = []
    daily_positions = []

    for i, rb in enumerate(rb_dates):
        if i + 1 >= len(rb_dates):
            break
        nxt = rb_dates[i + 1]

        # ── 调仓日选股 ──
        rb_slice = df[df["trade_date"] == rb].dropna(subset=[score_col]).copy()
        if len(rb_slice) < 1:
            # 无有效信号 → 全仓现金
            nd = len([d for d in dates if rb < d <= nxt])
            daily_rets.extend([0.0] * nd)
            daily_cash_flags.extend([True] * nd)
            daily_positions.extend([0] * nd)
            continue

        vals = rb_slice[score_col].values
        n_total = len(vals)

        if top_pct is not None:
            threshold = np.percentile(vals, 100 * (1 - top_pct))
            sel = rb_slice[vals >= threshold]
        elif top_n is not None:
            nt = min(top_n, n_total)
            idx = np.argsort(-vals)[:nt]
            sel = rb_slice.iloc[idx]
        else:
            sel = rb_slice

        sel = sel.dropna(subset=["close"])
        codes = sel["stock_code"].unique().tolist()
        entry_map = sel.set_index("stock_code")["close"].to_dict()

        # 如果选出的有效股票太少，空仓
        min_required = 3 if top_n is None or top_n >= 3 else top_n
        if len(codes) < min_required:
            nd = len([d for d in dates if rb < d <= nxt])
            daily_rets.extend([0.0] * nd)
            daily_cash_flags.extend([True] * nd)
            daily_positions.extend([0] * nd)
            continue

        # ── 持有期逐日收益 ──
        hold_dates = [d for d in dates if rb < d <= nxt]
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct):
                    continue
                day_rets.append(float(pct) / 100)
            if day_rets:
                daily_rets.append(np.mean(day_rets))
                daily_cash_flags.append(False)
                daily_positions.append(len(day_rets))
            else:
                daily_rets.append(0.0)
                daily_cash_flags.append(True)
                daily_positions.append(0)

        # ── 整段持有期收益（含交易成本） ──
        period_rets = []
        for sc in codes:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            ex_rows = df[(df["stock_code"] == sc) &
                         (df["trade_date"] > rb) &
                         (df["trade_date"] <= nxt)]
            if len(ex_rows) == 0:
                continue
            exit_c = ex_rows["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append((exit_c / entry_c - 1) - cost * 2)

        if period_rets:
            trades.append(np.mean(period_rets))

    # ── 汇总指标 ──
    out = {"trade_metrics": trade_metrics(np.array(trades))}

    if len(daily_rets) > 0:
        da = np.array(daily_rets)
        out["daily"] = {
            "n_days": len(da),
            "total_return": round(float((1 + da).prod() - 1), 4),
            "annual_return": round(float((1 + da.mean()) ** 252 - 1), 4),
            "daily_sharpe": round(da.mean() / max(da.std(), 1e-10) * np.sqrt(252), 4),
            "max_dd": round(float(((1 + da).cumprod() /
                                   np.maximum.accumulate((1 + da).cumprod()) - 1).min()), 6),
            "cash_pct": round(float(sum(daily_cash_flags)) / len(daily_cash_flags), 4),
            "avg_pos": float(np.mean(daily_positions)),
        }
    else:
        out["daily"] = {"n_days": 0, "total_return": 0, "daily_sharpe": 0}

    return out


# ─── 主函数 ──────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  极端信号集中持仓策略回测 — 真实因子回测")
    print("  核心: 只在最强信号时开仓 + 集中持仓 + 现金空仓")
    print("=" * 70)

    POOLS = ["csi500", "csi1000"]
    START = "2021-01-01"
    END = "2025-12-31"
    COST = 0.0015

    all_results = {}

    for POOL in POOLS:
        s = f"\n{'='*70}\n  [{POOL}] 数据加载\n{'='*70}"
        print(s, flush=True)

        t_start = time.time()
        df = load_data(POOL, START, END)
        if df is None:
            print(f"  [{POOL}] 数据加载失败")
            continue
        df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        has_mf = any(c in df.columns for c in ["buy_lg_vol", "buy_lg_amount"])
        print(f"  {len(df)}行, {df['stock_code'].nunique()}股, "
              f"{df['trade_date'].nunique()}天, MF={has_mf}, "
              f"T={time.time()-t_start:.1f}s", flush=True)

        # ── 因子计算 ──
        print("  [因子计算]", end=" ", flush=True)
        t0 = time.time()
        df["returns"] = df["pct_change"] / 100.0
        for fname, expr in FACTOR_EXPRS.items():
            try:
                vals = cf(df, expr)
                df[fname] = np.asarray(vals, dtype=float)
            except Exception as e:
                df[fname] = np.nan
        print(f"T={time.time()-t0:.1f}s", flush=True)

        # 组合得分
        combos = {
            "HC1_F7F15": lambda d: (d["F7"] + d["F15"]) / 2,
            "HC1B_F7F15B": lambda d: (d["F7"] + d["F15B"]) / 2,
            "HC3_F7F15F3": lambda d: (d["F7"] + d["F15"] + d["F3"]) / 3,
            "S5_F7F15F3F2F1": lambda d: (d["F7"] + d["F15"] + d["F3"] + d["F2"] + d["F1"]) / 5,
            "HC3_NOMF": lambda d: (d["F7"] + d["F3"] + d["F2"]) / 3,
            "F7": lambda d: d["F7"],
            "F15": lambda d: d["F15"],
            "F7_F15_RES": lambda d: np.where((d["F7"] > 0) & (d["F15"] > 0),
                                              (d["F7"] + d["F15"]) / 2, -999),
        }
        for cn, fn in combos.items():
            if cn in ("HC1_F7F15", "HC1B_F7F15B", "HC3_F7F15F3", "S5_F7F15F3F2F1", "F7_F15_RES", "F15") and not has_mf:
                continue
            df[cn] = fn(df)

        dates = sorted(df["trade_date"].unique())
        pool_results = {}

        def run_test(label, score_col, **kw):
            r = bt_concentrated(df, score_col, dates, **kw)
            if r and r["trade_metrics"]["n_trades"] > 0:
                tm = r["trade_metrics"]
                dm = r["daily"]
                kw_s = "; ".join(f"{k}={v}" for k, v in kw.items()
                                 if k in ("holding", "top_n", "top_pct"))
                print(f"  {label:<50s} wr={tm['win_rate']:.1%} "
                      f"n={tm['n_trades']:>3d} "
                      f"tr={dm['total_return']:>7.1%} "
                      f"sh={dm['daily_sharpe']:.3f} "
                      f"dd={dm['max_dd']:>6.1%} "
                      f"cash%={dm['cash_pct']:.0%}",
                      flush=True)
                pool_results[label] = r

        # ── 5天持有 × 集中度 × 组合 ──
        print("\n[3a] 5天持有 × 组合 × 集中度...", flush=True)
        for cn in combos:
            if cn in ("HC1_F7F15", "HC1B_F7F15B", "HC3_F7F15F3", "S5_F7F15F3F2F1", "F7_F15_RES", "F15") and not has_mf:
                continue
            for top_n in [3, 5, 10]:
                run_test(f"H5_{cn}_T{top_n}", cn, holding=5, top_n=top_n, cost=COST)

        # ── 5天持有 × 阈值模式 ──
        print("\n[3b] 5天持有 × 阈值 (Top P%)...", flush=True)
        for cn in ["HC1_F7F15", "HC3_F7F15F3", "PURE_F7" if "PURE_F7" in combos else "F7"]:
            if cn not in combos:
                continue
            if cn in ("HC1_F7F15", "HC3_F7F15F3") and not has_mf:
                continue
            for top_pct in [0.01, 0.02, 0.03, 0.05]:
                run_test(f"H5_{cn}_P{top_pct:.0%}", cn, holding=5, top_pct=top_pct, cost=COST)

        # ── 不同持有期 ──
        print("\n[3c] 持有期扫描 (10/20天)...", flush=True)
        for cn in ["HC1_F7F15", "HC3_F7F15F3"]:
            if cn not in combos or (not has_mf):
                continue
            for holding in [10, 20]:
                for top_n in [3, 5]:
                    run_test(f"H{holding}_{cn}_T{top_n}", cn, holding=holding, top_n=top_n, cost=COST)
                for top_pct in [0.02, 0.05]:
                    run_test(f"H{holding}_{cn}_P{top_pct:.0%}", cn, holding=holding, top_pct=top_pct, cost=COST)

        # ── 纯量价版本 ──
        print("\n[3d] 无资金流版本...", flush=True)
        for cn in ["HC3_NOMF", "F7"]:
            if cn not in combos:
                continue
            for top_n in [3, 5, 10]:
                run_test(f"H5_{cn}_T{top_n}", cn, holding=5, top_n=top_n, cost=COST)
            for top_pct in [0.02, 0.05]:
                run_test(f"H10_{cn}_P{top_pct:.0%}", cn, holding=10, top_pct=top_pct, cost=COST)

        all_results[POOL] = pool_results

    # ── 排名报告 ──
    print(f"\n{'='*70}", flush=True)
    print("  排名报告", flush=True)
    print('='*70, flush=True)

    for POOL in [p for p in POOLS if p in all_results]:
        pr = all_results[POOL]
        valid = [(k, v) for k, v in pr.items()
                 if v["trade_metrics"]["n_trades"] >= 10
                 and v["daily"]["n_days"] > 0]

        if not valid:
            print(f"\n  [{POOL}] 无有效结果", flush=True)
            continue

        def show(ttl, items, key, rev=True, top=15):
            items_sorted = sorted(items, key=lambda x: x[1]["trade_metrics"][key] if key in ["win_rate","n_trades"] else x[1]["daily"][key], reverse=rev)
            print(f"\n  ┌─ {ttl} [{POOL}]", flush=True)
            print(f"  │ {'名':>3}  {'名称':<44} {'胜率':>6} {'交易':>4} "
                  f"{'总收益':>8} {'年化':>6} {'Sharpe':>7} {'MDD':>7} "
                  f"{'现金%':>5} {'盈亏比':>6}", flush=True)
            print(f"  │ {'─'*95}", flush=True)
            for i, (k, v) in enumerate(items_sorted[:top], 1):
                tm = v["trade_metrics"]
                dm = v["daily"]
                print(f"  │ {i:>3}  {k[:43]:<44} {tm['win_rate']:>6.1%} "
                      f"{tm['n_trades']:>4d} "
                      f"{dm['total_return']:>7.1%} "
                      f"{dm['annual_return']:>5.1%} "
                      f"{dm['daily_sharpe']:>7.3f} "
                      f"{dm['max_dd']:>6.1%} "
                      f"{dm['cash_pct']:>4.0%} "
                      f"{tm.get('profit_ratio',0):>5.2f}", flush=True)

        show("按胜率 (Win Rate)", valid, "win_rate")
        show("按Sharpe", valid, "daily_sharpe")
        show("按总收益 (Total Return)", valid, "total_return")

        # 最佳策略详情
        best = sorted(valid, key=lambda x: -x[1]["trade_metrics"]["win_rate"])[0]
        print(f"\n  最佳胜率策略: {best[0]}", flush=True)
        tm = best[1]["trade_metrics"]
        dm = best[1]["daily"]
        print(f"    胜率: {tm['win_rate']:.1%} ({tm['n_wins']}/{tm['n_trades']})", flush=True)
        print(f"    平均盈利: +{tm['avg_win']:.2%}  平均亏损: {tm['avg_loss']:.2%}", flush=True)
        print(f"    盈亏比: {tm['profit_ratio']:.2f}", flush=True)
        print(f"    总收益: {dm['total_return']:.1%}  年化: {dm['annual_return']:.1%}", flush=True)
        print(f"    Sharpe: {dm['daily_sharpe']:.3f}  MDD: {dm['max_dd']:.1%}", flush=True)
        print(f"    现金天数%: {dm['cash_pct']:.1%}  平均持仓: {dm['avg_pos']:.0f}只", flush=True)

    # 保存
    out_path = os.path.join(OUTPUT_DIR, "xtreme_winrate_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n  结果保存: {out_path}", flush=True)
    print(f"\n  完成!", flush=True)


if __name__ == "__main__":
    main()
