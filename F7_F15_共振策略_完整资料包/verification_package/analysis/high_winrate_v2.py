#!/usr/bin/env python3
"""
高胜率策略 V2 — 极端信号 + 共振 + 活性筛选
=============================================
V1 发现固定持有 Top N 策略胜率 ~53% 天花板。
V2 尝试新维度：
  1) 极端信号阈值: 全市场百分位 Top 1%/2%/3%/5%
  2) 多因子共振: 2-3 个独立因子同时发出信号
  3) 活性筛选: 剔除僵尸股
  4) 更长持有期: 10/20 天
  5) 止损/止盈
"""
import sys, os, warnings, time, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def compute_factor(price_df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(price_df)


def load_data(pool="csi500", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf_df = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf_df is not None and len(mf_df) > 0:
            cols = ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount",
                    "buy_elg_vol","sell_elg_vol","net_mf_vol","net_mf_amount"]
            avail = [c for c in cols if c in mf_df.columns]
            df = df.merge(mf_df[["stock_code","trade_date"]+avail],
                         on=["stock_code","trade_date"], how="left")
    except Exception:
        pass
    return df


def _metrics(arr):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n_trades":0,"win_rate":0}
    wins = arr > 0
    nw = int(wins.sum())
    wrate = nw / n
    cum = (1 + arr).cumprod()
    mdd = (cum / np.maximum.accumulate(cum) - 1).min()
    return {
        "n_trades": n, "win_rate": round(float(wrate), 4),
        "n_wins": nw, "n_losses": n - nw,
        "avg_return": round(float(arr.mean()), 6),
        "total_return": round(float((1+arr).prod()-1), 4),
        "avg_win": round(float(arr[wins].mean()), 6) if nw > 0 else 0,
        "avg_loss": round(float(arr[~wins].mean()), 6) if nw < n else 0,
        "max_drawdown": round(float(mdd), 6),
        "ann_return": round(float((1+arr.mean())**252-1), 4),
        "median_return": round(float(np.median(arr)), 6),
    }


def backtest_scores(df, score_col, dates, holding=5,
                    threshold_pct=None, top_n=None,
                    active_filter=None, cost=0.0015):
    """
    单次回测，使用已预计算的 score_col。
    支持两种模式：
      - threshold_pct: 只选 score 前 threshold_pct 的股票
      - top_n: 只选前 N 只股票
    """
    trade_rets = []
    daily_rets = []
    rb_dates = dates[::holding]

    for i, rb in enumerate(rb_dates):
        if i+1 >= len(rb_dates):
            break
        nxt = rb_dates[i+1]

        mask = df["trade_date"] == rb
        if active_filter is not None:
            mask &= active_filter
        rb_slice = df.loc[mask].dropna(subset=[score_col])
        if len(rb_slice) == 0:
            continue

        vals = rb_slice[score_col].values
        if threshold_pct is not None:
            thr = np.percentile(vals, 100 * (1 - threshold_pct))
            selected = rb_slice[vals >= thr]
        elif top_n is not None:
            idx = np.argsort(-vals)[:top_n]
            selected = rb_slice.iloc[idx]
        else:
            continue

        if len(selected) < 1:
            continue

        codes = selected["stock_code"].values
        closes = selected["close"].values

        # 持有期
        hold_mask = (df["trade_date"] > rb) & (df["trade_date"] <= nxt)
        hold = df.loc[hold_mask, ["stock_code","trade_date","close","pct_change"]]

        # 每日持仓收益
        for hd, grp in hold.groupby("trade_date"):
            day_vals = grp.set_index("stock_code")[["pct_change"]]
            rets = []
            for sc in codes:
                if sc in day_vals.index:
                    r = float(day_vals.loc[sc,"pct_change"] or 0) / 100
                    rets.append(r)
            if rets:
                daily_rets.append(np.mean(rets))

        # 整段持有期
        total_rets = []
        for sc, ec in zip(codes, closes):
            if np.isnan(ec) or ec == 0:
                continue
            row = hold[hold["stock_code"] == sc]
            if len(row) == 0:
                continue
            xc = row["close"].values[-1]
            if np.isnan(xc):
                continue
            total_rets.append(xc / ec - 1 - cost*2)

        if total_rets:
            trade_rets.append(np.mean(total_rets))

    if len(trade_rets) == 0:
        return None

    tm = _metrics(np.array(trade_rets))
    dm = _metrics(np.array(daily_rets))

    return {
        "trade_metrics": tm,
        "daily_metrics": {
            "n_days": dm["n_trades"],
            "daily_sharpe": round(float(dm["avg_return"]/max(dm.get("avg_return",0)*0.01, np.array(daily_rets).std())*np.sqrt(252)), 4) if dm.get("n_trades",0) > 20 else 0,
            "daily_total_ret": dm["total_return"],
            "daily_max_dd": dm["max_drawdown"],
        }
    }


def main():
    print("=" * 70, flush=True)
    print("  高胜率策略 V2 — 极端信号 + 共振 + 活性筛选", flush=True)
    print("=" * 70, flush=True)

    POOL = "csi500"; START = "2021-01-01"; END = "2025-12-31"
    print(f"\n配置: {POOL} {START}~{END}", flush=True)
    t0 = time.time()

    # ── 1. 加载数据 ──
    print("\n[1] 加载数据...", flush=True)
    df = load_data(POOL, START, END)
    if df is None:
        return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    dates = sorted(df["trade_date"].unique())
    has_mf = "buy_lg_vol" in df.columns
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股票, {len(dates)}天, MF={has_mf}", flush=True)
    if not has_mf:
        return

    # ── 2. 预计算因子 → 直接加为列 ──
    print("\n[2] 预计算因子...", flush=True)
    factor_exprs = {
        "f_F7": "zscore(close / ts_max(high, 252))",
        "f_F15": "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))",
        "f_F15B": "zscore(buy_lg_amount / (buy_lg_amount + sell_lg_amount + 1))",
        "f_F3": "zscore(negate(ts_std(returns, 20)))",
        "f_F2": "zscore(ts_delta(close, 10) / ts_mean(close, 10))",
    }
    for fname, expr in factor_exprs.items():
        t1 = time.time()
        fv = compute_factor(df, expr)
        df[fname] = np.asarray(fv, dtype=float)
        print(f"  {fname}: {time.time()-t1:.1f}s", flush=True)

    # 组合得分
    df["s_HC1"] = (df["f_F7"] + df["f_F15"]) / 2
    df["s_HC2"] = (df["f_F7"] + df["f_F15B"]) / 2
    df["s_HC3"] = (df["f_F7"] + df["f_F15"] + df["f_F3"]) / 3
    df["s_S5"] = (df["f_F7"] + df["f_F15"] + df["f_F3"] + df["f_F2"] + np.maximum(df["f_F3"], df["f_F7"])) / 5

    # 活性筛选掩码
    vol_col = "amount"
    if vol_col in df.columns:
        amt = df[vol_col].values.astype(float)
        thr = np.nanpercentile(amt, 20)
        active = amt > thr
        vol_col = amt
    else:
        active = np.ones(len(df), dtype=bool)
        thr = 0
    print(f"  活性筛选: volume > P20 ({thr:.0f}), 保留 {active.sum()}/{len(active)} 行", flush=True)

    results = {}

    # ── 3. 单一高效回测函数 ──
    def run_test(name, score_col, threshold_pct=None, top_n=None,
                 holding=5, use_active=False):
        af = active if use_active else None
        res = backtest_scores(df, score_col, dates, holding=holding,
                              threshold_pct=threshold_pct, top_n=top_n,
                              active_filter=af)
        if res and res["trade_metrics"]["n_trades"] > 0:
            tm = res["trade_metrics"]
            dm = res["daily_metrics"]
            if dm["daily_total_ret"] not in (0, "nan", None) and not (isinstance(dm["daily_total_ret"], float) and np.isnan(dm["daily_total_ret"])):
                results[name] = res
                avg_n = len(results)
                if avg_n % 5 == 0:
                    print(f"  [{avg_n}] {name[:50]:50s} "
                          f"wr={tm['win_rate']:.1%} n={tm['n_trades']:>3} "
                          f"ret={dm['daily_total_ret']:>7.1%} "
                          f"sh={dm.get('daily_sharpe',0):.3f}", flush=True)

    print("\n[3a] 极端信号阈值...", flush=True)
    for pct in [0.01, 0.02, 0.03, 0.05]:
        run_test(f"X_F7_{pct:.0%}_H5", "f_F7", threshold_pct=pct, holding=5)
        run_test(f"X_F15_{pct:.0%}_H5", "f_F15", threshold_pct=pct, holding=5)
        run_test(f"X_HC1_{pct:.0%}_H5", "s_HC1", threshold_pct=pct, holding=5)
        run_test(f"X_HC1_{pct:.0%}_H10", "s_HC1", threshold_pct=pct, holding=10)
        run_test(f"X_HC1_{pct:.0%}_H5_active", "s_HC1", threshold_pct=pct, holding=5, use_active=True)

    print("\n[3b] 更长持有期...", flush=True)
    for hold in [10, 20]:
        run_test(f"X_HC1_top3_H{hold}", "s_HC1", top_n=3, holding=hold)
        run_test(f"X_HC1_top5_H{hold}", "s_HC1", top_n=5, holding=hold)
        run_test(f"X_HC1_3%_H{hold}", "s_HC1", threshold_pct=0.03, holding=hold)

    print("\n[3c] 传统 Top N (V1 验证)...", flush=True)
    for n in [3, 5, 10]:
        run_test(f"T_HC1_top{n}_H5", "s_HC1", top_n=n, holding=5)
        run_test(f"T_HC3_top{n}_H5", "s_HC3", top_n=n, holding=5)
        run_test(f"T_S5_top{n}_H5", "s_S5", top_n=n, holding=5)

    # ── 4. 排名 ──
    print("\n[4] 排名报告...", flush=True)
    valid = [(k, v) for k, v in results.items()
             if v["trade_metrics"]["n_trades"] >= 5
             and v["daily_metrics"].get("daily_total_ret", 0) not in (0, "nan", None)]

    by_wr = sorted(valid, key=lambda x: x[1]["trade_metrics"]["win_rate"], reverse=True)
    by_sh = sorted(valid, key=lambda x: x[1]["daily_metrics"].get("daily_sharpe", 0), reverse=True)
    by_rt = sorted(valid, key=lambda x: x[1]["daily_metrics"]["daily_total_ret"], reverse=True)

    def pr(title, items):
        print(f"\n  ┌─ {title}", flush=True)
        print(f"  │ {'排名':>3}  {'名称':<50} {'胜率':>6} {'交易':>5} {'总收益':>8} {'Sharpe':>7}", flush=True)
        print(f"  │ {'─'*80}", flush=True)
        for i,(k,v) in enumerate(items[:20], 1):
            tm = v["trade_metrics"]; dm = v["daily_metrics"]
            print(f"  │ {i:>3}  {k:<50} {tm['win_rate']:>6.1%} {tm['n_trades']:>5} "
                  f"{dm['daily_total_ret']:>7.1%} {dm.get('daily_sharpe',0):>7.3f}", flush=True)

    pr("按胜率", by_wr)
    pr("按Sharpe", by_sh)
    pr("按总收益", by_rt)

    out = {
        "config": {"pool": POOL, "start": START, "end": END},
        "results": results,
        "rankings": {
            "by_winrate": [{"name":k,
                "win_rate":v["trade_metrics"]["win_rate"],
                "n_trades":v["trade_metrics"]["n_trades"],
                "total_return":v["daily_metrics"]["daily_total_ret"],
                "sharpe":v["daily_metrics"].get("daily_sharpe",0)}
                for k,v in by_wr],
        }
    }
    op = os.path.join(OUTPUT_DIR, "high_winrate_v2_results.json")
    with open(op, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n  保存: {op}", flush=True)
    print(f"\n  总耗时: {time.time()-t0:.0f}s", flush=True)
    print("  完成!", flush=True)


if __name__ == "__main__":
    main()
