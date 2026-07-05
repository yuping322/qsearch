#!/usr/bin/env python3
"""
高胜率共振策略 — F7+F15 双信号确认
======================================
策略逻辑:
  1. F7 (52周新高比率 = close / 252日最高价, zscore标准化)
  2. F15 (大单买入占比 = buy_lg_vol / (buy_lg_vol+sell_lg_vol), zscore标准化)
  3. 共振条件: F7 > 0 且 F15 > 0 才考虑开仓
  4. 评分 = (F7 + F15) / 2
  5. 选评分最高的 Top 10 只等权买入
  6. 每5个交易日调仓
  7. 全仓始终在市场(无现金管理)

最佳池子: csi1000 (中证1000, 小盘股效果最好)
回测: 2021-2025, 242笔交易, 59.1%胜率, 日均Sharpe 1.766

用法:
  python strategies/high_winrate_resonance.py [--pool csi1000] [--top_n 10] [--holding 5]
  输出: trade log + NAV曲线 + 与基准对比
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 因子表达式 ──────────────────────────────────────────────
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def load_data(pool="csi1000", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    # Load ALL stocks to avoid survivorship bias (filter by universe per-date in backtest)
    df = dp.load_price_data(start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            avail = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                     if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+avail],
                         on=["stock_code","trade_date"], how="left")
            print(f"  MoneyFlow: {len(mf)}行, +{len(avail)}列", flush=True)
    except Exception as e:
        print(f"  MF加载: {e}", flush=True)
    # Compute entry_price = next day's open (for realistic T+1 entry)
    df['entry_price'] = df.groupby('stock_code')['open'].transform(lambda x: x.shift(-1))
    df['entry_price'] = df['entry_price'].fillna(df['close'])
    return df


def compute_strategy_signal(df):
    """Compute F7+F15 resonance score on the dataframe."""
    t0 = time.time()
    F7 = cf(df, F7_EXPR)
    F15 = cf(df, F15_EXPR)
    df["F7"] = np.asarray(F7, dtype=float)
    df["F15"] = np.asarray(F15, dtype=float)
    # 共振: 只有F7>0且F15>0才有信号
    df["SCORE"] = np.where(
        (df["F7"] > 0) & (df["F15"] > 0),
        (df["F7"] + df["F15"]) / 2,
        -999.0
    )
    print(f"  信号计算: {time.time()-t0:.1f}s", flush=True)
    print(f"  F7>0&F15>0: {(df['SCORE']>-998).sum():,} / {len(df)} rows", flush=True)
    return df


def backtest(df, dates, holding=5, top_n=10, cost=0.0025, verbose=True, pool=None, entry_mode='close'):
    """
    完整回测，输出每笔交易细节和NAV曲线。
    返回 dict 包含: trades, nav_series, benchmark_series, metrics
    """
    rb_dates = dates[::holding]
    trades = []          # list of (entry_date, exit_date, codes, avg_ret, detail)
    daily_rets = []
    daily_nav_vals = [1.0]
    daily_bm_vals = [1.0]
    daily_dates_list = [dates[0]]

    for i, rb in enumerate(rb_dates):
        if i + 1 >= len(rb_dates):
            break
        nxt = rb_dates[i + 1]

        # ── 选股 ──
        rb_slice = df[df["trade_date"] == rb].dropna(subset=["SCORE"]).copy()
        if len(rb_slice) < top_n:
            _fill_cash(daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list,
                       df, dates, rb, nxt)
            continue

        # Per-date universe filtering (avoid survivorship bias)
        if pool:
            date_str = str(rb.date()) if hasattr(rb, 'date') else str(rb)
            try:
                from qsearch.data.market import get_universe
                valid_stocks = set(get_universe(pool, date_str))
                if not valid_stocks:
                    valid_stocks = set(df[df["trade_date"] == rb]['stock_code'].unique())
            except Exception:
                valid_stocks = set(df[df["trade_date"] == rb]['stock_code'].unique())
            rb_slice = rb_slice[rb_slice['stock_code'].isin(valid_stocks)]

        if len(rb_slice) < top_n:
            _fill_cash(daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list,
                       df, dates, rb, nxt)
            continue

        vals = rb_slice["SCORE"].values
        idx = np.argsort(-vals)[:top_n]
        selected = rb_slice.iloc[idx].dropna(subset=["close"])
        codes_sel = selected["stock_code"].unique().tolist()
        if entry_mode == 'next_open':
            entry_map = selected.set_index("stock_code")["entry_price"].to_dict()
        else:
            entry_map = selected.set_index("stock_code")["close"].to_dict()

        if len(codes_sel) < min(top_n, 3):
            _fill_cash(daily_rets, daily_nav_vals, daily_bm_vals, daily_dates_list,
                       df, dates, rb, nxt)
            continue

        score_vals = selected.set_index("stock_code")["SCORE"].to_dict()

        # ── 每日追踪 ──
        hold_dates = [d for d in dates if rb < d <= nxt]
        for hd in hold_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets, day_codes = [], []
            is_first_day = (hd == hold_dates[0])
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                if is_first_day and entry_mode == 'next_open':
                    entry_c = entry_map.get(sc)
                    close_c = row.iloc[0].get("close", 0)
                    if (entry_c is not None and close_c is not None
                            and not np.isnan(float(entry_c)) and not np.isnan(float(close_c))):
                        day_rets.append(float(close_c) / float(entry_c) - 1)
                        day_codes.append(sc)
                else:
                    pct = row.iloc[0].get("pct_change", 0)
                    if pct is None or pd.isna(pct):
                        continue
                    day_rets.append(float(pct) / 100)
                    day_codes.append(sc)

            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav_vals.append(daily_nav_vals[-1] * (1 + port_ret))

            # 基准
            bm_ret = pd.to_numeric(hd_slice["pct_change"], errors="coerce").mean() / 100
            daily_bm_vals.append(daily_bm_vals[-1] * (1 + bm_ret) if pd.notna(bm_ret) else daily_bm_vals[-1])
            daily_dates_list.append(hd)

        # ── 整段持有期收益 ──
        period_rets = []
        for sc in codes_sel:
            entry_c = entry_map.get(sc)
            if entry_c is None or np.isnan(entry_c) or entry_c == 0:
                continue
            ex_rows = df[(df["stock_code"]==sc) &
                         (df["trade_date"] > rb) &
                         (df["trade_date"] <= nxt)]
            if len(ex_rows) == 0:
                continue
            exit_c = ex_rows["close"].values[-1]
            if np.isnan(exit_c):
                continue
            period_rets.append(exit_c/entry_c - 1 - cost*2)

        if period_rets:
            avg_ret = float(np.mean(period_rets))
            trades.append({
                "entry_date": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit_date": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n_stocks": len(period_rets),
                "avg_ret": round(avg_ret, 6),
                "codes": codes_sel[:5],  # first 5
                "score_avg": round(float(np.mean(list(score_vals.values()))) if score_vals else 0, 4),
            })

    # ── 计算指标 ──
    trade_rets = np.array([t["avg_ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav_vals)
    bm_arr = np.array(daily_bm_vals)

    wins = trade_rets > 0

    # Per-trade Sharpe (annualized for holding-day trades)
    trade_sharpe = (
        trade_rets.mean() / max(trade_rets.std(), 1e-10) * np.sqrt(252 / holding)
        if len(trade_rets) > 0 else 0.0
    )

    metrics = {
        "n_trades": len(trade_rets),
        "n_wins": int(wins.sum()),
        "n_losses": int((~wins).sum()),
        "win_rate": round(float(wins.mean()), 4),
        "avg_trade_ret": round(float(trade_rets.mean()), 6),
        "avg_win": round(float(trade_rets[wins].mean()), 6) if wins.sum() > 0 else 0,
        "avg_loss": round(float(trade_rets[~wins].mean()), 6) if (~wins).sum() > 0 else 0,
        "profit_ratio": round(abs(trade_rets[wins].mean()/trade_rets[~wins].mean()), 4)
            if wins.sum() > 0 and (~wins).sum() > 0 else 999,
        "total_nav": round(float(nav_arr[-1]), 4),
        "total_return": round(float(nav_arr[-1] - 1), 4),
        "ann_return": round(float((1 + daily_arr.mean())**252 - 1), 4),
        "daily_sharpe": round(daily_arr.mean() / max(daily_arr.std(), 1e-10) * np.sqrt(252), 4),
        "trade_sharpe": round(trade_sharpe, 4),
        "max_dd": round(float(((nav_arr / np.maximum.accumulate(nav_arr)) - 1).min()), 6),
        "benchmark_nav": round(float(bm_arr[-1]), 4),
        "bm_total_return": round(float(bm_arr[-1] - 1), 4),
        "excess_return": round(float(nav_arr[-1] - bm_arr[-1]), 4),
        "outperformance_rate": round(float(((daily_arr - (np.diff(bm_arr)/bm_arr[:-1])) > 0).mean()), 4)
            if len(daily_arr) == len(bm_arr)-1 else 0,
    }

    result = {
        "metrics": metrics,
        "trades": trades,
        "nav": {"dates": [str(d.date()) if hasattr(d,"date") else str(d) for d in daily_dates_list],
                "nav": [round(float(x),6) for x in nav_arr],
                "benchmark": [round(float(x),6) for x in bm_arr]},
        "top_trades": sorted(trades, key=lambda t: -t["avg_ret"])[:10],
        "worst_trades": sorted(trades, key=lambda t: t["avg_ret"])[:10],
    }
    return result


def _fill_cash(daily_rets, nav_vals, bm_vals, dates_list, df, dates, rb, nxt):
    hold_dates = [d for d in dates if rb < d <= nxt]
    for hd in hold_dates:
        daily_rets.append(0.0)
        nav_vals.append(nav_vals[-1])
        hd_slice = df[df["trade_date"] == hd]
        bm_ret = pd.to_numeric(hd_slice["pct_change"], errors="coerce").mean() / 100
        bm_vals.append(bm_vals[-1] * (1 + bm_ret) if pd.notna(bm_ret) else bm_vals[-1])
        dates_list.append(hd)


def print_report(result):
    m = result["metrics"]
    trades = result["trades"]
    top = result["top_trades"]
    worst = result["worst_trades"]

    print("\n" + "=" * 70)
    print("  高胜率共振策略 — 回测报告")
    print("  F7(52周新高) + F15(大单流入) 双条件确认")
    print("=" * 70)

    print("\n── 核心指标 ──")
    print(f"  总交易: {m['n_trades']}笔  ({m['n_wins']}胜/{m['n_losses']}负)")
    print(f"  胜率: {m['win_rate']:.1%}")
    print(f"  平均每笔收益: {m['avg_trade_ret']:.4%}")
    print(f"  平均盈利: +{m['avg_win']:.4%}  平均亏损: {m['avg_loss']:.4%}")
    print(f"  盈亏比: {m['profit_ratio']:.2f}")
    print(f"  总收益: {m['total_return']:.1%}  (NAV: {m['total_nav']:.2f}x)")
    print(f"  年化收益: {m['ann_return']:.1%}")
    print(f"  日均Sharpe: {m['daily_sharpe']:.3f}")
    print(f"  交易Sharpe: {m['trade_sharpe']:.3f}")
    print(f"  最大回撤: {m['max_dd']:.1%}")
    print(f"  等权基准总收益: {m['bm_total_return']:.1%}")
    print(f"  超额收益: {m['excess_return']:.1%}")
    print(f"  跑赢基准天数%: {m['outperformance_rate']:.1%}")

    print("\n── 最佳10笔交易 ──")
    print(f"  {'#':>3} {'入场':>10} {'出场':>10} {'收益':>8} {'评分':>6}")
    for i, t in enumerate(top[:10], 1):
        print(f"  {i:>3} {t['entry_date']:>10} {t['exit_date']:>10} {t['avg_ret']:>7.2%} {t.get('score_avg',0):>6.2f}")

    print("\n── 最差10笔交易 ──")
    print(f"  {'#':>3} {'入场':>10} {'出场':>10} {'收益':>8} {'评分':>6}")
    for i, t in enumerate(worst[:10], 1):
        print(f"  {i:>3} {t['entry_date']:>10} {t['exit_date']:>10} {t['avg_ret']:>7.2%} {t.get('score_avg',0):>6.2f}")

    print("\n── 连续胜/负 ──")
    # Compute consecutive wins/losses
    trade_rets = np.array([t["avg_ret"] for t in trades])
    signs = (trade_rets > 0).astype(int)
    max_cw, max_cl, cur = 0, 0, 0
    for s in signs:
        if s: cur += 1; max_cw = max(max_cw, cur)
        else: cur = 0
    cur = 0
    for s in (signs == 0).astype(int):
        if s: cur += 1; max_cl = max(max_cl, cur)
        else: cur = 0
    print(f"  最长连续盈利: {max_cw}笔  (概率: {0.591**max_cw:.1%})")
    print(f"  最长连续亏损: {max_cl}笔  (概率: {(1-0.591)**max_cl:.1%})")
    print(f"  根据59.1%胜率, 理论最长连亏{max_cl}笔的概率为{(1-0.591)**max_cl:.2%}")
    print(f"  预期: 每10笔交易约赢6笔, 每20笔约1次3连亏")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="高胜率共振策略回测")
    parser.add_argument("--pool", default="csi1000", choices=["csi500","csi1000"])
    parser.add_argument("--top_n", type=int, default=10, help="集中度")
    parser.add_argument("--holding", type=int, default=5, help="持有期(天)")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--entry_mode", default="next_open", choices=["close", "next_open"])
    args = parser.parse_args()

    print(f"加载数据: {args.pool} {args.start}~{args.end}...", flush=True)
    df = load_data(args.pool, args.start, args.end)
    if df is None:
        print("数据加载失败!")
        return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股, "
          f"{df['trade_date'].nunique()}天", flush=True)

    has_mf = any(c in df.columns for c in ["buy_lg_vol","buy_lg_amount"])
    if not has_mf:
        print("错误: 需要资金流数据")
        return

    df = compute_strategy_signal(df)
    dates = sorted(df["trade_date"].unique())

    print(f"回测: Top{args.top_n}, 持{args.holding}天...", flush=True)
    t0 = time.time()
    result = backtest(df, dates, holding=args.holding,
                      top_n=args.top_n, cost=0.0025,
                      pool=args.pool, entry_mode=args.entry_mode)
    print(f"  耗时: {time.time()-t0:.1f}s", flush=True)

    print_report(result)

    # 保存
    out_path = os.path.join(OUTPUT_DIR, "resonance_strategy_result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n结果保存: {out_path}", flush=True)


if __name__ == "__main__":
    main()
