#!/usr/bin/env python3
"""
多信号共振+集中持仓策略 — 综合回测系统
===========================================
测试信号组合对胜率和收益的影响:

信号源:
  1. F7: 52周新高 zscore > 0 (动量)
  2. F15: 大单买入占比 zscore > 0 (资金流)
  3. LHB: 龙虎榜净买入事件 (事件驱动)
  4. GDHS: 股东户数负变化 (筹码集中)

核心思路:
  - 单一信号胜率~50%, 双信号(F7+F15)共振胜率~59%
  - 三个独立信号同时确认时, 信号质量应该更高
  - 问题是: 三重/四重共振能否突破60%胜率?

用法:
  .venv/bin/python strategies/multi_signal_resonance.py
  输出: output/multi_signal/ 下含详细结果和排名表
"""

import sys, os, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "multi_signal")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 因子表达式
F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def _lhb_code_to_stock(c):
    """Convert LHB numeric code to stock_code format (sz.XXXXXX / sh.XXXXXX)"""
    n = int(c)
    if (600000 <= n <= 609999) or (601000 <= n <= 605999) or \
       (688000 <= n <= 689999) or (603000 <= n <= 603999):
        return f'sh.{c}'
    return f'sz.{c}'


def load_all_data(pool="csi1000", start="2021-01-01", end="2025-12-31",
                  load_gdhs=False):
    """
    Load and merge: OHLCV + MoneyFlow + LHB + (optional) GDHS
    """
    print("=" * 70)
    print(f"加载数据: pool={pool}, {start}~{end}, gdhs={load_gdhs}")
    print("=" * 70)

    # 1. OHLCV + MoneyFlow
    t0 = time.time()
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        print("ERROR: OHLCV数据加载失败")
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            avail = [c for c in ["buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount"]
                     if c in mf.columns]
            df = df.merge(mf[["stock_code", "trade_date"] + avail],
                          on=["stock_code", "trade_date"], how="left")
            print(f"  MoneyFlow: {len(mf)}行, +{len(avail)}列")
    except Exception as e:
        print(f"  MF加载失败: {e}")
    print(f"  基础数据: {len(df)}行, {df['stock_code'].nunique()}股, "
          f"{df['trade_date'].nunique()}天 [{time.time()-t0:.1f}s]")

    # 2. LHB 龙虎榜
    t0 = time.time()
    lhb = pd.read_parquet("data/tushare/lhb_detail/lhb_detail_full.parquet")
    lhb["stock_code"] = lhb["代码"].apply(_lhb_code_to_stock)
    lhb["dt"] = pd.to_datetime(lhb["上榜日"])
    lhb = lhb[(lhb["dt"] >= start) & (lhb["dt"] <= end)].copy()

    # LHB signal: top 30% by 净买额占总成交比 (净买>0)
    buy_events = lhb[lhb["龙虎榜净买额"] > 0]
    ratio_cutoff = buy_events["净买额占总成交比"].quantile(0.7)

    lhb_agg = lhb.groupby(["stock_code", "dt"]).agg(
        has_net_buy=("龙虎榜净买额", lambda x: (x > 0).any()),
        max_net_buy=("龙虎榜净买额", "max"),
        has_inst_buy=("解读",
            lambda x: x.str.contains("机构买入", na=False).any() if len(x) > 0 else False),
        has_power_buy=("净买额占总成交比",
            lambda x: (x > ratio_cutoff).any() if len(x) > 0 else False),
        lhb_forward_5d=("上榜后5日", "mean"),
    ).reset_index()
    lhb_agg.columns = ["stock_code", "dt", "has_net_buy", "max_net_buy",
                        "has_inst_buy", "has_power_buy", "lhb_forward_5d"]

    df = df.merge(
        lhb_agg.rename(columns={"dt": "trade_date"}),
        on=["stock_code", "trade_date"], how="left"
    )
    for c in ["has_net_buy", "has_inst_buy", "has_power_buy"]:
        df[c] = df[c].fillna(False).astype(bool)
    df["max_net_buy"] = df["max_net_buy"].fillna(0)

    n_lhb = df["has_net_buy"].sum()
    n_inst = df["has_inst_buy"].sum()
    n_power = df["has_power_buy"].sum()
    print(f"  LHB: {len(lhb):,}条事件 [{time.time()-t0:.1f}s]")
    print(f"    有净买>0: {n_lhb:,}  ({n_lhb/len(df)*100:.1f}%)")
    print(f"    有机构买入: {n_inst:,} ({n_inst/len(df)*100:.1f}%)")
    print(f"    有强力买入: {n_power:,} ({n_power/len(df)*100:.1f}%)")

    # 3. GDHS 股东户数 (optional)
    if load_gdhs:
        t0 = time.time()
        gdhs = pd.read_parquet("data/tushare/gdhs_daily_rebuilt.parquet",
                                columns=["stock_code", "trade_date",
                                         "gdhs_change_pct", "gdhs_count_current"])
        gdhs["trade_date"] = pd.to_datetime(gdhs["trade_date"])
        gdhs = gdhs[(gdhs["trade_date"] >= start) & (gdhs["trade_date"] <= end)]

        # Only keep rows where GDHS actually changed (report dates)
        gdhs = gdhs.sort_values(["stock_code", "trade_date"])
        gdhs["gdhs_changed"] = gdhs.groupby("stock_code")["gdhs_count_current"] \
            .transform(lambda x: x != x.shift(1))
        gdhs_signal = gdhs[gdhs["gdhs_changed"]].copy()

        df = df.merge(
            gdhs_signal[["stock_code", "trade_date", "gdhs_change_pct"]],
            on=["stock_code", "trade_date"], how="left"
        )
        # Forward-fill for non-report dates
        df["gdhs_change_pct"] = df.groupby("stock_code")["gdhs_change_pct"] \
            .transform(lambda x: x.ffill())
        # Winsorize + zscore
        chg = df["gdhs_change_pct"].fillna(0)
        lo, hi = np.percentile(chg, [1, 99])
        chg = np.clip(chg, lo, hi)
        df["gdhs_chg_z"] = (chg - chg.mean()) / max(chg.std(), 1e-10)

        print(f"  GDHS: {len(gdhs):,}行 [{time.time()-t0:.1f}s]")
        print(f"    变化事件: {len(gdhs_signal):,} ({gdhs_signal['trade_date'].nunique()}天)")
        print(f"    GDHS负变化比例: {(df['gdhs_change_pct']<0).mean()*100:.1f}%")
        print(f"    负zscore <-0.5比例: {(df['gdhs_chg_z']<-0.5).mean()*100:.1f}%")
    else:
        df["gdhs_chg_z"] = 0.0
        print("  GDHS: 跳过 (使用 --signals all 加载)")

    return df


def compute_signal_combinations(df):
    """
    Compute all signal combination scores.
    Each signal is binary (>0 / True means positive).
    """
    t0 = time.time()

    # Compute base factors
    F7 = np.asarray(cf(df, F7_EXPR), dtype=float)
    F15 = np.asarray(cf(df, F15_EXPR), dtype=float)
    df["F7"] = np.nan_to_num(F7, nan=0.0)
    df["F15"] = np.nan_to_num(F15, nan=0.0)

    # Binary signals
    df["SIG_F7"] = df["F7"] > 0
    df["SIG_F15"] = df["F15"] > 0
    df["SIG_LHB"] = df["has_net_buy"].values
    df["SIG_LHB_INST"] = df["has_inst_buy"].values
    df["SIG_LHB_POWER"] = df["has_power_buy"].values
    df["SIG_GDHS"] = df["gdhs_chg_z"] < -0.5

    # Combination scores
    combos = {
        # Dual signals (baseline)
        "F7_F15": (["SIG_F7", "SIG_F15"], ["F7", "F15"]),
        # F7/F15 + LHB variants
        "F7_F15_LHB": (["SIG_F7", "SIG_F15", "SIG_LHB"], ["F7", "F15"]),
        "F7_F15_LHB_INST": (["SIG_F7", "SIG_F15", "SIG_LHB_INST"], ["F7", "F15"]),
        "F7_F15_LHB_POWER": (["SIG_F7", "SIG_F15", "SIG_LHB_POWER"], ["F7", "F15"]),
        # F7/F15 + GDHS
        "F7_F15_GDHS": (["SIG_F7", "SIG_F15", "SIG_GDHS"], ["F7", "F15"]),
        # Triple LHB variants
        "F7_LHB_POWER": (["SIG_F7", "SIG_LHB_POWER"], ["F7"]),
        "F15_LHB_POWER": (["SIG_F15", "SIG_LHB_POWER"], ["F15"]),
        # LHB only (baselines)
        "LHB_ONLY": (["SIG_LHB"], []),
        "LHB_INST_ONLY": (["SIG_LHB_INST"], []),
        "LHB_POWER_ONLY": (["SIG_LHB_POWER"], []),
        # F7 only
        "F7_ONLY": (["SIG_F7"], ["F7"]),
        "F15_ONLY": (["SIG_F15"], ["F15"]),
    }

    for name, (sig_cols, score_cols) in combos.items():
        mask = np.all([df[c].values for c in sig_cols], axis=0)
        if score_cols:
            score = np.sum([df[c].values for c in score_cols], axis=0)
        else:
            score = np.ones(len(df))
        score[~mask] = -999.0
        df[f"COMBO_{name}"] = score
        n_active = mask.sum()
        print(f"  {name:>25}: {n_active:>8,} rows ({n_active/len(df)*100:.2f}%)")

    print(f"  信号计算: {time.time()-t0:.1f}s")
    return df


def backtest_combo(df, dates, combo_col, top_n=5, holding=5, cost=0.0015):
    """
    Single backtest for one signal combination at one concentration level.
    Returns dict with metrics.
    """
    rb_dates = dates[::holding]
    trades = []
    daily_rets = []
    daily_nav = [1.0]
    cash_days = 0
    total_days = 0

    for i, rb in enumerate(rb_dates):
        if i + 1 >= len(rb_dates):
            break
        nxt = rb_dates[i + 1]
        period_dates = [d for d in dates if rb < d <= nxt]
        total_days += len(period_dates)

        rb_slice = df[df["trade_date"] == rb].dropna(subset=[combo_col]).copy()
        if len(rb_slice) == 0:
            for _ in period_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
            cash_days += len(period_dates)
            continue

        vals = rb_slice[combo_col].values
        valid = vals > -500
        if valid.sum() < 1:
            for _ in period_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
            cash_days += len(period_dates)
            continue

        # FIX: require >= top_n qualifying stocks, otherwise stay in cash
        if valid.sum() < top_n:
            for _ in period_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
            cash_days += len(period_dates)
            continue

        # Select top N
        valid_idx = np.where(valid)[0]
        sorted_idx = valid_idx[np.argsort(-vals[valid_idx])]
        pick_idx = sorted_idx[:top_n]
        selected = rb_slice.iloc[pick_idx]
        codes_sel = selected["stock_code"].unique().tolist()
        entry_map = selected.set_index("stock_code")["close"].to_dict()

        if len(codes_sel) < 1:
            for _ in period_dates:
                daily_rets.append(0.0)
                daily_nav.append(daily_nav[-1])
            cash_days += len(period_dates)
            continue

        # Daily tracking
        for hd in period_dates:
            hd_slice = df[df["trade_date"] == hd]
            day_rets = []
            for sc in codes_sel:
                row = hd_slice[hd_slice["stock_code"] == sc]
                if len(row) == 0:
                    continue
                pct = row.iloc[0].get("pct_change", 0)
                if pct is None or pd.isna(pct):
                    continue
                day_rets.append(float(pct) / 100)
            port_ret = np.mean(day_rets) if day_rets else 0.0
            daily_rets.append(port_ret)
            daily_nav.append(daily_nav[-1] * (1 + port_ret))

        # Period return
        period_rets = []
        for sc in codes_sel:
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
            period_rets.append(exit_c / entry_c - 1 - cost * 2)

        if period_rets:
            avg_ret = float(np.mean(period_rets))
            trades.append({
                "entry": str(rb.date()) if hasattr(rb, "date") else str(rb),
                "exit": str(nxt.date()) if hasattr(nxt, "date") else str(nxt),
                "n": len(period_rets),
                "ret": round(avg_ret, 6),
            })

    # Metrics
    trade_rets = np.array([t["ret"] for t in trades])
    daily_arr = np.array(daily_rets)
    nav_arr = np.array(daily_nav)

    if len(trade_rets) == 0:
        return {
            "n_trades": 0, "win_rate": 0, "avg_return": 0,
            "annual_return": 0, "daily_sharpe": 0, "max_dd": 0,
            "total_nav": 1.0, "in_market_pct": 0, "avg_positions": 0, "max_consec_losses": 0,
        }

    wins = trade_rets > 0
    in_market_pct = (1 - cash_days / max(total_days, 1)) * 100
    avg_pos = np.mean([t["n"] for t in trades]) if trades else 0

    signs = (trade_rets > 0).astype(int)
    max_cl = 0
    cur = 0
    for s in (signs == 0).astype(int):
        if s:
            cur += 1
            max_cl = max(max_cl, cur)
        else:
            cur = 0

    metrics = {
        "n_trades": int(len(trade_rets)),
        "n_wins": int(wins.sum()),
        "n_losses": int((~wins).sum()),
        "win_rate": round(float(wins.mean()), 4),
        "avg_trade_ret": round(float(trade_rets.mean()), 6),
        "avg_win": round(float(trade_rets[wins].mean()), 6) if wins.sum() > 0 else 0,
        "avg_loss": round(float(trade_rets[~wins].mean()), 6) if (~wins).sum() > 0 else 0,
        "profit_ratio": round(abs(trade_rets[wins].mean() / trade_rets[~wins].mean()), 4)
            if wins.sum() > 0 and (~wins).sum() > 0 else 999,
        "total_nav": round(float(nav_arr[-1]), 4),
        "total_return": round(float(nav_arr[-1] - 1), 4),
        "annual_return": round(float((1 + daily_arr.mean()) ** 252 - 1), 4),
        "daily_sharpe": round(daily_arr.mean() / max(daily_arr.std(), 1e-10) * np.sqrt(252), 4),
        "max_dd": round(float(((nav_arr / np.maximum.accumulate(nav_arr)) - 1).min()), 6),
        "in_market_pct": round(in_market_pct, 1),
        "avg_positions": round(avg_pos, 1),
        "max_consec_losses": int(max_cl),
        "median_trade_ret": round(float(np.median(trade_rets)), 6),
    }
    return metrics


def run_all_backtests(df, dates, top_n_list=None, holding=5, cost=0.0015, save_path=None, save_config=None):
    """
    Run backtests for all signal combinations at all concentration levels.
    Returns ranked results list.
    """
    if top_n_list is None:
        top_n_list = [3, 5, 10, 20]

    combo_cols = [c for c in df.columns if c.startswith("COMBO_")]
    combo_names = [c.replace("COMBO_", "") for c in combo_cols]

    print("\n" + "=" * 70)
    print(f"运行回测: {len(combo_names)}个信号组合 × {len(top_n_list)}个集中度")
    print("=" * 70)

    all_results = []

    for combo_name, combo_col in zip(combo_names, combo_cols):
        for top_n in top_n_list:
            t0 = time.time()
            metrics = backtest_combo(df, dates, combo_col, top_n=top_n,
                                     holding=holding, cost=cost)
            elapsed = time.time() - t0
            result = {
                "signals": combo_name,
                "top_n": top_n,
                "holding": holding,
                **metrics,
            }
            all_results.append(result)

            wr = metrics.get("win_rate", 0)
            nt = metrics.get("n_trades", 0)
            ann = metrics.get("annual_return", 0)
            shp = metrics.get("daily_sharpe", 0)
            dd = metrics.get("max_dd", 0)
            imp = metrics.get("in_market_pct", 0)
            print(f"  {combo_name:>25} Top{top_n:>2}: "
                  f"WR={wr:.1%} N={nt:>4} Ann={ann:.1%} S={shp:.2f} "
                  f"DD={dd:.1%} InMkt={imp:.0f}% [{elapsed:.1f}s]")

        # Incremental save after each combo
        if save_path and len(all_results) % 4 == 0:
            _save_intermediate(save_path, all_results, save_config)

    # Rank by win rate
    ranked = sorted(all_results, key=lambda r: -r.get("win_rate", 0))

    print("\n" + "=" * 90)
    print("  结果排名 (按胜率)")
    print("=" * 90)
    hdr = f"  {'#':>3} {'信号组合':<28} {'Top':>4} {'胜率':>8} {'N':>5} "
    hdr += f"{'年化':>8} {'Sharp':>7} {'MDD':>7} {'在市':>5} {'连亏':>4}"
    print(hdr)
    print("  " + "-" * 77)

    for i, r in enumerate(ranked[:25], 1):
        line = f"  {i:>3} {r['signals']:<28} {r['top_n']:>4} "
        line += f"{r['win_rate']:>7.1%} {r['n_trades']:>5} "
        line += f"{r['annual_return']:>7.1%} {r['daily_sharpe']:>7.2f} "
        line += f"{r['max_dd']:>6.1%} {r['in_market_pct']:>5.0f} "
        line += f"{r.get('max_consec_losses', 0):>4}"
        print(line)

    return ranked


def _save_intermediate(out_path, all_results, config):
    """Save partial or complete results atomically (incremental checkpoint)."""
    ranked = sorted(all_results, key=lambda r: -r.get("win_rate", 0))
    with open(out_path, "w") as f:
        json.dump({
            "config": config if config else {},
            "n_configs": len(all_results),
            "ranked": ranked,
        }, f, indent=2, default=str)
    print(f"  [增量保存] {out_path} ({len(all_results)}个配置完成)")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="多信号共振策略回测")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--top_n", type=int, nargs="+", default=[3, 5, 10, 20])
    parser.add_argument("--holding", type=int, default=5)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--signals", default="lhb",
                        choices=["lhb", "all"],
                        help="'lhb'=F7+F15+LHB, 'all'=含GDHS")
    args = parser.parse_args()

    load_gdhs = (args.signals == "all")

    df = load_all_data(args.pool, args.start, args.end, load_gdhs=load_gdhs)
    if df is None:
        print("数据加载失败!")
        return
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    df = compute_signal_combinations(df)
    dates = sorted(df["trade_date"].unique())
    print(f"\n交易日数: {len(dates)}, 数据行: {len(df):,}")

    save_path = os.path.join(OUTPUT_DIR, "multi_signal_results.json")
    save_config = {"pool": args.pool, "start": args.start, "end": args.end,
                   "holding": args.holding, "signals": args.signals}
    ranked = run_all_backtests(df, dates, top_n_list=args.top_n,
                               holding=args.holding,
                               save_path=save_path, save_config=save_config)

    # Save
    out_path = os.path.join(OUTPUT_DIR, "multi_signal_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "config": {
                "pool": args.pool,
                "start": args.start,
                "end": args.end,
                "holding": args.holding,
                "signals": args.signals,
            },
            "ranked": ranked,
        }, f, indent=2, default=str)
    print(f"\n结果保存: {out_path}")


if __name__ == "__main__":
    main()
