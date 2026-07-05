#!/usr/bin/env python3
"""
Rolling IC Fusion Strategy — 动态因子权重融合
================================================================
核心理念: 用历史滚动IC(信息系数)决定每个因子的实时权重
  因子当前越有效 → 权重越高  (IC均值越大)
  因子近期失效   → 权重归零  (IC均值≤0)

5个因子 (全部OHLCV可计算, 不依赖资金流):
  F7  (52周新高):    zscore(close / ts_max(high, 252))
  F3  (低波20):      zscore(-1 * ts_std(returns, 20))
  F4  (低波60):      zscore(-1 * ts_std(returns, 60))
  F10 (AntiBeta):    zscore(-1 * ts_corr(close, ts_mean(close, 252), 60))
  VREV(低换手):      zscore(-1 * volume / ts_mean(volume, 20))

加权: 滚动60日平均Rank IC → max(0, IC)归一化 → 指数平滑(alpha=0.7)
选股: 综合得分 Top 50 等权, 5日非重叠持有
风控: CSI500波动率80pct减仓50% + 策略NAV<60日MA减仓50%

用法:
  .venv/bin/python3 rolling_ic_fusion/rolling_ic_strategy.py
  .venv/bin/python3 rolling_ic_fusion/rolling_ic_strategy.py --ic-only
  .venv/bin/python3 rolling_ic_fusion/rolling_ic_strategy.py --full
"""

import sys, os, warnings, json, time, argparse
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "rolling_ic_fusion", "backtest_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 5个因子表达式 (全部纯OHLCV) ──
FACTORS = {
    "F7_52w_high":   "zscore(close / ts_max(high, 252))",
    "F3_lowvol_20":  "zscore(-1 * ts_std(returns, 20))",
    "F4_lowvol_60":  "zscore(-1 * ts_std(returns, 60))",
    "F10_anti_beta": "zscore(-1 * ts_corr(close, ts_mean(close, 252), 60))",
    "VREV_low_turn": "zscore(-1 * volume / ts_mean(volume, 20))",
}

# ── 参数 ──
IC_WINDOW = 60         # 滚动IC窗口(交易日)
SMOOTH_ALPHA = 0.70    # 权重指数平滑
HOLDING = 5            # 持有期(交易日)
TOP_N = 50             # 选股数量
COST = 0.0015          # 单边交易成本
VOL_WINDOW, VOL_PCT, VOL_REDUCE = 20, 0.80, 0.50
NAV_MA_WINDOW = 60
NAV_REDUCE = 0.50

# ── 数据时间范围 ──
START_DATE = "2020-01-01"
END_DATE = "2026-06-22"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def cs_zscore(s):
    """截面zscore"""
    x = pd.Series(s)
    mu, sd = x.mean(), x.std()
    if sd == 0 or pd.isna(sd):
        return x * 0.0
    return (x - mu) / sd


def load_data(pool="csi500"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    print(f"[数据] {pool} {START_DATE}~{END_DATE}", flush=True)
    t0 = time.time()
    df = dp.load_price_data(universe=pool, start_date=START_DATE, end_date=END_DATE)
    if df is None or len(df) == 0:
        raise RuntimeError("数据加载失败!")
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    codes = df["stock_code"].unique().tolist()
    print(f"  OHLCV: {len(df):,}行 {len(codes)}股 [{time.time()-t0:.1f}s]", flush=True)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    # returns = pct_change/100
    df["returns"] = df.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    return df


def compute_factors(df):
    """计算5个因子 + 前向收益"""
    t0 = time.time()
    for name, expr in FACTORS.items():
        raw = np.asarray(cf(df, expr), dtype=float)
        df[f"{name}_raw"] = raw

    # 截面rank pct归一化
    for name in FACTORS.keys():
        df[f"{name}_rank"] = df.groupby("trade_date")[f"{name}_raw"].transform(
            lambda x: pd.Series(x).rank(pct=True).fillna(0.5))
        df[name] = df[f"{name}_rank"]  # 短引用

    dates = sorted(df["trade_date"].unique())

    # 前向收益
    df["fwd1"] = df.groupby("stock_code")["close"].transform(
        lambda x: x.shift(-1) / x - 1)
    df["fwd5"] = df.groupby("stock_code")["close"].transform(
        lambda x: x.shift(-5) / x - 1)

    print(f"  因子: {time.time()-t0:.1f}s | {dates[0]}~{dates[-1]} {len(dates)}交易日", flush=True)
    return df, dates


def compute_daily_ic(df, dates):
    """每日Rank IC (每个因子 vs 次日收益)"""
    t0 = time.time()
    factor_names = list(FACTORS.keys())
    ic_data = []

    for d in dates:
        sub = df[df["trade_date"] == d].dropna(subset=["fwd1"] +
                                                [f"{n}_raw" for n in factor_names])
        if len(sub) < 30:
            continue
        ic_row = {"date": d}
        for name in factor_names:
            vals = sub[f"{name}_raw"].values
            fwd = sub["fwd1"].values
            mask = np.isfinite(vals) & np.isfinite(fwd)
            if mask.sum() > 20:
                ic, _ = spearmanr(vals[mask], fwd[mask])
                ic_row[name] = ic if not np.isnan(ic) else 0.0
            else:
                ic_row[name] = 0.0
        ic_data.append(ic_row)

    ic_df = pd.DataFrame(ic_data).set_index("date")
    print(f"  每日IC: {len(ic_df)}天 [{time.time()-t0:.1f}s]", flush=True)
    return ic_df


def compute_rolling_weights(ic_df, rebalance_dates):
    """
    每个调仓日的因子权重:
    1. 滚动60日平均IC
    2. weight = max(0, mean_IC) / sum(max(0, mean_IC))
    3. 指数平滑 (alpha=0.70)
    """
    factor_names = list(FACTORS.keys())
    rolling_ic = ic_df.rolling(window=IC_WINDOW, min_periods=60).mean()
    weights = {}
    prev_w = None

    for rd in rebalance_dates:
        idx = rd
        if rd not in rolling_ic.index:
            avail = rolling_ic.index[rolling_ic.index <= rd]
            if len(avail) == 0:
                continue
            idx = avail[-1]

        row = rolling_ic.loc[idx]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]

        raw_w = np.array([max(0.0, row.get(n, 0.0)) for n in factor_names])
        total = raw_w.sum()
        if total > 0:
            w = raw_w / total
        else:
            w = np.ones(len(factor_names)) / len(factor_names)

        if prev_w is not None:
            w = SMOOTH_ALPHA * w + (1 - SMOOTH_ALPHA) * prev_w

        weights[rd] = {n: round(float(w[i]), 4) for i, n in enumerate(factor_names)}
        prev_w = w.copy()

    return weights


def compute_vol_filter(dates, df):
    """波动率风控: CSI500 20d波动率>80%分位 → 减仓50%"""
    dr = []
    for d in dates:
        sub = df[df["trade_date"] == d]
        dr.append(sub["pct_change"].dropna().mean() / 100.0 if len(sub) > 0 else 0.0)

    rs = pd.Series(dr, index=dates)
    vp = rs.rolling(VOL_WINDOW).std().mul(np.sqrt(252)).expanding().rank(pct=True)

    vf = {}
    for d in dates:
        x = vp.get(pd.Timestamp(d))
        vf[d] = VOL_REDUCE if (x is not None and not pd.isna(x) and x > VOL_PCT) else 1.0

    nr = sum(1 for m in vf.values() if m < 1.0)
    print(f"  波动风控: {nr}/{len(vf)}日减仓 ({nr/len(vf)*100:.1f}%)", flush=True)
    return vf


def backtest(df, dates, weights, vol_filter):
    """回测: 每5日调仓, 复合得分, TopN等权"""
    factor_names = list(FACTORS.keys())
    rb_dates = [d for d in dates[::HOLDING] if d in weights]

    dr, bm = [], []
    nav_s, trades = [], []
    weight_history = []

    all_d = {d: df[df["trade_date"] == d].dropna(subset=list(factor_names))
             for d in dates}

    cs, cb = 1.0, 1.0
    hist_r = []
    nav_s.append((rb_dates[0], cs, cb, 1.0))

    for i in range(len(rb_dates) - 1):
        rd, nd = rb_dates[i], rb_dates[i + 1]
        w = weights[rd]

        dd = all_d.get(rd)
        if dd is None or len(dd) < TOP_N:
            continue

        # ── 风控 ──
        pm = vol_filter.get(rd, 1.0)
        if len(hist_r) >= NAV_MA_WINDOW:
            hn = np.cumprod(1 + np.array(hist_r[-NAV_MA_WINDOW:]))
            if hn[-1] < np.mean(hn):
                pm *= NAV_REDUCE

        # ── 复合得分 ──
        dd = dd.copy()
        dd["composite"] = 0.0
        for name in factor_names:
            wgt = w.get(name, 0.0)
            if wgt > 0:
                z = cs_zscore(dd[f"{name}_raw"].values)
                dd["composite"] += wgt * z

        # ── 选股 ──
        n_pick = max(3, int(TOP_N * pm))
        sel = dd.sort_values("composite", ascending=False).head(n_pick)
        codes = sel["stock_code"].tolist()

        # ── 持有期 ──
        hdays = [d for d in dates if rd < d <= nd]
        for hd in hdays:
            hdd = all_d.get(hd)
            if hdd is None:
                continue
            rets = []
            for sc in codes:
                m = hdd[hdd["stock_code"] == sc]
                if len(m) > 0 and np.isfinite(m["pct_change"].iloc[0]):
                    rets.append(m["pct_change"].iloc[0] / 100.0)
            if rets:
                r_ = np.mean(rets) - COST / HOLDING
                dr.append(r_); hist_r.append(r_); cs *= (1 + r_)
            else:
                dr.append(0.0); hist_r.append(0.0)

            bm_r = hdd["pct_change"].dropna() / 100.0
            bm_r = bm_r[np.isfinite(bm_r)].mean() if len(bm_r) > 0 else 0.0
            bm.append(bm_r); cb *= (1 + bm_r)
            nav_s.append((hd, cs, cb, pm))

        # ── 记录 ──
        pr = []
        for sc in codes:
            row = dd[dd["stock_code"] == sc]
            if len(row) == 0: continue
            ec = row["close"].iloc[0]
            if np.isnan(ec) or ec == 0: continue
            ex = df[(df["stock_code"] == sc) & (df["trade_date"] == nd)]
            if len(ex) == 0: continue
            r_ = ex["close"].iloc[0] / ec - 1
            if np.isfinite(r_):
                pr.append(r_ - COST * 2)

        if pr:
            trades.append({
                "entry": str(rd)[:10], "exit": str(nd)[:10],
                "n": len(codes), "pos_pct": round(pm, 2),
                "avg_ret": round(float(np.mean(pr)), 4),
                "best": round(float(max(pr)), 4),
                "worst": round(float(min(pr)), 4),
            })

        weight_entry = {"date": str(rd)[:10]}
        weight_entry.update(w)
        weight_history.append(weight_entry)

    pd.DataFrame(nav_s, columns=["date", "strat", "bm", "pos"]).to_csv(
        os.path.join(OUTPUT_DIR, "nav.csv"), index=False)
    return dr, bm, trades, weight_history


def compute_metrics(dr, bm, weight_history):
    dr = np.array(dr)
    bm = np.array(bm)
    if len(dr) == 0:
        return {"error": "无交易"}

    ar = float(np.mean(dr) * 252)
    ba = float(np.mean(bm) * 252) if len(bm) > 0 else 0
    sp = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 0 else 0
    bs = float(np.mean(bm) / np.std(bm) * np.sqrt(252)) if len(bm) > 0 and np.std(bm) > 0 else 0

    cum = np.cumprod(1 + dr)
    rm = np.maximum.accumulate(cum)
    dd = cum / rm - 1
    mdd = float(np.min(dd))
    ca = ar / abs(mdd) if mdd < 0 else 0
    wr = float(np.mean(dr > 0))
    vol = float(np.std(dr) * np.sqrt(252))

    # 逐年
    di = pd.date_range(start=START_DATE, periods=len(dr), freq="B")[:len(dr)]
    ds = pd.Series(dr, index=di)
    yearly = {}
    for yr in sorted(set(ds.index.year)):
        yd = ds[ds.index.year == yr]
        if len(yd) > 0:
            ya = float(yd.mean() * 252)
            ys = float(yd.mean() / yd.std() * np.sqrt(252)) if yd.std() > 0 else 0
            yearly[str(yr)] = {"ann_ret_pct": round(ya * 100, 2), "sharpe": round(ys, 3),
                               "n_trading_days": len(yd)}

    ex = dr - bm if len(bm) == len(dr) else dr
    ex_ar = float(np.mean(ex) * 252)
    ex_sp = float(np.mean(ex) / np.std(ex) * np.sqrt(252)) if np.std(ex) > 0 else 0

    avg_weights = {}
    if weight_history:
        for name in list(FACTORS.keys()):
            vals = [w[name] for w in weight_history if name in w]
            if vals:
                avg_weights[name] = round(float(np.mean(vals)), 4)

    return {
        "strategy": "Rolling IC Fusion (5因子动态加权)",
        "period": f"{len(dr)}交易日",
        "ann_return_pct": round(ar * 100, 2),
        "benchmark_ann_return_pct": round(ba * 100, 2),
        "excess_ann_return_pct": round(ex_ar * 100, 2),
        "sharpe": round(sp, 3),
        "benchmark_sharpe": round(bs, 3),
        "excess_sharpe": round(ex_sp, 3),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(ca, 3),
        "win_rate_pct": round(wr * 100, 2),
        "volatility_pct": round(vol * 100, 2),
        "total_return_pct": round((cum[-1] - 1) * 100, 2),
        "yearly": yearly,
        "avg_factor_weights": avg_weights,
        "params": {"ic_window": IC_WINDOW, "smooth_alpha": SMOOTH_ALPHA,
                   "holding": HOLDING, "top_n": TOP_N},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--ic-only", action="store_true")
    parser.add_argument("--pool", default="csi500")
    args = parser.parse_args()

    print("=" * 70)
    print("  Rolling IC Fusion — 动态因子权重融合策略")
    print(f"  5因子: {', '.join(FACTORS.keys())}")
    print(f"  IC窗口: {IC_WINDOW}日 | 平滑: {SMOOTH_ALPHA} | Top{TOP_N} | {HOLDING}日")
    print("=" * 70)

    df = load_data(args.pool)
    df, dates = compute_factors(df)
    ic_df = compute_daily_ic(df, dates)

    if args.ic_only:
        print("\n[IC统计]", flush=True)
        print(f"  {'因子':<18s} {'均值IC':>8s} {'标准差':>8s} {'IR':>8s} {'正IC率':>8s} {'最新60dIC':>10s}")
        print("  " + "-" * 62)
        for name in FACTORS.keys():
            ic_vals = ic_df[name].dropna().values
            if len(ic_vals) > 0:
                mic = float(np.mean(ic_vals))
                sic = float(np.std(ic_vals))
                ir = mic / sic if sic > 0 else 0.0
                pos = float(np.mean(ic_vals > 0))
                lst = float(np.mean(ic_vals[-IC_WINDOW:])) if len(ic_vals) >= IC_WINDOW else 0.0
                print(f"  {name:<18s} {mic:>+8.4f} {sic:>8.4f} {ir:>8.4f} {pos:>8.1%} {lst:>+10.4f}")

        print(f"\n  因子IC相关系数:")
        ic_corr = ic_df[list(FACTORS.keys())].corr()
        header = "  " + " " * 16
        for n in FACTORS.keys():
            header += f" {n[:12]:>12s}"
        print(header)
        for n1 in FACTORS.keys():
            row = f"  {n1:<16s}"
            for n2 in FACTORS.keys():
                row += f" {ic_corr.loc[n1, n2]:>+12.5f}"
            print(row)
        return

    print(f"\n[回测]", flush=True)
    rb_dates = dates[::HOLDING]
    weights = compute_rolling_weights(ic_df, rb_dates)
    print(f"  权重: {len(weights)}个调仓日", flush=True)

    json.dump(
        [{"date": str(k)[:10], **v} for k, v in sorted(weights.items())],
        open(os.path.join(OUTPUT_DIR, "factor_weights_history.json"), "w"),
        indent=2, ensure_ascii=False)

    vf = compute_vol_filter(dates, df)

    t0 = time.time()
    dr, bm, trades, weight_hist = backtest(df, dates, weights, vf)
    print(f"  回测: {time.time()-t0:.1f}s, {len(dr)}交易日", flush=True)

    json.dump(weight_hist, open(os.path.join(OUTPUT_DIR, "weight_evolution.json"), "w"),
              indent=2, ensure_ascii=False)

    m = compute_metrics(dr, bm, weight_hist)

    print(f"\n{'='*60}")
    print(f"  滚动IC融合策略 绩效")
    print(f"{'='*60}")
    for k, v in [("年化收益", f"{m['ann_return_pct']:.2f}%"),
                 ("基准收益", f"{m['benchmark_ann_return_pct']:.2f}%"),
                 ("超额收益", f"{m['excess_ann_return_pct']:.2f}%"),
                 ("Sharpe", f"{m['sharpe']}"),
                 ("基准Sharpe", f"{m['benchmark_sharpe']}"),
                 ("超额Sharpe", f"{m['excess_sharpe']}"),
                 ("最大回撤", f"{m['max_drawdown_pct']:.2f}%"),
                 ("Calmar", f"{m['calmar']}"),
                 ("胜率", f"{m['win_rate_pct']:.1f}%"),
                 ("波动率", f"{m['volatility_pct']:.2f}%"),
                 ("累计收益", f"{m['total_return_pct']:.2f}%")]:
        print(f"  {k+':':<12s} {v}")

    print(f"\n  逐年:")
    print(f"  {'年份':<6s} {'年化':>8s} {'Sharpe':>8s} {'天数':>6s}")
    for yr, yd in sorted(m.get("yearly", {}).items()):
        print(f"  {yr:<6s} {yd['ann_ret_pct']:>6.2f}% {yd['sharpe']:>8.3f} {yd['n_trading_days']:>6d}")

    print(f"\n  平均因子权重:")
    for name, wgt in m.get("avg_factor_weights", {}).items():
        print(f"    {name:<18s} {wgt:.4f}")

    if args.full and trades:
        print(f"\n  最近5期:")
        print(f"  {'调仓日':<12s} {'平仓日':<12s} {'N':>5s} {'仓位':>6s} {'收益':>8s} {'最佳':>8s}")
        for t in trades[-5:]:
            print(f"  {t['entry']:<12s} {t['exit']:<12s} {t['n']:>5d} {t['pos_pct']:>6.2f} {t['avg_ret']:>+8.4f} {t['best']:>+8.4f}")
        json.dump(trades, open(os.path.join(OUTPUT_DIR, "detailed_periods.json"), "w"),
                  indent=2, ensure_ascii=False)

    json.dump({"metrics": m, "config": {"pool": args.pool, "factors": list(FACTORS.keys()),
                                         "ic_window": IC_WINDOW, "smooth_alpha": SMOOTH_ALPHA,
                                         "holding": HOLDING, "top_n": TOP_N, "cost": COST},
               "n_trades": len(trades)},
              open(os.path.join(OUTPUT_DIR, "metrics.json"), "w"),
              indent=2, ensure_ascii=False)

    print(f"\n  [保存] {OUTPUT_DIR}/")
    print(f"    metrics.json, nav.csv, factor_weights_history.json")
    print(f"\n完成!")


if __name__ == "__main__":
    main()
