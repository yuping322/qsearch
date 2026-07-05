#!/usr/bin/env python3
"""
Rolling IC Fusion v2 — 精简版(3因子)
================================================================
修正:
  1. F4移除 (与F3 96%相关, 冗余)
  2. F10移除 (近零IC +0.0025, IR=0.022, 纯噪声)
  3. 仅保留3个独立正交因子

因子:
  F7  (52周新高): 趋势, 2026年最强
  F3  (低波动20): 防御, 高IR
  VREV(低换手):   低关注红利, 最高IR(0.195), 与F7/F3负相关
================================================================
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

FACTORS = {
    "F7_52w_high":  "zscore(close / ts_max(high, 252))",
    "F3_lowvol_20": "zscore(-1 * ts_std(returns, 20))",
    "VREV_low_turn":"zscore(-1 * volume / ts_mean(volume, 20))",
}

IC_WINDOW = 60; SMOOTH_ALPHA = 0.70; HOLDING = 5; TOP_N = 50; COST = 0.0015
VOL_WINDOW, VOL_PCT, VOL_REDUCE = 20, 0.80, 0.50
NAV_MA_WINDOW = 60; NAV_REDUCE = 0.50
START_DATE = "2020-01-01"; END_DATE = "2026-06-22"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def cs_zscore(s):
    x = pd.Series(s)
    mu, sd = x.mean(), x.std()
    if sd == 0 or pd.isna(sd): return x * 0.0
    return (x - mu) / sd


def load_data(pool="csi500"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    print(f"[数据] {pool} {START_DATE}~{END_DATE}", flush=True)
    t0 = time.time()
    df = dp.load_price_data(universe=pool, start_date=START_DATE, end_date=END_DATE)
    if df is None or len(df) == 0: raise RuntimeError("数据加载失败!")
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    codes = df["stock_code"].unique().tolist()
    print(f"  OHLCV: {len(df):,}行 {len(codes)}股 [{time.time()-t0:.1f}s]", flush=True)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["returns"] = df.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    return df


def compute_factors(df):
    t0 = time.time()
    for name, expr in FACTORS.items():
        raw = np.asarray(cf(df, expr), dtype=float)
        df[f"{name}_raw"] = raw
        df[f"{name}_rank"] = df.groupby("trade_date")[f"{name}_raw"].transform(
            lambda x: pd.Series(x).rank(pct=True).fillna(0.5))
        df[name] = df[f"{name}_rank"]
    dates = sorted(df["trade_date"].unique())
    df["fwd1"] = df.groupby("stock_code")["close"].transform(lambda x: x.shift(-1) / x - 1)
    df["fwd5"] = df.groupby("stock_code")["close"].transform(lambda x: x.shift(-5) / x - 1)
    print(f"  因子: {time.time()-t0:.1f}s | {len(dates)}交易日", flush=True)
    return df, dates


def compute_daily_ic(df, dates):
    t0 = time.time()
    factor_names = list(FACTORS.keys())
    ic_data = []
    for d in dates:
        sub = df[df["trade_date"] == d].dropna(subset=["fwd1"] + [f"{n}_raw" for n in factor_names])
        if len(sub) < 30: continue
        row = {"date": d}
        for name in factor_names:
            vals = sub[f"{name}_raw"].values
            fwd = sub["fwd1"].values
            mask = np.isfinite(vals) & np.isfinite(fwd)
            if mask.sum() > 20:
                ic, _ = spearmanr(vals[mask], fwd[mask])
                row[name] = ic if not np.isnan(ic) else 0.0
            else:
                row[name] = 0.0
        ic_data.append(row)
    ic_df = pd.DataFrame(ic_data).set_index("date")
    print(f"  IC: {len(ic_df)}天 [{time.time()-t0:.1f}s]", flush=True)
    return ic_df


def compute_rolling_weights(ic_df, rebalance_dates):
    factor_names = list(FACTORS.keys())
    rolling_ic = ic_df.rolling(window=IC_WINDOW, min_periods=60).mean()
    weights = {}
    prev_w = None
    for rd in rebalance_dates:
        idx = rd
        if rd not in rolling_ic.index:
            avail = rolling_ic.index[rolling_ic.index <= rd]
            if len(avail) == 0: continue
            idx = avail[-1]
        row = rolling_ic.loc[idx]
        if isinstance(row, pd.DataFrame): row = row.iloc[-1]
        raw_w = np.array([max(0.0, row.get(n, 0.0)) for n in factor_names])
        total = raw_w.sum()
        w = raw_w / total if total > 0 else np.ones(len(factor_names)) / len(factor_names)
        if prev_w is not None:
            w = SMOOTH_ALPHA * w + (1 - SMOOTH_ALPHA) * prev_w
        weights[rd] = {n: round(float(w[i]), 4) for i, n in enumerate(factor_names)}
        prev_w = w.copy()
    return weights


def compute_vol_filter(dates, df):
    dr = [df[df["trade_date"] == d]["pct_change"].dropna().mean() / 100.0 if len(df[df["trade_date"] == d]) > 0 else 0.0 for d in dates]
    rs = pd.Series(dr, index=dates)
    vp = rs.rolling(VOL_WINDOW).std().mul(np.sqrt(252)).expanding().rank(pct=True)
    vf = {d: VOL_REDUCE if (x := vp.get(pd.Timestamp(d))) is not None and not pd.isna(x) and x > VOL_PCT else 1.0 for d in dates}
    nr = sum(1 for m in vf.values() if m < 1.0)
    print(f"  波动风控: {nr}/{len(vf)}日减仓 ({nr/len(vf)*100:.1f}%)", flush=True)
    return vf


def backtest(df, dates, weights, vol_filter):
    factor_names = list(FACTORS.keys())
    rb_dates = [d for d in dates[::HOLDING] if d in weights]
    dr, bm, nav_s, trades, weight_history = [], [], [], [], []
    all_d = {d: df[df["trade_date"] == d].dropna(subset=list(factor_names)) for d in dates}
    cs, cb, hist_r = 1.0, 1.0, []
    nav_s.append((rb_dates[0], cs, cb, 1.0))
    for i in range(len(rb_dates) - 1):
        rd, nd = rb_dates[i], rb_dates[i + 1]
        w = weights[rd]
        dd = all_d.get(rd)
        if dd is None or len(dd) < TOP_N: continue
        pm = vol_filter.get(rd, 1.0)
        if len(hist_r) >= NAV_MA_WINDOW:
            hn = np.cumprod(1 + np.array(hist_r[-NAV_MA_WINDOW:]))
            if hn[-1] < np.mean(hn): pm *= NAV_REDUCE
        dd = dd.copy()
        dd["composite"] = 0.0
        for name in factor_names:
            wgt = w.get(name, 0.0)
            if wgt > 0: dd["composite"] += wgt * cs_zscore(dd[f"{name}_raw"].values)
        n_pick = max(3, int(TOP_N * pm))
        sel = dd.sort_values("composite", ascending=False).head(n_pick)
        codes = sel["stock_code"].tolist()
        hdays = [d for d in dates if rd < d <= nd]
        for hd in hdays:
            hdd = all_d.get(hd)
            if hdd is None: continue
            rets = [hdd[hdd["stock_code"] == sc]["pct_change"].iloc[0] / 100.0 for sc in codes
                    if len(hdd[hdd["stock_code"] == sc]) > 0 and np.isfinite(hdd[hdd["stock_code"] == sc]["pct_change"].iloc[0])]
            if rets:
                r_ = np.mean(rets) - COST / HOLDING
                dr.append(r_); hist_r.append(r_); cs *= (1 + r_)
            else:
                dr.append(0.0); hist_r.append(0.0)
            bm_r = hdd["pct_change"].dropna() / 100.0
            bm_r = bm_r[np.isfinite(bm_r)].mean() if len(bm_r) > 0 else 0.0
            bm.append(bm_r); cb *= (1 + bm_r)
            nav_s.append((hd, cs, cb, pm))
        pr = []
        for sc in codes:
            row = dd[dd["stock_code"] == sc]
            if len(row) == 0: continue
            ec = row["close"].iloc[0]
            if np.isnan(ec) or ec == 0: continue
            ex = df[(df["stock_code"] == sc) & (df["trade_date"] == nd)]
            if len(ex) == 0: continue
            r_ = ex["close"].iloc[0] / ec - 1
            if np.isfinite(r_): pr.append(r_ - COST * 2)
        if pr:
            trades.append({"entry": str(rd)[:10], "exit": str(nd)[:10], "n": len(codes),
                           "pos_pct": round(pm, 2), "avg_ret": round(float(np.mean(pr)), 4),
                           "best": round(float(max(pr)), 4), "worst": round(float(min(pr)), 4)})
        weight_entry = {"date": str(rd)[:10]}
        weight_entry.update(w)
        weight_history.append(weight_entry)
    pd.DataFrame(nav_s, columns=["date", "strat", "bm", "pos"]).to_csv(
        os.path.join(OUTPUT_DIR, "nav_v2.csv"), index=False)
    return dr, bm, trades, weight_history


def compute_metrics(dr, bm, weight_history):
    dr, bm = np.array(dr), np.array(bm)
    if len(dr) == 0: return {"error": "无交易"}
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
    di = pd.date_range(start=START_DATE, periods=len(dr), freq="B")[:len(dr)]
    ds = pd.Series(dr, index=di)
    yearly = {}
    for yr in sorted(set(ds.index.year)):
        yd = ds[ds.index.year == yr]
        if len(yd) > 0: yearly[str(yr)] = {"ann_ret_pct": round(float(yd.mean() * 252), 2),
                                            "sharpe": round(float(yd.mean() / yd.std() * np.sqrt(252)) if yd.std() > 0 else 0, 3),
                                            "n_trading_days": len(yd)}
    ex = dr - bm if len(bm) == len(dr) else dr
    ex_ar = float(np.mean(ex) * 252)
    ex_sp = float(np.mean(ex) / np.std(ex) * np.sqrt(252)) if np.std(ex) > 0 else 0
    avg_weights = {}
    if weight_history:
        for name in list(FACTORS.keys()):
            vals = [w[name] for w in weight_history if name in w]
            if vals: avg_weights[name] = round(float(np.mean(vals)), 4)
    return {"strategy": "Rolling IC Fusion v2 (3因子精简版)", "period": f"{len(dr)}交易日",
            "ann_return_pct": round(ar * 100, 2), "benchmark_ann_return_pct": round(ba * 100, 2),
            "excess_ann_return_pct": round(ex_ar * 100, 2), "sharpe": round(sp, 3),
            "benchmark_sharpe": round(bs, 3), "excess_sharpe": round(ex_sp, 3),
            "max_drawdown_pct": round(mdd * 100, 2), "calmar": round(ca, 3),
            "win_rate_pct": round(wr * 100, 2), "volatility_pct": round(vol * 100, 2),
            "total_return_pct": round((cum[-1] - 1) * 100, 2), "yearly": yearly,
            "avg_factor_weights": avg_weights,
            "params": {"ic_window": IC_WINDOW, "smooth_alpha": SMOOTH_ALPHA, "holding": HOLDING, "top_n": TOP_N}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--pool", default="csi500")
    args = parser.parse_args()

    print("=" * 70)
    print("  Rolling IC Fusion v2 — 3因子精简版")
    print(f"  因子: {', '.join(FACTORS.keys())}")
    print(f"  IC窗口: {IC_WINDOW}日 | Top{TOP_N} | {HOLDING}日持有")
    print(f"  修正: 移除F4(冗余, 96%相关) + 移除F10(近零IC)")
    print("=" * 70)

    df = load_data(args.pool)
    df, dates = compute_factors(df)

    # IC统计
    ic_df = compute_daily_ic(df, dates)
    print(f"\n[IC统计]")
    print(f"  {'因子':<18s} {'均值IC':>8s} {'IR':>8s} {'最新60dIC':>10s}")
    for name in FACTORS.keys():
        ic_vals = ic_df[name].dropna().values
        if len(ic_vals) > 0:
            mic, sic = float(np.mean(ic_vals)), float(np.std(ic_vals))
            ir = mic / sic if sic > 0 else 0
            lst = float(np.mean(ic_vals[-IC_WINDOW:])) if len(ic_vals) >= IC_WINDOW else 0
            print(f"  {name:<18s} {mic:>+8.4f} {ir:>8.4f} {lst:>+10.4f}")

    print(f"\n[回测]", flush=True)
    rb_dates = dates[::HOLDING]
    weights = compute_rolling_weights(ic_df, rb_dates)
    vf = compute_vol_filter(dates, df)
    t0 = time.time()
    dr, bm, trades, weight_hist = backtest(df, dates, weights, vf)
    print(f"  回测: {time.time()-t0:.1f}s, {len(dr)}交易日", flush=True)
    m = compute_metrics(dr, bm, weight_hist)

    print(f"\n{'='*50}")
    print(f"  v2精简版 绩效")
    print(f"{'='*50}")
    for k, v in [("年化收益", f"{m['ann_return_pct']:.2f}%"), ("基准收益", f"{m['benchmark_ann_return_pct']:.2f}%"),
                 ("超额收益", f"{m['excess_ann_return_pct']:.2f}%"), ("Sharpe", f"{m['sharpe']}"),
                 ("Sharpe vs v1", f"--" if m.get('sharpe') is None else f"{m['sharpe']}"),
                 ("最大回撤", f"{m['max_drawdown_pct']:.2f}%"), ("Calmar", f"{m['calmar']}"),
                 ("胜率", f"{m['win_rate_pct']:.1f}%"), ("波动率", f"{m['volatility_pct']:.2f}%")]:
        print(f"  {k+':':<16s} {v}")
    print(f"\n  逐年:")
    print(f"  {'年份':<6s} {'年化':>8s} {'Sharpe':>8s} {'天数':>6s}")
    for yr, yd in sorted(m.get("yearly", {}).items()):
        print(f"  {yr:<6s} {yd['ann_ret_pct']:>6.2f}% {yd['sharpe']:>8.3f} {yd['n_trading_days']:>6d}")
    print(f"\n  平均权重: {m.get('avg_factor_weights', {})}")
    if args.full and trades:
        print(f"\n  最近5期:")
        for t in trades[-5:]:
            print(f"  {t['entry']}→{t['exit']} N={t['n']} 仓位={t['pos_pct']:.2f} 收益={t['avg_ret']:+8.4f}")

    json.dump({"metrics": m, "n_trades": len(trades)},
              open(os.path.join(OUTPUT_DIR, "metrics_v2.json"), "w"), indent=2)
    if args.full and trades:
        json.dump(trades, open(os.path.join(OUTPUT_DIR, "detailed_periods_v2.json"), "w"), indent=2)
    print(f"\n  [保存] {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
