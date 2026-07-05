#!/usr/bin/env python3
"""回测引擎 — 滚动IC加权因子融合策略

流程:
  1. 计算fwd收益 → 2. 每日Rank IC → 3. 滚动IC均值 → 4. IC→权重 → 5. 选股持有
  评估: 年化/Sharpe/MDD/Calmar/逐年/因子权重/IC统计
"""
import numpy as np
import pandas as pd
import json, os, time, warnings
from typing import Dict, List

import config
from ic_engine import (
    compute_daily_rank_ic, compute_rolling_ic,
    compute_weights_history, compute_composite_score, ic_summary_stats,
)

warnings.filterwarnings("ignore")


def compute_forward_returns(df: pd.DataFrame, horizons: List[int] = [5]) -> pd.DataFrame:
    """计算前向收益: fwd_ret_h = close_{t+h}/close_t - 1"""
    result = df.copy()
    for h in horizons:
        fwd_price = result.groupby("stock_code")["close"].transform(
            lambda x: x.shift(-h))
        result[f"fwd_ret_{h}"] = (fwd_price / result["close"]) - 1.0
        result[f"fwd_ret_{h}"] = result[f"fwd_ret_{h}"].replace(
            [np.inf, -np.inf], np.nan)
    return result


def run_backtest(df, factor_keys, factor_raw_cols, factor_z_cols, **kwargs):
    """完整滚动IC加权回测"""
    holding_period = kwargs.get("holding_period", config.FWD_HORIZON)
    top_n = kwargs.get("top_n", config.TOP_N)
    ic_window = kwargs.get("ic_window", config.IC_WINDOW)
    ic_min_periods = kwargs.get("ic_min_periods", config.IC_MIN_PERIODS)
    ic_method = kwargs.get("ic_method", config.IC_METHOD)
    weight_method = kwargs.get("weight_method", config.WEIGHT_METHOD)
    smooth_alpha = kwargs.get("smooth_alpha", config.SMOOTH_ALPHA)
    smooth_enabled = kwargs.get("smooth_enabled", config.SMOOTH_ENABLED)
    cost = kwargs.get("cost", config.COST)
    start_test = kwargs.get("start_test", config.TEST_START)
    do_vol_filter = kwargs.get("vol_filter", True)
    do_nav_filter = kwargs.get("nav_ma_filter", True)

    print(f"\n{'=' * 60}")
    print(f"[回测] 滚动IC加权 | 因子: {', '.join(config.active_factor_names())}")
    print(f"       Top{top_n} | 持有{holding_period}d | 成本{cost*100:.1f}%")
    print(f"       IC={ic_method}({ic_window}) | 权重={weight_method} | 平滑={smooth_alpha}")
    print(f"{'=' * 60}")

    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    all_dates = sorted(df["trade_date"].unique())
    start_ts = pd.Timestamp(start_test)
    test_dates = [d for d in all_dates if d >= start_ts]
    if not test_dates:
        raise ValueError("无测试数据")
    print(f"  全部: {len(all_dates)}日 | 测试: {len(test_dates)}日 "
          f"({test_dates[0].date()}~{test_dates[-1].date()})")

    fwd_col = f"fwd_ret_{config.FWD_HORIZON}"
    if fwd_col not in df.columns:
        df = compute_forward_returns(df)

    # 1. IC计算
    t0 = time.time()
    daily_ic = compute_daily_rank_ic(df, factor_raw_cols, forward_ret_col=fwd_col)
    rolling_ic = compute_rolling_ic(daily_ic, window=ic_window,
                                     min_periods=ic_min_periods, method=ic_method)
    print(f"  IC: {len(daily_ic)}日 → {len(rolling_ic)}日滚动 ({time.time()-t0:.1f}s)")

    ic_stats = ic_summary_stats(daily_ic)
    print("  IC摘要:")
    for _, r in ic_stats.iterrows():
        print(f"    {r['factor']:<12s} IC={r['mean_ic']:+.4f}  IR={r['ir']:.3f}  "
              f"正率={r['positive_pct']:.0f}%  最新60d={r['latest_60d']:+.4f}")

    # 2. 权重
    t0 = time.time()
    re_dates = test_dates[::holding_period]
    factor_names = [config.FACTOR_DEFS[k]["name"] for k in factor_keys]
    weights_hist = compute_weights_history(
        rolling_ic, re_dates, method=weight_method,
        smooth_alpha=smooth_alpha, smooth_enabled=smooth_enabled,
        min_weight=config.MIN_WEIGHT, factor_cols=factor_names)
    print(f"  权重: {len(weights_hist)}个调仓日 ({time.time()-t0:.1f}s)")

    # 3. 波动率风控
    vol_f = {}
    if do_vol_filter:
        dr_list = []
        for d in test_dates:
            sub = df[df["trade_date"] == d]
            ret_m = sub["pct_change"].dropna().mean() / 100.0 if len(sub) > 0 else 0.0
            dr_list.append(ret_m)
        rs = pd.Series(dr_list, index=test_dates)
        vol_a = rs.rolling(config.VOL_WINDOW).std().mul(np.sqrt(252))
        vol_pct = vol_a.expanding().rank(pct=True)
        for d in test_dates:
            x = vol_pct.get(pd.Timestamp(d))
            vol_f[d] = config.VOL_REDUCE if (x is not None and not pd.isna(x) and x > config.VOL_PCTILE) else 1.0
        n_r = sum(1 for v in vol_f.values() if v < 1.0)
        print(f"  波动率风控: {n_r}/{len(vol_f)}日触发 ({n_r/len(vol_f)*100:.1f}%)")

    # 4. 主回测
    daily_sr, daily_br = [], []
    nav_records = []
    trade_recs = []
    weight_series = []
    hist_daily = []
    cs_nav, cb_nav = 1.0, 1.0

    all_day = {}
    for d in all_dates:
        sub = df[df["trade_date"] == d].dropna(subset=factor_raw_cols)
        all_day[d] = sub

    for i in range(len(re_dates) - 1):
        entry_d, exit_d = re_dates[i], re_dates[i + 1]
        if entry_d not in weights_hist:
            continue
        w = weights_hist[entry_d]
        fnames = list(w.keys())
        dd = all_day.get(entry_d)
        if dd is None or len(dd) < top_n:
            continue

        pm = vol_f.get(entry_d, 1.0)
        if do_nav_filter and len(hist_daily) >= config.NAV_MA_WINDOW:
            nav_win = np.cumprod(1 + np.array(hist_daily[-config.NAV_MA_WINDOW:]))
            if nav_win[-1] < np.mean(nav_win):
                pm *= config.NAV_REDUCE
        pos = max(3, int(top_n * pm))

        scores = compute_composite_score(
            dd, [f"{n}_zscore" for n in fnames],
            np.array([w.get(n, 0) for n in fnames]))
        dd = dd.copy()
        dd["composite"] = scores
        selected = dd.nlargest(pos, "composite")
        codes = selected["stock_code"].tolist()

        hold_days = [d for d in all_dates if entry_d < d <= exit_d]
        for hd in hold_days:
            hd_data = all_day.get(hd)
            if hd_data is None:
                daily_sr.append(0.0)
                daily_br.append(0.0)
                continue
            rets = []
            for sc in codes:
                m = hd_data[hd_data["stock_code"] == sc]
                if len(m) > 0 and np.isfinite(m["pct_change"].iloc[0]):
                    rets.append(m["pct_change"].iloc[0] / 100.0)
            dr_ret = np.mean(rets) - cost / holding_period if rets else 0.0
            daily_sr.append(dr_ret)
            hist_daily.append(dr_ret)
            cs_nav *= (1 + dr_ret)

            bm_r = hd_data["pct_change"].dropna() / 100.0
            bm_r = bm_r[np.isfinite(bm_r)].mean() if len(bm_r) > 0 else 0.0
            daily_br.append(bm_r)
            cb_nav *= (1 + bm_r)
            nav_records.append((hd, cs_nav, cb_nav, pm))

        trade_recs.append({
            "entry": str(entry_d.date()), "exit": str(exit_d.date()),
            "n_stocks": len(codes), "pos_pct": round(pm, 2)})
        we = {"date": str(entry_d.date())}
        we.update(w)
        weight_series.append(we)

    if not daily_sr:
        print("  WARNING: 无数据!")
        return {"error": "no_data"}

    # Save NAV
    nav_df = pd.DataFrame(nav_records, columns=["date", "strat_nav", "bm_nav", "pos"])
    nav_df.to_csv(os.path.join(config.OUTPUT_DIR, "nav.csv"), index=False)
    print(f"  NAV: {len(nav_records)}日 → results/nav.csv")

    # 指标计算
    dr = np.array(daily_sr)
    br = np.array(daily_br[:len(dr)])
    nd = len(dr)
    ny = nd / 252
    ann_r = float((cs_nav ** (1 / max(ny, 0.1)) - 1)) if cs_nav > 0 else 0
    bm_ann = float((cb_nav ** (1 / max(ny, 0.1)) - 1)) if cb_nav > 0 else 0
    sp = float(np.mean(dr) / max(np.std(dr), 1e-10) * np.sqrt(252)) if nd > 1 else 0
    bm_sp = float(np.mean(br) / max(np.std(br), 1e-10) * np.sqrt(252)) if nd > 1 else 0
    cum = np.cumprod(1 + dr)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min(cum / peak - 1))
    cal = ann_r / abs(mdd) if mdd < 0 else 0.0
    wr = float(np.mean(dr > 0)) * 100
    vol_a = float(np.std(dr) * np.sqrt(252)) * 100
    ex = dr - br[:len(dr)]
    ex_a = float(np.mean(ex) * 252) * 100
    ex_sp = float(np.mean(ex) / max(np.std(ex), 1e-10) * np.sqrt(252)) if nd > 1 else 0
    total_r = float((cum[-1] - 1) * 100)

    # 逐年
    yearly = {}
    if len(nav_records) == nd:
        di = pd.DatetimeIndex([r[0] for r in nav_records])
        for yr in sorted(set(di.year)):
            m = di.year == yr
            if m.sum() == 0:
                continue
            yr_dr = dr[m]
            fi = np.where(m)[0][0]
            li = np.where(m)[0][-1]
            sv = 1.0 if fi == 0 else cum[fi - 1]
            yn = float((cum[li] / sv - 1) * 100) if sv > 0 else 0
            yearly[str(yr)] = {
                "ann_ret_pct": round(float(np.mean(yr_dr) * 252) * 100, 2),
                "sharpe": round(float(np.mean(yr_dr) / max(np.std(yr_dr), 1e-10) * np.sqrt(252)), 3),
                "nav_return_pct": round(yn, 2),
                "n_trading_days": int(m.sum()),
            }

    # 持有期胜率
    pw = 0.0
    if trade_recs:
        pr = []
        for tr in trade_recs:
            ed = pd.Timestamp(tr["entry"])
            xd = pd.Timestamp(tr["exit"])
            edd = all_day.get(ed)
            xdd = all_day.get(xd)
            if edd is None or xdd is None:
                continue
            ns = tr["n_stocks"]
            tr_codes = edd.nlargest(min(len(edd), ns), "composite" if "composite" in edd.columns else edd.columns[0])["stock_code"].tolist()
            rets = []
            for sc in tr_codes[:ns]:
                m = xdd[xdd["stock_code"] == sc]
                if len(m) > 0:
                    rets.append(m["pct_change"].iloc[0] / 100.0 - cost * 2)
            if rets:
                pr.append(1 if np.mean(rets) > 0 else 0)
        pw = float(np.mean(pr)) * 100 if pr else 0.0

    aw = {}
    if weight_series:
        for nm in config.active_factor_names():
            vals = [w[nm] for w in weight_series if nm in w]
            if vals:
                aw[nm] = round(float(np.mean(vals)), 4)

    results = {
        "strategy": "Rolling IC Fusion (F7+F15+F3+F4+F10)",
        "factors": config.active_factor_names(),
        "period": f"{nd} trading days ({ny:.1f} years)",
        "start_date": str(nav_records[0][0].date()) if nav_records else "",
        "end_date": str(nav_records[-1][0].date()) if nav_records else "",
        "ann_return_pct": round(ann_r * 100, 2),
        "benchmark_ann_return_pct": round(bm_ann * 100, 2),
        "excess_ann_return_pct": round(ex_a, 2),
        "total_return_pct": round(total_r, 2),
        "sharpe": round(sp, 3),
        "benchmark_sharpe": round(bm_sp, 3),
        "excess_sharpe": round(ex_sp, 3),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(cal, 3),
        "win_rate_pct": round(wr, 1),
        "period_win_rate_pct": round(pw, 1),
        "volatility_pct": round(vol_a, 2),
        "final_nav": round(float(cs_nav), 4),
        "final_bm_nav": round(float(cb_nav), 4),
        "yearly": yearly,
        "avg_factor_weights": aw,
        "n_periods": len(trade_recs),
        "ic_summary": ic_stats.to_dict("records"),
        "params": {"ic_window": ic_window, "ic_method": ic_method,
                   "weight_method": weight_method, "smooth_alpha": smooth_alpha,
                   "holding": holding_period, "top_n": top_n, "cost": cost,
                   "start_test": start_test},
    }

    # Save
    json.dump(trade_recs, open(os.path.join(config.OUTPUT_DIR, "trade_records.json"), "w"), indent=2, default=str)
    json.dump(weight_series, open(os.path.join(config.OUTPUT_DIR, "weight_evolution.json"), "w"), indent=2, default=str)
    return results


def print_results(r: Dict):
    print(f"\n{'=' * 60}")
    print(f"  {r['strategy']}")
    print(f"{'=' * 60}")
    print(f"  回测期: {r['start_date']} ~ {r['end_date']}  ({r['period']})")
    print(f"  年化收益:   {r['ann_return_pct']:>+.2f}%")
    print(f"  基准收益:   {r['benchmark_ann_return_pct']:>+.2f}%")
    print(f"  超额收益:   {r['excess_ann_return_pct']:>+.2f}%")
    print(f"  Sharpe:     {r['sharpe']:>.3f}  (基准 {r['benchmark_sharpe']:>.3f})")
    print(f"  最大回撤:   {r['max_drawdown_pct']:>.2f}%")
    print(f"  Calmar:     {r['calmar']:>.3f}")
    print(f"  波动率:     {r['volatility_pct']:>.2f}%")
    print(f"  日胜率:     {r['win_rate_pct']:>.1f}%")
    print(f"  持有期胜率: {r['period_win_rate_pct']:>.1f}%")
    print(f"  总收益:     {r['total_return_pct']:>+.2f}%  (NAV={r['final_nav']:.4f})")

    yearly = r.get("yearly", {})
    if yearly:
        print(f"\n  --- 逐年 ---")
        print(f"  {'年份':<6s} {'年化%':>8s} {'Sharpe':>8s} {'NAV%':>8s} {'天数':>6s}")
        for yr in sorted(yearly.keys()):
            y = yearly[yr]
            print(f"  {yr:<6s} {y['ann_ret_pct']:>+7.2f}% {y['sharpe']:>+7.3f} "
                  f"{y.get('nav_return_pct', 0):>+7.2f}% {y['n_trading_days']:>6d}")

    aw = r.get("avg_factor_weights", {})
    if aw:
        print(f"\n  --- 平均因子权重 ---")
        for n, w in sorted(aw.items(), key=lambda x: -x[1]):
            print(f"    {n:<12s} {w:.4f}")

    ic_s = r.get("ic_summary", [])
    if ic_s:
        print(f"\n  --- IC统计 ---")
        print(f"  {'因子':<10s} {'均值IC':>8s} {'IR':>8s} {'正IC%':>8s} {'最新60d':>10s}")
        for r_ in ic_s:
            print(f"  {r_['factor']:<10s} {r_['mean_ic']:>+8.4f} {r_['ir']:>8.3f} "
                  f"{r_['positive_pct']:>7.0f}% {r_.get('latest_60d', 0):>+10.4f}")
    print(f"\n{'=' * 60}")


def save_results(r: Dict) -> str:
    path = os.path.join(config.OUTPUT_DIR, "metrics.json")
    json.dump(r, open(path, "w"), indent=2, ensure_ascii=False, default=str)
    print(f"[保存] → {path}")
    return path
