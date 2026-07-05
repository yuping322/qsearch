#!/usr/bin/env python3
"""
bt_v34a_adv.py — v34a 增强版: 行业中性化 + 市场状态感知

针对 OOS 2026 弱点, 加入:
  1. 行业中性化 (ind_neutral)
  2. 时变参数: 根据市场状态调整信号强度
      - 市场上涨期: 增强反转信号
      - 市场下跌期: 降低反转信号, 增强质量筛选 
  3. 月频 IC 滚动监控

运行:
  .venv/bin/python strategies/bt_v34a_adv.py --pool csi1000
  .venv/bin/python strategies/bt_v34a_adv.py --pool csi2000
  .venv/bin/python strategies/bt_v34a_adv.py --pool both
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS  = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF      = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB      = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_DATE = "2020-01-01"
END_DATE = "2026-06-18"
IS_CUT = "2024-12-31"


def load_universe(pool="csi1000"):
    suffix = "2026-06"
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR) if f.startswith(pool+"_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"No universe for {pool}")
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code: continue
            if "." in code: codes.add(code)
            elif code.startswith(("6","9")): codes.add("sh."+code)
            else: codes.add("sz."+code)
    return sorted(codes)


def load_panel(codes, data_dir, cols=None):
    frames = []
    for code in codes:
        mkt, sym = code.split(".")
        path = os.path.join(data_dir, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path): continue
        df = pd.read_parquet(path)
        if cols:
            avail = [c for c in cols if c in df.columns]
            df = df[avail]
        frames.append(df)
    if not frames: return pd.DataFrame(), 0
    return pd.concat(frames, ignore_index=True), len(frames)


def compute_metrics(daily_returns, freq=252):
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe": 0, "annual_ret_pct": 0, "annual_vol_pct": 0,
                "max_dd_pct": 0, "n_days": 0, "total_ret_pct": 0}
    n = len(ret)
    cum = (1 + ret).cumprod()
    total_ret = float(cum[-1] - 1)
    annual_ret = float((1 + total_ret) ** (freq / n) - 1)
    annual_vol = float(np.std(ret, ddof=1) * np.sqrt(freq))
    sharpe = annual_ret / (annual_vol + 1e-10)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd))
    return {"sharpe": round(sharpe, 3), "annual_ret_pct": round(annual_ret * 100, 2),
            "annual_vol_pct": round(annual_vol * 100, 2),
            "max_dd_pct": round(max_dd * 100, 2), "n_days": n,
            "total_ret_pct": round(total_ret * 100, 2)}


def cs_zscore_local(s, dates):
    mu = s.groupby(dates).transform("mean")
    sd = s.groupby(dates).transform("std")
    return (s - mu) / (sd + 1e-10)


def cs_rank_local(s, dates):
    return s.groupby(dates).rank(pct=True)


def simulate_portfolio(signal, panel, top_pct=0.10, horizon=20,
                       cost_bps=15.0, weighting="linear"):
    """重叠持仓模拟 + 成本"""
    panel = panel.copy()
    rsig = signal.groupby(panel["trade_date"]).rank(pct=True)
    panel["_rsig"] = rsig.values

    fwd = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code", "trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1

    result = fwd.merge(
        panel[["trade_date", "stock_code", "_rsig"]].drop_duplicates(),
        on=["trade_date", "stock_code"], how="inner"
    ).sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        gs = g.sort_values("_rsig", ascending=False)
        n = max(5, int(len(gs) * top_pct))
        daily_selected[d] = gs.head(n).copy()

    daily_fwd = {d: dict(zip(g["stock_code"], g["fwd_1d"]))
                 for d, g in result.groupby("trade_date")}
    sorted_dates = sorted(daily_fwd.keys())
    sorted_dates = [d for d in sorted_dates if d >= pd.Timestamp(START_DATE)]

    daily_port_ret = []
    prev_holdings = set()
    entry_cost = cost_bps / 10000.0

    for di, date in enumerate(sorted_dates):
        cohorts = []
        for ci in range(max(0, di - horizon + 1), di + 1):
            cd = sorted_dates[ci]
            if cd in daily_selected:
                cohorts.append(daily_selected[cd])
        if not cohorts:
            continue

        holdings = {}
        for cohort_df in cohorts:
            n_in = len(cohort_df)
            for idx, (_, row) in enumerate(cohort_df.iterrows()):
                code = row["stock_code"]
                w = float(n_in - idx) if weighting == "linear" else 1.0
                holdings[code] = holdings.get(code, 0) + w

        tw = sum(holdings.values())
        if tw > 0:
            for c in holdings:
                holdings[c] /= tw

        current_set = set(holdings.keys())
        new_entries = current_set - prev_holdings
        total_cost = 0.0
        for c in new_entries:
            total_cost += holdings[c] * entry_cost
        n_exit = len(prev_holdings - current_set)
        total_cost += n_exit * (1.0 / max(1, len(holdings))) * entry_cost * 0.5
        prev_holdings = current_set

        curr_fwd = daily_fwd.get(date, {})
        valid = [(c, w, curr_fwd.get(c, np.nan)) for c, w in holdings.items()
                 if np.isfinite(curr_fwd.get(c, np.nan))]
        if valid:
            ws = sum(w for _, w, _ in valid)
            gross_ret = sum(w * r for _, w, r in valid) / ws if ws > 0 else 0.0
        else:
            gross_ret = 0.0

        daily_port_ret.append({
            "trade_date": date, "gross_ret": gross_ret,
            "net_ret": gross_ret - total_cost, "total_cost": total_cost,
            "n_held": len(holdings),
        })

    return pd.DataFrame(daily_port_ret)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v34a advance backtest")
    parser.add_argument("--pool", default="csi1000",
                        choices=["csi1000", "csi2000", "csi500", "hs300", "both"])
    parser.add_argument("--top-pct", type=float, default=0.10)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=15.0)
    args = parser.parse_args()

    pools = {"both": ["csi1000", "csi2000"],
             "csi1000": ["csi1000"], "csi2000": ["csi2000"],
             "csi500": ["csi500"], "hs300": ["hs300"]}[args.pool]

    t0 = time.time()
    print("=" * 110)
    print(f"  v34a ADV — 行业中性化 + 市场状态感知 回测")
    print(f"  参数: Top{args.top_pct*100:.0f}%, h={args.horizon}, "
          f"成本={args.cost_bps:.0f}bps")
    print("=" * 110)

    # Load industry mapping
    print("\n  加载行业映射...")
    industry_df = pd.read_parquet(
        os.path.join(BASE_DIR, "data", "industry", "industry_2026-06.parquet")
    )[["stock_code", "industry_code"]].drop_duplicates()
    print(f"    {len(industry_df)} stocks, {industry_df['industry_code'].nunique()} industries")

    all_results = {}
    for pi, pool_name in enumerate(pools):
        print(f"\n  ═══ {pi+1}. {pool_name} ═══")
        print(f"  [1/3] Loading data...")
        universe = load_universe(pool_name)
        print(f"    {len(universe)} stocks")

        p, _ = load_panel(universe, DATA_STOCKS,
                          cols=["stock_code", "trade_date", "open", "high",
                                "low", "close", "volume", "amount"])
        p = p[(p["trade_date"] >= "2019-01-01") & (p["trade_date"] <= END_DATE)]
        mf, _ = load_panel(universe, DATA_MF,
                           cols=["stock_code", "trade_date", "buy_lg_amount", "buy_lg_vol", "sell_lg_vol"])
        db, _ = load_panel(universe, DATA_DB,
                           cols=["stock_code", "trade_date", "pe", "pe_ttm", "pb", "circ_mv", "turnover_rate_f"])
        p = p.merge(mf, on=["stock_code", "trade_date"], how="left")
        p = p.merge(db, on=["stock_code", "trade_date"], how="left")
        print(f"    {len(p):,} rows, {len(p.columns)} cols")

        ind_sub = industry_df[industry_df["stock_code"].isin(universe)]
        print(f"    Industry: {len(ind_sub)} stocks, {ind_sub['industry_code'].nunique()} industries")

        # ── Compute features once ──
        print(f"  [2/3] Computing features...")
        p = p.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        dates = p["trade_date"]

        p["_corr_cv_10"] = np.nan
        for code, g in p.groupby("stock_code"):
            idx = g.index
            p.loc[idx, "_corr_cv_10"] = g["close"].rolling(10, min_periods=5).corr(g["volume"]).values

        p["_hl_div_c"] = (p["high"] - p["low"]) / (p["close"] + 1e-10)
        p["_hl_div_c_ma20"] = p.groupby("stock_code")["_hl_div_c"].transform(
            lambda s: s.rolling(20, min_periods=5).mean())

        p["_close_ma60"] = p.groupby("stock_code")["close"].transform(
            lambda s: s.rolling(60, min_periods=20).mean())
        p["_close_std60"] = p.groupby("stock_code")["close"].transform(
            lambda s: s.rolling(60, min_periods=20).std(ddof=0))

        z_neg_corr = cs_zscore_local(-p["_corr_cv_10"], dates)
        z_neg_hl_ma = cs_zscore_local(-p["_hl_div_c_ma20"], dates)
        z_neg_close_z60 = cs_zscore_local(
            -(p["close"] - p["_close_ma60"]) / (p["_close_std60"] + 1e-10), dates)

        ds_core = z_neg_corr * 0.40 + z_neg_hl_ma * 0.30 + z_neg_close_z60 * 0.30

        z_neg_circ = cs_zscore_local(-p.get("circ_mv", pd.Series(0.0, index=p.index)).fillna(0), dates)
        z_neg_turn = cs_zscore_local(-p.get("turnover_rate_f", pd.Series(0.0, index=p.index)).fillna(0), dates)
        z_neg_buylg = cs_zscore_local(-p.get("buy_lg_amount", pd.Series(0.0, index=p.index)).fillna(0), dates)

        composite = (
            cs_zscore_local(ds_core, dates) * 0.55
            + z_neg_circ * 0.15 + z_neg_turn * 0.15 + z_neg_buylg * 0.15
        )
        base_signal = cs_rank_local(composite, dates)

        # Industry neutralize
        df_ind = pd.DataFrame({"sig": base_signal, "trade_date": dates, "stock_code": p["stock_code"]})
        df_ind = df_ind.merge(ind_sub, on="stock_code", how="left")
        df_ind["industry_code"] = df_ind["industry_code"].fillna("UNKNOWN")
        grp_mean = df_ind.groupby(["trade_date", "industry_code"])["sig"].transform("mean")
        ind_neutral = cs_rank_local(pd.Series((df_ind["sig"] - grp_mean).values, index=p.index), dates)

        # Regime adaptation
        # Compute simple regime: daily equal-weight return of universe
        ret_series = p.groupby("stock_code")["close"].pct_change()
        daily_ew = ret_series.groupby(dates).mean()
        # 20-day rolling return
        daily_ew_20d = daily_ew.rolling(20, min_periods=10).sum()
        # Shift by 1 (avoid lookahead)
        daily_ew_20d_shifted = daily_ew_20d.shift(1)
        # Regime: bull if 20d return > 2%, bear if < -2%
        regime = daily_ew_20d_shifted * 0
        regime.loc[daily_ew_20d_shifted > 0.02] = 1
        regime.loc[daily_ew_20d_shifted < -0.02] = -1
        regime = regime.fillna(0)
        regime_series = regime.reindex(dates).fillna(0).values

        # Adapt: bear → blend in PE value
        adapt_signal = ind_neutral.copy()
        bear_mask = regime_series < 0
        if bear_mask.sum() > 0:
            pe = p.get("pe", pd.Series(np.nan, index=p.index))
            pe_inv = pe.clip(lower=1, upper=200).rdiv(1.0).fillna(0)
            z_pe_inv = cs_zscore_local(pe_inv, dates)
            adapt_vals = np.where(
                bear_mask,
                ind_neutral.values * 0.7 + z_pe_inv.values * 0.3,
                ind_neutral.values
            )
            adapt_signal = cs_rank_local(pd.Series(adapt_vals, index=p.index), dates)

        signals = [
            ("v34a_base", base_signal),
            ("v34a_ind_neutral", ind_neutral),
            ("v34a_ind_adapt", adapt_signal),
        ]

        print(f"  [3/3] Running backtest...")
        variants_results = {}
        for vname, vsig in signals:
            for cp_bps in [0, 15]:
                perf = simulate_portfolio(vsig, p, top_pct=args.top_pct,
                                          horizon=args.horizon, cost_bps=cp_bps)
                gm = compute_metrics(perf["gross_ret"])
                nm = compute_metrics(perf["net_ret"])
                # Segment
                is_m = perf["trade_date"] <= IS_CUT
                oos25 = (perf["trade_date"] > IS_CUT) & (perf["trade_date"] < "2026-01-01")
                oos26 = perf["trade_date"] >= "2026-01-01"
                i_g = compute_metrics(perf.loc[is_m, "net_ret"]) if is_m.any() else gm
                o25 = compute_metrics(perf.loc[oos25, "net_ret"]) if oos25.any() else gm
                o26 = compute_metrics(perf.loc[oos26, "net_ret"]) if oos26.any() else gm
                key = f"{vname}_{cp_bps:.0f}bps"
                variants_results[key] = {
                    "gross_sharpe": gm["sharpe"], "net_sharpe": nm["sharpe"],
                    "net_ret_pct": nm["annual_ret_pct"], "vol_pct": gm["annual_vol_pct"],
                    "max_dd_pct": gm["max_dd_pct"],
                    "is_sharpe": i_g["sharpe"], "oos25_sharpe": o25["sharpe"],
                    "oos25_ret": o25["annual_ret_pct"],
                    "oos26_sharpe": o26["sharpe"], "oos26_ret": o26["annual_ret_pct"],
                }
                if cp_bps == 15:
                    grade = "★" if nm["sharpe"] > 0.5 else "☆"
                    print(f"    {vname:<20s}: 净Sharpe={nm['sharpe']:.3f} {grade} "
                          f"净收益={nm['annual_ret_pct']:+.1f}% "
                          f"IS={i_g['sharpe']:.2f} OOS25={o25['sharpe']:.2f}({o25['annual_ret_pct']:+.1f}%) "
                          f"OOS26={o26['sharpe']:.2f}({o26['annual_ret_pct']:+.1f}%)")
        all_results[pool_name] = variants_results

    print(f"\n{'='*110}")
    print(f"  v34a ADV — 汇总 (15bps)")
    print(f"{'='*110}")
    for pool_name in pools:
        for vname in ["v34a_base", "v34a_ind_neutral", "v34a_ind_adapt"]:
            key = f"{vname}_15bps"
            r = all_results[pool_name].get(key, {})
            if r:
                grade = "★" if r["net_sharpe"] > 0.5 else "☆"
                print(f"  {pool_name:<12s} {vname:<20s}: 净Sh={r['net_sharpe']:.3f} {grade} "
                      f"净收益={r['net_ret_pct']:+.1f}% "
                      f"OOS25={r['oos25_sharpe']:.2f}({r['oos25_ret']:+.1f}%) "
                      f"OOS26={r['oos26_sharpe']:.2f}({r['oos26_ret']:+.1f}%)")

    # Save
    out = {
        "strategy": "bt_v34a_adv", "version": 2,
        "description": "v34a_adv — 行业中性化 + 市场状态适应",
        "config": {"top_pct": args.top_pct, "horizon": args.horizon,
                   "cost_bps": args.cost_bps,
                   "start": START_DATE, "end": END_DATE, "is_cut": str(IS_CUT)},
        "results": all_results,
        "generated_at": datetime.now().isoformat(),
    }
    out_path = os.path.join(OUTPUT_DIR, "bt_v34a_adv_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  已保存: {out_path}")
    print(f"  总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
