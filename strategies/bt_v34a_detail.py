#!/usr/bin/env python3
"""
bt_v34a_detail.py — v34a_ind_neutral 详细回测 + 选股分析

计算:
  1. 年度收益/回撤/Sharpe 明细
  2. 最近3天/1周/3月选股列表 (按信号强度)
  3. 选股的经济学特征分析 (市值/行业/换手率/波动率分布)
  4. 月度IC时序

运行:
  .venv/bin/python strategies/bt_v34a_detail.py --pool csi1000 > output/theme_eval/v34a_detail_csi1000.txt 2>&1
  .venv/bin/python strategies/bt_v34a_detail.py --pool both
"""

import sys, os, json, warnings
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS  = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF      = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB      = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
DATA_IND     = os.path.join(BASE_DIR, "data", "industry")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_DATE = "2020-01-01"
END_DATE = "2026-06-22"
IS_CUT = "2024-12-31"


def load_universe(pool="csi1000"):
    suffix = "2026-06"
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR) if f.startswith(pool+"_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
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
                "max_dd_pct": 0, "n_days": 0, "total_ret_pct": 0, "calmar": 0}
    n = len(ret)
    cum = (1 + ret).cumprod()
    total_ret = float(cum[-1] - 1)
    annual_ret = float((1 + total_ret) ** (freq / n) - 1)
    annual_vol = float(np.std(ret, ddof=1) * np.sqrt(freq))
    sharpe = annual_ret / (annual_vol + 1e-10)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd))
    calmar = annual_ret / (abs(max_dd) + 1e-10)
    return {"sharpe": round(sharpe, 3), "annual_ret_pct": round(annual_ret * 100, 2),
            "annual_vol_pct": round(annual_vol * 100, 2),
            "max_dd_pct": round(max_dd * 100, 2), "calmar": round(calmar, 3),
            "n_days": n, "total_ret_pct": round(total_ret * 100, 2)}


def cs_zscore(s, dates):
    mu = s.groupby(dates).transform("mean")
    sd = s.groupby(dates).transform("std")
    return (s - mu) / (sd + 1e-10)


def cs_rank(s, dates):
    return s.groupby(dates).rank(pct=True)


def compute_v34a_ind_signal(panel, industry_df):
    """v34a_ind_neutral signal"""
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    dates = panel["trade_date"]

    panel["_corr_cv_10"] = np.nan
    for code, g in panel.groupby("stock_code"):
        idx = g.index
        panel.loc[idx, "_corr_cv_10"] = g["close"].rolling(10, min_periods=5).corr(g["volume"]).values
    panel["_hl_div_c"] = (panel["high"] - panel["low"]) / (panel["close"] + 1e-10)
    panel["_hl_div_c_ma20"] = panel.groupby("stock_code")["_hl_div_c"].transform(
        lambda s: s.rolling(20, min_periods=5).mean())
    panel["_close_ma60"] = panel.groupby("stock_code")["close"].transform(
        lambda s: s.rolling(60, min_periods=20).mean())
    panel["_close_std60"] = panel.groupby("stock_code")["close"].transform(
        lambda s: s.rolling(60, min_periods=20).std(ddof=0))

    z_neg_corr = cs_zscore(-panel["_corr_cv_10"], dates)
    z_neg_hl_ma = cs_zscore(-panel["_hl_div_c_ma20"], dates)
    z_neg_close_z60 = cs_zscore(
        -(panel["close"] - panel["_close_ma60"]) / (panel["_close_std60"] + 1e-10), dates)
    ds_core = z_neg_corr * 0.40 + z_neg_hl_ma * 0.30 + z_neg_close_z60 * 0.30

    z_neg_circ = cs_zscore(-panel.get("circ_mv", pd.Series(0.0, index=panel.index)).fillna(0), dates)
    z_neg_turn = cs_zscore(-panel.get("turnover_rate_f", pd.Series(0.0, index=panel.index)).fillna(0), dates)
    z_neg_buylg = cs_zscore(-panel.get("buy_lg_amount", pd.Series(0.0, index=panel.index)).fillna(0), dates)
    composite = cs_zscore(ds_core, dates) * 0.55 + z_neg_circ * 0.15 + z_neg_turn * 0.15 + z_neg_buylg * 0.15
    base_sig = cs_rank(composite, dates)

    df_i = pd.DataFrame({"sig": base_sig, "trade_date": dates, "stock_code": panel["stock_code"]})
    df_i = df_i.merge(industry_df, on="stock_code", how="left")
    df_i["industry_code"] = df_i["industry_code"].fillna("UNKNOWN")
    grp_mean = df_i.groupby(["trade_date", "industry_code"])["sig"].transform("mean")
    ind_sig = cs_rank(pd.Series((df_i["sig"] - grp_mean).values, index=panel.index), dates)

    temp_cols = [c for c in panel.columns if c.startswith("_")]
    panel.drop(columns=temp_cols, inplace=True, errors="ignore")
    return ind_sig


def simulate_portfolio(signal, panel, top_pct=0.10, horizon=20, cost_bps=15.0):
    """Portfolio simulation returning full daily perf"""
    panel = panel.copy()
    rsig = signal.groupby(panel["trade_date"]).rank(pct=True)
    panel["_rsig"] = rsig.values

    fwd = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code", "trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1

    result = fwd.merge(panel[["trade_date", "stock_code", "_rsig"]].drop_duplicates(),
                       on=["trade_date", "stock_code"], how="inner")
    result = result.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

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
        if not cohorts: continue

        holdings = {}
        for cohort_df in cohorts:
            n_in = len(cohort_df)
            for i, (_, row) in enumerate(cohort_df.iterrows()):
                w = float(n_in - i)
                holdings[row["stock_code"]] = holdings.get(row["stock_code"], 0) + w
        tw = sum(holdings.values())
        if tw > 0:
            for c in holdings: holdings[c] /= tw

        cur_set = set(holdings.keys())
        total_cost = sum(holdings[c] * entry_cost for c in cur_set - prev_holdings)
        total_cost += len(prev_holdings - cur_set) * (1.0 / max(1, len(holdings))) * entry_cost * 0.5
        prev_holdings = cur_set

        cf = daily_fwd.get(date, {})
        valid = [(c, w, cf.get(c, np.nan)) for c, w in holdings.items() if np.isfinite(cf.get(c, np.nan))]
        gross_ret = sum(w * r for _, w, r in valid) / (sum(w for _, w, _ in valid) + 1e-10) if valid else 0.0
        daily_port_ret.append({"trade_date": date, "gross_ret": gross_ret,
                               "net_ret": gross_ret - total_cost, "n_held": len(holdings)})

    return pd.DataFrame(daily_port_ret)


def compute_monthly_ic(signal, panel, horizon=20):
    """Monthly rank IC"""
    df = pd.DataFrame({"sig": signal, "trade_date": panel["trade_date"], "stock_code": panel["stock_code"]})
    p = panel[["stock_code", "trade_date", "close"]].sort_values(["stock_code", "trade_date"]).copy()
    p["fwd"] = p.groupby("stock_code")["close"].shift(-horizon) / p["close"] - 1
    df = df.merge(p[["stock_code", "trade_date", "fwd"]], on=["stock_code", "trade_date"], how="left")
    df = df.dropna(subset=["sig", "fwd"]).copy()
    df["rank_sig"] = df.groupby("trade_date")["sig"].rank(pct=True)
    df["rank_fwd"] = df.groupby("trade_date")["fwd"].rank(pct=True)

    from scipy.stats import spearmanr
    ic_by_date = {}
    for d, g in df.groupby("trade_date"):
        if len(g) < 20: continue
        ic, _ = spearmanr(g["rank_sig"], g["rank_fwd"])
        if np.isfinite(ic):
            ic_by_date[d] = ic
    # Monthly aggregation
    ic_series = pd.Series(ic_by_date).sort_index()
    monthly_ic = ic_series.groupby(ic_series.index.to_period("M")).mean().dropna()
    return monthly_ic


def stock_picking_analysis(panel, signal, pool_name):
    """Recent stock picks analysis"""
    print(f"\n{'='*100}")
    print(f"  {pool_name}: 当前选股分析 (最近交易日: {panel['trade_date'].max()})")
    print(f"{'='*100}")

    dates = panel["trade_date"]
    rsig = signal.groupby(dates).rank(pct=True)

    # Recent dates
    last_3d = sorted(dates.unique())[-3:]
    last_1w = sorted(dates.unique())[-5:]
    last_3m = sorted(dates.unique())[-60:]

    for label, date_range, n_dates in [("最近3天", last_3d, 3), ("最近1周", last_1w, 5), ("最近3月", last_3m, 60)]:
        print(f"\n  ─── {label} ───")
        # Top 10% picks on each day
        all_picks = []
        for d in date_range:
            m = dates == d
            if m.sum() < 20: continue
            sigs = rsig[m].values
            codes = panel.loc[m, "stock_code"].values
            n_top = max(3, int(len(codes) * 0.10))
            top_idx = np.argsort(-sigs)[:n_top]
            all_picks.extend(codes[top_idx].tolist())

        pick_counts = Counter(all_picks)
        top_picks = pick_counts.most_common(15)

        # Gather stock characteristics
        pick_codes = [p[0] for p in top_picks]
        pick_freqs = {p[0]: p[1] for p in top_picks}

        # Get latest available data for these picks
        last_date = panel["trade_date"].max()
        m = (panel["trade_date"] == last_date) & (panel["stock_code"].isin(pick_codes))
        pick_data = panel[m].copy()

        print(f"  {'频率':>5s} {'代码':>12s} {'name':>12s} {'close':>8s} {'circ_mv':>10s} {'turn':>8s} {'buy_lg':>10s} {'pe':>8s} {'pb':>8s}")

        # Load name mapping
        names_df = pd.read_parquet(os.path.join(BASE_DIR, "data", "stock_names.parquet")) if os.path.exists(os.path.join(BASE_DIR, "data", "stock_names.parquet")) else None

        for code, freq in top_picks:
            rd = pick_data[pick_data["stock_code"] == code]
            if rd.empty:
                print(f"  {freq:>5d} {code:>12s} {'N/A':>12s} {'N/A':>8s} {'N/A':>10s} {'N/A':>8s} {'N/A':>10s} {'N/A':>8s} {'N/A':>8s} {'N/A':>12s}")
                continue
            r = rd.iloc[0]
            cm = r.get("circ_mv", 0)
            cm_str = f"{cm/1e4:.1f}亿" if np.isfinite(cm) and cm > 0 else "N/A"
            tr = r.get("turnover_rate_f", 0)
            tr_str = f"{tr:.2f}%" if np.isfinite(tr) else "N/A"
            bl = r.get("buy_lg_amount", 0)
            bl_str = f"{bl/1e4:.1f}亿" if np.isfinite(bl) and bl > 0 else "N/A"
            pe = r.get("pe", 0)
            pe_str = f"{pe:.1f}" if np.isfinite(pe) and pe > 0 else "N/A"
            pb = r.get("pb", 0)
            pb_str = f"{pb:.2f}" if np.isfinite(pb) and pb > 0 else "N/A"
            close_r = r.get("close", 0)
            close_str = f"{close_r:.2f}" if np.isfinite(close_r) else "N/A"

            name_str = "N/A"
            if names_df is not None:
                nm = names_df[names_df["stock_code"] == code]
                if len(nm) > 0:
                    name_str = nm.iloc[0].get("name", "N/A")[:12]
            print(f"  {freq:>5d} {code:>12s} {name_str:>12s} {close_str:>8s} {cm_str:>10s} {tr_str:>8s} {bl_str:>10s} {pe_str:>8s} {pb_str:>8s}")

        # Economic characteristics summary
        print(f"\n  ── 经济学特征 ({label}) ──")
        # Industry distribution
        ind_df = pd.read_parquet(os.path.join(BASE_DIR, "data", "industry", "industry_2026-06.parquet"))
        pick_ind = ind_df[ind_df["stock_code"].isin(pick_codes)][["stock_code", "industry"]].drop_duplicates()
        ind_counts = pick_ind["industry"].value_counts()
        print(f"  行业分布(Top 5): {dict(ind_counts.head(5))}")
        print(f"  覆盖行业数: {len(ind_counts)}")

        # Market cap distribution
        valid_mv = [panel.loc[(panel["stock_code"] == c) & (panel["trade_date"] == last_date), "circ_mv"].iloc[0]
                    for c in pick_codes if (panel["stock_code"] == c).any() and (panel["trade_date"] == last_date).any()]
        valid_mv = [v / 1e4 for v in valid_mv if np.isfinite(v) and v > 0]
        if valid_mv:
            print(f"  平均市值: {np.mean(valid_mv):.0f}亿, 中位: {np.median(valid_mv):.0f}亿, "
                  f"最小: {min(valid_mv):.0f}亿, 最大: {max(valid_mv):.0f}亿")

        # PE distribution
        valid_pe = [panel.loc[(panel["stock_code"] == c) & (panel["trade_date"] == last_date), "pe"].iloc[0]
                    for c in pick_codes if (panel["stock_code"] == c).any() and (panel["trade_date"] == last_date).any()]
        valid_pe = [v for v in valid_pe if np.isfinite(v) and v > 0 and v < 500]
        if valid_pe:
            print(f"  平均PE: {np.mean(valid_pe):.1f}, 中位PE: {np.median(valid_pe):.1f}, "
                  f"PE<0(亏损)比例: {sum(1 for v in valid_pe if v < 0)/len(valid_pe)*100:.1f}%")

        # Signal characteristics
        m_last = dates == last_date
        sig_vals = signal[m_last].values
        codes_last = panel.loc[m_last, "stock_code"].values
        pick_sigs = [sig_vals[np.where(codes_last == c)[0][0]] for c in pick_codes if c in codes_last]
        print(f"  平均信号强度(pctl): {np.mean(pick_sigs)*100:.1f}% "
              f"({min(pick_sigs)*100:.0f}%~{max(pick_sigs)*100:.0f}%)")

    return


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000", choices=["csi1000", "csi2000", "both"])
    args = parser.parse_args()

    pools = {"both": ["csi1000", "csi2000"], "csi1000": ["csi1000"], "csi2000": ["csi2000"]}[args.pool]

    print("=" * 100)
    print("  v34a_ind_neutral — 详细回测报告")
    print(f"  生成时间: {datetime.now().isoformat()}")
    print("=" * 100)

    # Load industry mapping
    ind_df = pd.read_parquet(os.path.join(BASE_DIR, "data", "industry", "industry_2026-06.parquet"))
    ind_df = ind_df[["stock_code", "industry_code", "industry"]].drop_duplicates()

    for pool_name in pools:
        print(f"\n{'#'*100}")
        print(f"#  宇宙: {pool_name}")
        print(f"{'#'*100}")

        print("\n  [1/4] Loading data...")
        universe = load_universe(pool_name)
        print(f"    Universe: {len(universe)} stocks")

        p, _ = load_panel(universe, DATA_STOCKS, cols=["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"])
        p = p[(p["trade_date"] >= "2019-01-01") & (p["trade_date"] <= END_DATE)]
        mf, _ = load_panel(universe, DATA_MF, cols=["stock_code", "trade_date", "buy_lg_amount", "buy_lg_vol", "sell_lg_vol"])
        db, _ = load_panel(universe, DATA_DB, cols=["stock_code", "trade_date", "pe", "pb", "circ_mv", "turnover_rate_f"])
        p = p.merge(mf, on=["stock_code", "trade_date"], how="left")
        p = p.merge(db, on=["stock_code", "trade_date"], how="left")
        print(f"    Panel: {len(p):,} rows, {len(p.columns)} cols")
        print(f"    Date range: {p['trade_date'].min()} ~ {p['trade_date'].max()}")

        ind_sub = ind_df[ind_df["stock_code"].isin(universe)]
        print(f"    Industry: {len(ind_sub)} stocks, {ind_sub['industry_code'].nunique()} industries")

        print("\n  [2/4] Computing v34a_ind_neutral signal...")
        signal = compute_v34a_ind_signal(p, ind_sub)
        print(f"    Signal computed: {len(signal)} values")

        print("\n  [3/4] Running portfolio simulation (15bps)...")
        perf = simulate_portfolio(signal, p, top_pct=0.10, horizon=20, cost_bps=15.0)
        print(f"    Portfolio: {len(perf)} trading days, {perf['n_held'].mean():.0f} avg holdings")

        # ═══ Annual performance ═══
        print(f"\n  {'─'*80}")
        print(f"  年度表现 (15bps)")
        print(f"  {'─'*80}")
        print(f"  {'Year':<8s} {'Sharpe':>8s} {'年化%':>9s} {'总收益%':>9s} {'波动%':>8s} {'MDD%':>8s} {'Calmar':>8s} {'N天':>5s}")
        print(f"  {'─'*8} {'─'*8} {'─'*9} {'─'*9} {'─'*8} {'─'*8} {'─'*8} {'─'*5}")
        perf["year"] = perf["trade_date"].dt.year

        full_m = compute_metrics(perf["net_ret"])
        print(f"  {'Full':<8s} {full_m['sharpe']:>8.3f} {full_m['annual_ret_pct']:>8.2f}% "
              f"{full_m['total_ret_pct']:>8.1f}% {full_m['annual_vol_pct']:>7.2f}% "
              f"{full_m['max_dd_pct']:>7.2f}% {full_m['calmar']:>7.3f} {full_m['n_days']:>5d}")

        yearly = []
        for yr, g in perf.groupby("year"):
            if len(g) < 20: continue
            m = compute_metrics(g["net_ret"])
            yearly.append({"year": yr, **m})
            print(f"  {yr:<8d} {m['sharpe']:>8.3f} {m['annual_ret_pct']:>8.2f}% "
                  f"{m['total_ret_pct']:>8.1f}% {m['annual_vol_pct']:>7.2f}% "
                  f"{m['max_dd_pct']:>7.2f}% {m['calmar']:>7.3f} {m['n_days']:>5d}")

        # ═══ Monthly IC ═══
        print("\n  [4/4] Computing monthly IC...")
        monthly_ic = compute_monthly_ic(signal, p, horizon=20)
        print(f"    Monthly IC computed: {len(monthly_ic)} months")

        print(f"\n  {'─'*80}")
        print(f"  月度 IC 统计")
        print(f"  {'─'*80}")
        print(f"  平均IC: {monthly_ic.mean():+.4f}")
        print(f"  中位IC: {monthly_ic.median():+.4f}")
        print(f"  IC标准差: {monthly_ic.std():.4f}")
        print(f"  IC_IR(月): {monthly_ic.mean()/(monthly_ic.std()+1e-10):.4f}")
        ic_positive = (monthly_ic > 0).mean()
        print(f"  IC>0比率: {ic_positive*100:.1f}%")
        print(f"  最佳月: {monthly_ic.idxmax()} ({monthly_ic.max():+.4f})")
        print(f"  最差月: {monthly_ic.idxmin()} ({monthly_ic.min():+.4f})")

        # Yearly IC stats
        print(f"\n  {'─'*80}")
        print(f"  年度 IC 明细")
        print(f"  {'─'*80}")
        print(f"  {'Year':<8s} {'平均IC':>8s} {'IC_IR':>8s} {'IC>0%':>8s} {'最佳月':>12s} {'最差月':>12s}")
        for yr in sorted(set(monthly_ic.index.year)):
            sub = monthly_ic[monthly_ic.index.year == yr]
            if len(sub) < 3: continue
            ic_ir = sub.mean()/(sub.std()+1e-10)
            pct = (sub > 0).mean()
            print(f"  {yr:<8d} {sub.mean():>+8.4f} {ic_ir:>+8.4f} {pct*100:>7.1f}% "
                  f"{str(sub.idxmax()):>12s}({sub.max():+.3f}) {str(sub.idxmin()):>12s}({sub.min():+.3f})")

        # ═══ Stock picking ═══
        stock_picking_analysis(p, signal, pool_name)

        # ═══ Save annual data ═══
        out = {
            "pool": pool_name,
            "full_period": full_m,
            "yearly": yearly,
            "monthly_ic": {str(k): round(float(v), 4) for k, v in monthly_ic.items()},
            "last_trade_date": str(p["trade_date"].max()),
        }
        out_path = os.path.join(OUTPUT_DIR, f"v34a_detail_{pool_name}.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n  结果已保存: {out_path}")

    print("\n[DONE]")
    print(f"生成时间: {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
