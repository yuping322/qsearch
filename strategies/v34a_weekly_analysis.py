#!/usr/bin/env python3
"""
v34a_weekly_analysis.py — 5-6月逐周分析
====================================
每周选股 + 收益追踪 + 风格暴露变化
"""

import sys, os, json, warnings, time as _time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_STOCKS = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF     = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB     = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
DATA_IND    = os.path.join(BASE_DIR, "data", "industry")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Import functions from the original v34a script ──
# We'll copy the needed functions to avoid circular imports

def load_universe(pool="csi1000"):
    path = os.path.join(UNIVERSE_DIR, f"{pool}_2026-06.txt")
    if not os.path.exists(path):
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

def load_stock_history(code, target_date, min_len=60):
    mkt, sym = code.split(".")
    path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
    if not os.path.exists(path):
        return None
    h = pd.read_parquet(path)
    h = h.dropna(subset=["trade_date"]).drop_duplicates(subset=["trade_date"], keep="last")
    h = h.sort_values("trade_date")
    h = h[h["trade_date"] <= target_date]
    if len(h) < min_len:
        return None
    return h

def cs_zscore(s, labels):
    mu = s.groupby(labels).transform("mean")
    sd = s.groupby(labels).transform("std")
    return (s - mu) / (sd + 1e-10)

def compute_v34a_signal(stock_codes, trade_date_str, industry_df):
    target = pd.Timestamp(trade_date_str)
    n_total = len(stock_codes)
    signals = {}
    missing = 0
    for code in stock_codes:
        h = load_stock_history(code, target, min_len=60)
        if h is None:
            missing += 1
            continue
        close = h["close"].values
        high = h["high"].values
        low = h["low"].values
        vol = h["volume"].values
        n = len(close)
        
        if n >= 10:
            c10 = close[-10:]; v10 = vol[-10:]
            if np.std(c10) > 1e-10 and np.std(v10) > 1e-10:
                corr_cv = np.corrcoef(c10, v10)[0,1]
            else:
                corr_cv = 0
        else:
            corr_cv = 0
        
        hl_div_c = (high - low) / (close + 1e-10)
        hl_ma20 = np.mean(hl_div_c[-20:]) if n >= 20 else np.mean(hl_div_c)
        
        if n >= 60:
            c60 = close[-60:]
            z60 = (close[-1] - np.mean(c60)) / (np.std(c60) + 1e-10)
        else:
            z60 = 0
        
        if n >= 25:
            returns = np.diff(close) / close[:-1]
            if len(returns) >= 20:
                ts_std = np.std(returns[-20:])
                ts_std_prev = np.std(returns[-25:-5])
                vol_delta_5 = ts_std - ts_std_prev
            else:
                vol_delta_5 = 0
        else:
            vol_delta_5 = 0
        
        amounts = h["amount"].values
        if n >= 15:
            amt10 = amounts[-10:]
            if len(amt10) >= 10 and np.std(amt10) > 1e-10:
                amt_z_curr = (amt10[-1] - np.mean(amt10)) / (np.std(amt10) + 1e-10)
            else:
                amt_z_curr = 0
            amt10_prev = amounts[-15:-5]
            if len(amt10_prev) >= 10 and np.std(amt10_prev) > 1e-10:
                amt_z_prev = (amt10_prev[-1] - np.mean(amt10_prev)) / (np.std(amt10_prev) + 1e-10)
            else:
                amt_z_prev = 0
            amt_delta_5 = amt_z_curr - amt_z_prev
        else:
            amt_delta_5 = 0
        
        signals[code] = {
            "_corr_cv_10": corr_cv, "_hl_div_c_ma20": hl_ma20,
            "_z60": z60, "_vol_delta_5": vol_delta_5,
            "_amt_delta_5": amt_delta_5, "_close": close[-1] if n > 0 else 0,
        }
    
    if len(signals) < 10:
        return None
    
    sig_df = pd.DataFrame.from_dict(signals, orient="index")
    sig_df.index.name = "stock_code"; sig_df = sig_df.reset_index()
    dates = pd.Series([target] * len(sig_df))
    
    z_neg_corr = cs_zscore(-sig_df["_corr_cv_10"], dates)
    z_neg_hl = cs_zscore(-sig_df["_hl_div_c_ma20"], dates)
    z_neg_z60 = cs_zscore(-sig_df["_z60"], dates)
    ds_core = z_neg_corr * 0.40 + z_neg_hl * 0.30 + z_neg_z60 * 0.30
    
    # Load daily_basic
    db_list = []
    for code in sig_df["stock_code"]:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_DB, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            db = pd.read_parquet(path)
            db = db.dropna(subset=["trade_date"])
            db_target = db[db["trade_date"] <= target]
            if len(db_target) > 0:
                db_latest = db_target.sort_values("trade_date").iloc[-1]
                db_list.append({"stock_code": code,
                               "pe": db_latest.get("pe", np.nan),
                               "pb": db_latest.get("pb", np.nan),
                               "circ_mv": db_latest.get("circ_mv", np.nan),
                               "turnover_rate_f": db_latest.get("turnover_rate_f", np.nan)})
    db_panel = pd.DataFrame(db_list) if db_list else pd.DataFrame(columns=["stock_code","pe","pb","circ_mv","turnover_rate_f"])
    
    # Load moneyflow
    mf_list = []
    for code in sig_df["stock_code"]:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MF, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            mf = pd.read_parquet(path)
            mf = mf.dropna(subset=["trade_date"])
            mf_target = mf[mf["trade_date"] <= target]
            if len(mf_target) > 0:
                mf_latest = mf_target.sort_values("trade_date").iloc[-1]
                mf_list.append({"stock_code": code,
                               "buy_lg_amount": mf_latest.get("buy_lg_amount", np.nan),
                               "net_mf_amount": mf_latest.get("net_mf_amount", np.nan),
                               "mf_date": mf_latest["trade_date"]})
    mf_panel = pd.DataFrame(mf_list) if mf_list else pd.DataFrame(columns=["stock_code","buy_lg_amount","net_mf_amount","mf_date"])
    
    sig_df = sig_df.merge(db_panel, on="stock_code", how="left")
    sig_df = sig_df.merge(mf_panel, on="stock_code", how="left")
    
    z_neg_circ = cs_zscore(-sig_df["circ_mv"].fillna(0), dates)
    z_neg_turn = cs_zscore(-sig_df["turnover_rate_f"].fillna(0), dates)
    z_neg_buylg = cs_zscore(-sig_df["buy_lg_amount"].fillna(0), dates)
    
    composite = cs_zscore(ds_core, dates) * 0.55 + z_neg_circ * 0.15 + z_neg_turn * 0.15 + z_neg_buylg * 0.15
    base_sig = cs_zscore(composite, dates)
    
    # Industry neutral
    ind_sub = industry_df[industry_df["stock_code"].isin(sig_df["stock_code"])]
    df_i = pd.DataFrame({"sig": base_sig, "trade_date": dates, "stock_code": sig_df["stock_code"]})
    df_i = df_i.merge(ind_sub, on="stock_code", how="left")
    df_i["industry_code"] = df_i["industry_code"].fillna("UNKNOWN")
    grp_mean = df_i.groupby(["trade_date", "industry_code"])["sig"].transform("mean")
    ind_sig = (df_i["sig"] - grp_mean).values
    
    sig_df["signal_pctl"] = (ind_sig - ind_sig.min()) / (ind_sig.max() - ind_sig.min() + 1e-10)
    
    # Names
    names_path = os.path.join(BASE_DIR, "data", "stock_names.parquet")
    if os.path.exists(names_path):
        names_df = pd.read_parquet(names_path)
        names_df["stock_code"] = names_df["stock_code"].str.strip()
        if "name" in names_df.columns:
            names_df = names_df[["stock_code", "name"]].drop_duplicates()
            sig_df = sig_df.merge(names_df, on="stock_code", how="left")
    if "name" not in sig_df.columns:
        sig_df["name"] = ""
    
    return sig_df


def compute_forward_returns(top_df, trade_date_str, forward_days=5):
    """Compute forward returns for stocks in top_df"""
    target = pd.Timestamp(trade_date_str)
    results = {}
    for code in top_df["stock_code"].values:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        h = pd.read_parquet(path)
        h = h.dropna(subset=["trade_date"]).drop_duplicates(subset=["trade_date"], keep="last")
        h = h.sort_values("trade_date")
        
        # Find entry price at target date
        entry_rows = h[h["trade_date"] == target]
        if len(entry_rows) == 0:
            continue
        entry_price = entry_rows["close"].iloc[0]
        if entry_price <= 0:
            continue
        
        # Use ALL available data (not filtered by target)
        future = h[h["trade_date"] > target]
        future = future[future["close"] > 0]
        
        row_rets = {}
        for d in [1, 3, 5]:
            if len(future) >= d:
                row_rets[f"ret_{d}d"] = (future.iloc[d-1]["close"] / entry_price - 1) * 100
            else:
                row_rets[f"ret_{d}d"] = None
        
        if row_rets:
            results[code] = row_rets
    return results


def compute_weekly_stats(sig_df_week, industry_df):
    """Compute style exposure stats for a week's signal"""
    top = sig_df_week.sort_values("signal_pctl", ascending=False).head(int(len(sig_df_week)*0.10))
    
    stats = {}
    mv = top["circ_mv"].dropna()
    mv = mv[mv > 0]
    stats["avg_mv"] = float(mv.mean() / 1e4) if len(mv) > 0 else 0
    stats["med_mv"] = float(mv.median() / 1e4) if len(mv) > 0 else 0
    
    pe = top["pe"].dropna()
    pe_pos = pe[(pe > 0) & (pe < 500)]
    stats["avg_pe"] = float(pe_pos.mean()) if len(pe_pos) > 0 else 0
    stats["med_pe"] = float(pe_pos.median()) if len(pe_pos) > 0 else 0
    
    tr = top["turnover_rate_f"].dropna()
    tr = tr[tr > 0]
    stats["avg_turnover"] = float(tr.mean()) if len(tr) > 0 else 0
    
    mf = top["buy_lg_amount"].dropna()
    stats["mf_pos_pct"] = float((mf > 0).mean() * 100) if len(mf) > 0 else 0
    
    ind_sub = industry_df[industry_df["stock_code"].isin(top["stock_code"])]
    stats["n_industries"] = int(ind_sub["industry"].nunique())
    stats["top_industry"] = str(ind_sub["industry"].value_counts().index[0]) if len(ind_sub) > 0 else ""
    stats["top_ind_pct"] = float(ind_sub["industry"].value_counts().iloc[0] / len(top) * 100) if len(ind_sub) > 0 else 0
    
    stats["avg_corr"] = float(sig_df_week["_corr_cv_10"].mean())
    stats["avg_hl"] = float(sig_df_week["_hl_div_c_ma20"].mean())
    stats["avg_z60"] = float(sig_df_week["_z60"].mean())
    stats["avg_vol"] = float(sig_df_week["_vol_delta_5"].mean())
    
    return stats


# ── Main Weekly Analysis ──

if __name__ == "__main__":
    t0 = _time.time()
    
    print(f"{'='*80}")
    print(f"  v34a 因子 5-6月逐周深度分析")
    print(f"  低位徘徊 + 波动率放大 → 上涨")
    print(f"  生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*80}")
    
    # Load industry data
    print(f"\n[加载] 行业数据...")
    industry_df = pd.read_parquet(os.path.join(DATA_IND, "industry_2026-06.parquet"))
    industry_df = industry_df[["stock_code", "industry_code", "industry"]].drop_duplicates()
    print(f"  {len(industry_df)} 只股票, {industry_df['industry_code'].nunique()} 个行业")
    
    # Load universe
    print(f"[加载] CSI1000宇宙...")
    univ = load_universe("csi1000")
    print(f"  {len(univ)} 只股票")
    
    # Define weekly dates (Fridays or last trading day of each week)
    # All dates are typical trading days
    weekly_dates = [
        ("2026-05-08", "W1(5/4-5/8)"),
        ("2026-05-15", "W2(5/11-5/15)"),
        ("2026-05-22", "W3(5/18-5/22)"),
        ("2026-05-29", "W4(5/25-5/29)"),
        ("2026-06-05", "W5(6/1-6/5)"),
        ("2026-06-12", "W6(6/8-6/12)"),
        ("2026-06-19", "W7(6/15-6/19)"),
        ("2026-06-22", "W8(6/22-6/26,Mon)"),
    ]
    
    all_weekly_results = {}
    
    for date_str, week_label in weekly_dates:
        print(f"\n{'─'*60}")
        print(f"  ▶ {week_label} ({date_str})")
        print(f"{'─'*60}")
        
        t1 = _time.time()
        sig_df = compute_v34a_signal(univ, date_str, industry_df)
        if sig_df is None:
            print(f"  ⚠ 信号计算失败")
            continue
        t2 = _time.time()
        print(f"  信号计算: {len(sig_df)} 只, {t2-t1:.1f}s")
        
        sig_df_sorted = sig_df.sort_values("signal_pctl", ascending=False).reset_index(drop=True)
        top10 = sig_df_sorted.head(10)
        top100 = sig_df_sorted.head(100)
        
        # Forward returns (for weeks where future data exists)
        fwd = compute_forward_returns(top10, date_str, 5)
        fwd_summary = {}
        for h in [1, 3, 5]:
            vals = [r.get(f"ret_{h}d") for r in fwd.values() if r.get(f"ret_{h}d") is not None]
            if vals:
                fwd_summary[f"{h}d"] = {
                    "mean": f"{np.mean(vals):+.2f}%",
                    "pos_pct": f"{sum(1 for v in vals if v>0)/len(vals)*100:.0f}%",
                    "n": len(vals)
                }
        
        # Compute stats
        stats = compute_weekly_stats(sig_df, industry_df)
        
        # Get stock names for display
        print(f"  Top10 选股:")
        for i, (_, r) in enumerate(top10.iterrows()):
            name = r.get("name", "")
            if not name or (isinstance(name, float) and np.isnan(name)):
                name = r["stock_code"].split(".")[1][:8]
            mv = r.get("circ_mv", 0)
            mv_s = f"{mv/1e4:.0f}亿" if np.isfinite(mv) and mv > 0 else "N/A"
            
            # Forward returns for this stock
            fwd_str = ""
            if r["stock_code"] in fwd:
                parts = []
                for h in [1, 3, 5]:
                    v = fwd[r["stock_code"]].get(f"ret_{h}d")
                    if v is not None:
                        parts.append(f"{h}d:{v:+.2f}%")
                if parts:
                    fwd_str = " [" + ", ".join(parts) + "]"
            
            print(f"    {r['signal_pctl']*100:5.1f}%  {r['stock_code']:<12} {str(name)[:8]:>8}  {mv_s:>6}  {fwd_str}")
        
        if fwd_summary:
            print(f"  前瞻收益(Top10):")
            for h, vals in fwd_summary.items():
                print(f"    {h}: 平均={vals['mean']}, 正收益={vals['pos_pct']}, n={vals['n']}")
        else:
            print(f"  前瞻收益: N/A (无未来数据)")
        
        print(f"  风格暴露: 市值={stats['med_mv']:.0f}亿(中位)  PE={stats['med_pe']:.0f}(中位)  换手率={stats['avg_turnover']:.2f}%")
        print(f"  行业: {stats['n_industries']}个  top={stats['top_industry']}({stats['top_ind_pct']:.0f}%)")
        print(f"  成分: corr(价量)={stats['avg_corr']:.3f}  hl(振幅)={stats['avg_hl']:.4f}  z60(低位)={stats['avg_z60']:.3f}")
        
        # Store
        all_weekly_results[date_str] = {
            "week_label": week_label,
            "n_stocks": len(sig_df),
            "stats": stats,
            "fwd_summary": fwd_summary,
            "top10_codes": top10["stock_code"].tolist(),
            "top10_sigs": [float(x) for x in top10["signal_pctl"].tolist()],
        }
        
        del sig_df  # Free memory
    
    # ── Summary ──
    print(f"\n\n{'='*80}")
    print(f"  逐周分析摘要")
    print(f"{'='*80}")
    
    print(f"\n  {'周':<20s} {'市值(中位)':>8s} {'PE(中位)':>8s} {'换手率':>6s} {'行业数':>6s} {'正资金':>6s} {'前1d':>8s} {'前3d':>8s} {'前5d':>8s}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")
    
    for date_str, week_label in weekly_dates:
        if date_str not in all_weekly_results:
            continue
        w = all_weekly_results[date_str]
        s = w["stats"]
        fwd = w["fwd_summary"]
        
        f1 = fwd.get("1d", {}).get("mean", "N/A") if fwd else "N/A"
        f3 = fwd.get("3d", {}).get("mean", "") if fwd else ""
        f5 = fwd.get("5d", {}).get("mean", "") if fwd else ""
        
        print(f"  {w['week_label']:<20s} {s['med_mv']:>7.0f}亿 {s['med_pe']:>7.0f} {s['avg_turnover']:>5.1f}% {s['n_industries']:>5d} {s['mf_pos_pct']:>5.0f}% {f1:>8s} {f3:>8s} {f5:>8s}")
    
    # ── Overlap analysis ──
    print(f"\n\n  连续周重叠度:")
    print(f"  {'周1':<20s} {'→':>4s} {'周2':<20s} {'重叠':>8s}")
    print(f"  {'-'*20} {'-'*4} {'-'*20} {'-'*8}")
    
    prev_codes = None
    for date_str, week_label in weekly_dates:
        if date_str not in all_weekly_results:
            prev_codes = None
            continue
        cur_codes = set(all_weekly_results[date_str]["top10_codes"])
        if prev_codes is not None:
            overlap = len(cur_codes & prev_codes)
            pct = round(overlap / 10 * 100)
            print(f"  {all_weekly_results.get(prev_date, {}).get('week_label','?'):<20s}  {'─':>4s}  {week_label:<20s}  {pct:>4d}%")
        prev_codes = cur_codes
        prev_date = date_str
    
    # ── Style evolution ──
    print(f"\n\n  因子成分演化:")
    print(f"  {'周':<20s} {'价量背离':>8s} {'振幅压缩':>8s} {'低位分位':>8s} {'波动放大':>8s}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    
    for date_str, week_label in weekly_dates:
        if date_str not in all_weekly_results:
            continue
        s = all_weekly_results[date_str]["stats"]
        print(f"  {all_weekly_results[date_str]['week_label']:<20s} {s['avg_corr']:>7.3f} {s['avg_hl']:>7.4f} {s['avg_z60']:>7.3f} {s['avg_vol']:>7.4f}")
    
    dt = _time.time() - t0
    print(f"\n\n  分析完成, 耗时 {dt:.0f}s")
