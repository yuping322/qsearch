#!/usr/bin/env python3
"""
v34a_june22_23_picks.py — 计算 v34a_ind_neutral 在 6月22日/23日的选股

使用可用数据计算因子信号, 输出详细选股结果。

运行:
  .venv/bin/python strategies/v34a_june22_23_picks.py
"""

import sys, os, json, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_STOCKS  = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF      = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB      = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
DATA_IND     = os.path.join(BASE_DIR, "data", "industry")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

def cs_zscore(s, labels):
    mu = s.groupby(labels).transform("mean")
    sd = s.groupby(labels).transform("std")
    return (s - mu) / (sd + 1e-10)

def cs_rank(s, labels):
    return s.groupby(labels).rank(pct=True)

def compute_v34a_signal_one_date(industry_df, trade_date_str, panel=None):
    """Compute v34a_ind_neutral signal for a single date"""
    target = pd.Timestamp(trade_date_str)
    panel = panel[panel["trade_date"] == target].copy()
    if len(panel) < 10:
        print(f"  ⚠ 仅 {len(panel)} 只股票有 {trade_date_str} 数据, 无法计算信号")
        return None
    
    print(f"  计算 {trade_date_str} 信号: {len(panel)} 只股票")
    
    # Need history for moving averages - load more history
    from collections import defaultdict
    
    # Compute factor components stock by stock
    stock_codes = panel["stock_code"].unique()
    
    signals = {}
    missing = 0
    for code in stock_codes:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            missing += 1
            continue
        
        h = pd.read_parquet(path)
        h = h.dropna(subset=["trade_date"]).drop_duplicates(subset=["trade_date"], keep="last")
        h = h.sort_values("trade_date")
        h = h[h["trade_date"] <= target]
        if len(h) < 60:
            missing += 1
            continue
        
        close = h["close"].values
        high = h["high"].values
        low = h["low"].values
        vol = h["volume"].values
        
        # corr(close, volume, 10)
        n = len(close)
        if n >= 10:
            c10 = close[-10:]; v10 = vol[-10:]
            if np.std(c10) > 1e-10 and np.std(v10) > 1e-10:
                corr_cv = np.corrcoef(c10, v10)[0,1]
            else:
                corr_cv = 0
        else:
            corr_cv = 0
        
        # (high-low)/close ma20
        hl_div_c = (high - low) / (close + 1e-10)
        if n >= 20:
            hl_ma20 = np.mean(hl_div_c[-20:])
        else:
            hl_ma20 = np.mean(hl_div_c)
        
        # zscore(close, 60)
        if n >= 60:
            c60 = close[-60:]
            z60 = (close[-1] - np.mean(c60)) / (np.std(c60) + 1e-10)
        else:
            z60 = 0
        
        signals[code] = {
            "_corr_cv_10": corr_cv,
            "_hl_div_c_ma20": hl_ma20,
            "_z60": z60,
        }
    
    if len(signals) < 10:
        print(f"  ⚠ 只有 {len(signals)} 只股票有历史数据, 不足")
        return None
    
    sig_df = pd.DataFrame.from_dict(signals, orient="index")
    sig_df.index.name = "stock_code"
    sig_df = sig_df.reset_index()
    
    dates = pd.Series([target] * len(sig_df))
    
    z_neg_corr = cs_zscore(-sig_df["_corr_cv_10"], dates)
    z_neg_hl = cs_zscore(-sig_df["_hl_div_c_ma20"], dates)
    z_neg_z60 = cs_zscore(-sig_df["_z60"], dates)
    
    ds_core = z_neg_corr * 0.40 + z_neg_hl * 0.30 + z_neg_z60 * 0.30
    
    # Merge daily_basic and moneyflow
    db_panel = pd.DataFrame()
    for code in sig_df["stock_code"]:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_DB, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            db = pd.read_parquet(path)
            db = db.dropna(subset=["trade_date"])
            db = db[db["trade_date"] == target]
            if len(db) > 0:
                db_panel = pd.concat([db_panel, db[["stock_code","pe","pb","circ_mv","turnover_rate_f"]]])
    
    mf_panel = pd.DataFrame()
    for code in sig_df["stock_code"]:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MF, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            mf = pd.read_parquet(path)
            mf = mf.dropna(subset=["trade_date"])
            mf = mf[mf["trade_date"] == target]
            if len(mf) > 0:
                mf_panel = pd.concat([mf_panel, mf[["stock_code","buy_lg_amount"]]])
    
    sig_df = sig_df.merge(db_panel, on="stock_code", how="left")
    sig_df = sig_df.merge(mf_panel, on="stock_code", how="left")
    
    z_neg_circ = cs_zscore(-sig_df["circ_mv"].fillna(0), dates)
    z_neg_turn = cs_zscore(-sig_df["turnover_rate_f"].fillna(0), dates)
    z_neg_buylg = cs_zscore(-sig_df["buy_lg_amount"].fillna(0), dates)
    
    composite = cs_zscore(ds_core, dates) * 0.55 + z_neg_circ * 0.15 + z_neg_turn * 0.15 + z_neg_buylg * 0.15
    base_sig = cs_rank(composite, dates)
    
    # Industry neutralize
    ind_sub = industry_df[industry_df["stock_code"].isin(sig_df["stock_code"])]
    df_i = pd.DataFrame({"sig": base_sig, "trade_date": dates, "stock_code": sig_df["stock_code"]})
    df_i = df_i.merge(ind_sub, on="stock_code", how="left")
    df_i["industry_code"] = df_i["industry_code"].fillna("UNKNOWN")
    grp_mean = df_i.groupby(["trade_date", "industry_code"])["sig"].transform("mean")
    ind_sig = cs_rank(pd.Series((df_i["sig"] - grp_mean).values, index=sig_df.index), dates)
    
    sig_df["signal_pctl"] = ind_sig.values
    sig_df["ds_core"] = ds_core.values
    sig_df["composite"] = cs_zscore(composite, dates).values
    
    # Load names
    names_df = None
    names_path = os.path.join(BASE_DIR, "data", "stock_names.parquet")
    if os.path.exists(names_path):
        names_df = pd.read_parquet(names_path)
    
    if names_df is not None:
        sig_df = sig_df.merge(names_df[["stock_code","name"]], on="stock_code", how="left")
    else:
        sig_df["name"] = ""
    
    return sig_df


def print_picks(sig_df, trade_date_str, top_pct=0.10, n_show=20):
    """Print stock selection results"""
    print(f"\n{'='*100}")
    print(f"  v34a_ind_neutral 选股结果: {trade_date_str}")
    print(f"  Top {top_pct*100:.0f}% from {len(sig_df)} stocks")
    print(f"{'='*100}")
    
    sig_df = sig_df.sort_values("signal_pctl", ascending=False).reset_index(drop=True)
    n_top = max(5, int(len(sig_df) * top_pct))
    top = sig_df.head(n_top)
    
    # Summary stats
    print(f"\n  选股数量: {n_top} / {len(sig_df)}")
    print(f"  信号分布: {top['signal_pctl'].min()*100:.1f}% ~ {top['signal_pctl'].max()*100:.1f}%")
    
    # Industry distribution
    ind_sub = industry_df[industry_df["stock_code"].isin(top["stock_code"])]
    ind_counts = ind_sub["industry"].value_counts()
    print(f"\n  行业分布(Top 5): {dict(ind_counts.head(5))}")
    print(f"  覆盖行业数: {len(ind_counts)}")
    
    # Market cap
    valid_mv = top["circ_mv"].dropna()
    valid_mv = valid_mv[valid_mv > 0] / 1e4
    if len(valid_mv) > 0:
        print(f"  市值(亿): 平均={valid_mv.mean():.0f} 中位={valid_mv.median():.0f} "
              f"最小={valid_mv.min():.0f} 最大={valid_mv.max():.0f}")
    
    # PE
    valid_pe = top["pe"].dropna()
    valid_pe_pos = valid_pe[(valid_pe > 0) & (valid_pe < 500)]
    if len(valid_pe_pos) > 0:
        neg_pct = (valid_pe < 0).sum() / len(valid_pe) * 100 if len(valid_pe) > 0 else 0
        print(f"  PE: 平均={valid_pe_pos.mean():.1f} 中位={valid_pe_pos.median():.1f} 亏损={neg_pct:.1f}%")
    
    print(f"\n  {'信号%':>6s} {'代码':>12s} {'名称':>10s} {'收盘':>8s} {'市值(亿)':>9s} {'换手率%':>8s} {'买LG(万)':>9s} {'PE':>8s} {'PB':>8s} {'行业':>10s}")
    print(f"  {'-'*6} {'-'*12} {'-'*10} {'-'*8} {'-'*9} {'-'*8} {'-'*9} {'-'*8} {'-'*8} {'-'*10}")
    
    for i in range(min(n_show, len(top))):
        r = top.iloc[i]
        signal = f"{r['signal_pctl']*100:.1f}%"
        code = r["stock_code"]
        name = r.get("name", "")
        if isinstance(name, float) or len(str(name)) > 10:
            name = str(name)[:10]
        close = r.get("close", 0)
        close_s = f"{close:.2f}" if np.isfinite(close) and close > 0 else "N/A"
        
        mv = r.get("circ_mv", 0)
        mv_s = f"{mv/1e4:.0f}" if np.isfinite(mv) and mv > 0 else "N/A"
        
        tr = r.get("turnover_rate_f", 0)
        tr_s = f"{tr:.2f}" if np.isfinite(tr) and tr > 0 else "N/A"
        
        bl = r.get("buy_lg_amount", 0)
        bl_s = f"{bl/1e4:.0f}" if np.isfinite(bl) and bl > 0 else "N/A"
        
        pe = r.get("pe", 0)
        pe_s = f"{pe:.1f}" if np.isfinite(pe) and pe > 0 and pe < 500 else ("负" if np.isfinite(pe) and pe < 0 else "N/A")
        
        pb = r.get("pb", 0)
        pb_s = f"{pb:.2f}" if np.isfinite(pb) and pb > 0 else "N/A"
        
        # Get industry
        ind = industry_df[industry_df["stock_code"] == code]
        ind_name = ind["industry"].iloc[0] if len(ind) > 0 else ""
        ind_name = str(ind_name)[:10]
        
        print(f"  {signal:>6s} {code:>12s} {name:>10s} {close_s:>8s} {mv_s:>9s} {tr_s:>8s} {bl_s:>9s} {pe_s:>8s} {pb_s:>8s} {ind_name:>10s}")
    
    return top


def compute_next_day_returns(top, trade_date_str):
    """Check next day returns for stock picks"""
    target = pd.Timestamp(trade_date_str)
    next_date = target + pd.Timedelta(days=1)
    
    # Find actual next trading day
    rets = {}
    for code in top["stock_code"].values:
        mkt, sym = code.split(".")
        path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        h = pd.read_parquet(path)
        h = h.dropna(subset=["trade_date"]).sort_values("trade_date")
        
        idx = h[h["trade_date"] == target].index
        if len(idx) == 0:
            continue
        pos = h.index.get_loc(idx[0])
        if pos + 1 < len(h):
            nd = h.iloc[pos + 1]
            close_t = h.iloc[pos]["close"]
            close_n = nd["close"]
            if close_t > 0:
                rets[code] = (close_n / close_t - 1) * 100
        
        # Also check if next day exists, try 2 days later
        if code not in rets and pos + 2 < len(h):
            nd = h.iloc[pos + 2]
            close_t = h.iloc[pos]["close"]
            close_n = nd["close"]
            if close_t > 0:
                rets[code] = (close_n / close_t - 1) * 100
    
    return rets


# ═══ Main ═══

if __name__ == "__main__":
    print(f"v34a_ind_neutral — June 22/23 选股分析")
    print(f"生成时间: {datetime.now().isoformat()}")
    print(f"{'='*100}")
    
    # Load industry data
    print("\n[1] 加载行业数据...")
    industry_df = pd.read_parquet(os.path.join(DATA_IND, "industry_2026-06.parquet"))
    industry_df = industry_df[["stock_code", "industry_code", "industry"]].drop_duplicates()
    print(f"  行业覆盖: {len(industry_df)} 只股票, {industry_df['industry_code'].nunique()} 个行业")
    
    # Load universe
    print("\n[2] 加载CSI1000宇宙...")
    univ = load_universe("csi1000")
    print(f"  CSI1000: {len(univ)} 只股票")
    
    # June 22 analysis
    print(f"\n{'#'*100}")
    print("#  June 22 (周一) 选股分析")
    print(f"{'#'*100}")
    
    sig_0622 = compute_v34a_signal_one_date(industry_df, "2026-06-22")
    if sig_0622 is not None:
        top_0622 = print_picks(sig_0622, "2026-06-22")
        
        # Check next day (June 23) returns
        print(f"\n  次日(6/23)收益:")
        rets = compute_next_day_returns(top_0622.head(10), "2026-06-22")
        for code in top_0622.head(10)["stock_code"].values:
            ret = rets.get(code)
            ret_s = f"{ret:+.2f}%" if ret is not None else "无数据"
            print(f"    {code:<12}: {ret_s}")
        if rets:
            avg_ret = np.mean(list(rets.values()))
            pos_ret = sum(1 for r in rets.values() if r > 0)
            print(f"  平均: {avg_ret:+.2f}% | 正收益: {pos_ret}/{len(rets)}")
    
    # June 23 analysis
    print(f"\n{'#'*100}")
    print("#  June 23 (周二) 选股分析")
    print(f"{'#'*100}")
    
    sig_0623 = compute_v34a_signal_one_date(industry_df, "2026-06-23")
    if sig_0623 is not None:
        top_0623 = print_picks(sig_0623, "2026-06-23")
        
        # Compare with June 22
        if sig_0622 is not None:
            print(f"\n\n  两日对比:")
            codes_22 = set(top_0622.head(10)["stock_code"].values)
            codes_23 = set(top_0623.head(10)["stock_code"].values)
            overlap = codes_22 & codes_23
            print(f"    6/22 Top10: {len(codes_22)} 只")
            print(f"    6/23 Top10: {len(codes_23)} 只")
            print(f"    重叠: {len(overlap)} 只")
            for c in overlap:
                s22 = sig_0622[sig_0622["stock_code"] == c]["signal_pctl"].iloc[0]
                s23 = sig_0623[sig_0623["stock_code"] == c]["signal_pctl"].iloc[0]
                print(f"      {c}: 6/22={s22*100:.1f}% → 6/23={s23*100:.1f}%")
    
    # Also try with all-A universe (all available stocks)
    print(f"\n{'#'*100}")
    print("#  All-A 全市场: June 22 选股")
    print(f"{'#'*100}")
    
    # For all stocks with data on June 22
    print("\n[尝试使用全市场股票]")
    sig_all = compute_v34a_signal_one_date(industry_df, "2026-06-22")
    if sig_all is not None:
        top_all = print_picks(sig_all, "2026-06-22 (全市场)", top_pct=0.05, n_show=20)
    
    print(f"\n[DONE] {datetime.now().isoformat()}")
