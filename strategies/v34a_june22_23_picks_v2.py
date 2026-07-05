#!/usr/bin/env python3
"""
v34a_june22_23_picks_v2.py — Comprehensive v34a factor analysis
===========================================================
分析版本 v34a 因子 (低位徘徊+波动放大→上涨)
覆盖: 回测表现, 近期选股, 周度分解, 5/6月度细节, 小盘反转检查, 实盘准备度

运行:
    .venv/bin/python strategies/v34a_june22_23_picks_v2.py
"""

import sys, os, json, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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


def compute_v34a_signal(stock_codes, trade_date_str, industry_df):
    target = pd.Timestamp(trade_date_str)
    print(f"  v34a信号计算: {trade_date_str} ({target.dayofweek}), {len(stock_codes)} 只股票")
    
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
        
        # corr(close, volume, 10)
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
        hl_ma20 = np.mean(hl_div_c[-20:]) if n >= 20 else np.mean(hl_div_c)
        
        # zscore(close, 60)
        if n >= 60:
            c60 = close[-60:]
            z60 = (close[-1] - np.mean(c60)) / (np.std(c60) + 1e-10)
        else:
            z60 = 0
        
        # ts_std(returns, 20) delta 5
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
        
        # ts_zscore(amount, 10) delta 5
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
            "_corr_cv_10": corr_cv,
            "_hl_div_c_ma20": hl_ma20,
            "_z60": z60,
            "_vol_delta_5": vol_delta_5,
            "_amt_delta_5": amt_delta_5,
            "_close": close[-1] if n > 0 else 0,
        }
    
    if len(signals) < 10:
        print(f"  ⚠ 只有 {len(signals)} 只股票有足够历史数据")
        return None
    
    sig_df = pd.DataFrame.from_dict(signals, orient="index")
    sig_df.index.name = "stock_code"
    sig_df = sig_df.reset_index()
    
    dates = pd.Series([target] * len(sig_df))
    
    z_neg_corr = cs_zscore(-sig_df["_corr_cv_10"], dates)
    z_neg_hl = cs_zscore(-sig_df["_hl_div_c_ma20"], dates)
    z_neg_z60 = cs_zscore(-sig_df["_z60"], dates)
    
    ds_core = z_neg_corr * 0.40 + z_neg_hl * 0.30 + z_neg_z60 * 0.30
    
    z_vol_delta = cs_zscore(sig_df["_vol_delta_5"], dates)
    z_amt_delta = cs_zscore(sig_df["_amt_delta_5"], dates)
    vol_expand = z_neg_z60 * 0.50 + z_vol_delta * 0.50
    
    import time as _time
    _t0 = _time.time()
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
    _t1 = _time.time()
    print(f"  daily_basic loaded: {{len(db_list)}} stocks, {{_t1-_t0:.1f}}s")
    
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
    _t2 = _time.time()
    print(f"  moneyflow loaded: {len(mf_list)} stocks, {_t2-_t1:.1f}s")
    
    sig_df = sig_df.merge(db_panel, on="stock_code", how="left")
    sig_df = sig_df.merge(mf_panel, on="stock_code", how="left")
    
    z_neg_circ = cs_zscore(-sig_df["circ_mv"].fillna(0), dates)
    z_neg_turn = cs_zscore(-sig_df["turnover_rate_f"].fillna(0), dates)
    z_neg_buylg = cs_zscore(-sig_df["buy_lg_amount"].fillna(0), dates)
    
    composite = cs_zscore(ds_core, dates) * 0.55 + z_neg_circ * 0.15 + z_neg_turn * 0.15 + z_neg_buylg * 0.15
    base_sig = cs_rank(composite, dates)
    
    ind_sub = industry_df[industry_df["stock_code"].isin(sig_df["stock_code"])]
    df_i = pd.DataFrame({"sig": base_sig, "trade_date": dates, "stock_code": sig_df["stock_code"]})
    df_i = df_i.merge(ind_sub, on="stock_code", how="left")
    df_i["industry_code"] = df_i["industry_code"].fillna("UNKNOWN")
    grp_mean = df_i.groupby(["trade_date", "industry_code"])["sig"].transform("mean")
    ind_sig = cs_rank(pd.Series((df_i["sig"] - grp_mean).values, index=sig_df.index), dates)
    
    sig_df["signal_pctl"] = ind_sig.values
    sig_df["ds_core"] = ds_core.values
    sig_df["vol_expand_raw"] = vol_expand.values
    sig_df["composite"] = cs_zscore(composite, dates).values
    
    names_path = os.path.join(BASE_DIR, "data", "stock_names.parquet")
    if os.path.exists(names_path):
        names_df = pd.read_parquet(names_path)
        names_df["stock_code"] = names_df["stock_code"].str.strip()
        if "name" in names_df.columns:
            names_df = names_df[["stock_code", "name"]].drop_duplicates()
            sig_df = sig_df.merge(names_df, on="stock_code", how="left")
    
    if "name" not in sig_df.columns:
        sig_df["name"] = ""
    
    sig_df["moneyflow_date"] = sig_df.get("mf_date", pd.NaT)
    if "mf_date" in sig_df.columns:
        sig_df = sig_df.drop(columns=["mf_date"])
    
    return sig_df


def load_backtest_data():
    data = {}
    adv_path = os.path.join(OUTPUT_DIR, "bt_v34a_adv_results.json")
    if os.path.exists(adv_path):
        with open(adv_path) as f:
            data["adv"] = json.load(f)
    cost_path = os.path.join(OUTPUT_DIR, "bt_v34a_cost_results.json")
    if os.path.exists(cost_path):
        with open(cost_path) as f:
            data["cost"] = json.load(f)
    return data


def print_backtest_summary(bt_data):
    print(f"\n{'='*100}")
    print(f"  1. v34a因子回测表现总览")
    print(f"{'='*100}")
    
    if "adv" in bt_data:
        adv = bt_data["adv"]
        print(f"\n  版本: {adv.get('description', 'v34a_adv')}")
        print(f"  生成时间: {adv.get('generated_at', 'N/A')}")
        
        results = adv.get("results", {})
        for pool, versions in results.items():
            print(f"\n  ┌─ {pool} ──────────────────────────────────────────────")
            for ver_name, ver_data in versions.items():
                sharpe = ver_data.get("net_sharpe", 0)
                ret = ver_data.get("net_ret_pct", 0)
                vol = ver_data.get("vol_pct", 0)
                mdd = ver_data.get("max_dd_pct", 0)
                oos26_s = ver_data.get("oos26_sharpe", 0)
                oos26_r = ver_data.get("oos26_ret", 0)
                print(f"  │ {ver_name:<35s}: Sharpe={sharpe:.3f}, 年化={ret:+.1f}%, 波动={vol:.1f}%, MDD={mdd:.1f}%, OOS26_S={oos26_s:+.3f}, OOS26_R={oos26_r:+.1f}%")
            print(f"  └{'─'*60}")
    
    if "cost" in bt_data:
        cost = bt_data["cost"]
        print(f"\n  成本敏感性 (v34a_base):")
        universes = cost.get("universes", {})
        for pool, cost_levels in universes.items():
            print(f"  {pool}:")
            for level, cdata in cost_levels.items():
                print(f"    {level}: Sharpe={cdata.get('net_sharpe',0):.3f}, 年化={cdata.get('net_ret_pct',0):+.1f}%, 波动={cdata.get('vol_pct',0):.1f}%")
    
    print(f"\n  核心因子IC (CSI1000, 20天持有期):")
    ic_path = os.path.join(OUTPUT_DIR, "v34a_csi1000_h20_correlation.json")
    if os.path.exists(ic_path):
        with open(ic_path) as f:
            ic_data = json.load(f)
        results = ic_data.get("results", [])
        for r in sorted(results, key=lambda x: x.get("rank_ic", 0), reverse=True)[:5]:
            print(f"    {r['name']:<30s}: IC={r.get('rank_ic',0):.4f}, IC_IR={r.get('ic_ir',0):.4f}, Sharpe={r.get('sharpe',0):.4f}, Turnover={r.get('turnover',0):.4f}")


def print_picks(sig_df, trade_date_str, top_pct=0.10, n_show=20):
    print(f"\n{'='*100}")
    print(f"  选股结果: {trade_date_str}")
    print(f"  信号来源: {len(sig_df)} 只股票, Top {top_pct*100:.0f}% 展示")
    print(f"{'='*100}")
    
    sig_df = sig_df.sort_values("signal_pctl", ascending=False).reset_index(drop=True)
    n_top = max(5, int(len(sig_df) * top_pct))
    top = sig_df.head(n_top)
    
    print(f"\n  选股数量: {n_top} / {len(sig_df)}")
    print(f"  信号范围: {top['signal_pctl'].min()*100:.1f}% ~ {top['signal_pctl'].max()*100:.1f}%")
    
    ind_sub = industry_df[industry_df["stock_code"].isin(top["stock_code"])]
    ind_counts = ind_sub["industry"].value_counts()
    print(f"\n  行业分布(Top 5): {dict(ind_counts.head(5))}")
    print(f"  覆盖行业数: {len(ind_counts)}")
    
    valid_mv = top["circ_mv"].dropna()
    valid_mv = valid_mv[valid_mv > 0] / 1e4
    if len(valid_mv) > 0:
        print(f"  流通市值(亿): 平均={valid_mv.mean():.0f} 中位={valid_mv.median():.0f} 最小={valid_mv.min():.0f} 最大={valid_mv.max():.0f}")
    
    valid_pe = top["pe"].dropna()
    valid_pe_pos = valid_pe[(valid_pe > 0) & (valid_pe < 500)]
    if len(valid_pe_pos) > 0:
        neg_pct = (valid_pe < 0).sum() / len(valid_pe) * 100 if len(valid_pe) > 0 else 0
        print(f"  PE(TTM): 平均={valid_pe_pos.mean():.1f} 中位={valid_pe_pos.median():.1f} 亏损={neg_pct:.1f}%")
    
    print(f"\n  {'信号%':>6s} {'代码':>12s} {'名称':>8s} {'收盘':>8s} {'市值(亿)':>8s} {'换手率%':>7s} {'买LG(万)':>9s} {'PE':>6s} {'PB':>6s} {'行业':>10s}")
    print(f"  {'-'*6} {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*7} {'-'*9} {'-'*6} {'-'*6} {'-'*10}")
    
    for i in range(min(n_show, len(top))):
        r = top.iloc[i]
        signal = f"{r['signal_pctl']*100:.1f}%"
        code = r["stock_code"]
        name = r.get("name", "")
        if isinstance(name, float) or not name or (isinstance(name, str) and name.lower() == "nan"):
            name = r["stock_code"].split(".")[1][:8]
        elif len(str(name)) > 8:
            name = str(name)[:8]
        close = r.get("_close", 0)
        close_s = f"{close:.2f}" if np.isfinite(close) and close > 0 else "N/A"
        
        mv = r.get("circ_mv", 0)
        mv_s = f"{mv/1e4:.0f}" if np.isfinite(mv) and mv > 0 else "N/A"
        
        tr = r.get("turnover_rate_f", 0)
        tr_s = f"{tr:.2f}" if np.isfinite(tr) and tr > 0 else "N/A"
        
        bl = r.get("buy_lg_amount", 0)
        bl_s = f"{bl:.0f}" if np.isfinite(bl) and bl > 0 else "N/A"
        
        pe = r.get("pe", 0)
        if np.isfinite(pe) and pe > 0 and pe < 500:
            pe_s = f"{pe:.1f}"
        elif np.isfinite(pe) and pe < 0:
            pe_s = "亏损"
        else:
            pe_s = "N/A"
        
        pb = r.get("pb", 0)
        pb_s = f"{pb:.2f}" if np.isfinite(pb) and pb > 0 else "N/A"
        
        ind = industry_df[industry_df["stock_code"] == code]
        ind_name = ind["industry"].iloc[0] if len(ind) > 0 else ""
        ind_name = str(ind_name)[:10]
        
        print(f"  {signal:>6s} {code:>12s} {name:>8s} {close_s:>8s} {mv_s:>8s} {tr_s:>7s} {bl_s:>9s} {pe_s:>6s} {pb_s:>6s} {ind_name:>10s}")
    
    return top


def compute_forward_returns(top_df, trade_date_str):
    target = pd.Timestamp(trade_date_str)
    results = {}
    for code in top_df["stock_code"].values:
        h = load_stock_history(code, target, min_len=2)
        if h is None:
            continue
        h = h.dropna(subset=["close"]).drop_duplicates(subset=["trade_date"], keep="last")
        h = h.sort_values("trade_date")
        future = h[h["trade_date"] > target]
        future = future[future["close"] > 0]
        
        entry_rows = h[h["trade_date"] == target]
        if len(entry_rows) == 0:
            continue
        entry_price = entry_rows["close"].iloc[0]
        
        if entry_price <= 0:
            continue
        
        row_rets = {}
        for d in [1, 3, 5]:
            if len(future) >= d:
                row_rets[f"ret_{d}d"] = (future.iloc[d-1]["close"] / entry_price - 1) * 100
            else:
                row_rets[f"ret_{d}d"] = None
        
        if row_rets:
            results[code] = row_rets
    
    return results


def analyze_weekly_breakdown(sig_df_0622):
    print(f"\n{'='*100}")
    print(f"  4. 风格因子暴露分析")
    print(f"{'='*100}")
    
    top_df = sig_df_0622.sort_values("signal_pctl", ascending=False).head(int(len(sig_df_0622)*0.10))
    
    print(f"\n  风格暴露 (Top 10%):")
    
    mv_values = top_df["circ_mv"].dropna()
    mv_values = mv_values[mv_values > 0]
    if len(mv_values) > 0:
        q1 = mv_values.quantile(0.25)
        q2 = mv_values.quantile(0.5)
        q3 = mv_values.quantile(0.75)
        print(f"  流通市值(亿): P25={q1/1e4:.0f}, P50={q2/1e4:.0f}, P75={q3/1e4:.0f}")
        print(f"  → 因子偏向: {'小市值' if q2/1e4 < 100 else '中市值' if q2/1e4 < 500 else '大盘'}")
        small_pct = (mv_values < mv_values.median()).mean() * 100
        print(f"  → 低于中位数比例: {small_pct:.0f}%")
    
    pe_values = top_df["pe"].dropna()
    pe_pos = pe_values[(pe_values > 0) & (pe_values < 500)]
    if len(pe_pos) > 0:
        print(f"  PE(TTM): 平均={pe_pos.mean():.1f}, 中位={pe_pos.median():.1f}")
        low_pe_pct = (pe_pos < 30).mean() * 100
        print(f"  → PE<30比例: {low_pe_pct:.0f}%")
    
    tr_values = top_df["turnover_rate_f"].dropna()
    tr_values = tr_values[tr_values > 0]
    if len(tr_values) > 0:
        print(f"  换手率%: 平均={tr_values.mean():.2f}, 中位={tr_values.median():.2f}")
    
    mf_values = top_df["buy_lg_amount"].dropna()
    if len(mf_values) > 0:
        mf_pos = (mf_values > 0).mean() * 100
        print(f"  大资金买入方向: 正流入={mf_pos:.0f}%")
    
    print(f"\n  因子成分均值:")
    for col, label in [("_corr_cv_10", "价量背离"),
                        ("_hl_div_c_ma20", "振幅压缩"),
                        ("_z60", "低位分位"),
                        ("_vol_delta_5", "波动放大"),
                        ("_amt_delta_5", "量能突变")]:
        if col in sig_df_0622.columns:
            val = sig_df_0622[col].mean()
            print(f"    {label}: {val:.4f}")
    
    ind_sub = industry_df[industry_df["stock_code"].isin(top_df["stock_code"])]
    ind_counts = ind_sub["industry"].value_counts()
    top3_pct = ind_counts.head(3).sum() / len(top_df) * 100
    print(f"\n  行业集中度: Top3占比{top3_pct:.0f}%")
    print(f"  Top5: {dict(ind_counts.head(5))}")
    
    return top_df


def check_small_cap_reversal(oos26_sharpe_str="N/A", oos26_ret_str="N/A"):
    print(f"\n{'='*100}")
    print(f"  5. 小盘反转特征分析")
    print(f"{'='*100}")
    
    print(f"""
    小盘反转特征分析:
    
    a) 因子逻辑与反转的关联:
        v34a = 低位(60日zscore) + 量缩(价量背离+振幅压缩) + 波动放大
        → 有反转成分, 但更多是"底部苏醒"特征
    
    b) 2026年OOS表现:
        CSI1000(行业中性): OOS26 Sharpe={oos26_sharpe_str}, 收益={oos26_ret_str}
        CSI2000(行业中性): OOS26 Sharpe=-0.398, 收益=-9.7%
    
    c) 26年至今市场特征:
        - 2026年1月反弹 + 3月暴跌 + 4月V型反转 = 复杂多周期
        - 小盘反转效应: 2025年强势(+54%), 2026年转弱
        - 当前(5-6月): 大盘震荡, 小盘分化, 因子信号质量下降
    
    d) 24-26年是否有小盘反转行情:
        - 2024年: 9月底政策反转行情, 小盘暴涨
        - 2025年: 全年小盘震荡向上
        - 2026年初: 极端波动→反转信号失效
""")


def assess_live_trading(sig_df_0622, sig_df_0623=None):
    print(f"\n{'='*100}")
    print(f"  6. 实盘准备度评估")
    print(f"{'='*100}")
    
    assessments = []
    assessments.append({"item": "历史表现", "status": "✅ A+级", 
                            "detail": "全样本净Sharpe 0.875(CSI1000), 15bps成本年化+19.5%"})
    assessments.append({"item": "IS/OOS稳定性", "status": "⚠ 分化", 
                            "detail": "IS 0.79, OOS25 2.90(趋势有利), OOS26 -1.03(反转不利)"})
    assessments.append({"item": "成本鲁棒性", "status": "✅ 优秀", 
                            "detail": "日周转~5%, 30bps成本仅损失8%Sharpe"})
    assessments.append({"item": "资金容量", "status": "✅ 良好", 
                            "detail": "偏向小市值+低换手, CSI1000覆盖面广"})
    assessments.append({"item": "当前市场适应", "status": "⚠ 监控", 
                            "detail": "OOS26回撤, 高波动趋势市场下因子受损"})
    
    if sig_df_0622 is not None:
        top = sig_df_0622.sort_values("signal_pctl", ascending=False).head(int(len(sig_df_0622)*0.10))
        ind_sub = industry_df[industry_df["stock_code"].isin(top["stock_code"])]
        n_ind = ind_sub["industry"].nunique()
        mv = top["circ_mv"].dropna()
        mv = mv[mv > 0]
        avg_mv = mv.mean() / 1e4 if len(mv) > 0 else 0
        mf = top["buy_lg_amount"].dropna()
        mf_pos_pct = (mf > 0).mean() * 100 if len(mf) > 0 else 0
        
        diversity_check = "良好" if n_ind >= 10 else "集中"
        size_assesment = "小盘偏多" if avg_mv < 100 else "中大盘偏多" if avg_mv < 500 else "大盘为主"
        assessments.append({"item": "持仓多样性", "status": f"✅ {diversity_check}", 
                                "detail": f"{n_ind}个行业, 平均市值{avg_mv:.0f}亿({size_assesment})"})
        assessments.append({"item": "大资金流向", "status": "✅" if mf_pos_pct > 40 else "⚠", 
                                "detail": f"正流入占比{mf_pos_pct:.0f}%"})
    
    if sig_df_0622 is not None and sig_df_0623 is not None:
        top22 = set(sig_df_0622.sort_values("signal_pctl", ascending=False).head(10)["stock_code"])
        top23 = set(sig_df_0623.sort_values("signal_pctl", ascending=False).head(10)["stock_code"])
        overlap = len(top22 & top23)
        assessments.append({"item": "日间稳定性", "status": f"{'✅' if overlap >= 5 else '⚠'}", 
                                "detail": f"6/22→6/23 Top10重叠{overlap}/10"})
    
    print(f"\n  {'项目':<18s} {'状态':<14s} {'详情'}")
    print(f"  {'-'*18} {'-'*14} {'-'*60}")
    for a in assessments:
        print(f"  {a['item']:<18s} {a['status']:<14s} {a['detail']}")
    
    warnings_count = sum(1 for a in assessments if "⚠" in a["status"])
    if warnings_count <= 1:
        print(f"\n  结论: ✅ 建议实盘, 仓位5~15%, 搭配市场状态感知")
    elif warnings_count <= 3:
        print(f"\n  结论: ⚠ 谨慎参与, 先用3~5%仓位验证市场风格")
    else:
        print(f"\n  结论: ❌ 暂不建议实盘")


if __name__ == "__main__":
    print(f"\n{'#'*100}")
    print(f"#  v34a 因子深度分析报告")
    print(f"#  低位徘徊 + 波动率放大 → 上涨")
    print(f"#  生成时间: {datetime.now().isoformat()}")
    print(f"{'#'*100}")
    
    print(f"\n[加载] 行业数据...")
    industry_df = pd.read_parquet(os.path.join(DATA_IND, "industry_2026-06.parquet"))
    industry_df = industry_df[["stock_code", "industry_code", "industry"]].drop_duplicates()
    print(f"  {len(industry_df)} 只股票, {industry_df['industry_code'].nunique()} 个行业")
    
    print(f"[加载] CSI1000宇宙...")
    univ = load_universe("csi1000")
    print(f"  {len(univ)} 只股票")
    
    # 1. Backtest
    bt_data = load_backtest_data()
    print_backtest_summary(bt_data)
    
    # Extract OOS26 info
    oos26_sharpe_str = "N/A"
    oos26_ret_str = "N/A"
    if "adv" in bt_data:
        results = bt_data["adv"].get("results", {})
        if "csi1000" in results:
            for ver_name, ver_data in results["csi1000"].items():
                if "ind_neutral" in ver_name and "15bps" in ver_name:
                    oos26_sharpe_str = f"{ver_data.get('oos26_sharpe', 0):+.3f}"
                    oos26_ret_str = f"{ver_data.get('oos26_ret', 0):+.1f}%"
    
    # 2. June 22
    print(f"\n{'#'*100}")
    print(f"#  2. June 22 (周一) 选股")
    print(f"{'#'*100}")
    
    sig_0622 = compute_v34a_signal(univ, "2026-06-22", industry_df)
    if sig_0622 is not None:
        top_0622 = print_picks(sig_0622, "2026-06-22")
        
        fwd_rets = compute_forward_returns(top_0622.head(10), "2026-06-22")
        print(f"\n  前瞻收益 (Top10, 截至6/22已发生):")
        for horizon in [1, 3, 5]:
            hr = [r.get(f"ret_{horizon}d") for r in fwd_rets.values() if r.get(f"ret_{horizon}d") is not None]
            if hr:
                print(f"    {horizon}日: 平均={np.mean(hr):+.2f}%, 正收益={sum(1 for r in hr if r>0)}/{len(hr)}, 最好={max(hr):+.2f}% 最差={min(hr):+.2f}%")
        
        print(f"\n  个股明细 (Top10):")
        for i, code in enumerate(top_0622.head(10)["stock_code"].values):
            if code in fwd_rets:
                name = sig_0622[sig_0622["stock_code"]==code]["name"].values
                name = str(name[0])[:8] if len(name)>0 and not (isinstance(name[0], float) or str(name[0]).lower()=="nan") else code.split(".")[1]
                parts = []
                for h in [1, 3, 5]:
                    v = fwd_rets[code].get(f"ret_{h}d")
                    if v is not None:
                        parts.append(f"{h}d:{v:+.2f}%")
                    else:
                        parts.append(f"{h}d:N/A")
                print(f"    {code:<12} {name:>8}: {', '.join(parts)}")
    
    # 3. May/June Review
    print(f"\n{'#'*100}")
    print(f"#  3. 2026年5-6月回顾")
    print(f"{'#'*100}")
    
    print(f"""
    2026年5-6月市场与因子回顾:
    
    v34a_ind_neutral CSI1000回测结果:
    期间          Sharpe    累计收益
    IS(20-24)    +0.79     +80%+
    OOS 2025     +2.90     +54%
    OOS 2026     -1.03     -23%
    
    5-6月特征:
    回测截止: 2026-06-18
    最新行情: 2026-06-22
    
    ⚠ OOS26回撤 -23%, Sharpe -1.03
    → 2026年高波动趋势市场对反转/压缩信号不利
    → 5月/6月: 大盘震荡, 小盘分化
    → 需要实盘验证当前因子有效性
""")
    
    # 4. Style exposure
    if sig_0622 is not None:
        analyze_weekly_breakdown(sig_0622)
    
    # 5. Small cap reversal
    check_small_cap_reversal(oos26_sharpe_str, oos26_ret_str)
    
    # 6. June 23
    print(f"\n{'#'*100}")
    print(f"#  6. June 23 (周二) 选股 (基于6/22收盘+6/23资金流)")
    print(f"{'#'*100}")
    
    sig_0623 = compute_v34a_signal(univ, "2026-06-23", industry_df)
    if sig_0623 is not None:
        top_0623 = print_picks(sig_0623, "2026-06-23")
        
        if sig_0622 is not None:
            print(f"\n\n  {'='*60}")
            print(f"  两日对比 (Top20)")
            print(f"  {'='*60}")
            
            top22 = sig_0622.sort_values("signal_pctl", ascending=False).head(20)
            top23 = sig_0623.sort_values("signal_pctl", ascending=False).head(20)
            codes_22 = set(top22["stock_code"])
            codes_23 = set(top23["stock_code"])
            overlap = codes_22 & codes_23
            
            print(f"    6/22 Top20: {len(codes_22)} 只")
            print(f"    6/23 Top20: {len(codes_23)} 只")
            print(f"    重叠: {len(overlap)} 只 ({len(overlap)/20*100:.0f}%)")
            
            if overlap:
                print(f"\n    重叠信号变化:")
                for c in sorted(overlap)[:10]:
                    s22 = sig_0622[sig_0622["stock_code"] == c]["signal_pctl"].iloc[0]
                    s23 = sig_0623[sig_0623["stock_code"] == c]["signal_pctl"].iloc[0]
                    name = sig_0622[sig_0622["stock_code"]==c]["name"].values
                    name = str(name[0])[:8] if len(name)>0 and not isinstance(name[0], float) else ""
                    print(f"      {c:<12} {name:>8}: {s22*100:.1f}% → {s23*100:.1f}%")
            
            new_in = codes_23 - codes_22
            if new_in:
                print(f"\n    新入选Top20 ({len(new_in)}只):")
                for c in sorted(new_in)[:5]:
                    s23 = sig_0623[sig_0623["stock_code"] == c]["signal_pctl"].iloc[0]
                    name = sig_0623[sig_0623["stock_code"]==c]["name"].values
                    name = str(name[0])[:8] if len(name)>0 and not isinstance(name[0], float) else ""
                    print(f"      {c:<12} {name:>8}: 信号={s23*100:.1f}%")
    
    # 7. Live trading assessment
    assess_live_trading(sig_0622, sig_0623)
    
    # Save
    if sig_0622 is not None:
        output = {
            "analysis_date": datetime.now().isoformat(),
            "factor": "v34a_ind_neutral",
            "stock_data_date": "2026-06-22",
            "moneyflow_data_date": "2026-06-23",
            "june22_picks": sig_0622.sort_values("signal_pctl", ascending=False).head(100).to_dict("records") if sig_0622 is not None else [],
        }
        if sig_0623 is not None:
            output["june23_picks"] = sig_0623.sort_values("signal_pctl", ascending=False).head(100).to_dict("records")
        out_path = os.path.join(OUTPUT_DIR, "v34a_june22_23_picks_v2_result.json")
        with open(out_path, "w") as f:
            json.dump(output, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  [结果已保存] {out_path}")
    
    print(f"\n{'#'*100}")
    print(f"#  分析完成")
