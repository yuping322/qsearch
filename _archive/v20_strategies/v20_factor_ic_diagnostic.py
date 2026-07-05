#!/usr/bin/env python3
"""V20+ 增强因子 — 全面 IC 分析与收益归因诊断

核心问题: 这个收益是否太低？是时间段的问题还是因子失效？
方法:
  1. 多系统并行对比 (V11, Standard, V20+ enhanced, CSI500)
  2. 因子级别 IC 分析 (每个因子的预测能力)
  3. 方向级别 IC 分析 (6个方向的预测能力)
  4. 周度收益归因 (哪些周赚钱、哪些亏钱)
"""
import sys, os, warnings, time, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from qsearch.data.provider import DataProvider
from qsearch.lib.expression import parse_expression
from scipy.stats import spearmanr

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "factor_data", "v20")
os.makedirs(OUTPUT_DIR, exist_ok=True)
N_PICKS = 10
FWD_RET_CLIP = 30

# ─── V20+ Enhanced Factors ───
FACTORS = [
    ("d1_decay_corr_cv_20_5",          "rank(decay_linear(ts_corr(close, volume, 20), 5))",               "d1", "价量相关性衰减"),
    ("d1_decay_corr_ra_10_10",         "rank(decay_linear(ts_corr(returns, amount, 10), 10))",            "d1", "收益-金额相关性衰减"),
    ("d1_decay_corr_std_amt_10_5",     "rank(decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5))","d1", "波动-金额相关性衰减"),
    ("d1_decay_corr_ca_20_5",          "rank(decay_linear(ts_corr(close, amount, 20), 5))",              "d1", "价额相关性衰减"),
    ("d1_decay_corr_rv_10_10",         "rank(decay_linear(ts_corr(returns, volume, 10), 10))",            "d1", "收益-量相关性衰减"),
    ("d1_decay_corr_av_10_5",          "rank(decay_linear(ts_corr(amount, volume, 10), 5))",              "d1", "金额-量相关性衰减"),
    ("d1_decay_corr_std_rv_5_5",       "rank(decay_linear(ts_corr(ts_std(returns, 5), volume, 10), 5))", "d1", "短期波动-量相关性衰减"),
    ("d1_decay_corr_ret_vw_10_5",      "rank(decay_linear(ts_corr(returns, vwap, 10), 5))",              "d1", "收益-VWAP相关性衰减"),
    ("d1_decay_corr_rt_10_5",          "rank(decay_linear(ts_corr(returns, turnover_rate_f, 10), 5))",   "d1", "收益-换手率相关性衰减"),
    ("d1_decay_corr_ct_20_5",          "rank(decay_linear(ts_corr(close, turnover_rate_f, 20), 5))",     "d1", "价-换手率相关性衰减"),
    ("d2_neg_skew_ret_60",             "rank(negate(ts_skew(returns, 60)))",         "d2", "负偏度溢价(60日)"),
    ("d2_kurt_ret_20",                 "rank(ts_kurt(returns, 20))",                 "d2", "高峰度溢价(20日)"),
    ("d2_skew_vol_20",                 "rank(ts_skew(volume, 20))",                  "d2", "成交量偏度"),
    ("d2_neg_skew_ret_40",             "rank(negate(ts_skew(returns, 40)))",         "d2", "负偏度溢价(40日)"),
    ("d2_neg_kurt_ret_60",             "rank(negate(ts_kurt(returns, 60)))",         "d2", "负峰度溢价(60日)"),
    ("d2_skew_tr_20",                  "rank(ts_skew(turnover_rate_f, 20))",         "d2", "换手率偏度"),
    ("d2_kurt_tr_20",                  "rank(ts_kurt(turnover_rate_f, 20))",         "d2", "换手率峰度"),
    ("d2_neg_skew_tr_20",              "rank(negate(ts_skew(turnover_rate_f, 20)))", "d2", "负换手率偏度"),
    ("d3_delta_amt_20",                "rank(ts_delta(amount, 20))",                            "d3", "成交额短期变化"),
    ("d3_neg_corr_ret_damt5_10",       "rank(negate(ts_corr(returns, ts_delta(amount, 5), 10)))","d3", "收益-成交额变化负相关"),
    ("d3_std_amt_10",                  "rank(ts_std(amount, 10))",                              "d3", "成交额波动性"),
    ("d3_neg_decay_amt_10",            "rank(negate(ts_decay_linear(amount, 10)))",              "d3", "成交额负衰减"),
    ("d3_delta_tr_20",                 "rank(ts_delta(turnover_rate_f, 20))",                  "d3", "换手率短期变化(20日)"),
    ("d3_delta_tr_5",                  "rank(ts_delta(turnover_rate_f, 5))",                   "d3", "换手率短期变化(5日)"),
    ("d3_neg_corr_ret_dtr5_10",        "rank(negate(ts_corr(returns, ts_delta(turnover_rate_f, 5), 10)))","d3", "收益-换手率变化负相关"),
    ("d3_std_tr_10",                   "rank(ts_std(turnover_rate_f, 10))",                    "d3", "换手率稳定性"),
    ("d3_neg_decay_tr_10",             "rank(negate(ts_decay_linear(turnover_rate_f, 10)))",    "d3", "换手率负衰减(10日)"),
    ("d3_neg_decay_tr_20",             "rank(negate(ts_decay_linear(turnover_rate_f, 20)))",    "d3", "换手率负衰减(20日)"),
    ("d3_zscore_tr_20",                "rank(ts_zscore(turnover_rate_f, 20))",                 "d3", "换手率Z-Score"),
    ("d4_neg_delta_close_60",          "rank(negate(ts_delta(close, 60)))",                    "d4", "价格下降(60日)"),
    ("d4_corr_d_close_d_ret_20_10",    "rank(ts_corr(ts_delta(close, 20), ts_delta(returns, 20), 10))","d4", "价变-收益变相关性"),
    ("d4_delta_close_20_r_mean_60",    "rank(ts_delta(close, 20) / ts_mean(close, 60))",      "d4", "价格标准化变化率"),
    ("d4_mean_ret_20",                 "rank(ts_mean(returns, 20))",                           "d4", "20日均收益"),
    ("d4_corr_close_amt_20",           "rank(ts_corr(close, amount, 20))",                     "d4", "价额相关性"),
    ("d4_neg_delta_pe_60",             "rank(negate(ts_delta(pe_ttm, 60)))",                   "d4", "PE下降(60日)"),
    ("d4_delta_pe_20_r_mean_60",       "rank(ts_delta(pe_ttm, 20) / ts_mean(pe_ttm, 60))",     "d4", "PE标准化变化率"),
    ("d4_neg_delta_pb_20",             "rank(negate(ts_delta(pb, 20)))",                       "d4", "PB下降(20日)"),
    ("d4_delta_pe_20_corr_ret_10",     "rank(ts_corr(ts_delta(pe_ttm, 20), returns, 10))",     "d4", "PE变化-收益背离"),
    ("d5_grp_rank_std_ret_20",         "group_rank(ts_std(returns, 20), industry)",            "d5", "行业内波动率排名"),
    ("d5_zscore_d_amt_10",             "zscore(ts_delta(amount, 10))",                         "d5", "成交额变化ZScore"),
    ("d5_grp_rank_corr_ca_20",         "group_rank(ts_corr(close, amount, 20), industry)",     "d5", "行业内价额相关排名"),
    ("d5_zscore_d_tr_10",              "zscore(ts_delta(turnover_rate_f, 10))",                "d5", "换手率变化ZScore"),
    ("d5_grp_rank_std_tr_20",          "group_rank(ts_std(turnover_rate_f, 20), industry)",    "d5", "行业内换手率波动排名"),
    ("d6_argmax_close_60",             "rank(ts_argmax(close, 60))",                           "d6", "最近创新高(60日)"),
    ("d6_argmin_close_60",             "rank(ts_argmin(close, 60))",                           "d6", "最近创新低(60日)"),
    ("d6_argmax_d_close_20_10",        "rank(ts_argmax(ts_delta(close, 20), 10))",             "d6", "近期涨幅最大位置"),
    ("d6_argmax_v_sub_argmin_v_20",    "rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))",  "d6", "成交量位置差"),
    ("d6_argmax_ret_60",               "rank(ts_argmax(returns, 60))",                         "d6", "收益创新高"),
    ("d6_argmin_ret_60",               "rank(ts_argmin(returns, 60))",                         "d6", "收益创新低"),
    ("d6_argmax_d_amt_20_10",          "rank(ts_argmax(ts_delta(amount, 20), 10))",            "d6", "成交额最大涨幅位置"),
    ("d6_argmax_close_120",            "rank(ts_argmax(close, 120))",                          "d6", "最近创新高(120日)"),
    ("d6_argmin_vol_60",               "rank(ts_argmin(volume, 60))",                          "d6", "最近成交量新低"),
    ("d6_argmax_ret_sub_amin_ret_40",  "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))","d6", "收益位置差"),
    ("d6_argmax_tr_20",                "rank(ts_argmax(turnover_rate_f, 20))",                 "d6", "换手率新高"),
    ("d6_argmin_tr_20",                "rank(ts_argmin(turnover_rate_f, 20))",                 "d6", "换手率新低"),
]
DIR_NAMES = {"d1": "D1-跨算子", "d2": "D2-尾部风险", "d3": "D3-换手率结构", "d4": "D4-估值动量", "d5": "D5-截面时序", "d6": "D6-时序动量"}

def load_data(start_date, end_date):
    dp = DataProvider()
    df = dp.load_price_data(stock_codes="csi500", start_date=start_date, end_date=end_date)
    if df.empty:
        raise ValueError(f"No price data for {start_date}~{end_date}")
    # Add returns
    if "returns" not in df.columns:
        df["returns"] = df.groupby("stock_code")["close"].pct_change()
    # Merge tushare daily_basic
    codes = df["stock_code"].unique().tolist()
    tdf = dp.load_tushare_data("daily_basic", stock_codes=codes, start_date=start_date, end_date=end_date)
    if not tdf.empty:
        keep = [c for c in ["stock_code","trade_date","pe_ttm","pb","turnover_rate_f"] if c in tdf.columns]
        tdf = tdf[keep]
        df = df.merge(tdf, on=["stock_code","trade_date"], how="left")
    
    # Merge industry map (static cross-sectional mapping)
    try:
        with open("data/industry_map_v9.json") as f:
            ind_map = json.load(f)
        stock_to_ind = {}
        for sc, info in ind_map.items():
            if isinstance(info, dict) and "industry" in info:
                stock_to_ind[sc] = info["industry"]
        if stock_to_ind:
            df["industry"] = df["stock_code"].map(stock_to_ind)
            df["industry"] = df["industry"].fillna("Unknown")
            ninst = df["industry"].nunique()
            nun = (df["industry"]=="Unknown").sum()
            print(f"  Industry mapped: {ninst} groups, {nun}/{len(df)} unknown")
    except Exception as e:
        print(f"  Warning: Could not load industry map: {e}")
        df["industry"] = "Unknown"
    
    return df

def compute_factor_values(df, use_cache=True):
    all_factors = {}
    cache_dir = OUTPUT_DIR
    for name, expr, _dir, _desc in FACTORS:
        cache_path = os.path.join(cache_dir, f"{name}.parquet")
        if use_cache and os.path.exists(cache_path):
            try:
                fdf = pd.read_parquet(cache_path)
                fdf = fdf.set_index(["trade_date","stock_code"])["value"]
                all_factors[name] = fdf
                continue
            except:
                pass
        t0 = time.time()
        try:
            fn = parse_expression(expr)
            values = fn(df)
            if values is None: continue
            if isinstance(values, pd.Series) and isinstance(values.index, pd.MultiIndex):
                ser = values
            else:
                ser = pd.Series(values.values, index=pd.MultiIndex.from_frame(df[["trade_date","stock_code"]]))
            ser = ser.dropna()
            all_factors[name] = ser
            out = pd.DataFrame({"value": ser.values}, index=ser.index).reset_index()
            out.to_parquet(cache_path, index=False)
        except:
            pass
    result = pd.DataFrame(all_factors)
    return result

def compute_weekly(rebalance_dates, factor_df, fwd_ret_df):
    """For each week, get factor values, compute IC, and simulate top-10 portfolio."""
    weeks = []
    for i, rdate in enumerate(rebalance_dates):
        if rdate not in factor_df.index.get_level_values("trade_date"):
            continue
        xs = factor_df.xs(rdate, level="trade_date")
        if len(xs) < 20: continue
        
        # Get forward returns (5 trading days ≈ 1 week)
        fwd = fwd_ret_df[fwd_ret_df["trade_date"] == rdate]
        if fwd.empty:
            # Try next available forward date
            all_dates = sorted(fwd_ret_df["trade_date"].unique())
            idx = all_dates.index(rdate) if rdate in all_dates else -1
            if idx >= 0 and idx + 1 < len(all_dates):
                fwd = fwd_ret_df[fwd_ret_df["trade_date"] == all_dates[idx+1]]
            if fwd.empty: continue
        
        ret_map = fwd.set_index("stock_code")["fwd_ret"]
        # Fix: fwd_ret stored as raw percentage (5% = 5.0), convert to decimal, clip extremes
        ret_map = ret_map / 100.0
        ret_map = ret_map.clip(lower=-FWD_RET_CLIP/100.0, upper=FWD_RET_CLIP/100.0)
        common = xs.index.intersection(ret_map.index)
        if len(common) < 10: continue
        
        xs = xs.loc[common]
        rets = ret_map.loc[common]
        
        # Per-factor rank IC
        ics = {}
        for col in xs.columns:
            vals = xs[col].dropna()
            if len(vals) < 10: continue
            common2 = vals.index.intersection(rets.index)
            if len(common2) < 10: continue
            rho, p = spearmanr(vals.loc[common2], rets.loc[common2])
            ics[col] = rho
        
        # Direction composite IC
        dir_ics = {}
        for pfx in ["d1","d2","d3","d4","d5","d6"]:
            dcols = [c for c in ics if c.startswith(pfx)]
            if dcols:
                dir_ics[pfx] = np.nanmean([ics[c] for c in dcols])
        
        # Overall composite
        all_ic = np.nanmean(list(ics.values())) if ics else 0
        
        # Z-score and build composite
        zs = pd.DataFrame(index=xs.index)
        for col in xs.columns:
            vals = xs[col]
            zs[col] = (vals - vals.mean()) / vals.std()
        
        dir_scores = {}
        for pfx in ["d1","d2","d3","d4","d5","d6"]:
            dcols = [c for c in zs.columns if c.startswith(pfx)]
            if dcols:
                dir_scores[pfx] = zs[dcols].mean(axis=1)
        dir_df = pd.DataFrame(dir_scores)
        composite = dir_df.mean(axis=1)
        
        # Top N portfolio
        top = composite.nlargest(N_PICKS)
        port_ret = rets.loc[top.index].mean()
        median_ret = rets.loc[top.index].median()
        win_rate = (rets.loc[top.index] > 0).mean()
        
        # Equal-weight CSI500 benchmark
        bm_ret = rets.mean()
        
        weeks.append({
            "date": rdate,
            "factor_ic_mean": all_ic,
            "factor_ic_std": np.std(list(ics.values())),
            "n_factors": len(ics),
            **{f"ic_{p}": dir_ics.get(p, np.nan) for p in ["d1","d2","d3","d4","d5","d6"]},
            "port_ret": port_ret,
            "med_ret": median_ret,
            "bm_ret": bm_ret,
            "excess": port_ret - bm_ret,
            "win_rate": win_rate,
            "n_stocks": len(common),
        })
    return pd.DataFrame(weeks)

def main():
    t0 = time.time()
    print("=" * 100)
    print("V20+ 增强因子 — 全面 IC 分析与收益归因诊断")
    print(f"  诊断时间段: 2026-03 ~ 2026-06 (13周)")
    print("=" * 100)
    
    # ── 1. Load data ──
    print("\n[1/5] Loading data...")
    df = load_data("2025-12-01", "2026-06-22")
    print(f"  Price data: {len(df):,} rows, {df['stock_code'].nunique()} stocks")
    print(f"  pe_ttm: {'pe_ttm' in df.columns}, pb: {'pb' in df.columns}, turnover_rate_f: {'turnover_rate_f' in df.columns}")
    
    # ── 2. Load / compute factors ──
    print("\n[2/5] Computing V20+ enhanced factor values...")
    factor_df = compute_factor_values(df, use_cache=True)
    print(f"  Factor matrix: {factor_df.shape} ({len(factor_df.columns)}/{len(FACTORS)} factors OK)")
    
    # ── 3. Load forward returns ──
    print("\n[3/5] Loading forward returns (fwd_ret_5d)...")
    fwd_ret_5d = pd.read_parquet("data/fwd_ret_5d.parquet")
    fwd_ret_5d = fwd_ret_5d[fwd_ret_5d["trade_date"] >= "2026-03-01"]
    print(f"  Fwd ret 5d: {len(fwd_ret_5d):,} rows, {fwd_ret_5d['trade_date'].nunique()} dates")
    
    # ── 4. Weekly IC analysis ──
    print("\n[4/5] Computing weekly IC and portfolio returns...")
    all_dates = sorted(factor_df.index.get_level_values("trade_date").unique())
    # Find weekly rebalance dates (Thu/Fri preferred)
    week_map = {}
    for d in all_dates:
        if d < pd.Timestamp("2026-03-16"): continue
        wk = d.isocalendar().week
        yr = d.isocalendar().year
        key = (yr, wk)
        if key not in week_map or d.weekday() in [3,4]:
            week_map[key] = d
        elif d > week_map[key]:
            week_map[key] = d
    
    rebalance_dates = sorted(week_map.values())
    print(f"  Rebalance dates: {len(rebalance_dates)} weeks")
    
    weekly = compute_weekly(rebalance_dates, factor_df, fwd_ret_5d)
    print(f"  Computed: {len(weekly)} weeks with valid data")
    
    # ── 5. Results ──
    print("\n[5/5] ====== V20+ Enhanced Backtest Results ======")
    print(f"  Week range: {weekly['date'].min().date()} ~ {weekly['date'].max().date()}")
    print(f"  Number of weeks: {len(weekly)}")
    
    valid = weekly.dropna(subset=["port_ret"])
    if len(valid) > 0:
        avg_ret = valid["port_ret"].mean()
        avg_bm = valid["bm_ret"].mean()
        avg_excess = valid["excess"].mean()
        avg_wr = valid["win_rate"].mean()
        cum_ret = (1 + valid["port_ret"]).prod() - 1
        cum_bm = (1 + valid["bm_ret"]).prod() - 1
        sharpe = avg_ret / valid["port_ret"].std() * np.sqrt(52) if valid["port_ret"].std() > 0 else 0
        info_r = avg_excess / valid["excess"].std() * np.sqrt(52) if valid["excess"].std() > 0 else 0
        
        print(f"\n  核心指标:")
        print(f"    Top-{N_PICKS} 周均收益: {avg_ret*100:+.2f}%")
        print(f"    CSI500周均基准: {avg_bm*100:+.2f}%")
        print(f"    周均超额: {avg_excess*100:+.2f}%")
        print(f"    胜率: {avg_wr*100:.1f}%")
        print(f"    累计收益 (13周): {cum_ret*100:+.2f}%")
        print(f"    累计基准: {cum_bm*100:+.2f}%")
        print(f"    年化夏普: {sharpe:.2f}")
        print(f"    信息比: {info_r:.2f}")
        print(f"    正周数: {(valid['port_ret']>0).sum()}/{len(valid)}")
        
        # Factor IC analysis
        print(f"\n  因子IC分析 (IC = Spearman Rank Correlation):")
        print(f"    平均因子IC: {weekly['factor_ic_mean'].mean():+.4f}")
        print(f"    因子IC标准差: {weekly['factor_ic_std'].mean():.4f}")
        print(f"    正IC周数: {(weekly['factor_ic_mean']>0).sum()}/{len(weekly)}")
        
        print(f"\n  方向IC分析 (各大方向平均Rank IC):")
        for pfx in ["d1","d2","d3","d4","d5","d6"]:
            ic_col = f"ic_{pfx}"
            if ic_col in weekly.columns:
                vals = weekly[ic_col].dropna()
                if len(vals) > 0:
                    print(f"    {DIR_NAMES[pfx]}: 平均IC={vals.mean():+.4f}, 正IC率={(vals>0).mean():.1%}, 正周={(vals>0).sum()}/{len(vals)}")
        
        print(f"\n  每周详细:")
        for _, r in weekly.iterrows():
            ret_s = f"{r['port_ret']*100:+6.2f}%" if pd.notna(r['port_ret']) else "  N/A  "
            bm_s = f"{r['bm_ret']*100:+6.2f}%" if pd.notna(r['bm_ret']) else "  N/A  "
            ic_s = f"{r['factor_ic_mean']:+.3f}" if pd.notna(r['factor_ic_mean']) else "  N/A"
            print(f"    {str(r['date'].date()):>12s}: port={ret_s} bm={bm_s} ic={ic_s} wr={r['win_rate']:.0%}")
    
    # ── Load V11 results for comparison ──
    print("\n  ====== 系统对比 ======")
    try:
        v11 = pd.read_parquet("output/weekly_v11_analysis_v2.parquet")
        v11_avg = v11["avg_ret"].mean()
        v11_win = v11["hit_rate"].mean()
        v11_cum = (1 + v11["avg_ret"]/100).prod() - 1
        print(f"  V11系统 (16周, 3/6~6/18):")
        print(f"    周均: {v11_avg:+.2f}%, 胜率: {v11_win:.1f}%, 累计: {v11_cum*100:+.2f}%")
    except: pass
    
    try:
        with open("output/stock_picks_analysis_0623.json") as f:
            std_data = json.load(f)
        ws = std_data["weekly_summary"]
        print(f"  Standard系统 (11周, 3/20~6/12):")
        print(f"    周均: {ws['avg_ret']:+.2f}%, 基准: {ws['avg_bm']:+.2f}%, 累计: {ws['cum_ret']:+.2f}%, 累计基准: {ws['cum_bm']:+.2f}%")
    except: pass
    
    # ── 6. June 22 picks ──
    print(f"\n  ====== 2026-06-22 选股 ======")
    target = pd.Timestamp("2026-06-22")
    if target in factor_df.index.get_level_values("trade_date"):
        xs = factor_df.xs(target, level="trade_date")
        zs = pd.DataFrame(index=xs.index)
        for col in xs.columns:
            vals = xs[col].dropna()
            if len(vals) > 5:
                zs[col] = (vals - vals.mean()) / vals.std()
        
        dir_scores = {}
        for pfx in ["d1","d2","d3","d4","d5","d6"]:
            dcols = [c for c in zs.columns if c.startswith(pfx)]
            if dcols:
                dir_scores[pfx] = zs[dcols].mean(axis=1)
        dir_df = pd.DataFrame(dir_scores)
        composite = dir_df.mean(axis=1)
        
        # Get latest prices
        latest = df[df["trade_date"] == target].set_index("stock_code")
        top = composite.nlargest(20)
        print(f"  {'Rank':>4s} {'Code':>10s} {'Price':>8s} {'Comp':>7s} {'D1':>7s} {'D2':>7s} {'D3':>7s} {'D4':>7s} {'D5':>7s} {'D6':>7s}")
        print(f"  {'-'*70}")
        for rank_i, (sc, val) in enumerate(top.items(), 1):
            price = latest.loc[sc, "close"] if sc in latest.index else None
            d_vals = {p: dir_df.loc[sc, p] if sc in dir_df.index else 0 for p in ["d1","d2","d3","d4","d5","d6"]}
            price_s = f"¥{price:.2f}" if price else "N/A"
            print(f"  {rank_i:4d} {sc:>10s} {price_s:>8s} {val:>+7.2f} "
                  f"{d_vals['d1']:>+7.2f} {d_vals['d2']:>+7.2f} {d_vals['d3']:>+7.2f} "
                  f"{d_vals['d4']:>+7.2f} {d_vals['d5']:>+7.2f} {d_vals['d6']:>+7.2f}")
    
    # ── 7. Per-factor IC ranking ──
    print(f"\n  ====== 因子IC排序 (所有因子在所有周的平均Rank IC) ======")
    all_factor_ics = {col: [] for col in factor_df.columns}
    for _, r in weekly.iterrows():
        date = r["date"]
        if date not in factor_df.index.get_level_values("trade_date"):
            continue
        xs = factor_df.xs(date, level="trade_date")
        fwd = fwd_ret_5d[fwd_ret_5d["trade_date"] == date]
        if fwd.empty: continue
        ret_map = fwd.set_index("stock_code")["fwd_ret"]
        for col in factor_df.columns:
            vals = xs[col].dropna()
            common = vals.index.intersection(ret_map.index)
            if len(common) >= 10:
                rho, _ = spearmanr(vals.loc[common], ret_map.loc[common])
                all_factor_ics[col].append(rho)
    
    factor_ranking = [(col, np.mean(ics), np.std(ics), np.mean([1 for v in ics if v > 0]), len(ics))
                      for col, ics in all_factor_ics.items() if len(ics) >= 3]
    factor_ranking.sort(key=lambda x: x[1], reverse=True)
    
    print(f"  {'Factor':<35s} {'Avg IC':>8s} {'Std':>6s} {'Pos%':>6s} {'N':>4s}")
    print(f"  {'-'*60}")
    for col, avg_ic, std_ic, pos_pct, n in factor_ranking:
        print(f"  {col:<35s} {avg_ic:>+8.4f} {std_ic:>6.4f} {pos_pct:>6.1%} {n:>4d}")
    
    print(f"\n  总结: 正IC因子数: {sum(1 for _, avg, _,_,_ in factor_ranking if avg > 0)}/{len(factor_ranking)}")
    print(f"        负IC因子数: {sum(1 for _, avg, _,_,_ in factor_ranking if avg < 0)}/{len(factor_ranking)}")
    
    print(f"\n完成. 总耗时 {time.time()-t0:.1f}s")
    return weekly, factor_ranking

if __name__ == "__main__":
    weekly, factor_ranking = main()
