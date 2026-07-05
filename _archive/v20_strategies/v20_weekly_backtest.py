#!/usr/bin/env python3
"""V20 六大方向因子 — 近3个月周度选股回测.

每周末调仓, 等权买入 Top 10 股票, 持有至下周调仓日.
"""
import sys, os, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np
from qsearch.data.provider import DataProvider
from qsearch.lib.expression import parse_expression

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "factor_data", "v20")
FACTOR_CACHE = OUTPUT_DIR  # parquet files from earlier run

FACTORS = [
    ("d1_decay_corr_cv_20_5",          "rank(decay_linear(ts_corr(close, volume, 20), 5))"),
    ("d1_decay_corr_ra_10_10",         "rank(decay_linear(ts_corr(returns, amount, 10), 10))"),
    ("d1_decay_corr_std_amt_10_5",     "rank(decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5))"),
    ("d1_decay_corr_ca_20_5",          "rank(decay_linear(ts_corr(close, amount, 20), 5))"),
    ("d1_decay_corr_rv_10_10",         "rank(decay_linear(ts_corr(returns, volume, 10), 10))"),
    ("d1_decay_corr_av_10_5",          "rank(decay_linear(ts_corr(amount, volume, 10), 5))"),
    ("d1_decay_corr_std_rv_5_5",       "rank(decay_linear(ts_corr(ts_std(returns, 5), volume, 10), 5))"),
    ("d1_decay_corr_ret_vw_10_5",      "rank(decay_linear(ts_corr(returns, vwap, 10), 5))"),
    ("d2_neg_skew_ret_60",             "rank(negate(ts_skew(returns, 60)))"),
    ("d2_kurt_ret_20",                 "rank(ts_kurt(returns, 20))"),
    ("d2_skew_vol_20",                 "rank(ts_skew(volume, 20))"),
    ("d2_neg_skew_ret_40",             "rank(negate(ts_skew(returns, 40)))"),
    ("d2_neg_kurt_ret_60",             "rank(negate(ts_kurt(returns, 60)))"),
    ("d2_skew_amt_20",                 "rank(ts_skew(amount, 20))"),
    ("d2_neg_skew_amt_20",             "rank(negate(ts_skew(amount, 20)))"),
    ("d2_kurt_amt_20",                 "rank(ts_kurt(amount, 20))"),
    ("d2_skew_vw_20",                  "rank(ts_skew(vwap, 20))"),
    ("d3_delta_amt_20",                "rank(ts_delta(amount, 20))"),
    ("d3_neg_corr_ret_damt5_10",       "rank(negate(ts_corr(returns, ts_delta(amount, 5), 10)))"),
    ("d3_std_amt_10",                  "rank(ts_std(amount, 10))"),
    ("d3_neg_decay_amt_10",            "rank(negate(ts_decay_linear(amount, 10)))"),
    ("d3_delta_amt_5",                 "rank(ts_delta(amount, 5))"),
    ("d3_zscore_amt_20",               "rank(ts_zscore(amount, 20))"),
    ("d3_neg_corr_ret_amt_10",         "rank(negate(ts_corr(returns, amount, 10)))"),
    ("d3_neg_decay_amt_20",            "rank(negate(ts_decay_linear(amount, 20)))"),
    ("d3_amt_div_vol",                 "rank(amount / volume)"),
    ("d3_delta_amt_div_vol_10",        "rank(ts_delta(amount / volume, 10))"),
    ("d4_neg_delta_close_60",          "rank(negate(ts_delta(close, 60)))"),
    ("d4_corr_d_close_d_ret_20_10",    "rank(ts_corr(ts_delta(close, 20), ts_delta(returns, 20), 10))"),
    ("d4_delta_close_20_r_mean_60",    "rank(ts_delta(close, 20) / ts_mean(close, 60))"),
    ("d4_neg_delta_close_20",          "rank(negate(ts_delta(close, 20)))"),
    ("d4_neg_delta_close_120",         "rank(negate(ts_delta(close, 120)))"),
    ("d4_mean_ret_20",                 "rank(ts_mean(returns, 20))"),
    ("d4_corr_close_amt_20",           "rank(ts_corr(close, amount, 20))"),
    ("d4_neg_delta_vw_20",             "rank(negate(ts_delta(vwap, 20)))"),
    ("d4_delta_vw_20_r_mean_60",       "rank(ts_delta(vwap, 20) / ts_mean(vwap, 60))"),
    ("d5_grp_rank_std_ret_20",         "group_rank(ts_std(returns, 20), volume)"),
    ("d5_zscore_d_amt_10",             "zscore(ts_delta(amount, 10))"),
    ("d5_grp_rank_corr_ca_20",         "group_rank(ts_corr(close, amount, 20), volume)"),
    ("d5_zscore_neg_ret",              "zscore(negate(returns))"),
    ("d5_grp_rank_decay_corr_cv_5",    "group_rank(decay_linear(ts_corr(close, volume, 20), 5), amount)"),
    ("d5_zscore_neg_vw",               "zscore(negate(vwap))"),
    ("d6_argmax_close_60",             "rank(ts_argmax(close, 60))"),
    ("d6_argmin_close_60",             "rank(ts_argmin(close, 60))"),
    ("d6_argmax_d_close_20_10",        "rank(ts_argmax(ts_delta(close, 20), 10))"),
    ("d6_argmax_v_sub_argmin_v_20",    "rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))"),
    ("d6_argmax_ret_60",               "rank(ts_argmax(returns, 60))"),
    ("d6_argmin_ret_60",               "rank(ts_argmin(returns, 60))"),
    ("d6_argmax_d_amt_20_10",          "rank(ts_argmax(ts_delta(amount, 20), 10))"),
    ("d6_argmax_close_120",            "rank(ts_argmax(close, 120))"),
    ("d6_argmin_vol_60",               "rank(ts_argmin(volume, 60))"),
    ("d6_argmax_ret_sub_amin_ret_40",  "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))"),
    ("d6_argmax_vol_20",               "rank(ts_argmax(volume, 20))"),
    ("d6_argmin_close_120",            "rank(ts_argmin(close, 120))"),
    ("d6_argmax_amt_20",               "rank(ts_argmax(amount, 20))"),
    ("d6_argmin_amt_20",               "rank(ts_argmin(amount, 20))"),
]

LABELS_D = {
    "d1": "D1-跨算子", "d2": "D2-尾部风险", "d3": "D3-换手",
    "d4": "D4-价格", "d5": "D5-截面", "d6": "D6-时序",
}

N_PICKS = 10
REBALANCE_WEEKDAYS = [3, 4]  # Thu or Fri

def compute_factor_values(df):
    """Compute all 56 factors, return DataFrame with MultiIndex (trade_date, stock_code)."""
    all_factors = {}
    for name, expr in FACTORS:
        cache_path = os.path.join(FACTOR_CACHE, f"{name}.parquet")
        if os.path.exists(cache_path):
            try:
                fdf = pd.read_parquet(cache_path)
                fdf = fdf.set_index(["trade_date", "stock_code"])["value"]
                all_factors[name] = fdf
                continue
            except Exception:
                pass
        # Compute if no cache
        t0 = time.time()
        fn = parse_expression(expr)
        values = fn(df)
        if values is None:
            continue
        if isinstance(values, pd.Series) and isinstance(values.index, pd.MultiIndex):
            ser = values
        else:
            ser = pd.Series(values.values, index=pd.MultiIndex.from_frame(df[["trade_date", "stock_code"]]))
        ser = ser.dropna()
        all_factors[name] = ser
        # Save
        out = pd.DataFrame({"value": ser.values}, index=ser.index).reset_index()
        out.to_parquet(cache_path, index=False)
    return pd.DataFrame(all_factors)


def compute_composite(factor_df, date):
    """Get cross-section at date, z-score, return composite."""
    if date not in factor_df.index.get_level_values("trade_date"):
        return None
    xs = factor_df.xs(date, level="trade_date")
    if len(xs) == 0:
        return None

    # Z-score each factor
    zs = pd.DataFrame(index=xs.index)
    for col in xs.columns:
        vals = xs[col]
        zs[col] = (vals - vals.mean()) / vals.std()

    # Direction composites
    dir_scores = {}
    for p in ["d1","d2","d3","d4","d5","d6"]:
        dir_cols = [c for c in zs.columns if c.startswith(p)]
        if dir_cols:
            dir_scores[p] = zs[dir_cols].mean(axis=1)
    dir_df = pd.DataFrame(dir_scores)

    # Overall composite (average of direction composites for equal weighting)
    composite = dir_df.mean(axis=1)
    # Z-score the composite itself for clean ranking
    composite = (composite - composite.mean()) / composite.std()
    return pd.DataFrame({"composite": composite, **{f"dir_{p}": dir_df[p] for p in dir_scores}})


def get_forward_prices(price_df, start_date, holding_days=5):
    """Get close prices at start_date and start_date + holding_days for each stock."""
    all_dates = sorted(price_df["trade_date"].unique())
    
    if start_date not in all_dates:
        return None
    
    idx_start = all_dates.index(start_date)
    
    # Find forward date approximately holding_days later
    target_dates = []
    closings = []
    
    # For each stock, get close at start and at forward
    stocks_at_start = price_df[price_df["trade_date"] == start_date][["stock_code", "close"]].set_index("stock_code")["close"]
    
    # Find best forward date (closest to holding_days ahead, must exist)
    idx_forward = min(idx_start + holding_days, len(all_dates) - 1)
    fwd_date = all_dates[idx_forward]
    
    if fwd_date == start_date:
        return None
    
    forward_prices = price_df[price_df["trade_date"] == fwd_date][["stock_code", "close"]].set_index("stock_code")["close"]
    
    return stocks_at_start, forward_prices, fwd_date


def main():
    print("=" * 90)
    print("V20 六大方向因子 — 近3个月周度选股回测")
    print(f"  调仓周期: 每周一次, Top {N_PICKS} 等权, 持有至下周")
    print("=" * 90)

    # ── 1. Load price data ──
    print("\n[1/4] Loading price data...")
    dp = DataProvider()
    price_df = dp.load_price_data(stock_codes="csi500", start_date="2025-12-01", end_date="2026-06-22")
    print(f"  {len(price_df):,} rows, {price_df['stock_code'].nunique()} stocks")

    # ── 2. Compute all factor values ──
    print("\n[2/4] Computing/loading 56 factor values...")
    t0 = time.time()
    factor_df = compute_factor_values(price_df)
    print(f"  Factor matrix: {factor_df.shape} [{time.time()-t0:.1f}s]")

    # ── 3. Identify weekly rebalance dates ──
    print("\n[3/4] Finding weekly rebalance dates...")
    all_dates = sorted(factor_df.index.get_level_values("trade_date").unique())
    price_dates = set(price_df["trade_date"].unique())

    # Find last trading day of each ISO week (Thu-Fri preferred)
    week_map = {}
    for d in all_dates:
        wk = d.isocalendar().week
        yr = d.isocalendar().year
        key = (yr, wk)
        if key not in week_map or d.weekday() in [3, 4]:  # Prefer Thu/Fri
            week_map[key] = d
        elif d.weekday() not in [5, 6] and d > week_map[key]:
            week_map[key] = d

    rebalance_dates = sorted(week_map.values())
    # Only 2026 dates, starting from mid-March
    rebalance_dates = [d for d in rebalance_dates if d >= pd.Timestamp("2026-03-20")]
    # Remove the very last date if it's the same as the last (no forward data)
    if len(rebalance_dates) > 1 and rebalance_dates[-1] == all_dates[-1]:
        rebalance_dates = rebalance_dates[:-1]

    print(f"  Rebalance dates: {len(rebalance_dates)} weeks")
    print(f"  Range: {rebalance_dates[0].date()} ~ {rebalance_dates[-1].date()}")

    # ── 4. Run weekly backtest ──
    print("\n[4/4] Running backtest...")
    
    weekly_results = []
    # For cumulative tracking
    cum_return_h1 = 1.0  # 1-week hold
    cum_return_h2 = 1.0  # 2-week hold
    
    for i, rdate in enumerate(rebalance_dates):
        # Get forward dates
        if i + 1 < len(rebalance_dates):
            fwd_date_1w = rebalance_dates[i + 1]
        else:
            # Last rebalance - find N days forward
            dates_after = [d for d in all_dates if d > rdate]
            if len(dates_after) >= 5:
                fwd_date_1w = dates_after[min(4, len(dates_after)-1)]
            else:
                fwd_date_1w = None

        # Get forward date for 2-week hold
        if i + 2 < len(rebalance_dates):
            fwd_date_2w = rebalance_dates[i + 2]
        else:
            dates_after = [d for d in all_dates if d > rdate]
            if len(dates_after) >= 10:
                fwd_date_2w = dates_after[min(9, len(dates_after)-1)]
            else:
                fwd_date_2w = None

        # Compute composite at rebalance date
        result = compute_composite(factor_df, rdate)
        if result is None:
            continue
        
        # Pick top N
        top10 = result.nlargest(N_PICKS, "composite")
        
        # Get forward prices (for 1w and 2w)
        entry_prices = price_df[price_df["trade_date"] == rdate].set_index("stock_code")["close"]
        
        returns_1w = {}
        returns_2w = {}
        for sc in top10.index:
            if sc not in entry_prices.index:
                continue
            entry = entry_prices[sc]
            
            # 1w return
            if fwd_date_1w is not None:
                fwd_row = price_df[(price_df["stock_code"] == sc) & (price_df["trade_date"] == fwd_date_1w)]
                if len(fwd_row) == 1:
                    fwd_price = fwd_row.iloc[0]["close"]
                    returns_1w[sc] = fwd_price / entry - 1
            
            # 2w return  
            if fwd_date_2w is not None:
                fwd_row2 = price_df[(price_df["stock_code"] == sc) & (price_df["trade_date"] == fwd_date_2w)]
                if len(fwd_row2) == 1:
                    fwd_price2 = fwd_row2.iloc[0]["close"]
                    returns_2w[sc] = fwd_price2 / entry - 1
        
        # Portfolio returns (equal weight)
        if returns_1w:
            port_ret_1w = np.mean(list(returns_1w.values()))
            cum_return_h1 *= (1 + port_ret_1w)
        else:
            port_ret_1w = np.nan
        
        if returns_2w:
            port_ret_2w = np.mean(list(returns_2w.values()))
            cum_return_h2 *= (1 + port_ret_2w)
        else:
            port_ret_2w = np.nan
        
        # Count winners
        win_rate_1w = sum(1 for r in returns_1w.values() if r > 0) / len(returns_1w) if returns_1w else np.nan
        win_rate_2w = sum(1 for r in returns_2w.values() if r > 0) / len(returns_2w) if returns_2w else np.nan
        
        # Direction breakdown
        dir_avg = {p: top10.get(f"dir_{p}", pd.Series([0])).mean() for p in ["d1","d2","d3","d4","d5","d6"]}
        
        weekly_results.append({
            "week": i + 1,
            "rebalance_date": rdate.date(),
            "fwd_date_1w": fwd_date_1w.date() if fwd_date_1w is not None else None,
            "fwd_date_2w": fwd_date_2w.date() if fwd_date_2w is not None else None,
            "n_picks": len(top10),
            "port_ret_1w": port_ret_1w,
            "port_ret_2w": port_ret_2w,
            "win_rate_1w": win_rate_1w,
            "win_rate_2w": win_rate_2w,
            "cum_ret_1w": cum_return_h1,
            "cum_ret_2w": cum_return_h2,
            **{f"dir_{p}": dir_avg[p] for p in ["d1","d2","d3","d4","d5","d6"]},
            "top_picks": ", ".join(top10.index[:5].tolist()),
            "avg_composite": top10["composite"].mean(),
        })
        
        # Print weekly result line
        ret_s = f"{port_ret_1w*100:+6.2f}%" if not np.isnan(port_ret_1w) else "  N/A "
        cum_s = f"{cum_return_h1:+.4f}" if not np.isnan(cum_return_h1) else " N/A "
        win_s = f"{win_rate_1w*100:.0f}%" if not np.isnan(win_rate_1w) else "N/A"
        picks = ", ".join(top10.index[:3].tolist())
        print(f"  W{i+1:2d} {rdate.date()} → {fwd_date_1w.date() if fwd_date_1w is not None else '--'}: "
              f"ret={ret_s} win={win_s} cum={cum_s} | {picks}")

    # ── 5. Summary ──
    results_df = pd.DataFrame(weekly_results)
    
    print("\n" + "=" * 90)
    print("回测汇总")
    print("=" * 90)
    
    valid_1w = results_df.dropna(subset=["port_ret_1w"])
    valid_2w = results_df.dropna(subset=["port_ret_2w"])
    
    if len(valid_1w) > 0:
        avg_ret_1w = valid_1w["port_ret_1w"].mean()
        avg_win_1w = valid_1w["win_rate_1w"].mean()
        total_ret_1w = valid_1w["cum_ret_1w"].iloc[-1] - 1
        sharpe_like = avg_ret_1w / valid_1w["port_ret_1w"].std() * np.sqrt(52) if valid_1w["port_ret_1w"].std() > 0 else 0
        
        print(f"\n  持有期 1周:")
        print(f"    回测期数: {len(valid_1w)} 周")
        print(f"    平均周收益: {avg_ret_1w*100:+.2f}%")
        print(f"    周收益波动率: {valid_1w['port_ret_1w'].std()*100:.2f}%")
        print(f"    年化夏普(近似): {sharpe_like:.2f}")
        print(f"    平均胜率: {avg_win_1w*100:.1f}%")
        print(f"    累计收益: {total_ret_1w*100:+.2f}%")
        print(f"    正周数: {(valid_1w['port_ret_1w'] > 0).sum()}/{len(valid_1w)}")
    
    if len(valid_2w) > 0:
        avg_ret_2w = valid_2w["port_ret_2w"].mean()
        avg_win_2w = valid_2w["win_rate_2w"].mean()
        total_ret_2w = valid_2w["cum_ret_2w"].iloc[-1] - 1
        
        print(f"\n  持有期 2周:")
        print(f"    回测期数: {len(valid_2w)} 个双周")
        print(f"    平均双周收益: {avg_ret_2w*100:+.2f}%")
        print(f"    平均胜率: {avg_win_2w*100:.1f}%")
        print(f"    累计收益: {total_ret_2w*100:+.2f}%")
        print(f"    正双周数: {(valid_2w['port_ret_2w'] > 0).sum()}/{len(valid_2w)}")

    # ── 6. Detailed weekly table ──
    print("\n" + "=" * 90)
    print("每周选股详情")
    print("=" * 90)
    
    for _, r in results_df.iterrows():
        ret_s = f"{r['port_ret_1w']*100:+6.2f}%" if not np.isnan(r['port_ret_1w']) else "  N/A  "
        cum_s = f"{r['cum_ret_1w']-1:+6.2%}" if not np.isnan(r['cum_ret_1w']) else "  N/A  "
        win_s = f"{r['win_rate_1w']*100:.0f}%" if not np.isnan(r['win_rate_1w']) else " N/A "
        picks_s = r['top_picks']
        print(f"  W{r['week']:2d} | {r['rebalance_date']} → {r['fwd_date_1w']} | "
              f"ret={ret_s} win={win_s} cum={cum_s}")
        print(f"      Top5: {picks_s}")
        dir_str = " | ".join([f"{p}: {r[f'dir_{p}']:+.2f}" for p in ["d1","d2","d3","d4","d5","d6"]])
        print(f"      Dirs: {dir_str}")
        print()

    # ── 7. Direction importance ──
    print("\n方向表现分析 (Top10选股中的方向平均分):")
    dir_summary = []
    for p in ["d1","d2","d3","d4","d5","d6"]:
        col = f"dir_{p}"
        vals = results_df[col].dropna()
        dir_summary.append({
            "方向": LABELS_D[p],
            "平均得分": vals.mean(),
            "标准差": vals.std(),
            "正周占比": (vals > 0).mean(),
        })
    print(pd.DataFrame(dir_summary).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n{'='*90}")
    print("完成")
    print(f"{'='*90}")
    
    return results_df


if __name__ == "__main__":
    results = main()
