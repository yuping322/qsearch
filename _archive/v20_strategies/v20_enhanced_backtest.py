#!/usr/bin/env python3
"""V20+ 增强因子 — 六大方向 × 换手率 + 估值的全因子回测

在 V20 原始 56 个因子基础上, 新增 turnover_rate, pe_ttm, pb 因子:
  D1: decay_linear + ts_corr + turnover_rate
  D2: skew/kurt + turnover_rate
  D3: turnover_rate 多周期差分
  D4: pe_ttm/pb 估值变化率
  D5: group_rank + turnover_rate/pe
  D6: ts_argmax/ts_argmin + turnover_rate

用法:
  python3 strategies/v20_enhanced_backtest.py
"""
import sys, os, time, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from qsearch.data.provider import DataProvider
from qsearch.lib.expression import parse_expression

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "factor_data", "v20")
N_PICKS = 10
LABELS_D = {
    "d1": "D1-跨算子",
    "d2": "D2-尾部风险",
    "d3": "D3-换手率",
    "d4": "D4-估值动量",
    "d5": "D5-截面时序",
    "d6": "D6-时序动量",
}
FACTORS = [
    ("d1_decay_corr_cv_20_5",          "rank(decay_linear(ts_corr(close, volume, 20), 5))",               "d1", "价量相关性衰减"),
    ("d1_decay_corr_ra_10_10",         "rank(decay_linear(ts_corr(returns, amount, 10), 10))",            "d1", "收益-金额相关性衰减"),
    ("d1_decay_corr_std_amt_10_5",     "rank(decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5))","d1", "波动-金额相关性衰减"),
    ("d1_decay_corr_ca_20_5",          "rank(decay_linear(ts_corr(close, amount, 20), 5))",              "d1", "价额相关性衰减"),
    ("d1_decay_corr_rv_10_10",         "rank(decay_linear(ts_corr(returns, volume, 10), 10))",            "d1", "收益-量相关性衰减"),
    ("d1_decay_corr_av_10_5",          "rank(decay_linear(ts_corr(amount, volume, 10), 5))",              "d1", "金额-量相关性衰减"),
    ("d1_decay_corr_std_rv_5_5",       "rank(decay_linear(ts_corr(ts_std(returns, 5), volume, 10), 5))", "d1", "短期波动-量相关性衰减"),
    ("d1_decay_corr_ret_vw_10_5",      "rank(decay_linear(ts_corr(returns, vwap, 10), 5))",              "d1", "收益-VWAP相关性衰减"),
    ("d1_decay_corr_rt_10_5",          "rank(decay_linear(ts_corr(returns, turnover_rate, 10), 5))",     "d1", "收益-换手率相关性衰减"),
    ("d1_decay_corr_ct_20_5",          "rank(decay_linear(ts_corr(close, turnover_rate, 20), 5))",       "d1", "价-换手率相关性衰减"),
    ("d1_decay_corr_at_10_5",          "rank(decay_linear(ts_corr(amount, turnover_rate, 10), 5))",      "d1", "金额-换手率相关性衰减"),
    ("d2_neg_skew_ret_60",             "rank(negate(ts_skew(returns, 60)))",         "d2", "负偏度溢价(60日)"),
    ("d2_kurt_ret_20",                 "rank(ts_kurt(returns, 20))",                 "d2", "高峰度溢价(20日)"),
    ("d2_skew_vol_20",                 "rank(ts_skew(volume, 20))",                  "d2", "成交量偏度"),
    ("d2_neg_skew_ret_40",             "rank(negate(ts_skew(returns, 40)))",         "d2", "负偏度溢价(40日)"),
    ("d2_neg_kurt_ret_60",             "rank(negate(ts_kurt(returns, 60)))",         "d2", "负峰度溢价(60日)"),
    ("d2_skew_tr_20",                  "rank(ts_skew(turnover_rate, 20))",           "d2", "换手率偏度"),
    ("d2_kurt_tr_20",                  "rank(ts_kurt(turnover_rate, 20))",           "d2", "换手率峰度"),
    ("d2_neg_skew_tr_20",              "rank(negate(ts_skew(turnover_rate, 20)))",   "d2", "负换手率偏度"),
    ("d3_delta_amt_20",                "rank(ts_delta(amount, 20))",                            "d3", "成交额短期变化"),
    ("d3_neg_corr_ret_damt5_10",       "rank(negate(ts_corr(returns, ts_delta(amount, 5), 10)))","d3", "收益-成交额变化负相关"),
    ("d3_std_amt_10",                  "rank(ts_std(amount, 10))",                              "d3", "成交额波动性"),
    ("d3_neg_decay_amt_10",            "rank(negate(ts_decay_linear(amount, 10)))",              "d3", "成交额负衰减"),
    ("d3_delta_tr_20",                 "rank(ts_delta(turnover_rate, 20))",                   "d3", "换手率短期变化(20日)"),
    ("d3_delta_tr_5",                  "rank(ts_delta(turnover_rate, 5))",                    "d3", "换手率短期变化(5日)"),
    ("d3_neg_corr_ret_dtr5_10",        "rank(negate(ts_corr(returns, ts_delta(turnover_rate, 5), 10)))","d3", "收益-换手率变化负相关"),
    ("d3_std_tr_10",                   "rank(ts_std(turnover_rate, 10))",                    "d3", "换手率稳定性"),
    ("d3_neg_decay_tr_10",             "rank(negate(ts_decay_linear(turnover_rate, 10)))",     "d3", "换手率负衰减(10日)"),
    ("d3_neg_decay_tr_20",             "rank(negate(ts_decay_linear(turnover_rate, 20)))",     "d3", "换手率负衰减(20日)"),
    ("d3_zscore_tr_20",                "rank(ts_zscore(turnover_rate, 20))",                  "d3", "换手率Z-Score"),
    ("d4_neg_delta_close_60",          "rank(negate(ts_delta(close, 60)))",                    "d4", "价格下降(60日)"),
    ("d4_corr_d_close_d_ret_20_10",    "rank(ts_corr(ts_delta(close, 20), ts_delta(returns, 20), 10))","d4", "价变-收益变相关性"),
    ("d4_delta_close_20_r_mean_60",    "rank(ts_delta(close, 20) / ts_mean(close, 60))",     "d4", "价格标准化变化率"),
    ("d4_mean_ret_20",                 "rank(ts_mean(returns, 20))",                          "d4", "20日均收益"),
    ("d4_corr_close_amt_20",           "rank(ts_corr(close, amount, 20))",                    "d4", "价额相关性"),
    ("d4_neg_delta_pe_60",             "rank(negate(ts_delta(pe_ttm, 60)))",                 "d4", "PE下降(60日)"),
    ("d4_delta_pe_20_r_mean_60",       "rank(ts_delta(pe_ttm, 20) / ts_mean(pe_ttm, 60))",   "d4", "PE标准化变化率"),
    ("d4_neg_delta_pb_20",             "rank(negate(ts_delta(pb, 20)))",                     "d4", "PB下降(20日)"),
    ("d4_neg_pe_ttm",                  "rank(negate(pe_ttm))",                               "d4", "低PE(负=高PE)"),
    ("d4_delta_pe_20_corr_ret_10",     "rank(ts_corr(ts_delta(pe_ttm, 20), returns, 10))",   "d4", "PE变化-收益背离"),
    ("d5_grp_rank_std_ret_20",         "group_rank(ts_std(returns, 20), amount)",             "d5", "按金额分组波动率排名"),
    ("d5_zscore_d_amt_10",             "zscore(ts_delta(amount, 10))",                        "d5", "成交额变化ZScore"),
    ("d5_grp_rank_corr_ca_20",         "group_rank(ts_corr(close, amount, 20), volume)",      "d5", "按体积分组价额相关排名"),
    ("d5_grp_rank_decay_corr_cv_5",    "group_rank(decay_linear(ts_corr(close, volume, 20), 5), amount)","d5", "按金额分组价量衰减排名"),
    ("d5_zscore_d_tr_10",              "zscore(ts_delta(turnover_rate, 10))",                 "d5", "换手率变化ZScore"),
    ("d5_grp_rank_std_tr_20",          "group_rank(ts_std(turnover_rate, 20), amount)",       "d5", "按金额分组换手率波动"),
    ("d5_zscore_neg_delt_pe_20",       "zscore(negate(ts_delta(pe_ttm, 20)))",                "d5", "PE下降ZScore"),
    ("d5_grp_rank_delt_pe_20",         "group_rank(ts_delta(pe_ttm, 20), amount)",            "d5", "按金额分组PE变化"),
    ("d6_argmax_close_60",             "rank(ts_argmax(close, 60))",                           "d6", "最近创新高(60日)"),
    ("d6_argmin_close_60",             "rank(ts_argmin(close, 60))",                           "d6", "最近创新低(60日)"),
    ("d6_argmax_d_close_20_10",        "rank(ts_argmax(ts_delta(close, 20), 10))",            "d6", "近期涨幅最大位置"),
    ("d6_argmax_v_sub_argmin_v_20",    "rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))", "d6", "成交量位置差"),
    ("d6_argmax_ret_60",               "rank(ts_argmax(returns, 60))",                        "d6", "收益创新高"),
    ("d6_argmin_ret_60",               "rank(ts_argmin(returns, 60))",                        "d6", "收益创新低"),
    ("d6_argmax_d_amt_20_10",          "rank(ts_argmax(ts_delta(amount, 20), 10))",          "d6", "成交额最大涨幅位置"),
    ("d6_argmax_close_120",            "rank(ts_argmax(close, 120))",                         "d6", "最近创新高(120日)"),
    ("d6_argmin_vol_60",               "rank(ts_argmin(volume, 60))",                         "d6", "最近成交量新低"),
    ("d6_argmax_ret_sub_amin_ret_40",  "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))","d6", "收益位置差"),
    ("d6_argmax_tr_20",                "rank(ts_argmax(turnover_rate, 20))",                  "d6", "换手率新高"),
    ("d6_argmin_tr_20",                "rank(ts_argmin(turnover_rate, 20))",                  "d6", "换手率新低"),
    ("d6_argmin_pe_60",                "rank(ts_argmin(pe_ttm, 60))",                        "d6", "PE最低点"),
    ("d6_argmax_amt_sub_amin_tr_20",   "rank(ts_argmax(amount, 20) - ts_argmin(turnover_rate, 20))","d6", "成交额-换手率位置差异"),
]
def load_data(start_date, end_date):
    dp = DataProvider()
    df = dp.load_price_data(stock_codes="csi500", start_date=start_date, end_date=end_date)
    if df.empty:
        raise ValueError(f"No price data loaded for {start_date}~{end_date}")
    codes = df["stock_code"].unique().tolist()
    tdf = dp.load_tushare_data("daily_basic", stock_codes=codes, start_date=start_date, end_date=end_date)
    if not tdf.empty:
        keep = ["stock_code", "trade_date", "pe_ttm", "pb", "ps_ttm", "circ_mv", "volume_ratio", "turnover_rate_f"]
        keep = [c for c in keep if c in tdf.columns]
        tdf = tdf[keep]
        df = df.merge(tdf, on=["stock_code", "trade_date"], how="left")
        print(f"  Merged tushare daily_basic: {len(tdf):,} rows -> {keep}")
    return df
def compute_factor_values(df, use_cache=True):
    all_factors = {}
    cache_dir = OUTPUT_DIR
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir, exist_ok=True)
    for name, expr, _dir, _desc in FACTORS:
        cache_path = os.path.join(cache_dir, f"{name}.parquet")
        if use_cache and os.path.exists(cache_path):
            try:
                fdf = pd.read_parquet(cache_path)
                fdf = fdf.set_index(["trade_date", "stock_code"])["value"]
                all_factors[name] = fdf
                continue
            except Exception:
                pass
        t0 = time.time()
        try:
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
            out = pd.DataFrame({"value": ser.values}, index=ser.index).reset_index()
            out.to_parquet(cache_path, index=False)
        except Exception:
            pass
    result = pd.DataFrame(all_factors)
    print(f"  Factor matrix: {result.shape}")
    return result
def compute_composite(factor_df, date):
    if date not in factor_df.index.get_level_values("trade_date"):
        return None
    xs = factor_df.xs(date, level="trade_date")
    if len(xs) == 0:
        return None
    zs = pd.DataFrame(index=xs.index)
    for col in xs.columns:
        vals = xs[col].dropna()
        if len(vals) < 10:
            continue
        zs[col] = (vals - vals.mean()) / vals.std()
    zs = zs.dropna(how="all")
    if len(zs) == 0:
        return None
    dir_scores = {}
    for p in ["d1", "d2", "d3", "d4", "d5", "d6"]:
        dir_cols = [c for c in zs.columns if c.startswith(p)]
        if dir_cols:
            dir_scores[p] = zs[dir_cols].mean(axis=1)
    dir_df = pd.DataFrame(dir_scores)
    composite = dir_df.mean(axis=1)
    composite = (composite - composite.mean()) / composite.std()
    return pd.DataFrame({"composite": composite, **{f"dir_{p}": dir_df[p] for p in dir_scores}})
def get_forward_returns(price_df, rdate, fwd_date):
    entry = price_df[price_df["trade_date"] == rdate].set_index("stock_code")["close"]
    if fwd_date is None:
        return {}
    fwd = price_df[price_df["trade_date"] == fwd_date].set_index("stock_code")["close"]
    result = {}
    for sc in entry.index:
        if sc in fwd.index and entry[sc] > 0:
            result[sc] = fwd[sc] / entry[sc] - 1
    return result
def run_weekly_backtest(factor_df, price_df):
    all_dates = sorted(factor_df.index.get_level_values("trade_date").unique())
    week_map = {}
    for d in all_dates:
        wk = d.isocalendar().week
        yr = d.isocalendar().year
        key = (yr, wk)
        if key not in week_map or d.weekday() in [3, 4]:
            week_map[key] = d
        elif d.weekday() not in [5, 6] and d > week_map[key]:
            week_map[key] = d
    rebalance_dates = sorted(week_map.values())
    rebalance_dates = [d for d in rebalance_dates if d >= pd.Timestamp("2026-03-20")]
    if len(rebalance_dates) > 1 and rebalance_dates[-1] == all_dates[-1]:
        rebalance_dates = rebalance_dates[:-1]
    print(f"  Rebalance dates: {len(rebalance_dates)} weeks")
    weekly_results = []
    cum_ret = 1.0
    for i, rdate in enumerate(rebalance_dates):
        if i + 1 < len(rebalance_dates):
            fwd_date = rebalance_dates[i + 1]
        else:
            dates_after = [d for d in all_dates if d > rdate]
            fwd_date = dates_after[min(4, len(dates_after)-1)] if len(dates_after) >= 5 else None
        result = compute_composite(factor_df, rdate)
        if result is None:
            continue
        top10 = result.nlargest(N_PICKS, "composite")
        fwd_ret = get_forward_returns(price_df, rdate, fwd_date)
        port_ret = np.mean(list(fwd_ret.values())) if fwd_ret else np.nan
        if not np.isnan(port_ret):
            cum_ret *= (1 + port_ret)
        win_rate = sum(1 for r in fwd_ret.values() if r > 0) / len(fwd_ret) if fwd_ret else np.nan
        dir_avg = {p: top10.get(f"dir_{p}", pd.Series([0])).mean() for p in ["d1","d2","d3","d4","d5","d6"]}
        weekly_results.append({
            "week": i + 1, "rebalance_date": rdate.date(),
            "fwd_date": fwd_date.date() if fwd_date is not None else None,
            "port_ret": port_ret, "win_rate": win_rate, "cum_ret": cum_ret,
            **{f"dir_{p}": dir_avg[p] for p in ["d1","d2","d3","d4","d5","d6"]},
            "top5": ", ".join(top10.index[:5].tolist()),
        })
    return pd.DataFrame(weekly_results)
def make_jun22_picks(factor_df, price_df, pick_date=pd.Timestamp("2026-06-22")):
    result = compute_composite(factor_df, pick_date)
    if result is None:
        return None
    top20 = result.nlargest(20, "composite")
    entry_prices = price_df[price_df["trade_date"] == pick_date].set_index("stock_code")["close"]
    pe_vals = price_df[price_df["trade_date"] == pick_date].set_index("stock_code").get("pe_ttm", pd.Series(dtype=float))
    pb_vals = price_df[price_df["trade_date"] == pick_date].set_index("stock_code").get("pb", pd.Series(dtype=float))
    tr_vals = price_df[price_df["trade_date"] == pick_date].set_index("stock_code").get("turnover_rate_f", pd.Series(dtype=float))
    picks = []
    for sc in top20.index:
        picks.append({
            "rank": len(picks) + 1,
            "stock_code": sc,
            "composite": top20.loc[sc, "composite"],
            "dir_d1": top20.loc[sc, "dir_d1"],
            "dir_d2": top20.loc[sc, "dir_d2"],
            "dir_d3": top20.loc[sc, "dir_d3"],
            "dir_d4": top20.loc[sc, "dir_d4"],
            "dir_d5": top20.loc[sc, "dir_d5"],
            "dir_d6": top20.loc[sc, "dir_d6"],
            "price": entry_prices.get(sc, None),
            "pe_ttm": pe_vals.get(sc, None),
            "pb": pb_vals.get(sc, None),
            "turnover_rate_f": tr_vals.get(sc, None),
        })
    return pd.DataFrame(picks)
def main():
    global t0
    t0 = time.time()
    print("=" * 90)
    print("V20+ 增强因子 — 六大方向 × 换手率+估值")
    print("=" * 90)
    print("\n[1/4] Loading data (price + tushare daily_basic)...")
    price_df = load_data("2025-12-01", "2026-06-22")
    print(f"  Data: {len(price_df):,} rows, {price_df['stock_code'].nunique()} stocks")
    print(f"  pe_ttm={'pe_ttm' in price_df.columns}, pb={'pb' in price_df.columns}, turnover_rate_f={'turnover_rate_f' in price_df.columns}")
    print(f"\n[2/4] Computing {len(FACTORS)} factor values...")
    factor_df = compute_factor_values(price_df, use_cache=True)
    print(f"  Factors: {len(factor_df.columns)}/{len(FACTORS)}")
    print("\n[3/4] Running weekly backtest (last 3 months)...")
    weekly = run_weekly_backtest(factor_df, price_df)
    print("\n" + "=" * 90)
    print("周度回测汇总")
    print("=" * 90)
    valid = weekly.dropna(subset=["port_ret"])
    if len(valid) > 0:
        avg_ret = valid["port_ret"].mean()
        avg_win = valid["win_rate"].mean()
        total_ret = valid["cum_ret"].iloc[-1] - 1
        sharpe = avg_ret / valid["port_ret"].std() * np.sqrt(52) if valid["port_ret"].std() > 0 else 0
        print(f"  持有期 1周: 平均周收益 {avg_ret*100:+.2f}%, 胜率 {avg_win*100:.1f}%, 累计 {total_ret*100:+.2f}%, 夏普 {sharpe:.2f}")
        print(f"  正周数: {(valid['port_ret'] > 0).sum()}/{len(valid)}")
    print("\n方向表现分析:")
    for p in ["d1","d2","d3","d4","d5","d6"]:
        col = f"dir_{p}"
        vals = weekly[col].dropna()
        print(f"  {LABELS_D[p]}: 平均 {vals.mean():+.3f}, 正周 {(vals>0).mean():.1%}")
    print("\n每周选股时间线:")
    for _, r in weekly.iterrows():
        ret_s = f"{r['port_ret']*100:+6.2f}%" if not np.isnan(r['port_ret']) else "  N/A  "
        print(f"  W{r['week']:2d} {r['rebalance_date']}->{r['fwd_date']}: ret={ret_s} cum={r['cum_ret']-1:+6.2%} | {r['top5'][:60]}")
    print("\n" + "=" * 90)
    print("[4/4] 2026-06-22 选股清单 (Top 20)")
    print("=" * 90)
    picks = make_jun22_picks(factor_df, price_df, pd.Timestamp("2026-06-22"))
    if picks is not None:
        for _, r in picks.iterrows():
            price_s = f"¥{r['price']:.2f}" if pd.notna(r['price']) else "N/A"
            print(f"  #{r['rank']:2d} {r['stock_code']:<14s} {price_s:>8s} | "
                  f"Z={r['composite']:+.2f} | D1:{r['dir_d1']:+.2f} D2:{r['dir_d2']:+.2f} "
                  f"D3:{r['dir_d3']:+.2f} D4:{r['dir_d4']:+.2f} D5:{r['dir_d5']:+.2f} D6:{r['dir_d6']:+.2f}")
            extra = " | ".join(filter(None, [
                f"PE={r['pe_ttm']:.1f}" if pd.notna(r['pe_ttm']) else "",
                f"PB={r['pb']:.2f}" if pd.notna(r['pb']) else "",
                f"TR={r['turnover_rate_f']:.1f}%" if pd.notna(r['turnover_rate_f']) else "",
            ]))
            if extra:
                print(f"     {extra}")
    print(f"\n完成. 总耗时 {time.time()-t0:.1f}s")
    return weekly, picks
if __name__ == "__main__":
    weekly, picks = main()
