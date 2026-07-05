#!/usr/bin/env python3
"""完整回测引擎 — 滚动IC加权因子融合

核心流程:
  1. 在每个持有期开始日计算各因子的历史滚动IC
  2. 用IC确定因子权重
  3. 加权复合得分选股 (Top-N)
  4. 持有并跟踪每日收益 (含日度NAV)
  5. 基准对比 + 逐年分解

评估指标:
  - 年化收益 (策略 + 基准 + 超额)
  - Sharpe比率 (策略 + 基准 + 超额)
  - 最大回撤 + Calmar比率
  - 胜率 (日度 + 持有期)
  - 逐年表现
  - 因子权重演化
  - IC统计
"""
import numpy as np
import pandas as pd
import json, os, time, warnings
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import config
from factor_engine import compute_all_factors, cs_zscore
from ic_engine import (
    compute_daily_rank_ic,
    compute_rolling_ic,
    compute_weights_history,
    compute_composite_score,
    ic_summary_stats,
)

warnings.filterwarnings("ignore")


def load_data(
    universe: str = "csi500",
    start_date: str = "2020-01-01",
    end_date: str = "2026-06-22",
    load_moneyflow: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """加载价格数据 + 资金流数据 + 基准收益"""
    print("=" * 60)
    print(f"[Data] Loading {universe}: {start_date} ~ {end_date}")
    print("=" * 60)

    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=config.DATA_DIR)

    t0 = time.time()
    price_df = dp.load_price_data(
        universe=universe, start_date=start_date, end_date=end_date
    )
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])
    price_df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    print(f"  Price: {len(price_df):,} rows, {price_df['stock_code'].nunique()} stocks, "
          f"{price_df['trade_date'].nunique()} days ({time.time()-t0:.1f}s)")

    # 资金流数据
    moneyflow_df = pd.DataFrame()
    if load_moneyflow:
        t0 = time.time()
        import glob
        mf_dir = os.path.join(config.DATA_DIR, "tushare", "moneyflow")
        if os.path.isdir(mf_dir):
            parts = []
            codes = price_df["stock_code"].unique()
            for code in codes:
                fname = code.replace(".", "_") + ".parquet"
                fpath = os.path.join(mf_dir, fname)
                if os.path.exists(fpath):
                    try:
                        parts.append(pd.read_parquet(fpath))
                    except Exception:
                        pass
            if parts:
                moneyflow_df = pd.concat(parts, ignore_index=True)
                moneyflow_df["trade_date"] = pd.to_datetime(moneyflow_df["trade_date"])
                moneyflow_df = moneyflow_df.sort_values(["stock_code", "trade_date"])
                print(f"  MoneyFlow: {len(moneyflow_df):,} rows, "
                      f"{moneyflow_df['stock_code'].nunique()} stocks ({time.time()-t0:.1f}s)")
                print(f"    date range: {moneyflow_df['trade_date'].min()} ~ {moneyflow_df['trade_date'].max()}")
            else:
                print("  MoneyFlow: 0 files loaded")
        else:
            print(f"  MoneyFlow dir not found: {mf_dir}")

    # 基准
    bench_map = {"csi500": "zz500", "hs300": "hs300", "csi1000": "zz1000"}
    bench_name = bench_map.get(universe, "zz500")
    bench_path = os.path.join(config.DATA_DIR, "benchmark", f"benchmark_{bench_name}.parquet")
    if os.path.exists(bench_path):
        bench = pd.read_parquet(bench_path)
        bench.columns = ["trade_date", "close", "daily_return"]
        bench["trade_date"] = pd.to_datetime(bench["trade_date"])
        bench = bench.set_index("trade_date")["daily_return"]
        print(f"  Benchmark: {len(bench)} days")
    else:
        print(f"  WARNING: Benchmark not found at {bench_path}")
        bench = pd.Series(dtype=float)

    return price_df, moneyflow_df, bench


def compute_forward_returns(df: pd.DataFrame, horizons: List[int] = [5, 10, 20]) -> pd.DataFrame:
    """计算未来N日收益"""
    result = df.copy()
    for h in horizons:
        fwd = result.groupby("stock_code")["pct_change"].transform(
            lambda x: x.shift(-h) / 100.0
        )
        result[f"fwd_ret_{h}"] = fwd
    return result


def run_backtest(
    df: pd.DataFrame,
    bench: pd.Series,
    factor_keys: List[str],
    factor_raw_cols: List[str],
    factor_z_cols: List[str],
    holding_period: int = 5,
    top_n: int = 50,
    ic_window: int = 60,
    ic_min_periods: int = 20,
    ic_method: str = "rolling",
    weight_method: str = "positive",
    smooth_alpha: float = 0.70,
    smooth_enabled: bool = True,
    cost: float = 0.0015,
    start_test: str = "2024-01-01",
    vol_filter: bool = True,
    nav_ma_filter: bool = True,
) -> Dict:
    """完整滚动IC加权回测

    Parameters
    ----------
    df : pd.DataFrame
        含因子值和前向收益的数据
    bench : pd.Series
        基准日收益序列
    factor_keys : list
        因子键列表 (如 ["F7_52w_high", ...])
    factor_raw_cols : list
        因子raw列名 (如 ["f7_raw", "f15_raw", ...])
    factor_z_cols : list
        因子zscore列名 (如 ["f7_zscore", "f15_zscore", ...])

    Returns
    -------
    dict : 包含回测结果的字典
    """
    print(f"\n{'=' * 60}")
    print(f"[Backtest] 滚动IC加权融合 | {', '.join(config.active_factor_names())}")
    print(f"           Top{top_n} | Holding={holding_period}d | Cost={cost*100:.1f}%")
    print(f"           IC={ic_method}({ic_window}) | Weight={weight_method} | Smooth={smooth_alpha}")
    print(f"{'=' * 60}")

    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    all_dates = sorted(df["trade_date"].unique())

    # 过滤测试期
    test_start_ts = pd.Timestamp(start_test)
    test_dates = [d for d in all_dates if d >= test_start_ts]
    print(f"  All: {len(all_dates)} days | Test: {len(test_dates)} days ({test_dates[0]}~{test_dates[-1]})")

    fwd_ret_col = f"fwd_ret_{config.FWD_HORIZON}"
    if fwd_ret_col not in df.columns:
        df = compute_forward_returns(df)

    # ── IC计算 ──
    t0 = time.time()
    daily_ic = compute_daily_rank_ic(
        df, factor_raw_cols, forward_ret_col=fwd_ret_col, min_stocks=30
    )
    rolling_ic = compute_rolling_ic(
        daily_ic, window=ic_window, min_periods=ic_min_periods,
        method=ic_method, halflife=config.IC_HALFLIFE
    )
    print(f"  IC: {len(daily_ic)} days IC → {len(rolling_ic)} days rolling ({time.time()-t0:.1f}s)")

    # IC统计
    ic_stats = ic_summary_stats(daily_ic)
    print("  IC Summary:")
    for _, row in ic_stats.iterrows():
        print(f"    {row['factor']:<12s} mean_IC={row['mean_ic']:+.4f}  IR={row['ir']:.3f}  "
              f"pos%={row['positive_pct']:.0f}%  latest60d={row['latest_60d']:+.4f}")

    # ── 调仓日 ──
    t0 = time.time()
    rebalance_dates = test_dates[::holding_period]
    weights_history = compute_weights_history(
        rolling_ic, rebalance_dates,
        method=weight_method,
        smooth_alpha=smooth_alpha,
        smooth_enabled=smooth_enabled,
        min_weight=config.MIN_WEIGHT,
        factor_cols=[config.FACTOR_DEFS[k]["name"].lower() for k in factor_keys],
    )
    print(f"  Weights: {len(weights_history)} rebalance dates ({time.time()-t0:.1f}s)")

    # ── 波动率风控 ──
    vol_filter_dict = {}
    if vol_filter:
        dr_list = []
        for d in test_dates:
            sub = df[df["trade_date"] == d]
            dr_list.append(sub["pct_change"].dropna().mean() / 100.0 if len(sub) > 0 else 0.0)
        rs = pd.Series(dr_list, index=test_dates)
        vol_annual = rs.rolling(config.VOL_WINDOW).std().mul(np.sqrt(252))
        vol_percentile = vol_annual.expanding().rank(pct=True)
        for d in test_dates:
            x = vol_percentile.get(pd.Timestamp(d))
            vol_filter_dict[d] = config.VOL_REDUCE if (
                x is not None and not pd.isna(x) and x > config.VOL_PCTILE
            ) else 1.0
        nr = sum(1 for v in vol_filter_dict.values() if v < 1.0)
        print(f"  Vol Filter: {nr}/{len(vol_filter_dict)} days reduced ({nr/len(vol_filter_dict)*100:.1f}%)")

    # ── 回测主循环 ──
    daily_strat_rets = []
    daily_bm_rets = []
    nav_records = []
    trade_records = []
    weight_series = []
    hist_daily_rets = []

    cs_nav = 1.0  # 策略NAV
    cb_nav = 1.0  # 基准NAV
    strat_start_date = None

    # 预加载每日数据
    all_day_data = {}
    for d in all_dates:
        sub = df[df["trade_date"] == d].dropna(subset=factor_raw_cols)
        all_day_data[d] = sub

    for i in range(len(rebalance_dates) - 1):
        entry_date = rebalance_dates[i]
        exit_date = rebalance_dates[i + 1]

        if entry_date not in weights_history:
            continue

        weights = weights_history[entry_date]
        factor_names = list(weights.keys())

        # 获取当日数据选股
        day_data = all_day_data.get(entry_date)
        if day_data is None or len(day_data) < top_n:
            continue

        # 仓位管理
        pos_mult = vol_filter_dict.get(entry_date, 1.0)

        # NAV MA 风控
        if nav_ma_filter and len(hist_daily_rets) >= config.NAV_MA_WINDOW:
            nav_window = np.cumprod(1 + np.array(hist_daily_rets[-config.NAV_MA_WINDOW:]))
            nav_ma = np.mean(nav_window)
            if nav_window[-1] < nav_ma:
                pos_mult *= config.NAV_REDUCE

        pos = max(3, int(top_n * pos_mult))

        # 复合得分选股
        dd = day_data.copy()
        composite_scores = compute_composite_score(
            dd, [f"{n}_zscore" for n in factor_names], 
            np.array([weights.get(n, 0) for n in factor_names])
        )
        dd["composite"] = composite_scores

        # 前pos名
        selected = dd.nlargest(pos, "composite")
        codes = selected["stock_code"].tolist()

        if strat_start_date is None:
            strat_start_date = entry_date

        # 持有期逐日收益
        holding_days = [d for d in all_dates if entry_date < d <= exit_date]
        for hd in holding_days:
            hdd = all_day_data.get(hd)
            if hdd is None:
                daily_strat_rets.append(0.0)
                daily_bm_rets.append(0.0)
                continue

            # 策略日收益
            stock_rets = []
            for sc in codes:
                match = hdd[hdd["stock_code"] == sc]
                if len(match) > 0 and np.isfinite(match["pct_change"].iloc[0]):
                    stock_rets.append(match["pct_change"].iloc[0] / 100.0)
            if stock_rets:
                # 成本按持有期分摊
                dr_ret = np.mean(stock_rets) - cost / holding_period
            else:
                dr_ret = 0.0

            daily_strat_rets.append(dr_ret)
            hist_daily_rets.append(dr_ret)
            cs_nav *= (1 + dr_ret)

            # 基准日收益
            bm_ret = hdd["pct_change"].dropna() / 100.0
            bm_ret = bm_ret[np.isfinite(bm_ret)].mean() if len(bm_ret) > 0 else 0.0
            daily_bm_rets.append(bm_ret)
            cb_nav *= (1 + bm_ret)

            nav_records.append((hd, cs_nav, cb_nav, pos_mult))

        # 记录本次交易
        pr = []
        for sc in codes:
            row = dd[dd["stock_code"] == sc]
            if len(row) == 0:
                continue
            ec = row["close"].iloc[0]
            if np.isnan(ec) or ec == 0:
                continue
            ex = df[(df["stock_code"] == sc) & (df["trade_date"] == exit_date)]
            if len(ex) == 0:
                continue
            r_ = ex["close"].iloc[0] / ec - 1
            if np.isfinite(r_):
                pr.append(r_ - cost * 2)

        if pr:
            trade_records.append({
                "entry": str(entry_date)[:10],
                "exit": str(exit_date)[:10],
                "n": len(codes),
                "pos_pct": round(pos_mult, 2),
                "avg_ret": round(float(np.mean(pr)), 4),
                "best": round(float(max(pr)), 4),
                "worst": round(float(min(pr)), 4),
                "win": 1 if np.mean(pr) > 0 else 0,
            })

        # 保存权重历史
        w_entry = {"date": str(entry_date)[:10]}
        w_entry.update(weights)
        weight_series.append(w_entry)

    # ── 保存NAV ──
    nav_df = pd.DataFrame(nav_records, columns=["date", "strat_nav", "bm_nav", "pos"])
    nav_path = os.path.join(config.OUTPUT_DIR, "nav.csv")
    nav_df.to_csv(nav_path, index=False)
    print(f"  NAV: {len(nav_records)} days → {nav_path}")

    # ── 计算业绩指标 ──
    dr_arr = np.array(daily_strat_rets)
    bm_arr = np.array(daily_bm_rets[:len(dr_arr)])
    n_days = len(dr_arr)

    # 年化收益
    n_years = n_days / 252
    ann_ret = float((cs_nav ** (1 / max(n_years, 0.1)) - 1)) if cs_nav > 0 else 0
    bm_ann_ret = float((cb_nav ** (1 / max(n_years, 0.1)) - 1)) if cb_nav > 0 else 0

    # Sharpe
    sp = float(np.mean(dr_arr) / max(np.std(dr_arr), 1e-10) * np.sqrt(252)) if n_days > 1 else 0
    bm_sp = float(np.mean(bm_arr) / max(np.std(bm_arr), 1e-10) * np.sqrt(252)) if n_days > 1 else 0

    # 最大回撤
    cum = np.cumprod(1 + dr_arr)
    peak = np.maximum.accumulate(cum)
    dd = cum / peak - 1
    mdd = float(np.min(dd))
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0.0

    # 胜率
    win_rate = float(np.mean(dr_arr > 0)) * 100
    vol_ann = float(np.std(dr_arr) * np.sqrt(252)) * 100

    # 超额
    if len(bm_arr) == len(dr_arr):
        ex_arr = dr_arr - bm_arr
    else:
        ex_arr = dr_arr
    ex_ann = float(np.mean(ex_arr) * 252) * 100
    ex_sp = float(np.mean(ex_arr) / max(np.std(ex_arr), 1e-10) * np.sqrt(252)) if n_days > 1 else 0

    # 逐年表现
    # 用实际交易日期确定年份
    nav_dates = [r[0] for r in nav_records]
    yearly = {}
    if len(nav_dates) == len(dr_arr):
        date_index = pd.DatetimeIndex(nav_dates)
        for yr in sorted(set(date_index.year)):
            mask = date_index.year == yr
            if mask.sum() == 0:
                continue
            yret = dr_arr[mask]
            ybm = bm_arr[mask]
            ya = float(np.mean(yret) * 252) * 100
            ys = float(np.mean(yret) / max(np.std(yret), 1e-10) * np.sqrt(252)) if np.std(yret) > 0 else 0
            # NAV return for the year
            if mask.sum() > 0:
                first_idx = np.where(mask)[0][0]
                last_idx = np.where(mask)[0][-1]
                if first_idx < len(cum) and last_idx < len(cum):
                    y_nav_ret = (cum[last_idx] / (cum[first_idx - 1] if first_idx > 0 else 1) - 1) * 100
                else:
                    y_nav_ret = 0
            yearly[str(yr)] = {
                "ann_ret_pct": round(ya, 2),
                "sharpe": round(ys, 3),
                "nav_return_pct": round(y_nav_ret, 2),
                "n_trading_days": int(mask.sum()),
            }

    # 持有期胜率
    period_win_rate = 0.0
    if trade_records:
        period_win_rate = np.mean([t["win"] for t in trade_records]) * 100

    # 权重统计
    avg_weights = {}
    if weight_series:
        for name in factor_names:
            vals = [w[name] for w in weight_series if name in w]
            if vals:
                avg_weights[name] = round(float(np.mean(vals)), 4)

    total_ret = float((cum[-1] - 1) * 100) if len(cum) > 0 else 0

    # 构建结果
    results = {
        "strategy": "Rolling IC Fusion (F7+F15+F3+F4+F10)",
        "factors": config.active_factor_names(),
        "period": f"{n_days} trading days",
        "start_date": str(nav_dates[0])[:10] if nav_dates else "",
        "end_date": str(nav_dates[-1])[:10] if nav_dates else "",
        "ann_return_pct": round(ann_ret * 100, 2),
        "benchmark_ann_return_pct": round(bm_ann_ret * 100, 2),
        "excess_ann_return_pct": round(ex_ann, 2),
        "sharpe": round(sp, 3),
        "benchmark_sharpe": round(bm_sp, 3),
        "excess_sharpe": round(ex_sp, 3),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "win_rate_pct": round(win_rate, 1),
        "period_win_rate_pct": round(period_win_rate, 1),
        "volatility_pct": round(vol_ann, 2),
        "total_return_pct": round(total_ret, 2),
        "final_nav": round(float(cs_nav), 4),
        "final_bm_nav": round(float(cb_nav), 4),
        "yearly": yearly,
        "avg_factor_weights": avg_weights,
        "n_periods": len(trade_records),
        "n_trades": len(trade_records),
        "ic_summary": ic_stats.to_dict("records"),
        "params": {
            "ic_window": ic_window,
            "ic_method": ic_method,
            "weight_method": weight_method,
            "smooth_alpha": smooth_alpha,
            "holding": holding_period,
            "top_n": top_n,
            "cost": cost,
            "start_test": start_test,
        },
    }

    # 保存trade记录
    trade_path = os.path.join(config.OUTPUT_DIR, "detailed_periods.json")
    with open(trade_path, "w") as f:
        json.dump(trade_records, f, indent=2, default=str)

    # 保存权重演化
    weight_path = os.path.join(config.OUTPUT_DIR, "weight_evolution.json")
    with open(weight_path, "w") as f:
        json.dump(weight_series, f, indent=2, default=str)

    return results


def print_results(results: Dict):
    """打印回测结果"""
    print(f"\n{'=' * 60}")
    print(f"  {results.get('strategy', 'N/A')}")
    print(f"{'=' * 60}")
    print(f"  回测期:       {results.get('start_date', '')} ~ {results.get('end_date', '')}")
    print(f"  {results.get('period', 'N/A')}")
    print(f"  ")
    print(f"  年化收益:     {results.get('ann_return_pct', 0):.2f}%")
    print(f"  基准收益:     {results.get('benchmark_ann_return_pct', 0):.2f}%")
    print(f"  超额收益:     {results.get('excess_ann_return_pct', 0):.2f}%")
    print(f"  ")
    print(f"  Sharpe:       {results.get('sharpe', 0):.3f}")
    print(f"  基准Sharpe:   {results.get('benchmark_sharpe', 0):.3f}")
    print(f"  超额Sharpe:   {results.get('excess_sharpe', 0):.3f}")
    print(f"  ")
    print(f"  最大回撤:     {results.get('max_drawdown_pct', 0):.2f}%")
    print(f"  Calmar:       {results.get('calmar', 0):.3f}")
    print(f"  波动率:       {results.get('volatility_pct', 0):.2f}%")
    print(f"  日胜率:       {results.get('win_rate_pct', 0):.1f}%")
    print(f"  持有期胜率:   {results.get('period_win_rate_pct', 0):.1f}%")
    print(f"  总收益:       {results.get('total_return_pct', 0):.2f}% (NAV={results.get('final_nav', 0):.4f})")
    print(f"  基准总收益:   {results.get('total_return_pct', 0):.2f}% (BM_NAV={results.get('final_bm_nav', 0):.4f})")

    yearly = results.get("yearly", {})
    if yearly:
        print(f"\n  --- 逐年表现 ---")
        print(f"  {'年份':<6s} {'年化%':>8s} {'Sharpe':>8s} {'NAV%':>8s} {'天数':>6s}")
        for yr in sorted(yearly.keys()):
            yd = yearly[yr]
            print(f"  {yr:<6s} {yd['ann_ret_pct']:>+7.2f}% {yd['sharpe']:>+7.3f} "
                  f"{yd.get('nav_return_pct', 0):>+7.2f}% {yd['n_trading_days']:>6d}")

    aw = results.get("avg_factor_weights", {})
    if aw:
        print(f"\n  --- 平均因子权重 ---")
        for name, w in sorted(aw.items(), key=lambda x: -x[1]):
            print(f"    {name:<12s} {w:.4f}")

    ic_s = results.get("ic_summary", [])
    if ic_s:
        print(f"\n  --- 因子IC统计 ---")
        print(f"  {'因子':<10s} {'均值IC':>8s} {'IR':>8s} {'正IC%':>8s} {'最新60d':>10s}")
        for r in ic_s:
            print(f"  {r['factor']:<10s} {r['mean_ic']:>+8.4f} {r['ir']:>8.3f} "
                  f"{r['positive_pct']:>7.0f}% {r.get('latest_60d', 0):>+10.4f}")

    print(f"\n{'=' * 60}")


def save_results(results: Dict):
    """保存结果到JSON"""
    path = os.path.join(config.OUTPUT_DIR, "metrics.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"[Save] → {path}")
    return path
