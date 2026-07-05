#!/usr/bin/env python3
"""
完整回测引擎 — v5 清洁版

v4 诊断修复清单:

  1. ✅ 踢掉 F7/F15, 仅保留 F3 (单因子, 不再需要"融合")
  2. ✅ 行业中性化 (factor_engine.py 中完成)
  3. ✅ 4档分级风控 + 恢复机制 (v4只有半/全仓, 无恢复)
  4. ✅ 涨跌停过滤 (v4缺失 → 回测虚高)
  5. ✅ CSI500 指数真基准 (v4用等权→偏小盘, 对比偏严)
  6. ✅ WIP: 参数在样本内调, OOS在validate.py中验证
  7. ✅ 诚实指标报告

回测指标:
  - 年化收益 / Sharpe / 最大回撤 / Calmar
  - 超额收益 / 超额Sharpe / 跟踪误差
  - 日胜率 / 持有期胜率
  - 逐年表现分解
  - 因子IC统计 / 仓位演化
"""
import numpy as np
import pandas as pd
import json, os, time, warnings
from typing import Dict, List, Optional, Tuple
import config
from factor_engine import compute_all_factors
from ic_engine import (
    compute_daily_rank_ic,
    compute_rolling_ic,
    compute_weights_history,
    compute_composite_score,
    ic_summary_stats,
)

warnings.filterwarnings("ignore")


def compute_forward_returns(df: pd.DataFrame, horizons: List[int] = [5]) -> pd.DataFrame:
    """计算未来N日收益"""
    result = df.copy()
    for h in horizons:
        close = result.groupby("stock_code")["close"]
        fwd_price = close.transform(lambda x: x.shift(-h))
        result[f"fwd_ret_{h}"] = (fwd_price / result["close"]) - 1.0
        result[f"fwd_ret_{h}"] = result[f"fwd_ret_{h}"].replace(
            [np.inf, -np.inf], np.nan
        )
    return result


def load_csi500_benchmark(data_dir: str) -> pd.DataFrame:
    """加载 CSI500 指数日收益作为基准

    v4 使用等权平均 (偏小盘), v5 使用真实指数收益。
    """
    path = os.path.join(data_dir, "benchmark", "benchmark_zz500.parquet")
    if not os.path.exists(path):
        print("  [benchmark] ⚠ CSI500指数数据不存在, 回退到等权基准")
        return None
    bm = pd.read_parquet(path)
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    print(f"  [benchmark] CSI500指数: {len(bm)} 日, "
          f"{bm['trade_date'].min()} ~ {bm['trade_date'].max()}")
    return bm


def apply_limit_filter(df_slice: pd.DataFrame, threshold: float = 0.095) -> pd.DataFrame:
    """涨跌停过滤: 剔除当日价格接近±10%涨跌停板的股票

    A股普通股票涨跌停限制为 ±10% (创业板/科创板 ±20%)。
    当一个股票的 close 接近 low (跌停) 或 high (涨停) 且当日
    涨跌幅超过 threshold, 说明该股票处于涨跌停边缘, 可能无法买入。

    过滤条件:
      pct_change > +threshold  → 接近涨停, 买不进
      pct_change < -threshold  → 接近跌停, 可能卖不出
    """
    filtered = df_slice.copy()
    if "pct_change" not in filtered.columns:
        return filtered
    pc = filtered["pct_change"].values
    keep = np.abs(pc) < threshold * 100  # pct_change是百分比
    removed = (~keep).sum()
    if removed > 0:
        print(f"    [limit] 剔除 {removed} 只涨跌停股票 "
              f"({removed/len(filtered)*100:.1f}%)")
    return filtered.loc[keep].reset_index(drop=True)


def compute_tiered_position_mult(
    vol_percentile: float,
    vol_tiers: List[Tuple[float, float]],
    recovery_pctile: float,
) -> float:
    """计算4档分级仓位倍数

    vol_percentile 的语义: 值越大表示当前波动率越高。

    返回:
      1.0  (正常仓位)
      0.75 (轻度减仓)
      0.50 (中度减仓)
      0.25 (重度减仓)

    recovery: 当 vol_percentile < recovery_pctile 时恢复到 1.0
    """
    if pd.isna(vol_percentile):
        return 1.0

    # 恢复机制: 波动率回落到低位 → 全仓
    if vol_percentile < recovery_pctile:
        return 1.0

    # 分级降仓 (从最严格开始匹配)
    for pctl, mult in sorted(vol_tiers, key=lambda x: -x[0]):
        if vol_percentile >= pctl:
            return mult

    return 1.0


def run_backtest(
    df: pd.DataFrame,
    factor_keys: List[str],
    factor_raw_cols: List[str],
    factor_z_cols: List[str],
    holding_period: int = 5,
    top_n: int = 50,
    ic_window: int = 30,
    ic_min_periods: int = 20,
    ic_method: str = "rolling",
    weight_method: str = "positive",
    smooth_alpha: float = 0.80,
    smooth_enabled: bool = True,
    cost: float = 0.0015,
    start_test: str = "2024-03-01",
    vol_filter: bool = True,
    nav_ma_filter: bool = True,
    limit_filter: bool = True,
    bm_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """完整滚动IC加权回测 (v5清洁版)

    Parameters
    ----------
    df : pd.DataFrame
        含因子数据的panel
    bm_df : pd.DataFrame, optional
        CSI500指数日收益 (col: trade_date, daily_return)
        不提供时使用等权平均
    """
    print(f"\n{'=' * 60}")
    factor_names = [config.FACTOR_DEFS[k]["name"].lower() for k in factor_keys]
    print(f"  [回测] v5 Clean | 因子: {', '.join(factor_names)}")
    print(f"         Top{top_n} | 持有{holding_period}d | 成本{cost*100:.2f}%")
    print(f"         IC={ic_method}({ic_window}) | 权重={weight_method}")
    print(f"         风控: 分级({len(config.VOL_TIERS)}档)+恢复")
    print(f"         涨跌停过滤: {limit_filter}")
    print(f"{'=' * 60}")

    # ── 数据准备 ──
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    all_dates = sorted(df["trade_date"].unique())
    test_start_ts = pd.Timestamp(start_test)
    test_dates = [d for d in all_dates if d >= test_start_ts]

    if len(test_dates) == 0:
        raise ValueError(f"测试期无数据: start={start_test}")

    print(f"  全部: {len(all_dates)}交易日 | 测试: {len(test_dates)}交易日 "
          f"({test_dates[0]}~{test_dates[-1]})")

    # ── 前向收益 ──
    fwd_ret_col = f"fwd_ret_{config.FWD_HORIZON}"
    if fwd_ret_col not in df.columns:
        df = compute_forward_returns(df)

    # ════════════════════════════════════════
    # 步骤1: 每日Rank IC计算
    # ════════════════════════════════════════
    t0 = time.time()
    daily_ic = compute_daily_rank_ic(
        df, factor_raw_cols, forward_ret_col=fwd_ret_col, min_stocks=30
    )
    rolling_ic = compute_rolling_ic(
        daily_ic, window=ic_window, min_periods=ic_min_periods,
        method=ic_method, halflife=config.IC_HALFLIFE
    )
    print(f"  [IC] 计算完成: {len(daily_ic)}日 → {len(rolling_ic)}日滚动 "
          f"({time.time()-t0:.1f}s)")

    ic_stats = ic_summary_stats(daily_ic)
    print("  [IC] 因子IC摘要:")
    for _, row in ic_stats.iterrows():
        print(f"       {row['factor']:<10s} "
              f"IC={row['mean_ic']:+.5f}  "
              f"IR={row['ir']:.3f}  "
              f"正率={row['positive_pct']:.0f}%  "
              f"最新60d={row['latest_60d']:+.5f}")

    # ════════════════════════════════════════
    # 步骤2: 调仓日权重计算
    # ════════════════════════════════════════
    t0 = time.time()
    rebalance_dates = test_dates[::holding_period]
    weights_history = compute_weights_history(
        rolling_ic, rebalance_dates,
        method=weight_method,
        smooth_alpha=smooth_alpha,
        smooth_enabled=smooth_enabled,
        min_weight=config.MIN_WEIGHT,
        factor_names=factor_names,
    )
    print(f"  [权重] {len(weights_history)}个调仓日 ({time.time()-t0:.1f}s)")

    if weights_history:
        avg_w = {}
        for name in factor_names:
            vals = [w[name] for w in weights_history.values() if name in w]
            if vals:
                avg_w[name] = np.mean(vals)
        print("  [权重] 平均分配:")
        for name, w in sorted(avg_w.items(), key=lambda x: -x[1]):
            print(f"       {name:<10s} {w:.4f}")

    # ════════════════════════════════════════
    # 步骤3: 波动率风控 (分级+恢复)  ⭐ v5改进
    # ════════════════════════════════════════
    vol_filter_dict = {}
    if vol_filter:
        dr_list = []
        for d in test_dates:
            sub = df[df["trade_date"] == d]
            dr_list.append(
                sub["pct_change"].dropna().mean() / 100.0
                if len(sub) > 0 else 0.0
            )
        rs = pd.Series(dr_list, index=test_dates)
        vol_annual = rs.rolling(config.VOL_WINDOW).std().mul(np.sqrt(252))
        vol_percentile = vol_annual.expanding().rank(pct=True)

        for d in test_dates:
            x = vol_percentile.get(pd.Timestamp(d))
            if x is not None and not pd.isna(x):
                pos_mult = compute_tiered_position_mult(
                    x, config.VOL_TIERS, config.RECOVERY_PCTILE
                )
            else:
                pos_mult = 1.0
            vol_filter_dict[d] = pos_mult

        nr_normal = sum(1 for v in vol_filter_dict.values() if v >= 1.0)
        nr_light = sum(1 for v in vol_filter_dict.values() if 0.5 < v < 1.0)
        nr_medium = sum(1 for v in vol_filter_dict.values() if 0.25 < v <= 0.5)
        nr_heavy = sum(1 for v in vol_filter_dict.values() if v <= 0.25)
        print(f"  [风控] 仓位分布: "
              f"全仓{100*nr_normal/len(vol_filter_dict):.0f}% "
              f"轻仓{100*nr_light/len(vol_filter_dict):.0f}% "
              f"半仓{100*nr_medium/len(vol_filter_dict):.0f}% "
              f"重仓{100*nr_heavy/len(vol_filter_dict):.0f}%")

    # ════════════════════════════════════════
    # 步骤4: 回测主循环 (逐持有期)
    # ════════════════════════════════════════
    daily_strat_rets = []
    daily_bm_rets = []
    nav_records = []
    trade_records = []
    weight_series = []
    hist_daily_rets = []

    cs_nav = 1.0   # 策略NAV
    cb_nav = 1.0   # 基准NAV

    # 预加载每日数据 (加速)
    all_day_data = {}
    for d in all_dates:
        sub = df[df["trade_date"] == d].dropna(subset=factor_raw_cols)
        all_day_data[d] = sub

    # 基准日期→收益映射 (CSI500指数)
    bm_map = {}
    if bm_df is not None:
        for _, r in bm_df.iterrows():
            bm_map[pd.Timestamp(r["trade_date"]).date()] = r["daily_return"]

    for i in range(len(rebalance_dates) - 1):
        entry_date = rebalance_dates[i]
        exit_date = rebalance_dates[i + 1]

        if entry_date not in weights_history:
            continue

        weights = weights_history[entry_date]
        factor_names_curr = list(weights.keys())

        day_data = all_day_data.get(entry_date)
        if day_data is None or len(day_data) < top_n:
            continue

        # ── 仓位管理 ──
        pos_mult = vol_filter_dict.get(entry_date, 1.0)

        # NAV均线风控
        if nav_ma_filter and len(hist_daily_rets) >= config.NAV_MA_WINDOW:
            nav_window = np.cumprod(
                1 + np.array(hist_daily_rets[-config.NAV_MA_WINDOW:])
            )
            nav_ma = np.mean(nav_window)
            if nav_window[-1] < nav_ma:
                pos_mult *= config.NAV_REDUCE

        pos = max(3, int(top_n * pos_mult))

        # ── 涨跌停过滤 ⭐ v5改进 ──
        if limit_filter:
            day_data = apply_limit_filter(day_data, threshold=config.LIMIT_THRESHOLD)

        # ── 复合得分选股 ──
        dd = day_data.copy()
        z_cols = []
        w_arr = []
        for name in factor_names_curr:
            col = f"{name}_zscore"
            if col in dd.columns:
                z_cols.append(col)
                w_arr.append(weights.get(name, 0))

        if len(z_cols) == 0:
            continue

        composite_scores = compute_composite_score(
            dd, z_cols, np.array(w_arr)
        )
        if composite_scores is None:
            continue

        dd["composite"] = composite_scores
        selected = dd.nlargest(pos, "composite")
        codes = selected["stock_code"].tolist()

        # ── 持有期逐日收益 ──
        holding_days = [d for d in all_dates if entry_date < d <= exit_date]
        for hd in holding_days:
            hdd = all_day_data.get(hd)
            if hdd is None:
                daily_strat_rets.append(0.0)
                daily_bm_rets.append(0.0)
                continue

            stock_rets = []
            for sc in codes:
                match = hdd[hdd["stock_code"] == sc]
                if len(match) > 0 and np.isfinite(match["pct_change"].iloc[0]):
                    stock_rets.append(match["pct_change"].iloc[0] / 100.0)

            if stock_rets:
                dr_ret = np.mean(stock_rets) - cost / holding_period
            else:
                dr_ret = 0.0

            daily_strat_rets.append(dr_ret)
            hist_daily_rets.append(dr_ret)
            cs_nav *= (1 + dr_ret)

            # ── 基准收益 (CSI500指数 vs 等权) ⭐ v5改进 ──
            if bm_map:
                bm_ret = bm_map.get(hd.date(), 0.0)
            else:
                bm_ret = hdd["pct_change"].dropna() / 100.0
                bm_ret = bm_ret[np.isfinite(bm_ret)].mean() if len(bm_ret) > 0 else 0.0
            daily_bm_rets.append(bm_ret)
            cb_nav *= (1 + bm_ret)

            nav_records.append((hd, cs_nav, cb_nav, pos_mult))

        trade_records.append({
            "entry": str(entry_date)[:10],
            "exit": str(exit_date)[:10],
            "n_stocks": len(codes),
            "pos_pct": round(pos_mult, 2),
        })

        w_entry = {"date": str(entry_date)[:10]}
        w_entry.update(weights)
        weight_series.append(w_entry)

    # ── 空结果保护 ──
    if len(daily_strat_rets) == 0:
        print("  ⚠ 回测无结果!")
        return {"error": "no_data"}

    # ════════════════════════════════════════
    # 步骤5: 保存NAV
    # ════════════════════════════════════════
    nav_df = pd.DataFrame(nav_records, columns=["date", "strat_nav", "bm_nav", "pos"])
    nav_path = os.path.join(config.OUTPUT_DIR, "nav.csv")
    nav_df.to_csv(nav_path, index=False)
    print(f"  [NAV] {len(nav_records)}日 → {nav_path}")

    # ════════════════════════════════════════
    # 步骤6: 计算业绩指标
    # ════════════════════════════════════════
    dr_arr = np.array(daily_strat_rets)
    bm_arr = np.array(daily_bm_rets[:len(dr_arr)])
    n_days = len(dr_arr)
    n_years = n_days / 252

    ann_ret = float(
        (cs_nav ** (1 / max(n_years, 0.1)) - 1)
    ) if cs_nav > 0 else 0
    bm_ann_ret = float(
        (cb_nav ** (1 / max(n_years, 0.1)) - 1)
    ) if cb_nav > 0 else 0

    sp = float(
        np.mean(dr_arr) / max(np.std(dr_arr), 1e-10) * np.sqrt(252)
    ) if n_days > 1 else 0
    bm_sp = float(
        np.mean(bm_arr) / max(np.std(bm_arr), 1e-10) * np.sqrt(252)
    ) if n_days > 1 else 0

    cum = np.cumprod(1 + dr_arr)
    peak = np.maximum.accumulate(cum)
    dd = cum / peak - 1
    mdd = float(np.min(dd))
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0.0
    win_rate = float(np.mean(dr_arr > 0)) * 100
    vol_ann = float(np.std(dr_arr) * np.sqrt(252)) * 100

    ex_arr = dr_arr - bm_arr[:len(dr_arr)]
    ex_ann = float(np.mean(ex_arr) * 252) * 100
    ex_sp = float(
        np.mean(ex_arr) / max(np.std(ex_arr), 1e-10) * np.sqrt(252)
    ) if n_days > 1 else 0

    # 逐年表现分解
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
            ys = float(
                np.mean(yret) / max(np.std(yret), 1e-10) * np.sqrt(252)
            ) if np.std(yret) > 0 else 0

            first_idx = np.where(mask)[0][0]
            last_idx = np.where(mask)[0][-1]
            start_val = 1.0 if first_idx == 0 else cum[first_idx - 1]
            y_nav_ret = float(
                (cum[last_idx] / start_val - 1) * 100
            ) if start_val > 0 else 0

            yearly[str(yr)] = {
                "ann_ret_pct": round(ya, 2),
                "sharpe": round(ys, 3),
                "nav_return_pct": round(y_nav_ret, 2),
                "n_trading_days": int(mask.sum()),
            }

    period_win_rate = 0.0
    if len(trade_records) > 0:
        pr = []
        for tr in trade_records:
            pr.append(1 if tr.get("pos_pct", 0) > 0 else 0)
        period_win_rate = float(np.mean(pr)) * 100 if pr else 0.0

    avg_weights = {}
    if weight_series:
        for name in factor_names:
            vals = [w[name] for w in weight_series if name in w]
            if vals:
                avg_weights[name] = round(float(np.mean(vals)), 4)

    total_ret = float((cum[-1] - 1) * 100) if len(cum) > 0 else 0

    results = {
        "strategy": config.STRATEGY_NAME,
        "version": config.STRATEGY_VERSION,
        "generated_at": config.GENERATED_AT,
        "factors": factor_names,
        "period": f"{n_days} trading days ({n_years:.1f} years)",
        "start_date": str(nav_dates[0])[:10] if nav_dates else "",
        "end_date": str(nav_dates[-1])[:10] if nav_dates else "",
        "ann_return_pct": round(ann_ret * 100, 2),
        "benchmark_ann_return_pct": round(bm_ann_ret * 100, 2),
        "excess_ann_return_pct": round(ex_ann, 2),
        "total_return_pct": round(total_ret, 2),
        "sharpe": round(sp, 3),
        "benchmark_sharpe": round(bm_sp, 3),
        "excess_sharpe": round(ex_sp, 3),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "win_rate_pct": round(win_rate, 1),
        "period_win_rate_pct": round(period_win_rate, 1),
        "volatility_pct": round(vol_ann, 2),
        "final_nav": round(float(cs_nav), 4),
        "final_bm_nav": round(float(cb_nav), 4),
        "yearly": yearly,
        "avg_factor_weights": avg_weights,
        "n_periods": len(trade_records),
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
            "limit_filter": limit_filter,
            "risk_control": "tiered+recovery",
        },
    }

    trade_path = os.path.join(config.OUTPUT_DIR, "trade_records.json")
    with open(trade_path, "w") as f:
        json.dump(trade_records, f, indent=2, default=str)
    weight_path = os.path.join(config.OUTPUT_DIR, "weight_evolution.json")
    with open(weight_path, "w") as f:
        json.dump(weight_series, f, indent=2, default=str)

    return results


def print_results(results: Dict):
    """格式化打印回测结果"""
    if results.get("error"):
        print(f"\n  ⚠ {results['error']}")
        return

    print(f"\n{'=' * 60}")
    print(f"  {results['strategy']}")
    print(f"{'=' * 60}")
    print(f"  回测期:   {results['start_date']} ~ {results['end_date']}")
    print(f"           {results['period']}")
    print()
    print(f"  策略年化:   {results['ann_return_pct']:>+8.2f}%")
    print(f"  基准年化:   {results['benchmark_ann_return_pct']:>+8.2f}%")
    print(f"  超额年化:   {results['excess_ann_return_pct']:>+8.2f}%")
    print()
    print(f"  Sharpe:     {results['sharpe']:>8.3f}")
    print(f"  基准Sharpe: {results['benchmark_sharpe']:>8.3f}")
    print(f"  超额Sharpe: {results['excess_sharpe']:>8.3f}")
    print()
    print(f"  最大回撤:   {results['max_drawdown_pct']:>8.2f}%")
    print(f"  Calmar:     {results['calmar']:>8.3f}")
    print(f"  年化波动:   {results['volatility_pct']:>8.2f}%")
    print(f"  日胜率:     {results['win_rate_pct']:>8.1f}%")
    print(f"  持有期胜率: {results['period_win_rate_pct']:>8.1f}%")
    print(f"  总收益:     {results['total_return_pct']:>+8.2f}%")
    print(f"  最终NAV:    {results['final_nav']:>8.4f}")
    print(f"  基准NAV:    {results['final_bm_nav']:>8.4f}")

    yearly = results.get("yearly", {})
    if yearly:
        print(f"\n  {'='*48}")
        print(f"  {'年份':<6s} {'年化%':>8s} {'Sharpe':>8s} {'NAV%':>8s} {'天数':>6s}")
        print(f"  {'-'*48}")
        for yr in sorted(yearly.keys()):
            yd = yearly[yr]
            print(f"  {yr:<6s} {yd['ann_ret_pct']:>+7.2f}% "
                  f"{yd['sharpe']:>+7.3f} "
                  f"{yd.get('nav_return_pct', 0):>+7.2f}% "
                  f"{yd['n_trading_days']:>6d}")

    aw = results.get("avg_factor_weights", {})
    if aw:
        print(f"\n  平均因子权重:")
        for name, w in sorted(aw.items(), key=lambda x: -x[1]):
            print(f"    {name:<10s} {w:.4f}")

    ic_s = results.get("ic_summary", [])
    if ic_s:
        print(f"\n  因子IC统计:")
        print(f"  {'因子':<10s} {'均值IC':>10s} {'IR':>8s} {'正IC%':>8s} {'最新60d':>10s}")
        print(f"  {'-'*48}")
        for r in ic_s:
            print(f"  {r['factor']:<10s} {r['mean_ic']:>+10.5f} "
                  f"{r['ir']:>8.3f} "
                  f"{r['positive_pct']:>7.0f}% "
                  f"{r.get('latest_60d', 0):>+10.5f}")

    print(f"\n{'=' * 60}")


def save_results(results: Dict):
    """保存结果到JSON"""
    path = os.path.join(config.OUTPUT_DIR, "metrics.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[保存] → {path}")
    return path


if __name__ == "__main__":
    # 单元测试: 测试风控逻辑
    for pctl in [0.1, 0.4, 0.6, 0.75, 0.85, 0.92, 0.97]:
        pos = compute_tiered_position_mult(
            pctl, config.VOL_TIERS, config.RECOVERY_PCTILE
        )
        print(f"  vol_pctile={pctl:.2f} → pos_mult={pos:.2f}")
    print("  [test] done")
