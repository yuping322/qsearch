#!/usr/bin/env python3
"""
完整回测引擎 — S5+v8_best+LHB 三级融合策略

三层独立信号家族 (r<0.20):
  Layer1 S5: F7(52周新高) + F15(资金流强度) + F3(20日低波动)
  Layer2 v8: F1(成交额倒序) + F2(20日动量倒序)
  Layer3 LHB: 龙虎榜净买入强度(事件驱动Alpha)

核心: 6因子→滚动Rank IC加权→positive截断→指数平滑→分散度自适应Top-N→4档风控
"""
import numpy as np
import pandas as pd
import json, os, time, warnings
from typing import Dict, List, Optional, Tuple
import config
from factor_engine import compute_all_factors
from ic_engine import (
    compute_daily_rank_ic, compute_rolling_ic,
    compute_weights_history, compute_composite_score, ic_summary_stats,
)

warnings.filterwarnings("ignore")


def compute_forward_returns(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """计算未来N日收益 (非重叠持有期)"""
    result = df.copy()
    close_grp = result.groupby("stock_code")["close"]
    fwd_price = close_grp.transform(lambda x: x.shift(-horizon))
    result[f"fwd_ret_{horizon}"] = (fwd_price / result["close"]) - 1.0
    result[f"fwd_ret_{horizon}"] = result[f"fwd_ret_{horizon}"].replace(
        [np.inf, -np.inf], np.nan
    )
    return result


def load_benchmark_index(data_dir: str) -> pd.DataFrame:
    """加载 CSI500 指数日收益基准"""
    path = os.path.join(data_dir, "benchmark", "benchmark_zz500.parquet")
    if not os.path.exists(path):
        print("  [基准] ⚠ CSI500指数不存在, 使用等权基准")
        return None
    bm = pd.read_parquet(path)
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    # 识别收益列名
    ret_col = [c for c in ["pct_change", "pct_chg", "daily_return"]
               if c in bm.columns]
    if ret_col:
        bm["daily_return"] = bm[ret_col[0]]
    else:
        print("  [基准] ⚠ 未找到收益列")
        return None
    bm = bm[["trade_date", "daily_return"]].set_index("trade_date")
    return bm


def compute_dispersion_factor(
    df: pd.DataFrame, factor_z_cols: List[str], date: pd.Timestamp
) -> float:
    """计算截面因子分散度 → 自适应选股数

    因子间Spearman相关系数的标准差。
    高std=因子间分歧大→需分散选股(更多股票)
    低std=因子间一致→可集中选股(更少股票)
    排除全零列(LHB稀疏信号)避免NaN
    """
    sub = df[df["trade_date"] == date].dropna(subset=factor_z_cols)
    if len(sub) < 20 or len(factor_z_cols) < 2:
        return 0.5  # 中位数
    # 排除全零列(如LHB稀疏信号), 避免corr返回NaN
    valid_cols = [c for c in factor_z_cols if sub[c].std() > 1e-10]
    if len(valid_cols) < 2:
        return 0.5
    corr = sub[valid_cols].corr(method="spearman")
    vals = corr.values[np.triu_indices_from(corr.values, k=1)]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.5
    disp = float(np.std(vals))
    return float(np.clip(disp * 5, 0.0, 1.0))


def filter_limit_stocks(df: pd.DataFrame, date: pd.Timestamp,
                        threshold: float = 0.095) -> set:
    """涨跌停过滤: 返回当日不可买入的股票集合"""
    sub = df[df["trade_date"] == date]
    if len(sub) == 0 or "pct_change" not in sub.columns:
        return set()
    mask = sub["pct_change"].abs() >= threshold * 100
    return set(sub.loc[mask, "stock_code"].tolist())


def run_backtest(
    df: pd.DataFrame,
    factor_keys: List[str],
    factor_raw_cols: List[str],
    factor_z_cols: List[str],
    holding_period: int = 5,
    base_top_n: int = 50,
    min_top_n: int = 20,
    max_top_n: int = 80,
    dispersion_adaptive: bool = True,
    ic_window: int = 30,
    ic_min_periods: int = 20,
    ic_method: str = "rolling",
    weight_method: str = "positive",
    smooth_alpha: float = 0.85,
    smooth_enabled: bool = True,
    cost: float = 0.0015,
    start_test: str = "2024-03-01",
    limit_filter: bool = True,
    data_dir: Optional[str] = None,
) -> Dict:
    """三级融合策略完整回测"""
    factor_names = [
        config.FACTOR_DEFS[k]["name"].lower() for k in factor_keys
    ]

    print(f"\n{'='*64}")
    layers = {d.get("layer", "其他"): [] for d in config.FACTOR_DEFS.values()}
    for k in factor_keys:
        layers[config.FACTOR_DEFS[k].get("layer", "其他")].append(
            config.FACTOR_DEFS[k]["name"].lower()
        )
    for layer, names in layers.items():
        print(f"  [{layer}] {' + '.join(names)}")
    print(f"  Top{base_top_n}({min_top_n}~{max_top_n}自适应) | 持有{holding_period}d | 成本{cost*100:.2f}%")
    print("=" * 64)

    # ── 数据排序 ──
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    all_dates = sorted(df["trade_date"].unique())
    test_start_ts = pd.Timestamp(start_test)
    test_dates = [d for d in all_dates if d >= test_start_ts]
    if len(test_dates) == 0:
        raise ValueError(f"测试期无数据: {start_test}")
    print(f"  全部 {len(all_dates)}日 | 测试 {len(test_dates)}日 "
          f"({test_dates[0]}~{test_dates[-1]})")

    # ── 前向收益 ──
    fwd_col = f"fwd_ret_{holding_period}"
    if fwd_col not in df.columns:
        df = compute_forward_returns(df, horizon=holding_period)

    # ── 基准指数 ──
    bm_index = load_benchmark_index(data_dir)

    # ── 每日IC ──
    t0 = time.time()
    daily_ic = compute_daily_rank_ic(
        df, factor_raw_cols, forward_ret_col=fwd_col, min_stocks=30
    )
    rolling_ic = compute_rolling_ic(
        daily_ic, window=ic_window, min_periods=ic_min_periods, method=ic_method
    )
    print(f"  [IC] {len(daily_ic)}日 → {len(rolling_ic)}日滚动 "
          f"({time.time()-t0:.1f}s)")

    # ── 60日滚动IC (用于IC动态准入) ──
    rolling_ic_60 = compute_rolling_ic(
        daily_ic, window=config.IC_LONG_WINDOW,
        min_periods=config.IC_LONG_WINDOW // 2, method=ic_method
    )

    # Fix IC lookahead: daily IC uses fwd_ret_{holding_period},
    # shift rolling IC by holding_period to exclude forward-looking info
    rolling_ic = rolling_ic.shift(holding_period)
    rolling_ic_60 = rolling_ic_60.shift(holding_period)

    ic_stats = ic_summary_stats(daily_ic)
    print("  [IC] 因子IC摘要:")
    for _, row in ic_stats.iterrows():
        print(f"       {row['factor']:<12s} IC={row['mean_ic']:+.5f}  "
              f"IR={row['ir']:.3f}  正率={row['positive_pct']:.0f}%  "
              f"最新60d={row.get('latest_60d', 0):+.5f}")

    # ── 4档波动率风控 ──
    dr_list = []
    for d in test_dates:
        sub = df[df["trade_date"] == d]
        dr_list.append(
            sub["pct_change"].dropna().mean() / 100.0 if len(sub) > 0 else 0.0
        )
    rs = pd.Series(dr_list, index=test_dates)
    vol_annual = rs.rolling(config.VOL_WINDOW).std().mul(np.sqrt(252))
    vol_pctile = vol_annual.expanding().rank(pct=True)
    vol_filter = {}
    for d in test_dates:
        x = vol_pctile.get(pd.Timestamp(d))
        pos = 1.0
        if x is not None and not pd.isna(x):
            for pt, r in sorted(config.VOL_TIERS, key=lambda t: -t[0]):
                if x > pt:
                    pos = min(pos, r)
        vol_filter[d] = pos
    trigger_days = sum(1 for v in vol_filter.values() if v < 1.0)
    print(f"  [风控] 4档触发: {trigger_days}/{len(vol_filter)}日 "
          f"({trigger_days/len(vol_filter)*100:.1f}%)")

    # ── 调仓日权重 ──
    rebalance_dates = test_dates[::holding_period]
    weights_history = compute_weights_history(
        rolling_ic, rebalance_dates, method=weight_method,
        smooth_alpha=smooth_alpha, smooth_enabled=smooth_enabled,
        min_weight=config.MIN_WEIGHT, max_weight=config.MAX_WEIGHT, factor_names=factor_names,
    )
    print(f"  [权重] {len(weights_history)}个调仓日 ({time.time()-t0:.1f}s)")

    if weights_history:
        for name in factor_names:
            vals = [w.get(name, 0) for w in weights_history.values()]
            if vals:
                avg = np.mean(vals)
                print(f"       {name:<12s} 平均权重={avg:.4f}")

    # ── 回测主循环 ──
    daily_strat_rets = []
    daily_bm_rets = []
    nav_records = []
    trade_records = []
    weight_series = []
    period_returns_list = []
    hist_daily_rets = []
    period_bm_returns_list = []
    cs_nav = 1.0
    portfolio_positions = []
    cb_nav = 1.0

    all_day_data = {d: df[df["trade_date"] == d] for d in all_dates}

    for i in range(len(rebalance_dates) - 1):
        entry_date = rebalance_dates[i]
        exit_date = rebalance_dates[i + 1]
        if entry_date not in weights_history:
            continue

        weights = weights_history[entry_date]
        # ── IC动态准入: 60d滚动IC低于门槛则移除该因子 ──
        if config.DYNAMIC_IC_FILTER:
            ic_60d_row = None
            if entry_date in rolling_ic_60.index:
                ic_60d_row = rolling_ic_60.loc[entry_date]
            else:
                avail = rolling_ic_60.index[rolling_ic_60.index <= entry_date]
                if len(avail) > 0:
                    ic_60d_row = rolling_ic_60.loc[avail[-1]]
            if ic_60d_row is not None:
                if isinstance(ic_60d_row, pd.DataFrame):
                    ic_60d_row = ic_60d_row.iloc[-1]
                _excluded = []
                for name in list(weights.keys()):
                    if name in ic_60d_row.index:
                        ic_val = float(ic_60d_row[name])
                        if ic_val < config.IC_THRESHOLD:
                            weights[name] = 0.0
                            _excluded.append(name)
                if _excluded and config.IC_FILTER_RENORMALIZE:
                    _total = sum(weights.values())
                    if _total > 0:
                        for name in weights:
                            weights[name] /= _total

        # 记录权重变化
        weight_series.append({"date": str(entry_date)[:10],
                              "weights": {k: round(v, 4) for k, v in weights.items()}})

        curr_factor_names = list(weights.keys())
        day_data = all_day_data.get(entry_date)
        if day_data is None or len(day_data) < base_top_n:
            continue

        # 仓位倍数
        pos_mult = vol_filter.get(entry_date, 1.0)

        # 记录本持有期开始时的NAV

        period_start_nav = cs_nav
        # NAV均线风控
        period_start_bm_nav = cb_nav
        if len(hist_daily_rets) >= config.NAV_MA_WINDOW:
            nav_window = np.cumprod(
                1 + np.array(hist_daily_rets[-config.NAV_MA_WINDOW:])
            )
            nav_ma = np.mean(nav_window)
            if nav_window[-1] < nav_ma:
                pos_mult *= config.NAV_REDUCE

        # 分散度自适应选股数
        if dispersion_adaptive and len(factor_z_cols) >= 2:
            disp = compute_dispersion_factor(df, factor_z_cols, entry_date)
            curr_top_n = int(max_top_n - (max_top_n - min_top_n) * disp)
        else:
            curr_top_n = base_top_n
        final_top_n = max(min_top_n, min(int(curr_top_n * pos_mult), max_top_n))
        final_top_n = max(5, final_top_n)

        # 涨跌停过滤
        limit_set = set()
        if limit_filter:
            limit_set = filter_limit_stocks(df, entry_date, config.LIMIT_THRESHOLD)

        # 复合得分选股
        dd = day_data.copy()
        z_cols, w_arr = [], []
        for name in curr_factor_names:
            col = f"{name}_zscore"
            if col in dd.columns:
                z_cols.append(col)
                w_arr.append(weights.get(name, 0))
        if len(z_cols) == 0:
            continue

        composite = compute_composite_score(dd, z_cols, np.array(w_arr))
        if composite is None:
            continue
        dd["composite"] = composite

        codes_avail = dd[~dd["stock_code"].isin(limit_set)]
        if len(codes_avail) < final_top_n:
            codes_avail = dd  # fallback
        selected = codes_avail.nlargest(final_top_n, "composite")
        codes = selected["stock_code"].tolist()

        # 持有期逐日收益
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
            dr_ret = np.mean(stock_rets) - cost / holding_period if stock_rets else 0.0

            daily_strat_rets.append(dr_ret)
            hist_daily_rets.append(dr_ret)
            cs_nav *= (1 + dr_ret)

            if bm_index is not None and hd in bm_index.index:
                bm_ret = float(bm_index.loc[hd, "daily_return"])
            else:
                bm_ret = hdd["pct_change"].dropna() / 100.0
                bm_ret = float(bm_ret.mean()) if len(bm_ret) > 0 else 0.0
            daily_bm_rets.append(bm_ret)
            cb_nav *= (1 + bm_ret)
            nav_records.append((hd, cs_nav, cb_nav, pos_mult))

        # 计算持有期整体收益

        period_return_net = float(cs_nav / period_start_nav - 1)
        period_bm_net = float(cb_nav / period_start_bm_nav - 1)
        trade_records.append({
            "entry": str(entry_date)[:10], "exit": str(exit_date)[:10],
            "n_stocks": len(codes), "pos_pct": round(pos_mult, 2),
            "top_n": final_top_n,
            "period_return": round(period_return_net, 6),
        })
        period_returns_list.append(period_return_net)
        period_bm_returns_list.append(period_bm_net)

        # 记录持仓详情（用于period_returns.json）
        avg_cs = 0.0
        if len(codes) > 0 and "composite" in selected.columns:
            try:
                avg_cs = round(float(np.mean(
                    [selected.loc[selected["stock_code"]==sc, "composite"].values[0]
                     for sc in codes if sc in selected["stock_code"].values]
                )), 4)
            except Exception:
                avg_cs = 0.0
        portfolio_positions.append({
            "entry": str(entry_date)[:10], "exit": str(exit_date)[:10],
            "position": float(pos_mult), "n_stocks": len(codes),
            "avg_composite_score": avg_cs, "stocks": codes,
        })

    if len(daily_strat_rets) == 0:
        print("  ⚠ 回测无结果!")
        return {"error": "no_data"}

    # ── 保存NAV ──
    nav_df = pd.DataFrame(nav_records, columns=["date", "strat_nav", "bm_nav", "pos"])
    nav_path = os.path.join(config.OUTPUT_DIR, "nav.csv")
    nav_df.to_csv(nav_path, index=False)
    print(f"  [NAV] {len(nav_records)}日 → {nav_path}")

    # ── 业绩指标计算 ──
    dr_arr = np.array(daily_strat_rets)
    bm_arr = np.array(daily_bm_rets[:len(dr_arr)])
    n_days = len(dr_arr)
    n_years = n_days / 252

    ann_ret = float((cs_nav ** (1 / max(n_years, 0.1)) - 1)) if cs_nav > 0 else 0
    bm_ann = float((cb_nav ** (1 / max(n_years, 0.1)) - 1)) if cb_nav > 0 else 0
    sp = float(np.mean(dr_arr) / max(np.std(dr_arr), 1e-10) * np.sqrt(252)) if n_days > 1 else 0
    bm_sp = float(np.mean(bm_arr) / max(np.std(bm_arr), 1e-10) * np.sqrt(252)) if n_days > 1 else 0

    cum = np.cumprod(1 + dr_arr)
    peak = np.maximum.accumulate(cum)
    dd = cum / peak - 1
    mdd = float(np.min(dd))
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0.0
    win_rate = float(np.mean(dr_arr > 0)) * 100
    vol_ann = float(np.std(dr_arr) * np.sqrt(252)) * 100

    ex_arr = dr_arr - bm_arr[:len(dr_arr)]
    ex_ann = float(np.mean(ex_arr) * 252) * 100
    ex_sp = float(np.mean(ex_arr) / max(np.std(ex_arr), 1e-10) * np.sqrt(252)) if n_days > 1 else 0

    # ── 保存每个持有期的详细收益 ──
    periods_path = os.path.join(config.OUTPUT_DIR, "period_returns.json")
    period_data = []
    for p_idx, (pp, pr, br) in enumerate(zip(portfolio_positions, period_returns_list, period_bm_returns_list)):
        period_data.append({
            "entry": pp["entry"], "exit": pp["exit"],
            "period_return": round(pr, 6),
            "benchmark_return": round(br, 6),
            "excess_return": round(pr - br, 6),
            "position": float(pp["position"]),
            "n_stocks": pp["n_stocks"],
            "avg_composite_score": pp.get("avg_composite_score", 0.0),
            "stocks": pp.get("stocks", []),
        })
    with open(periods_path, "w") as f:
        json.dump({"n_periods": len(period_data), "periods": period_data}, f, indent=2, ensure_ascii=False)
    print(f"  [持有期] {len(period_data)}期收益 → {periods_path}")
    nav_dates = [r[0] for r in nav_records]
    yearly = {}
    if len(nav_dates) == len(dr_arr):
        di = pd.DatetimeIndex(nav_dates)
        for yr in sorted(set(di.year)):
            mask = di.year == yr
            if mask.sum() == 0:
                continue
            yret = dr_arr[mask]
            ya = float(np.mean(yret) * 252) * 100
            ys = float(np.mean(yret) / max(np.std(yret), 1e-10) * np.sqrt(252)) if np.std(yret) > 0 else 0
            fi, li = np.where(mask)[0][0], np.where(mask)[0][-1]
            sv = 1.0 if fi == 0 else cum[fi-1]
            ynr = float((cum[li] / sv - 1) * 100) if sv > 0 else 0
            yearly[str(yr)] = {
                "ann_ret_pct": round(ya, 2), "sharpe": round(ys, 3),
                "nav_return_pct": round(ynr, 2), "n_trading_days": int(mask.sum()),
            }

    total_ret = float((cum[-1] - 1) * 100) if len(cum) > 0 else 0
    avg_weights = {}
    if weight_series:
        for name in factor_names:
            vals = [w.get("weights", {}).get(name, 0) for w in weight_series]
            if vals:
                avg_weights[name] = round(float(np.mean(vals)), 4)

    results = {
        "strategy": config.STRATEGY_NAME,
        "version": config.STRATEGY_VERSION,
        "generated_at": config.GENERATED_AT,
        "factors": factor_names,
        "period": f"{n_days} trading days ({n_years:.1f} years)",
        "start_date": str(nav_dates[0])[:10] if nav_dates else "",
        "end_date": str(nav_dates[-1])[:10] if nav_dates else "",
        "ann_return_pct": round(ann_ret * 100, 2),
        "benchmark_ann_return_pct": round(bm_ann * 100, 2),
        "excess_ann_return_pct": round(ex_ann, 2),
        "total_return_pct": round(total_ret, 2),
        "sharpe": round(sp, 3),
        "benchmark_sharpe": round(bm_sp, 3),
        "excess_sharpe": round(ex_sp, 3),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "win_rate_pct": round(win_rate, 1),
        "volatility_pct": round(vol_ann, 2),
        "final_nav": round(float(cs_nav), 4),
        "final_bm_nav": round(float(cb_nav), 4),
        "yearly": yearly,
        "avg_factor_weights": avg_weights,
        "n_periods": len(trade_records),
        "ic_summary": ic_stats.to_dict("records"),
        "holding_period_win_rate": round(float(np.mean([r > 0 for r in period_returns_list])) * 100, 1) if period_returns_list else 0.0,
        "params": {
            "ic_window": ic_window, "weight_method": weight_method,
            "smooth_alpha": smooth_alpha, "base_top_n": base_top_n,
            "dispersion_adaptive": dispersion_adaptive,
            "cost": cost, "start_test": start_test,
            "ic_lookahead_fix": f"shift{holding_period} applied",
        },
    }

    # 保存
    trade_path = os.path.join(config.OUTPUT_DIR, "trade_records.json")
    with open(trade_path, "w") as f:
        json.dump(trade_records, f, indent=2, default=str)
    weight_path = os.path.join(config.OUTPUT_DIR, "weight_evolution.json")
    with open(weight_path, "w") as f:
        json.dump(weight_series, f, indent=2, default=str)
    metrics_path = os.path.join(config.OUTPUT_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"  [保存] → {metrics_path}")
    return results


def print_results(results: Dict):
    """格式化打印回测结果"""
    if results.get("error"):
        print(f"\n  ⚠ 回测错误: {results['error']}")
        return
    print(f"\n{'='*64}")
    print(f"  {results['strategy']} v{results['version']}")
    print(f"  {results.get('generated_at', '')}")
    print(f"{'='*64}")
    print(f"  回测期: {results['start_date']} ~ {results['end_date']}")
    print(f"          {results['period']}")
    print(f"\n  策略年化:   {results['ann_return_pct']:>+8.2f}%")
    print(f"  基准年化:   {results['benchmark_ann_return_pct']:>+8.2f}%")
    print(f"  超额年化:   {results['excess_ann_return_pct']:>+8.2f}%")
    print(f"\n  Sharpe:     {results['sharpe']:>8.3f}")
    print(f"  基准Sharpe: {results['benchmark_sharpe']:>8.3f}")
    print(f"  超额Sharpe: {results['excess_sharpe']:>8.3f}")
    print(f"\n  最大回撤:   {results['max_drawdown_pct']:>8.2f}%")
    print(f"  Calmar:     {results['calmar']:>8.3f}")
    print(f"  年化波动:   {results['volatility_pct']:>8.2f}%")
    print(f"  日胜率:     {results['win_rate_pct']:>8.1f}%")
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
                  f"{yd['sharpe']:>+7.3f} {yd.get('nav_return_pct', 0):>+7.2f}% "
                  f"{yd['n_trading_days']:>6d}")

    aw = results.get("avg_factor_weights", {})
    if aw:
        print(f"\n  平均因子权重:")
        for n, w in sorted(aw.items(), key=lambda x: -x[1]):
            print(f"    {n:<12s} {w:.4f}")

    ic_s = results.get("ic_summary", [])
    if ic_s:
        print(f"\n  因子IC统计:")
        print(f"  {'因子':<12s} {'均值IC':>10s} {'IR':>8s} {'正IC%':>8s} {'最新60d':>10s}")
        print(f"  {'-'*52}")
        for r in ic_s:
            print(f"  {r['factor']:<12s} {r['mean_ic']:>+10.5f} "
                  f"{r['ir']:>8.3f} {r['positive_pct']:>7.0f}% "
                  f"{r.get('latest_60d', 0):>+10.5f}")
    print(f"\n{'='*64}")


if __name__ == "__main__":
    print("backtest.py - 使用 run.py 启动回测")
