"""滚动IC加权融合策略回测引擎

核心逻辑:
  1. 在每个持有期开始日计算各因子的历史IC
  2. 用IC确定因子权重 (IC越高权重越大)
  3. 加权复合得分选股 (Top-N)
  4. 持有并跟踪每日收益

评估指标:
  - 年化收益率、超额收益、Sharpe比率
  - 最大回撤、Calmar比率、胜率
  - 逐年表现、因子权重变化
"""
import numpy as np
import pandas as pd
import json, os, warnings, time
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path

warnings.filterwarnings("ignore")

from rolling_ic_fusion.factor_engine import compute_all_factors
from rolling_ic_fusion.rolling_ic import (
    compute_rolling_ic, compute_rolling_ic_ewm,
    compute_weights_from_ic, compute_composite_score,
)


def load_data(
    universe: str = "csi500",
    start_date: str = "2020-01-01",
    end_date: str = "2026-06-22",
    load_moneyflow: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """加载数据"""
    print("=" * 60)
    print(f"[Data] Loading {universe}: {start_date} ~ {end_date}")
    print("=" * 60)

    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")

    t0 = time.time()
    price_df = dp.load_price_data(universe=universe, start_date=start_date, end_date=end_date)
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])
    price_df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    print(f"  Price: {len(price_df):,} rows, {price_df['stock_code'].nunique()} stocks, "
          f"{price_df['trade_date'].nunique()} days ({time.time()-t0:.1f}s)")

    # Moneyflow
    moneyflow_df = pd.DataFrame()
    if load_moneyflow:
        t0 = time.time()
        codes = price_df["stock_code"].unique()
        import glob
        mf_parts = []
        for code in codes:
            fname = code.replace(".", "_") + ".parquet"
            fpath = f"data/tushare/moneyflow/{fname}"
            if os.path.exists(fpath):
                try:
                    mf_parts.append(pd.read_parquet(fpath))
                except Exception:
                    pass
        if mf_parts:
            moneyflow_df = pd.concat(mf_parts, ignore_index=True)
            moneyflow_df["trade_date"] = pd.to_datetime(moneyflow_df["trade_date"])
            moneyflow_df = moneyflow_df.sort_values(["stock_code", "trade_date"])
            print(f"  Moneyflow: {len(moneyflow_df):,} rows, "
                  f"{moneyflow_df['stock_code'].nunique()} stocks ({time.time()-t0:.1f}s)")

    # Benchmark
    bench_map = {"csi500": "zz500", "hs300": "hs300", "csi1000": "zz1000"}
    bench_name = bench_map.get(universe, "zz500")
    bench = dp.load_benchmark_returns(benchmark=bench_name, start_date=start_date, end_date=end_date)
    if bench is None:
        bench = pd.read_parquet(f"data/benchmark/benchmark_{bench_name}.parquet")
        bench.columns = ["trade_date", "close", "daily_return"]
        bench["trade_date"] = pd.to_datetime(bench["trade_date"])
        bench = bench.set_index("trade_date")["daily_return"]
    print(f"  Benchmark: {len(bench)} days")
    return price_df, moneyflow_df, bench


def compute_forward_returns(df: pd.DataFrame, horizons: List[int] = [5]) -> pd.DataFrame:
    """计算未来收益"""
    result = df.copy()
    for h in horizons:
        ret = result.groupby("stock_code")["pct_change"].transform(lambda x: x.shift(-h))
        result[f"fwd_ret_{h}"] = ret / 100.0
    return result


def run_backtest(
    df: pd.DataFrame, bench: pd.Series,
    factor_cols: List[str], holding_period: int = 5, top_n: int = 50,
    ic_window: int = 60, ic_method: str = "ewm", weight_method: str = "softmax",
    halflife: int = 40, temperature: float = 1.0, min_weight: float = 0.05,
    cost_pct: float = 0.0015, start_test: str = "2022-01-01",
) -> Dict:
    """完整滚动IC加权回测"""
    print(f"\n{'=' * 60}")
    print(f"[Backtest] Holding={holding_period}d Top={top_n} IC={ic_method}({ic_window}) W={weight_method}")
    print(f"{'=' * 60}")

    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    all_dates = sorted(df["trade_date"].unique())
    test_dates = [d for d in all_dates if d >= pd.Timestamp(start_test)]
    print(f"  Dates: total={len(all_dates)} test={len(test_dates)}")

    fwd_ret_col = "fwd_ret_5"
    if fwd_ret_col not in df.columns:
        df = compute_forward_returns(df)

    t0 = time.time()
    if ic_method == "ewm":
        ic_history = compute_rolling_ic_ewm(df, factor_cols, fwd_ret_col,
            halflife=halflife, min_periods=max(20, ic_window // 3))
    else:
        ic_history = compute_rolling_ic(df, factor_cols, fwd_ret_col,
            ic_window=ic_window, min_periods=max(20, ic_window // 3))
    print(f"  IC: {len(ic_history)} days ({time.time()-t0:.1f}s)")

    # Backtest loop
    t0 = time.time()
    portfolio = []
    rebalance_dates = test_dates[::holding_period]

    for i, entry_date in enumerate(rebalance_dates[:-1]):
        exit_date = rebalance_dates[i + 1]

        # IC weights
        if entry_date in ic_history.index:
            ic_row = ic_history.loc[entry_date]
            if ic_row.isna().all():
                weights = np.ones(len(factor_cols)) / len(factor_cols)
            else:
                weights = compute_weights_from_ic(ic_row.fillna(0),
                    method=weight_method, temperature=temperature, min_weight=min_weight)
        else:
            weights = np.ones(len(factor_cols)) / len(factor_cols)

        # Select stocks
        d = df[df["trade_date"] == entry_date].dropna(subset=factor_cols).copy()
        if len(d) < top_n:
            continue
        d["composite"] = compute_composite_score(d, factor_cols, weights)
        selected = d.nlargest(top_n, "composite")
        selected_stocks = selected["stock_code"].values

        # Daily P&L during holding period
        period_dates = [d for d in all_dates if entry_date <= d <= exit_date]
        daily_rets = [0.0]
        for day in period_dates[1:]:
            day_data = df[(df["trade_date"] == day) & (df["stock_code"].isin(selected_stocks))]
            daily_rets.append(day_data["pct_change"].mean() / 100.0 if len(day_data) > 0 else 0.0)

        # Cost at rebalance
        daily_rets[0] = -cost_pct  # cost on entry

        period_ret = float(np.prod(1 + np.array(daily_rets)) - 1)  # compound return

        period_info = {
            "entry_date": str(entry_date)[:10],
            "exit_date": str(exit_date)[:10],
            "period_days": len(period_dates) - 1,
            "weights": {col: round(float(w), 4) for col, w in zip(factor_cols, weights)},
            "n_stocks": len(selected_stocks),
            "period_ret_pct": round(period_ret * 100, 2),
        }
        portfolio.append(period_info)

    print(f"  Complete: {len(portfolio)} periods ({time.time()-t0:.1f}s)")

    # === Compute metrics ===
    results = compute_metrics(portfolio, bench, factor_cols, ic_history)
    return results


def compute_metrics(portfolio, bench, factor_cols, ic_history):
    """计算业绩指标，含基准对比"""
    # Build daily NAV from period returns
    cum = 1.0
    nav_records = []
    for p in portfolio:
        ret = p["period_ret_pct"] / 100.0
        cum *= (1 + ret)
        nav_records.append({"date": p["exit_date"], "nav": cum})
        # Also approximate daily entries from period_days

    years = len(portfolio) * max(portfolio[0].get("period_days", 5), 1) / 252 if portfolio else 1
    ann_ret = (cum ** (1 / max(years, 0.1)) - 1) if nav_records else 0

    # Period-level stats
    period_rets = [p["period_ret_pct"] for p in portfolio]
    period_win = np.mean([r > 0 for r in period_rets]) * 100 if period_rets else 0

    # Sharpe (period-level)
    rets_arr = np.array(period_rets) / 100.0
    n_periods = len(rets_arr)
    ann_factor = max(252 / (portfolio[0]["period_days"]), 1) if portfolio else 252
    sharpe = np.sqrt(ann_factor) * rets_arr.mean() / max(rets_arr.std(), 1e-10) if n_periods > 1 else 0

    # Vol
    ann_vol = rets_arr.std() * np.sqrt(ann_factor) * 100 if n_periods > 1 else 0

    # Max DD from period NAV
    n_nav = len(nav_records)
    if n_nav > 2:
        nav_vals = np.array([r["nav"] for r in nav_records])
        peak = np.maximum.accumulate(nav_vals)
        dd = (nav_vals - peak) / peak
        max_dd = dd.min()
        calmar = ann_ret / abs(max_dd) if max_dd != 0 else float("inf")
    else:
        max_dd = 0
        calmar = 0

    # IC stats
    ic_clean = ic_history.dropna()
    ic_summary = {}
    for col in factor_cols:
        if col in ic_clean.columns:
            v = ic_clean[col].dropna().values
            ic_summary[col] = {
                "mean_ic": round(float(np.mean(v)), 4),
                "std_ic": round(float(np.std(v)), 4),
                "ir": round(float(np.mean(v) / max(np.std(v), 0.001)), 3),
                "positive_pct": round(float(np.mean(v > 0) * 100), 1),
            }

    # Weights stats
    weight_records = {col: [] for col in factor_cols}
    for p in portfolio:
        for col in factor_cols:
            weight_records[col].append(p["weights"].get(col, 0))
    weights_summary = {}
    for col in factor_cols:
        vals = weight_records[col]
        weights_summary[col] = {
            "mean": round(np.mean(vals), 4),
            "std": round(np.std(vals), 4),
            "max": round(max(vals), 4),
            "min": round(min(vals), 4),
        }

    results = {
        "strategy": "Rolling IC Weighted Fusion",
        "factors": factor_cols,
        "config": {"holding_period": portfolio[0]["period_days"] if portfolio else 5,
                   "top_n": portfolio[0]["n_stocks"] if portfolio else 50},
        "period": f"{n_periods} periods over {years:.1f} years",
        "ann_return_pct": round(ann_ret * 100, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "calmar": round(calmar, 3),
        "period_win_rate_pct": round(period_win, 1),
        "volatility_pct": round(ann_vol, 2),
        "n_periods": n_periods,
        "weights_summary": weights_summary,
        "ic_summary": ic_summary,
    }
    return results


def save_results(results: Dict, output_dir: str = "rolling_ic_fusion/results"):
    """保存结果"""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "backtest_result.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[Save] -> {path}")
    return path


def print_results(results: Dict):
    """打印结果"""
    print(f"\n{'=' * 60}")
    print(f"[Results] {results.get('strategy', 'N/A')}")
    print(f"{'=' * 60}")
    print(f"  Period:          {results.get('period', 'N/A')}")
    print(f"  Ann Return:      {results.get('ann_return_pct', 0):.2f}%")
    print(f"  Benchmark Ann:   {results.get('benchmark_ann_return_pct', 0):.2f}%")
    print(f"  Excess Ann:      {results.get('excess_ann_return_pct', 0):.2f}%")
    print(f"  Sharpe:          {results.get('sharpe', 0):.3f}")
    print(f"  Max DD:          {results.get('max_drawdown_pct', 0):.2f}%")
    print(f"  Calmar:          {results.get('calmar', 0):.3f}")
    print(f"  Volatility:      {results.get('volatility_pct', 0):.2f}%")
    print(f"  Period Win Rate: {results.get('period_win_rate_pct', 0):.1f}%")
    print(f"  Total Periods:   {results.get('n_periods', 0)}")

    ws = results.get("weights_summary", {})
    if ws:
        print(f"\n  --- Factor Weights ---")
        for col, s in ws.items():
            print(f"  {col}: mean={s['mean']:.3f}  std={s['std']:.3f}  range=[{s['min']:.3f},{s['max']:.3f}]")

    ic_s = results.get("ic_summary", {})
    if ic_s:
        print(f"\n  --- Factor IC ---")
        for col, s in ic_s.items():
            print(f"  {col}: mean_IC={s['mean_ic']:.4f}  IR={s['ir']:.3f}  pos%={s['positive_pct']:.0f}%")
    print(f"\n{'=' * 60}\n")


def run(factor_cols=None, holding_period=5, top_n=50,
        ic_window=60, ic_method="ewm", weight_method="softmax",
        halflife=40, temperature=1.0, start_date="2020-01-01",
        end_date="2026-06-22", start_test="2022-01-01"):
    """便捷入口"""
    if factor_cols is None:
        factor_cols = ["f7", "f15", "f3", "f4", "f10"]

    price_df, mf_df, bench = load_data(
        universe="csi500", start_date=start_date, end_date=end_date)
    df = compute_all_factors(price_df, mf_df, factor_cols)
    df = compute_forward_returns(df)

    results = run_backtest(
        df=df, bench=bench, factor_cols=factor_cols,
        holding_period=holding_period, top_n=top_n,
        ic_window=ic_window, ic_method=ic_method,
        weight_method=weight_method, halflife=halflife,
        temperature=temperature, start_test=start_test)
    print_results(results)
    save_results(results)
    return results


if __name__ == "__main__":
    run()
