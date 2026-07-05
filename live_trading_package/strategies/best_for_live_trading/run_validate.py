#!/usr/bin/env python3
"""
run_validate.py — QSearch 实盘策略本地快速验证脚本

用法:
  python run_validate.py                    # 使用模拟数据做快速验证
  python run_validate.py --strategy S5      # 只验证S5

说明:
  - 生成200只股票的2年模拟随机游走数据
  - 计算S5_低波动率动量信号并回测
  - 输出IC、Sharpe、年化收益等指标
  - 仅供代码逻辑验证，模拟数据无法验证实际策略性能
"""

import json, os, sys
import numpy as np
import pandas as pd


def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "data", "best_factor_weights.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)
    return None


def generate_mock_data(n_stocks=200, n_days=504):
    """生成模拟OHLCV+资金流数据"""
    np.random.seed(42)
    stocks = [f"S{i:04d}" for i in range(n_stocks)]
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")

    rows = []
    for sid in stocks:
        p = 20 * np.exp(np.cumsum(np.random.randn(n_days) * 0.016))
        v = np.random.uniform(0.8, 2.0, n_days) * 1e7
        vw = p * (1 + np.random.randn(n_days) * 0.004)
        for j, d in enumerate(dates):
            rows.append({
                "stock_code": sid,
                "trade_date": d,
                "open": p[j] * (1 - np.random.rand() * 0.02),
                "high": p[j] * (1 + np.random.rand() * 0.03),
                "low": p[j] * (1 - np.random.rand() * 0.03),
                "close": p[j],
                "volume": v[j],
                "vwap": vw[j],
                "buy_lg_vol": v[j] * np.random.uniform(0.1, 0.5),
                "sell_lg_vol": v[j] * np.random.uniform(0.1, 0.5),
                "net_mf_vol": v[j] * np.random.uniform(-0.3, 0.3),
                "turnover_rate_f": np.random.uniform(0.003, 0.05),
            })
    return pd.DataFrame(rows)


def compute_s5_signal(panel):
    """直接计算S5五因子等权信号"""
    df = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["ret"] = df.groupby("stock_code")["close"].pct_change()

    # F15: 资金流强度
    denom = df["buy_lg_vol"] + df["sell_lg_vol"]
    df["f15"] = np.where(denom > 0, df["buy_lg_vol"] / (denom + 1e-10), 0.5)

    # F7: 52周新高
    df["high_252"] = df.groupby("stock_code")["high"].transform(lambda x: x.rolling(252, min_periods=60).max())
    df["f7"] = df["close"] / df["high_252"].replace(0, 1e-10)

    # F3: 20日低波动(空)
    df["f3"] = -df.groupby("stock_code")["ret"].transform(lambda x: x.rolling(20, min_periods=5).std())

    # F1: 5日动量
    df["f1"] = df.groupby("stock_code")["close"].pct_change(5)

    # F2: 10日动量
    df["f2"] = df.groupby("stock_code")["close"].pct_change(10)

    # 截面Rank标准化 → 等权合成
    for col in ["f15", "f7", "f3", "f1", "f2"]:
        df[f"r_{col}"] = df.groupby("trade_date")[col].rank(pct=True).fillna(0.5)

    df["score"] = df[["r_f15", "r_f7", "r_f3", "r_f1", "r_f2"]].mean(axis=1)
    df["signal"] = df.groupby("trade_date")["score"].rank(pct=True)

    # 前向收益 (5日)
    df["fwd_ret"] = df.groupby("stock_code")["close"].transform(lambda x: x.pct_change(5).shift(-5))
    return df


def compute_s4_signal(panel):
    """计算S4纯OHLCV信号 (5因子, 不需要资金流)"""
    df = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["ret"] = df.groupby("stock_code")["close"].pct_change()

    # F7: 52周新高
    df["high_252"] = df.groupby("stock_code")["high"].transform(lambda x: x.rolling(252, min_periods=60).max())
    df["f7"] = df["close"] / df["high_252"].replace(0, 1e-10)

    # F10: AntiBeta
    df["bench_ret"] = df.groupby("trade_date")["ret"].transform("mean")
    df["f10_raw"] = df.groupby("stock_code")[["ret", "bench_ret"]].apply(
        lambda g: g["ret"].rolling(60).corr(g["bench_ret"]),
        include_groups=False,
    ).reset_index(level=0, drop=True).fillna(0)
    df["f10"] = -df["f10_raw"]

    # F5: VWAP偏离
    df["f5"] = df["vwap"] / df["close"].replace(0, 1e-10)

    # F4: 60日低波动
    df["f4"] = -df.groupby("stock_code")["ret"].transform(lambda x: x.rolling(60, min_periods=10).std())

    # F3: 20日低波动
    df["f3"] = -df.groupby("stock_code")["ret"].transform(lambda x: x.rolling(20, min_periods=5).std())

    for col in ["f7", "f10", "f5", "f4", "f3"]:
        df[f"r_{col}"] = df.groupby("trade_date")[col].rank(pct=True).fillna(0.5)

    df["score"] = df[["r_f7", "r_f10", "r_f5", "r_f4", "r_f3"]].mean(axis=1)
    df["signal"] = df.groupby("trade_date")["score"].rank(pct=True)
    df["fwd_ret"] = df.groupby("stock_code")["close"].transform(lambda x: x.pct_change(5).shift(-5))
    return df


def calc_ic(panel, factor_col="score", ret_col="fwd_ret"):
    """计算RankIC"""
    ics = []
    for date, g in panel.dropna(subset=[factor_col, ret_col]).groupby("trade_date"):
        if len(g) > 20:
            ic = g[factor_col].rank().corr(g[ret_col].rank())
            ics.append({"date": date, "ic": ic})
    if not ics:
        return 0.0
    return pd.DataFrame(ics)["ic"].mean()


def calc_sharpe(ret_series):
    if len(ret_series) < 5:
        return 0.0
    s = ret_series.std()
    return ret_series.mean() / s * np.sqrt(252) if s > 0 else 0.0


def run_simple_backtest(panel, signal_col="signal", top_pct=0.10, hold=5, cost=0.0015):
    """简易分组回测"""
    results = []
    dates = sorted(panel["trade_date"].unique())
    for i, d in enumerate(dates):
        if i % hold != 0:
            continue
        day = panel[panel["trade_date"] == d].dropna(subset=[signal_col])
        if len(day) < 20:
            continue
        cutoff = day[signal_col].quantile(1 - top_pct)
        buys = day[day[signal_col] >= cutoff]["stock_code"].values
        if len(buys) == 0:
            continue

        fd = dates[min(i + hold, len(dates) - 1)]
        fut = panel[panel["trade_date"] == fd].set_index("stock_code")
        ew_ret = fut.loc[fut.index.isin(buys), "fwd_ret"].mean() if "fwd_ret" in fut.columns else 0

        results.append({
            "entry": d, "exit": fd,
            "n": len(buys),
            "ret": ew_ret - cost * 2,
        })

    if not results:
        return {"sharpe": 0, "annual_ret": 0, "n_trades": 0, "win_rate": 0}

    df = pd.DataFrame(results)
    sr = calc_sharpe(df["ret"])
    ann = df["ret"].mean() * (252 / hold) * 100
    return {
        "sharpe": round(sr, 3),
        "annual_ret_pct": round(ann, 2),
        "n_trades": len(df),
        "avg_trade_ret_pct": round(df["ret"].mean() * 100, 2),
        "win_rate": round((df["ret"] > 0).mean(), 3),
    }


def main():
    print("=" * 64)
    print("  QSearch 实盘策略 — 本地快速验证")
    print("=" * 64)

    strategy_filter = None
    for i, a in enumerate(sys.argv[1:]):
        if a == "--strategy" and i + 2 <= len(sys.argv):
            strategy_filter = sys.argv[i + 2].upper()

    config = load_config()
    if config:
        n_primary = len(config.get("primary_strategies", {}))
        n_factors = len(config.get("factor_rankings_by_sharpe_local", []))
        print(f"  配置: {n_primary}个主策略, {n_factors}个因子排名")

    print(f"  数据: 200只股票 × 504天 (模拟, seed=42)")
    panel = generate_mock_data(200, 504)
    print(f"  行数: {len(panel):,}")

    strategies = {
        "S5": {"name": "S5_低波动率动量", "expected_sharpe": 0.787, "fn": compute_s5_signal},
        "S4": {"name": "S4_最优OHLCV",   "expected_sharpe": 0.522, "fn": compute_s4_signal},
    }

    for sk, sv in strategies.items():
        if strategy_filter and sk != strategy_filter:
            continue

        print(f"\n{'─' * 64}")
        print(f"  📈 策略: {sv['name']}  (预期Sharpe={sv['expected_sharpe']})")
        print(f"{'─' * 64}")

        df = sv["fn"](panel)

        # RankIC
        ic = calc_ic(df)
        print(f"  RankIC: {ic:.4f}  {'✅ >0.01' if abs(ic) > 0.01 else '⚠️ 偏弱'}")

        # 分组回测
        bt = run_simple_backtest(df, top_pct=0.10)
        print(f"  Sharpe:      {bt['sharpe']}")
        print(f"  年化收益:    {bt['annual_ret_pct']}%")
        print(f"  交易次数:    {bt['n_trades']}")
        print(f"  平均单笔:    {bt['avg_trade_ret_pct']}%")
        print(f"  胜率:        {bt['win_rate']}")

        # 与预期对比 (模拟数据仅供代码逻辑验证)
        exp = sv["expected_sharpe"]
        actual = bt["sharpe"]
        deviation = abs(actual - exp) / abs(exp) * 100 if exp != 0 else abs(actual) * 100
        print(f"  预期Sharpe:   {exp}")
        print(f"  实际Sharpe:   {actual}")
        print(f"  偏差:         {deviation:.1f}%")
        print(f"  ⚠️ 模拟随机游走数据不可靠，以上数值仅供代码逻辑验证")

    print(f"\n{'=' * 64}")
    print("  验证完成。结构速览:")
    print(f"  ├─ data/best_factor_weights.json    (机器配置)")
    print(f"  ├─ utils/factor_computations.py    (22因子库)")
    print(f"  ├─ strategies/                      (6个策略)")
    print(f"  ├─ joinquant_ready/                (JQ一键部署)")
    print(f"  └─ reports/                         (分析报告+清单)")
    print(f"{'=' * 64}")


if __name__ == "__main__":
    main()
