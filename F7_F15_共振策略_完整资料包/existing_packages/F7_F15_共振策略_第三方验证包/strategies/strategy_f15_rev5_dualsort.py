#!/usr/bin/env python3
"""
F15+REV5双高组合 — QSearch验证最强Alpha策略 (2024-2026)

核心逻辑:
  双重排序 (Dual Sort): CSI500 内, 先按F15(大单买入占比)选前20%,
  再按REV5(5日反转=short-term跌幅)选前20%, 取交集。

  逻辑: 聪明钱在调整时买入 (Smart Money Buy-the-Dip)
  F15(资金流)与REV5(反转)相关系数仅-0.066 → 两个独立Alpha信号叠加

指标:
  5日持有: Sharpe=0.658, 年化18.18%, MDD=-45.95%
  10日持有: Sharpe=0.641, 年化23.92%, 最佳Calmar=0.511

数据依赖: OHLCV日线 + MoneyFlow资金流
部署: 本地运行 or 移植JoinQuant (需将数据替换为jqdata源)
"""
import os, sys, time, json, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ===== 配置 =====
UNIVERSE = "csi500"
START_DATE = "2020-01-01"
END_DATE = "2026-06-22"
TEST_START = "2024-03-01"  # 样本外验证起始
FWD_HORIZON = 5            # 持有期: 5日
TOP_PCT_F15 = 0.20         # F15选前20%
TOP_PCT_REV5 = 0.20        # REV5选前20%
COST = 0.0015              # 单边成本0.15%
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(ROOT), "data")
OUTPUT_DIR = os.path.join(ROOT, "results_dualsort")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_csi500_universe() -> list:
    path = os.path.join(DATA_DIR, "universe", "csi500_2026-06.txt")
    codes = [c.strip() for c in open(path).read().strip().split() if c.strip()]
    print(f"  [Universe] CSI500: {len(codes)}只成分股")
    return codes


def load_data(codes: list) -> pd.DataFrame:
    """加载OHLCV + 资金流, 合并为一个DataFrame"""
    t0 = time.time()
    stk_dir = os.path.join(DATA_DIR, "stocks")
    mf_dir = os.path.join(DATA_DIR, "tushare", "moneyflow")

    frames = []
    total = len(codes)

    for i, code in enumerate(codes):
        fname = code.replace('.', '_') + '.parquet'
        stk_path = os.path.join(stk_dir, fname)
        mf_path = os.path.join(mf_dir, fname)

        if not os.path.exists(stk_path):
            continue

        # 加载OHLCV
        try:
            d = pd.read_parquet(stk_path)
        except Exception:
            continue

        cols = [c for c in ['trade_date', 'stock_code', 'close', 'pct_change', 'volume', 'amount']
                if c in d.columns]
        d = d[cols]
        d["trade_date"] = pd.to_datetime(d["trade_date"])

        # 加载资金流 (F15需要)
        if os.path.exists(mf_path):
            try:
                mf = pd.read_parquet(mf_path)
                mf["trade_date"] = pd.to_datetime(mf["trade_date"])
                # F15 = 大单买入占比
                if 'buy_lg_vol' in mf.columns and 'sell_lg_vol' in mf.columns:
                    mf['f15_raw'] = mf['buy_lg_vol'] / (mf['buy_lg_vol'] + mf['sell_lg_vol'] + 1e-10)
                    mf = mf[['trade_date', 'f15_raw']]
                    d = d.merge(mf, on='trade_date', how='left')
            except Exception:
                pass

        frames.append(d)

        if (i + 1) % 100 == 0:
            print(f"    ... {i+1}/{total}")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # 时间过滤
    s, e = pd.Timestamp(START_DATE), pd.Timestamp(END_DATE)
    df = df[(df["trade_date"] >= s) & (df["trade_date"] <= e)].reset_index(drop=True)

    print(f"  [Data] {len(frames)}只, {len(df):,}行, {df['trade_date'].nunique()}日, {time.time()-t0:.0f}s")
    return df


def compute_factors(df: pd.DataFrame) -> pd.DataFrame:
    """计算F15(资金流)和REV5(5日反转)"""
    result = df.copy()
    result = result.sort_values(["stock_code", "trade_date"])

    # F15: 用原始值 (已归一化0-1区间, 无需额外计算)
    # 如果f15_raw为空, 用中位数填充
    if 'f15_raw' in result.columns:
        result['f15'] = result.groupby('stock_code')['f15_raw'].transform(
            lambda x: x.fillna(x.median() if x.notna().sum() > 0 else 0.5)
        )
    else:
        result['f15'] = 0.5

    # REV5: 5日跌幅 = -pct_change.rolling(5).sum()
    result['rev5'] = -result.groupby('stock_code')['pct_change'].transform(
        lambda x: x.rolling(5, min_periods=3).sum()
    )

    # 截面秩标准化
    for col in ['f15', 'rev5']:
        # 每交易日的截面百分位
        result[f'{col}_rank'] = result.groupby('trade_date')[col].transform(
            lambda x: x.rank(pct=True) if x.notna().sum() > 10 else pd.Series(0.5, index=x.index)
        )

    return result


def dual_sort_backtest(df: pd.DataFrame) -> dict:
    """双重排序回测: 每5日调仓, 非重叠持有期"""
    t0 = time.time()
    dates = sorted(df['trade_date'].unique())
    test_start = pd.Timestamp(TEST_START)
    dates = [d for d in dates if d >= test_start]

    # 非重叠5日持有期的调仓日
    rebalance_dates = []
    for i, d in enumerate(dates):
        if i % FWD_HORIZON == 0:
            rebalance_dates.append(d)

    print(f"  [Backtest] {len(rebalance_dates)}个调仓日 ({TEST_START}~{END_DATE})")

    # 记录
    trades = []
    nav = 1.0
    navs = [(rebalance_dates[0], 1.0)]
    daily_rets = {}
    all_dates_in_test = sorted([d for d in dates if d >= test_start])

    for i, rb_date in enumerate(rebalance_dates):
        # 当前调仓日的截面数据
        today = df[df['trade_date'] == rb_date].copy()
        if len(today) < 20:
            continue

        # 双重排序
        # 第1重: F15前20%
        f15_threshold = today['f15_rank'].quantile(1 - TOP_PCT_F15)
        pool_f15 = today[today['f15_rank'] >= f15_threshold]

        if len(pool_f15) < 5:
            continue

        # 第2重: REV5前20% (在F15 pool内)
        rev5_threshold = pool_f15['rev5_rank'].quantile(1 - TOP_PCT_REV5)
        picks = pool_f15[pool_f15['rev5_rank'] >= rev5_threshold]

        if len(picks) < 3:
            continue

        pick_codes = picks['stock_code'].tolist()
        n_picks = len(pick_codes)

        # 计算持有期收益
        exit_date_idx = all_dates_in_test.index(rb_date) + FWD_HORIZON
        if exit_date_idx >= len(all_dates_in_test):
            break
        exit_date = all_dates_in_test[exit_date_idx]

        # 获取每只股票的持有期收益
        period_rets = []
        for code in pick_codes:
            stock_data = df[(df['stock_code'] == code) &
                           (df['trade_date'] >= rb_date) &
                           (df['trade_date'] <= exit_date)]
            if len(stock_data) >= 2:
                entry_close = stock_data.iloc[0]['close']
                exit_close = stock_data.iloc[-1]['close']
                ret = (exit_close / entry_close) - 1.0
                period_rets.append(ret)

        if not period_rets:
            continue

        # 等权 + 成本
        avg_ret = np.mean(period_rets)
        net_ret = avg_ret - COST * 2  # 双边成本

        # 每日收益还原 (用于Sharpe计算)
        if exit_date_idx > 0 and exit_date_idx <= len(all_dates_in_test):
            for j in range(i * FWD_HORIZON, min((i + 1) * FWD_HORIZON, len(all_dates_in_test))):
                d = all_dates_in_test[j]
                if j < len(all_dates_in_test):
                    if d not in daily_rets:
                        daily_rets[d] = []
                    daily_rets[d].append(net_ret / FWD_HORIZON)

        # 更新NAV
        nav *= (1 + net_ret)
        navs.append((exit_date, nav))

        trades.append({
            'entry_date': str(rb_date.date()),
            'exit_date': str(exit_date.date()),
            'n_picks': n_picks,
            'avg_ret': round(avg_ret, 4),
            'net_ret': round(net_ret, 4),
            'nav': round(nav, 4),
            'picks': pick_codes[:10],  # 前10只示例
        })

    # 计算指标
    nav_df = pd.DataFrame(navs, columns=['date', 'nav'])
    nav_df['return'] = nav_df['nav'].pct_change()
    nav_df = nav_df.dropna()

    total_return = nav / 1.0 - 1.0
    n_years = (pd.Timestamp(END_DATE) - test_start).days / 365.25
    ann_ret = (nav / 1.0) ** (1 / n_years) - 1.0 if n_years > 0 else 0
    volatility = nav_df['return'].std() * np.sqrt(252)
    sharpe = (ann_ret - 0.02) / volatility if volatility > 0 else 0  # 假设无风险利率2%

    # 最大回撤
    nav_df['cummax'] = nav_df['nav'].cummax()
    nav_df['drawdown'] = nav_df['nav'] / nav_df['cummax'] - 1
    mdd = nav_df['drawdown'].min()

    win_rate = sum(1 for t in trades if t['avg_ret'] > 0) / len(trades) if trades else 0

    results = {
        'strategy': 'F15+REV5双高组合',
        'universe': UNIVERSE,
        'period': f"{TEST_START} ~ {END_DATE}",
        'n_trades': len(trades),
        'total_return_pct': round(total_return * 100, 2),
        'ann_return_pct': round(ann_ret * 100, 2),
        'sharpe': round(sharpe, 3),
        'max_drawdown_pct': round(mdd * 100, 2),
        'volatility_pct': round(volatility * 100, 2),
        'win_rate_pct': round(win_rate * 100, 1),
        'avg_holding': FWD_HORIZON,
        'cost': COST,
        'params': {
            'f15_top_pct': TOP_PCT_F15,
            'rev5_top_pct': TOP_PCT_REV5,
            'horizon': FWD_HORIZON,
        },
        'time_seconds': round(time.time() - t0, 1),
    }

    return results, trades, nav_df


def print_results(results: dict):
    print("\n" + "=" * 56)
    print(f"  F15+REV5双高组合 — 回测结果")
    print("=" * 56)
    print(f"  区间:         {results['period']}")
    print(f"  交易次数:      {results['n_trades']}")
    print(f"  总收益:        {results['total_return_pct']:.2f}%")
    print(f"  年化收益:      {results['ann_return_pct']:.2f}%")
    print(f"  Sharpe:        {results['sharpe']:.3f}")
    print(f"  最大回撤:      {results['max_drawdown_pct']:.2f}%")
    print(f"  年化波动率:    {results['volatility_pct']:.2f}%")
    print(f"  胜率:          {results['win_rate_pct']:.1f}%")
    print(f"  持有期:        {results['avg_holding']}日")
    print(f"  成本:          {results['cost']*100:.2f}%")
    print(f"  耗时:          {results['time_seconds']:.0f}s")
    print("=" * 56)


def run():
    print(f"\n{'='*56}")
    print(f"  F15+REV5双高组合 — Dual Sort Strategy")
    print(f"  CSI500 | F15前{TOP_PCT_F15*100:.0f}% × REV5前{TOP_PCT_REV5*100:.0f}%")
    print(f"  持有期{FWD_HORIZON}日 | 成本{COST*100:.2f}% | 测试期{TEST_START}~{END_DATE}")
    print(f"{'='*56}\n")

    t_start = time.time()

    # 1. 加载数据
    print("[1/4] 加载数据...")
    codes = load_csi500_universe()
    df = load_data(codes)
    print(f"  → {len(df):,}行, {df['trade_date'].nunique()}个交易日")

    # 2. 计算因子
    print("[2/4] 计算因子 (F15资金流 + REV5反转)...")
    df = compute_factors(df)
    print(f"  → F15均值={df['f15'].mean():.3f}, REV5均值={df['rev5'].mean():.4f}")

    # 3. 回测
    print("[3/4] 双重排序回测...")
    results, trades, nav_df = dual_sort_backtest(df)
    print_results(results)

    # 4. 保存结果
    print("[4/4] 保存结果...")
    metrics_path = os.path.join(OUTPUT_DIR, 'metrics.json')
    trades_path = os.path.join(OUTPUT_DIR, 'trades.json')
    nav_path = os.path.join(OUTPUT_DIR, 'nav.csv')

    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(trades_path, 'w') as f:
        json.dump(trades, f, indent=2, ensure_ascii=False)
    nav_df.to_csv(nav_path, index=False)

    total_t = time.time() - t_start
    print(f"\n✅ 完成! 耗时{total_t:.0f}s")
    print(f"  → 指标: {metrics_path}")
    print(f"  → 交易: {trades_path}")
    print(f"  → NAV: {nav_path}")


if __name__ == '__main__':
    run()
