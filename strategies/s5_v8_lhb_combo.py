#!/usr/bin/env python3
"""
S5 + v8_best + LHB 三重融合策略 — 综合回测
==========================================

核心逻辑:
  S5动量低波 (35%) + v8_best价值动量 (35%) + LHB事件驱动 (20%) + 稳定性 (10%)

数据源:
  - v8因子信号: factor/v8_20260623_因子综合评价与最优策略发布/daily_data/FACTOR_SIGNALS_CSI500.parquet
  - LHB龙虎榜数据: data/tushare/lhb_detail/lhb_detail_full.parquet
  - 5日收益: data/fwd_ret_5d.parquet
  - 基准: data/benchmark/benchmark_zz500.parquet

使用方法:
  python strategies/s5_v8_lhb_combo.py

输出: output/s5_v8_lhb_combo/ 目录
"""

import sys, os, warnings, json, time
from pathlib import Path
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUTPUT_DIR = ROOT / "output" / "s5_v8_lhb_combo"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIG = {
    "pool": "csi500",
    "top_n": 50,
    "holding_days": 5,
    "cost_pct": 0.15,
    "start": "2021-01-04",
    "end": "2026-06-09",
    "w_s5": 0.35,
    "w_v8": 0.35,
    "w_lhb": 0.20,
    "w_stable": 0.10,
    "s5_factors": {
        "mom_5": 0.20, "mom_10": 0.20, "high_pct_52w": 0.20,
        "low_vol_20": 0.20, "buy_ratio": 0.20,
    },
    "v8_factors": {
        "pb_inv": 0.25, "high_pct_52w": 0.25,
        "vwap_ratio": 0.20, "mom_10": 0.15, "pe_inv": 0.15,
    },
    "lhb_lookback": 5,
    "lhb_boost": 0.15,
}


def load_v8_signals():
    fp = ROOT / "factor/v8_20260623_因子综合评价与最优策略发布/daily_data/FACTOR_SIGNALS_CSI500.parquet"
    df = pd.read_parquet(fp)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)


def load_lhb():
    fp = ROOT / "data/tushare/lhb_detail/lhb_detail_full.parquet"
    lhb = pd.read_parquet(fp)
    lhb["dt"] = pd.to_datetime(lhb["上榜日"])
    def mc(c):
        n = str(c).strip()
        if n.startswith("6"): return f"sh.{n}"
        elif n.startswith("0") or n.startswith("3"): return f"sz.{n}"
        else: return f"sz.{n}"
    lhb["stock_code"] = lhb["代码"].apply(mc)
    # 只保留机构买入+净买额>0
    lhb = lhb[(lhb["龙虎榜净买额"] > 0) & (lhb["解读"].str.contains("机构买入", na=False))].copy()
    print(f"  LHB机构买入正净额事件: {len(lhb):,}条, {lhb['stock_code'].nunique()}只股票")
    return lhb[["stock_code", "dt"]].drop_duplicates()


def load_fwd_ret():
    df = pd.read_parquet(ROOT / "data/fwd_ret_5d.parquet")
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["fwd_ret_5"] = df["fwd_ret"] / 100.0
    return df[["trade_date", "stock_code", "fwd_ret_5"]]


def load_benchmark():
    df = pd.read_parquet(ROOT / "data/benchmark/benchmark_zz500.parquet")
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["bm_ret"] = df["daily_return"]
    return df[["trade_date", "bm_ret"]]


def compute_lhb_boost(trade_date, stock_codes, lhb_events):
    td = pd.Timestamp(trade_date)
    mask = (lhb_events["dt"] >= td - pd.Timedelta(days=CONFIG["lhb_lookback"]*2)) & \
           (lhb_events["dt"] < td)
    recent_set = set(lhb_events.loc[mask, "stock_code"].unique())
    boost = np.zeros(len(stock_codes))
    for i, sc in enumerate(stock_codes):
        if sc in recent_set:
            boost[i] = CONFIG["lhb_boost"]
    return boost


def backtest():
    t0 = time.time()
    print("=" * 60)
    print("S5 + v8_best + LHB 三重融合策略 回测")
    print(f"权重: S5={CONFIG['w_s5']:.0%} + v8={CONFIG['w_v8']:.0%} + "
          f"LHB={CONFIG['w_lhb']:.0%} + 稳定={CONFIG['w_stable']:.0%}")
    print(f"池: {CONFIG['pool']}, Top{CONFIG['top_n']}, "
          f"持有{CONFIG['holding_days']}天, 成本{CONFIG['cost_pct']:.2f}%")
    print("=" * 60)

    print("\n[1/4] 加载数据...")
    panel = load_v8_signals()
    print(f"  v8信号: {len(panel):,}行, {panel['trade_date'].nunique()}天, "
          f"{panel['stock_code'].nunique()}只股票")
    lhb = load_lhb()
    fwd = load_fwd_ret()
    bm = load_benchmark()
    panel = panel.merge(fwd, on=["trade_date", "stock_code"], how="left")
    print(f"  合并fwd_ret后: {len(panel):,}行")
    panel = panel[(panel["trade_date"] >= CONFIG["start"]) & (panel["trade_date"] <= CONFIG["end"])].copy()
    print(f"  时间窗口: {len(panel):,}行, {panel['trade_date'].nunique()}天")

    print("\n[2/4] 交易日历...")
    dates = sorted(panel["trade_date"].unique())
    rebal_dates = [dates[0]]
    for d in dates[1:]:
        if (d - rebal_dates[-1]).days >= CONFIG["holding_days"]:
            rebal_dates.append(d)
    print(f"  交易日: {len(dates)}, 调仓日: {len(rebal_dates)}")

    print("\n[3/4] 逐期回测...")
    results = []
    strat_nav = 1.0
    bm_nav = 1.0

    for pi, entry_date in enumerate(rebal_dates):
        entry_idx = dates.index(entry_date)
        exit_idx = min(entry_idx + CONFIG["holding_days"], len(dates) - 1)

        day_data = panel[panel["trade_date"] == entry_date].copy()
        if len(day_data) < 50:
            continue
        sc = day_data["stock_code"].values

        # S5评分
        s5_factors = [f for f in CONFIG["s5_factors"] if f in day_data.columns]
        s5_w = np.array([CONFIG["s5_factors"][f] for f in s5_factors])
        s5_w = s5_w / s5_w.sum()
        s5_raw = sum(day_data[f].values * w for f, w in zip(s5_factors, s5_w))
        s5_rank = pd.Series(s5_raw).rank(pct=True).values

        # v8_best评分
        v8_factors = [f for f in CONFIG["v8_factors"] if f in day_data.columns]
        v8_w = np.array([CONFIG["v8_factors"][f] for f in v8_factors])
        v8_w = v8_w / v8_w.sum()
        v8_raw = sum(day_data[f].values * w for f, w in zip(v8_factors, v8_w))
        v8_rank = pd.Series(v8_raw).rank(pct=True).values

        # 稳定性
        stable_raw = day_data["turnover_reverse"].values if "turnover_reverse" in day_data.columns else np.ones(len(sc))*0.5
        stable_rank = pd.Series(stable_raw).rank(pct=True).values

        # LHB加分
        lhb_boost = compute_lhb_boost(entry_date, sc, lhb)

        # 综合评分
        composite = (s5_rank * CONFIG["w_s5"] + v8_rank * CONFIG["w_v8"] +
                     stable_rank * CONFIG["w_stable"] + lhb_boost)

        day_data["signal"] = composite
        day_data = day_data.sort_values("signal", ascending=False)
        picks = day_data.head(CONFIG["top_n"]).copy()
        n_picks = len(picks)
        if n_picks < 5:
            continue

        period_ret = picks["fwd_ret_5"].mean()
        period_ret_net = period_ret - CONFIG["cost_pct"] / 100.0
        bm_ret = bm[(bm["trade_date"] >= entry_date) & (bm["trade_date"] <= dates[exit_idx])]["bm_ret"].sum()
        strat_nav *= (1 + period_ret_net)
        bm_nav *= (1 + bm_ret)

        results.append({
            "period": pi+1, "entry": str(entry_date.date()),
            "exit": str(dates[exit_idx].date()),
            "n_picks": n_picks,
            "period_ret": round(float(period_ret), 4),
            "period_ret_net": round(float(period_ret_net), 4),
            "bm_ret": round(float(bm_ret), 4),
            "excess_ret": round(float(period_ret_net - bm_ret), 4),
            "strat_nav": round(float(strat_nav), 4),
            "bm_nav": round(float(bm_nav), 4),
        })
        if (pi+1) % 30 == 0 or pi == 0:
            print(f"  期{pi+1}: {entry_date.date()}~{dates[exit_idx].date()} "
                  f"选{n_picks}只, 收益={period_ret_net:.2%}, BM={bm_ret:.2%}, "
                  f"超额={period_ret_net-bm_ret:.2%}, Nav={strat_nav:.4f}")

    print("\n[4/4] 计算指标...")
    df = pd.DataFrame(results)
    n_periods = len(df)
    if n_periods == 0:
        print("错误: 无回测结果")
        return None

    rets = df["period_ret_net"].values
    bm_rets = df["bm_ret"].values
    avg_ret = np.mean(rets)
    std_ret = np.std(rets, ddof=1)
    periods_per_year = 250 / CONFIG["holding_days"]
    ann_ret = avg_ret * periods_per_year
    ann_vol = std_ret * np.sqrt(periods_per_year)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

    strat_navs = df["strat_nav"].values
    peak = np.maximum.accumulate(strat_navs)
    dd = (strat_navs - peak) / peak
    mdd = np.min(dd) if len(dd) > 0 else 0
    win_rate = (rets > 0).mean()

    bm_avg = np.mean(bm_rets)
    bm_std = np.std(bm_rets, ddof=1)
    bm_ann_ret = bm_avg * periods_per_year
    bm_sharpe = bm_ann_ret / (bm_std * np.sqrt(periods_per_year)) if bm_std > 0 else 0

    bm_navs = df["bm_nav"].values
    bm_peak = np.maximum.accumulate(bm_navs)
    bm_dd = (bm_navs - bm_peak) / bm_peak
    bm_mdd = np.min(bm_dd) if len(bm_dd) > 0 else 0

    excess_total = results[-1]["excess_ret"] if results else 0

    metrics = {
        "strategy": "S5+v8_best+LHB",
        "period": f"{CONFIG['start']} ~ {CONFIG['end']}",
        "n_periods": n_periods,
        "total_return_pct": round(float((strat_nav - 1) * 100), 2),
        "bm_total_return_pct": round(float((bm_nav - 1) * 100), 2),
        "excess_return_pct": round(float(excess_total), 2),
        "ann_return_pct": round(float(ann_ret * 100), 2),
        "ann_vol_pct": round(float(ann_vol * 100), 2),
        "sharpe": round(float(sharpe), 3),
        "max_drawdown_pct": round(float(mdd * 100), 2),
        "calmar": round(float(ann_ret / (-mdd) if mdd < 0 else 0), 3),
        "win_rate_pct": round(float(win_rate * 100), 2),
        "avg_period_ret_pct": round(float(avg_ret * 100), 3),
        "bm_ann_return_pct": round(float(bm_ann_ret * 100), 2),
        "bm_sharpe": round(float(bm_sharpe), 3),
        "bm_max_drawdown_pct": round(float(bm_mdd * 100), 2),
        "config": {k: v for k, v in CONFIG.items() if not isinstance(v, dict)},
    }

    df["year"] = df["entry"].str[:4]
    for yr in sorted(df["year"].unique()):
        yr_data = df[df["year"] == yr]
        yr_rets = yr_data["period_ret_net"].values
        yr_ann = yr_rets.mean() * periods_per_year
        yr_sharpe = yr_ann / (yr_rets.std(ddof=1) * np.sqrt(periods_per_year)) if yr_rets.std(ddof=1) > 0 else 0
        metrics[f"year_{yr}"] = {"ann_ret_pct": round(float(yr_ann*100),2), "sharpe": round(float(yr_sharpe),3), "n_periods": int(len(yr_data))}

    elapsed = time.time() - t0
    metrics["elapsed_sec"] = round(elapsed, 1)

    print("\n" + "="*60)
    print("📊 回测结果")
    print("="*60)
    print(f"总收益: 策略={metrics['total_return_pct']:.2f}% vs 基准={metrics['bm_total_return_pct']:.2f}%")
    print(f"年化: {metrics['ann_return_pct']:.2f}% (波动{metrics['ann_vol_pct']:.2f}%)")
    print(f"Sharpe: {metrics['sharpe']:.3f} (基准: {metrics['bm_sharpe']:.3f})")
    print(f"最大回撤: {metrics['max_drawdown_pct']:.2f}%, Calmar: {metrics['calmar']:.3f}")
    print(f"胜率: {metrics['win_rate_pct']:.1f}%, 期数: {metrics['n_periods']}")
    print(f"耗时: {elapsed:.1f}秒")

    for yr in sorted([k for k in metrics if k.startswith("year_")]):
        yd = metrics[yr]
        print(f"  {yr}: 年化{yd['ann_ret_pct']:.2f}% Sharpe={yd['sharpe']:.3f} ({yd['n_periods']}期)")

    out = {"metrics": metrics, "period_results": results}
    with open(OUTPUT_DIR / "backtest_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    nav_list = [{"date": r["entry"], "strat": r["strat_nav"], "bm": r["bm_nav"]} for r in results]
    pd.DataFrame(nav_list).to_csv(OUTPUT_DIR / "nav.csv", index=False)
    print(f"\n结果已保存: {OUTPUT_DIR}")
    return out


if __name__ == "__main__":
    backtest()
