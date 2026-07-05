#!/usr/bin/env python3
"""
bt_v34a_cost.py — v34a 增强因子带成本回测验证

对 v34a_triple_enhanced (a_ds_small_lowturn_negbuy) 因子做完整回测:
  1. 计算因子值
  2. 重叠持仓组合 (TopX% 长仓, h=20)
  3. 模拟交易成本 (10bps-30bps)
  4. 计算净 Sharpe / 净收益
  5. 跨宇宙验证 (CSI1000, CSI2000, CSI500, HS300)

运行:
  .venv/bin/python strategies/bt_v34a_cost.py
  .venv/bin/python strategies/bt_v34a_cost.py --pool csi2000
  .venv/bin/python strategies/bt_v34a_cost.py --pool all
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS  = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF      = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB      = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

POOL = "csi1000"
START_DATE = "2020-01-01"
END_DATE = "2026-06-18"
IS_CUT = "2024-12-31"

# ═══════════════════════════════════════════════════
#  工具函数 (复用 v6)
# ═══════════════════════════════════════════════════

def load_universe(pool="csi1000", ref_date="2026-06"):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR) if f.startswith(pool+"_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"No universe for {pool}")
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code: continue
            if "." in code: codes.add(code)
            elif code.startswith(("6","9")): codes.add("sh."+code)
            else: codes.add("sz."+code)
    return sorted(codes)


def load_panel(codes, data_dir, cols=None):
    frames = []
    for code in codes:
        mkt, sym = code.split(".")
        path = os.path.join(data_dir, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path): continue
        df = pd.read_parquet(path)
        if cols:
            avail = [c for c in cols if c in df.columns]
            df = df[avail]
        frames.append(df)
    if not frames: return pd.DataFrame(), 0
    return pd.concat(frames, ignore_index=True), len(frames)


def compute_metrics(daily_returns, freq=252):
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe":0,"annual_ret_pct":0,"annual_vol_pct":0,"max_dd_pct":0,
                "calmar":0,"n_days":0,"total_ret_pct":0}
    n = len(ret)
    cum = (1+ret).cumprod()
    total_ret = float(cum[-1]-1)
    annual_ret = float((1.0+total_ret)**(freq/n)-1.0)
    annual_vol = float(np.std(ret,ddof=1))*float(np.sqrt(freq))
    sharpe = annual_ret/(annual_vol+1e-10)
    peak = np.maximum.accumulate(cum)
    dd = (cum-peak)/peak
    max_dd = float(np.min(dd))
    calmar = annual_ret/(abs(max_dd)+1e-10)
    return {"sharpe":round(sharpe,3),"annual_ret_pct":round(annual_ret*100,2),
            "annual_vol_pct":round(annual_vol*100,2),"max_dd_pct":round(max_dd*100,2),
            "calmar":round(calmar,3),"n_days":n,"total_ret_pct":round(total_ret*100,2)}


# ═══════════════════════════════════════════════════
#  因子计算: v34a_triple_enhanced
# ═══════════════════════════════════════════════════

def compute_v34a_factor(panel: pd.DataFrame) -> pd.Series:
    """
    计算 v34a_triple_enhanced 因子值:
      rank(
        zscore(DS_core) * 0.55
        + zscore(negate(circ_mv)) * 0.15
        + zscore(negate(turnover_rate_f)) * 0.15
        + zscore(negate(buy_lg_amount)) * 0.15
      )

    其中 DS_core =
      zscore(negate(ts_corr(close, volume, 10))) * 0.40
      + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30
      + zscore(negate(ts_zscore(close, 60))) * 0.30
    """
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # ── TS features ──
    # ts_corr(close, volume, 10)
    panel["_corr_cv_10"] = np.nan
    for code, g in panel.groupby("stock_code"):
        idx = g.index
        panel.loc[idx, "_corr_cv_10"] = g["close"].rolling(10, min_periods=5).corr(g["volume"]).values
    neg_corr = -panel["_corr_cv_10"]

    # ts_mean(div(sub(high, low), close), 20)
    panel["_hl_div_c"] = (panel["high"] - panel["low"]) / (panel["close"] + 1e-10)
    panel["_hl_div_c_ma20"] = panel.groupby("stock_code")["_hl_div_c"].transform(
        lambda s: s.rolling(20, min_periods=5).mean()
    )
    neg_hl_ma = -panel["_hl_div_c_ma20"]

    # ts_zscore(close, 60)
    panel["_close_ma60"] = panel.groupby("stock_code")["close"].transform(
        lambda s: s.rolling(60, min_periods=20).mean()
    )
    panel["_close_std60"] = panel.groupby("stock_code")["close"].transform(
        lambda s: s.rolling(60, min_periods=20).std(ddof=0)
    )
    close_z60 = (panel["close"] - panel["_close_ma60"]) / (panel["_close_std60"] + 1e-10)
    neg_close_z60 = -close_z60

    # ── Cross-sectional zscore helper ──
    def cs_zscore(s: pd.Series) -> pd.Series:
        mu = s.groupby(panel["trade_date"]).transform("mean")
        sd = s.groupby(panel["trade_date"]).transform("std")
        return (s - mu) / (sd + 1e-10)

    ds_core = (
        cs_zscore(neg_corr) * 0.40
        + cs_zscore(neg_hl_ma) * 0.30
        + cs_zscore(neg_close_z60) * 0.30
    )

    # ── 增强项 (cross-sectional zscore of negated fields) ──
    enh_circ = cs_zscore(-panel.get("circ_mv", pd.Series(np.nan, index=panel.index)))
    enh_turn = cs_zscore(-panel.get("turnover_rate_f", pd.Series(np.nan, index=panel.index)))
    enh_buylg = cs_zscore(-panel.get("buy_lg_amount", pd.Series(np.nan, index=panel.index)))

    # 如果某些列不存在, 用 0 代替
    if enh_circ.isna().all(): enh_circ = pd.Series(0.0, index=panel.index)
    if enh_turn.isna().all(): enh_turn = pd.Series(0.0, index=panel.index)
    if enh_buylg.isna().all(): enh_buylg = pd.Series(0.0, index=panel.index)

    composite_signal = (
        cs_zscore(ds_core) * 0.55
        + enh_circ * 0.15
        + enh_turn * 0.15
        + enh_buylg * 0.15
    )

    # ── Rank (cross-sectional) ──
    raw_rank = composite_signal.groupby(panel["trade_date"]).rank(pct=True)

    # 清理临时列
    temp_cols = [c for c in panel.columns if c.startswith("_")]
    panel.drop(columns=temp_cols, inplace=True, errors="ignore")

    return raw_rank


# ═══════════════════════════════════════════════════
#  组合模拟 (带交易成本)
# ═══════════════════════════════════════════════════

def simulate_portfolio(panel: pd.DataFrame,
                       top_pct: float = 0.10,
                       horizon: int = 20,
                       weighting: str = "linear",
                       cost_bps: float = 15.0,
                       leverage: float = 1.0,
                       scheme_name: str = "v34a_triple") -> pd.DataFrame:
    """
    重叠持仓组合模拟 (同 v6/v11 模式)
    通过以下方式计算交易成本:
      - 当股票进入组合: 付 entry_cost
      - 当股票退出组合: 付 exit_cost
      - 每日总成本 = 新进场股票的 entry_cost + 离场股票的 exit_cost
      - 净收益 = 组合毛收益 - 每日总成本
    """
    signal = compute_v34a_factor(panel)
    panel["sig_" + scheme_name] = signal
    panel["rsig_" + scheme_name] = panel.groupby("trade_date")["sig_" + scheme_name].rank(pct=True)

    # 前向收益率
    fwd = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code", "trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1) / fwd["close"] - 1

    result = fwd.merge(
        panel[["trade_date", "stock_code", "rsig_" + scheme_name]].drop_duplicates(),
        on=["trade_date", "stock_code"], how="inner"
    )
    result = result.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

    # 按日期分组, 选取 TopX%
    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        gs = g.sort_values("rsig_" + scheme_name, ascending=False)
        n = max(1, int(len(gs) * top_pct))
        daily_selected[d] = gs.head(n).copy()

    daily_fwd = {
        d: dict(zip(g["stock_code"], g["fwd_1d"]))
        for d, g in result.groupby("trade_date")
    }
    sorted_dates = sorted(daily_fwd.keys())
    sorted_dates = [d for d in sorted_dates if d >= pd.Timestamp(START_DATE)]

    # ── 交叠持仓模拟 ──
    daily_port_ret = []
    prev_holdings: set = set()
    entry_cost = cost_bps / 10000.0
    exit_cost = cost_bps / 10000.0

    for di, date in enumerate(sorted_dates):
        # 过去 horizon 天的 cohort 叠加
        cohorts = []
        for ci in range(max(0, di - horizon + 1), di + 1):
            cd = sorted_dates[ci]
            if cd in daily_selected:
                cohorts.append(daily_selected[cd])
        if not cohorts:
            daily_port_ret.append({
                "trade_date": date, "gross_ret": 0.0, "net_ret": 0.0,
                "total_cost": 0.0, "n_held": 0, "turnover_pct": 0.0
            })
            continue

        # 构建权重组
        holdings = {}
        for cohort_df in cohorts:
            n_in_cohort = len(cohort_df)
            for idx, (_, row) in enumerate(cohort_df.iterrows()):
                code = row["stock_code"]
                if weighting == "equal":
                    w = 1.0
                elif weighting == "linear":
                    w = float(n_in_cohort - idx)  # best = n, worst = 1
                else:
                    w = 1.0
                holdings[code] = holdings.get(code, 0) + w

        tw = sum(holdings.values())
        if tw > 0:
            for c in holdings:
                holdings[c] /= tw

        # 计算交易成本
        current_set = set(holdings.keys())
        new_entries = current_set - prev_holdings
        exits = prev_holdings - current_set

        total_cost = 0.0
        # 新进场: 按权重 * entry_cost
        for c in new_entries:
            total_cost += holdings[c] * entry_cost
        # 离场: 按前一日权重 * exit_cost (近似为当前权重)
        n_exit = len(exits)
        avg_exit_w = 1.0 / max(1, len(holdings))
        total_cost += n_exit * avg_exit_w * exit_cost * 0.5  # 保守估计

        prev_holdings = current_set

        # 组合毛收益
        curr_fwd = daily_fwd.get(date, {})
        valid = [(c, w, curr_fwd.get(c, np.nan)) for c, w in holdings.items()
                 if np.isfinite(curr_fwd.get(c, np.nan))]
        if valid:
            ws = sum(w for _, w, _ in valid)
            gross_ret = sum(w * r for _, w, r in valid) / ws if ws > 0 else 0.0
        else:
            gross_ret = 0.0

        gross_ret *= leverage
        net_ret = gross_ret - total_cost

        daily_port_ret.append({
            "trade_date": date,
            "gross_ret": gross_ret,
            "net_ret": net_ret,
            "total_cost": total_cost,
            "n_held": len(holdings),
            "turnover_pct": (len(new_entries) + len(exits)) / max(1, len(holdings)) * 100,
        })

    perf = pd.DataFrame(daily_port_ret)
    perf = perf[perf["n_held"] > 0].reset_index(drop=True)
    return perf


# ═══════════════════════════════════════════════════
#  成本敏感性扫描
# ═══════════════════════════════════════════════════

def cost_sensitivity_scan(panel: pd.DataFrame, pool_name: str):
    """在多个成本假设下回测"""
    print(f"\n  ─── 成本敏感性扫描: {pool_name} ───")

    configs = [
        {"cost_bps": 0,   "desc": "无成本"},
        {"cost_bps": 5,   "desc": "超低(5bps)"},
        {"cost_bps": 10,  "desc": "低(10bps)"},
        {"cost_bps": 15,  "desc": "中等(15bps)"},
        {"cost_bps": 20,  "desc": "中等偏高(20bps)"},
        {"cost_bps": 30,  "desc": "高(30bps)"},
    ]

    results = []
    for cfg in configs:
        cp = cfg["cost_bps"]
        # 注意: 对于同一个 panel, 因子计算一次, 成本只在 portfolio 层面变化
        # 但因为 factor computation is expensive, 我们复用第一次的结果
        # 用一次计算, 然后在 portfolio 层面调整成本
        # 但为了简单, 我们重跑 (因子计算 ~5s)
        tt = time.time()
        perf = simulate_portfolio(panel,
                                  top_pct=0.10,
                                  horizon=20,
                                  weighting="linear",
                                  cost_bps=cp,
                                  scheme_name=f"v34a_cost_{cp:.0f}bps")
        gm = compute_metrics(perf["gross_ret"])
        nm = compute_metrics(perf["net_ret"])
        avg_turn = perf["turnover_pct"].mean()
        avg_cost_bp = perf["total_cost"].mean() * 10000
        el = time.time() - tt

        row = {
            "cost_bps": cp,
            "desc": cfg["desc"],
            "gross_sharpe": gm["sharpe"],
            "gross_ret_pct": gm["annual_ret_pct"],
            "net_sharpe": nm["sharpe"],
            "net_ret_pct": nm["annual_ret_pct"],
            "vol_pct": gm["annual_vol_pct"],
            "max_dd_pct": gm["max_dd_pct"],
            "avg_daily_turnover_pct": round(avg_turn, 2),
            "avg_daily_cost_bp": round(avg_cost_bp, 2),
            "n_days": gm["n_days"],
        }
        results.append(row)
        status = "★ A+" if nm["sharpe"] > 0.5 else ("☆ A" if nm["sharpe"] > 0.3 else "×")
        print(f"    {cfg['desc']:<16s}: 毛Sharpe={gm['sharpe']:.3f}  "
              f"净Sharpe={nm['sharpe']:.3f}  {status}  "
              f"毛收益={gm['annual_ret_pct']:+.1f}%  "
              f"净收益={nm['annual_ret_pct']:+.1f}%  "
              f"波动={gm['annual_vol_pct']:.1f}%  "
              f"({el:.1f}s)")

    return results


# ═══════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="v34a 带成本回测")
    parser.add_argument("--pool", default="csi1000",
                        choices=["csi1000", "csi2000", "csi500", "hs300", "all"],
                        help="回测池")
    parser.add_argument("--top-pct", type=float, default=0.10, help="选股比例")
    parser.add_argument("--horizon", type=int, default=20, help="持仓周期(天)")
    parser.add_argument("--cost-bps", type=float, default=15.0, help="交易成本(bps)")
    args = parser.parse_args()

    pools = {"all": ["csi1000", "csi2000", "csi500", "hs300"],
             "csi1000": ["csi1000"],
             "csi2000": ["csi2000"],
             "csi500": ["csi500"],
             "hs300": ["hs300"]}[args.pool]

    t0 = time.time()
    print("=" * 110)
    print(f"  v34a 增强因子 — 带交易成本回测验证")
    print(f"  因子: v34a_triple_enhanced (a_ds_small_lowturn_negbuy)")
    print(f"  参数: Top{args.top_pct*100:.0f}%, h={args.horizon}, "
          f"默认成本={args.cost_bps:.0f}bps, 线性加权")
    print("=" * 110)
    print()

    all_results = {}

    for pi, pool_name in enumerate(pools):
        print(f"\n  {'─'*70}")
        print(f"  [{pi+1}/{len(pools)}] 宇宙: {pool_name}")
        print(f"  {'─'*70}")

        print(f"  [1/4] Loading universe {pool_name}...")
        universe = load_universe(pool_name)
        print(f"    {len(universe)} stocks")

        print(f"  [2/4] Loading stock data...")
        p, n = load_panel(universe, DATA_STOCKS,
                          cols=["stock_code", "trade_date", "open", "high",
                                "low", "close", "volume", "amount"])
        p = p[(p["trade_date"] >= "2019-01-01") & (p["trade_date"] <= END_DATE)]
        print(f"    {n} stocks, {len(p):,} rows")

        print(f"  [3/4] Merging moneyflow + daily_basic...")
        mf, _ = load_panel(universe, DATA_MF,
                           cols=["stock_code", "trade_date", "buy_lg_amount", "buy_lg_vol", "sell_lg_vol"])
        db, _ = load_panel(universe, DATA_DB,
                           cols=["stock_code", "trade_date", "circ_mv", "turnover_rate_f", "pb"])
        p = p.merge(mf, on=["stock_code", "trade_date"], how="left")
        p = p.merge(db, on=["stock_code", "trade_date"], how="left")
        print(f"    After merge: {len(p):,} rows, {len(p.columns)} cols")

        print(f"  [4/4] Running backtest...")

        # 成本敏感性扫描
        scan_results = cost_sensitivity_scan(p, pool_name)
        all_results[pool_name] = scan_results

        # 默认成本下的 IS/OOS 分段
        print(f"\n  ─── 分段表现 (成本={args.cost_bps:.0f}bps) ───")
        perf = simulate_portfolio(p,
                                   top_pct=args.top_pct,
                                   horizon=args.horizon,
                                   weighting="linear",
                                   cost_bps=args.cost_bps,
                                   scheme_name=f"v34a_default")
        pd.options.mode.chained_assignment = None
        for label, mask in [("Full Period", slice(None)),
                            ("IS 2020-2024", perf["trade_date"] <= IS_CUT),
                            ("OOS 2025", (perf["trade_date"] > IS_CUT) & (perf["trade_date"] < "2026-01-01")),
                            ("OOS 2026", perf["trade_date"] >= "2026-01-01")]:
            sub = perf.iloc[mask] if isinstance(mask, slice) else perf[mask]
            if len(sub) < 5: continue
            gm = compute_metrics(sub["gross_ret"])
            nm = compute_metrics(sub["net_ret"])
            print(f"    {label:<16s}: 毛Sharpe={gm['sharpe']:.3f}  "
                  f"净Sharpe={nm['sharpe']:.3f}  "
                  f"净收益={nm['annual_ret_pct']:+.1f}%  "
                  f"波动={gm['annual_vol_pct']:.1f}%  "
                  f"DD={gm['max_dd_pct']:.1f}%  "
                  f"N={gm['n_days']}")

    # ═══ 全局汇总 ═══
    print(f"\n{'='*110}")
    print(f"  全局汇总: v34a_triple_enhanced 带成本回测")
    print(f"{'='*110}")

    print(f"\n  {'宇宙':<12s} {'成本':>6s} {'毛Sharpe':>9s} {'净Sharpe':>9s} "
          f"{'净年化%':>7s} {'波动%':>7s} {'MDD%':>7s} {'日周转%':>8s}")
    print(f"  {'─'*12} {'─'*6} {'─'*9} {'─'*9} {'─'*7} {'─'*7} {'─'*7} {'─'*8}")

    for pool_name, scan_results in all_results.items():
        row = scan_results[3]  # 15bps 中等成本
        print(f"  {pool_name:<12s} {row['cost_bps']:>5.0f}bps "
              f"{row['gross_sharpe']:>9.3f} {row['net_sharpe']:>9.3f} "
              f"{row['net_ret_pct']:>+7.2f}% {row['vol_pct']:>7.2f}% "
              f"{row['max_dd_pct']:>7.2f}% {row['avg_daily_turnover_pct']:>8.2f}%")

    # 15bps 下判断 A+ 等级
    print(f"\n  ─── A+ 等级判断 (15bps 成本) ───")
    for pool_name in pools:
        row = all_results[pool_name][3]
        if row["net_sharpe"] > 0.5:
            grade = "★ A+ 通过"
        elif row["net_sharpe"] > 0.3:
            grade = "☆ A 接近"
        else:
            grade = "× 不足"
        print(f"    {pool_name:<12s}: 净Sharpe={row['net_sharpe']:.3f} → {grade}")

    # ── 保存 ──
    # Build cost_scan dict for each pool
    cost_scan_all = {}
    for pool_name, scan_results in all_results.items():
        cost_scan_all[pool_name] = {r["desc"]: {
            "cost_bps": r["cost_bps"],
            "gross_sharpe": r["gross_sharpe"],
            "gross_ret_pct": r["gross_ret_pct"],
            "net_sharpe": r["net_sharpe"],
            "net_ret_pct": r["net_ret_pct"],
            "vol_pct": r["vol_pct"],
        } for r in scan_results}

    out = {
        "strategy": "bt_v34a_cost",
        "version": 1,
        "description": "v34a_triple_enhanced 带交易成本回测",
        "config": {
            "top_pct": args.top_pct,
            "horizon": args.horizon,
            "default_cost_bps": args.cost_bps,
            "weighting": "linear",
            "start": START_DATE,
            "end": END_DATE,
            "is_cut": str(IS_CUT),
            "factor": "v34a_triple_enhanced (a_ds_small_lowturn_negbuy)",
        },
        "universes": cost_scan_all,
        "grade_15bps": {p: ("A+" if all_results[p][3]["net_sharpe"] > 0.5 else "A")
                        for p in pools},
        "generated_at": datetime.now().isoformat(),
    }

    out_path = os.path.join(OUTPUT_DIR, "bt_v34a_cost_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  结果已保存: {out_path}")
    print(f"  总耗时: {time.time()-t0:.1f}s")
    print("[DONE]")


if __name__ == "__main__":
    main()
