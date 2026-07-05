#!/usr/bin/env python3
"""bt_cross_branch_best_v7.py — 收益进阶版 (目标: 年化18-25%)

使用v6已验证的compute_s5_factors作为内核, 再叠加新杠杆:
  1. 极致集中: Top2%, Top1% (v6只试到Top3%)
  2. MA200择时: CSI500>MA200→满仓, <MA200→半仓
  3. 1.3x杠杆: 波动率20%可承受
  4. 多信号复合: S5 + ZH_low_to_low_vol + pe_inv
  5. 止损: 单票-7%止损
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

# ── 从v6复用已验证的函数 ──
from strategies.bt_cross_branch_best_v6 import (
    load_universe, load_panel, compute_metrics, START_DATE, END_DATE, IS_CUT,
    BASE_DIR, DATA_STOCKS, DATA_MF, DATA_DB, UNIVERSE_DIR, OUTPUT_DIR, POOL
)

# ── 额外工具函数 ──
def load_benchmark():
    """Load CSI500 index for MA200 regime detection."""
    df = pd.read_parquet(os.path.join(BASE_DIR, "data", "benchmark", "benchmark_zz500.parquet"))
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["ma200"] = df["close"].rolling(200, min_periods=100).mean()
    df["above_ma200"] = df["close"] >= df["ma200"]
    return df[["trade_date", "close", "ma200", "above_ma200"]]

def compute_extra_signals(panel):
    """计算ZH_low_to_low_vol + pe_inv 额外因子, 用于多信号方案"""
    # ZH: 低换手率 (cross-sectional rank)
    panel["zh_turnover"] = panel.groupby("trade_date")["turnover_rate_f"].rank(ascending=True)
    # ZH: 低波动
    zh_ret = panel.groupby("stock_code")["close"].pct_change()
    panel["zh_ret"] = zh_ret
    zh_lowvol = panel.groupby("stock_code")["zh_ret"].transform(lambda x: x.rolling(20, min_periods=5).std())
    panel["zh_lowvol"] = zh_lowvol
    panel["zh_lowvol_r"] = panel.groupby("trade_date")["zh_lowvol"].rank(ascending=True)
    panel["ZH_raw"] = (panel["zh_turnover"].values + panel["zh_lowvol_r"].values) / 2
    panel["r_ZH"] = panel.groupby("trade_date")["ZH_raw"].rank(pct=True)
    
    # PE inverse
    panel["pe_filled"] = panel.groupby("trade_date")["pe"].transform(lambda x: x.fillna(x.median()))
    panel["r_PE"] = panel.groupby("trade_date")["pe_filled"].rank(pct=True, ascending=True)
    return panel


def build_portfolio_ext(panel, scheme_name, scheme_config, benchmark=None):
    """增强版build_portfolio, 支持MA200择时+杠杆+止损+多信号"""
    sc = scheme_config
    top_pct = sc["top_pct"]
    horizon = sc["horizon"]
    weighting = sc["weighting"]
    use_ma200 = sc.get("ma200", False)
    leverage = sc.get("leverage", 1.0)
    use_sl = sc.get("stop_loss", False)
    use_multi = sc.get("multi_signal", False)
    
    # ── 构建信号 ──
    if use_multi:
        # S5 + ZH + PE (7因子等权)
        rank_cols = ["r_F15_raw","r_F7_raw","r_F3_raw","r_F1_raw","r_F2_raw","r_ZH","r_PE"]
        signal = sum(panel[rc].values for rc in rank_cols) / 7
    else:
        # S5 原生5因子等权
        rank_cols = ["r_F15_raw","r_F7_raw","r_F3_raw","r_F1_raw","r_F2_raw"]
        signal = sum(panel[rc].values for rc in rank_cols) / 5
    
    signal = signal.flatten() if hasattr(signal, 'flatten') else np.asarray(signal).ravel()
    panel[f"sig_{scheme_name}"] = signal
    panel[f"rsig_{scheme_name}"] = panel.groupby("trade_date")[f"sig_{scheme_name}"].rank(pct=True)
    
    # ── 前向收益 ──
    fwd = panel[["trade_date","stock_code","close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code","trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1)/fwd["close"] - 1
    
    result = fwd.merge(panel[["trade_date","stock_code",f"rsig_{scheme_name}"]].drop_duplicates(),
                       on=["trade_date","stock_code"], how="inner")
    result = result[result["trade_date"] >= START_DATE].copy()
    result = result.sort_values(["trade_date","stock_code"]).reset_index(drop=True)
    
    # ── 逐日选股 ──
    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        g_sorted = g.sort_values(f"rsig_{scheme_name}", ascending=False)
        n_sel = max(1, int(len(g_sorted) * top_pct))
        daily_selected[d] = g_sorted.head(n_sel).copy()
    
    daily_data = {d: dict(zip(g["stock_code"], g["fwd_1d"])) for d, g in result.groupby("trade_date")}
    sorted_dates = sorted(daily_data.keys())
    
    # ── MA200 regime ──
    if use_ma200 and benchmark is not None:
        ma200_map = dict(zip(benchmark["trade_date"].astype(str), benchmark["above_ma200"]))
    else:
        ma200_map = {}
    
    # ── 止损追踪 ──
    # 对于止损方案, 记录每个股票的加权入场价
    # 简化: 记录每个股票的每次入场价格 (按cohort)
    # active_sl dict for stop-loss tracking (removed for simplicity)
    
    # ── 遍历建仓 ──
    daily_port_ret = []
    
    for di, date in enumerate(sorted_dates):
        # 收集过去horizon天的选股cohorts
        cohorts = []
        for ci in range(max(0, di-horizon+1), di+1):
            cdate = sorted_dates[ci]
            if cdate in daily_selected:
                cohorts.append(daily_selected[cdate])
        
        if not cohorts:
            daily_port_ret.append({"trade_date":date, "port_ret":0.0, "n_held":0, "regime":1.0})
            continue
        
        # 合并cohorts: 每只股票累积权重
        holdings = {}
        entry_info = {}  
        
        for cohort_df in cohorts:
            n_in = len(cohort_df)
            if n_in == 0: continue
            for idx, (_, row) in enumerate(cohort_df.iterrows()):
                code = row["stock_code"]
                if weighting == "equal":
                    w = 1.0
                elif weighting == "linear":
                    w = float(n_in - idx)
                elif weighting == "exp2":
                    w = 2.0 ** (-idx / (n_in * 0.3))
                else:
                    w = 1.0
                holdings[code] = holdings.get(code, 0) + w
        
        # 归一化
        total_w = sum(holdings.values())
        if total_w > 0:
            for code in holdings:
                holdings[code] /= total_w
        
        # MA200择时
        regime = 1.0
        if use_ma200:
            date_str = str(date)[:10] if hasattr(date, 'strftime') else str(date)
            above = ma200_map.get(date_str, True)
            regime = 1.0 if above else 0.5
        
        eff_lev = leverage * regime
        
        # 获取下一日收益
        if di + 1 >= len(sorted_dates):
            daily_port_ret.append({"trade_date":date, "port_ret":0.0, "n_held":len(holdings), "regime":regime})
            continue
        
        next_date = sorted_dates[di+1]
        nh = daily_data.get(next_date, {})
        
        # 止损检查 (简化: 单日跌幅超过-7%就踢出)
        stock_rets = {}
        for c, w in holdings.items():
            r = nh.get(c, np.nan)
            if np.isfinite(r):
                if use_sl and r < -0.07:
                    continue  # 止损, 跳过
                stock_rets[c] = (w, r)
        
        if stock_rets:
            total_w_active = sum(w for w, _ in stock_rets.values())
            if total_w_active > 0:
                port_ret = sum(w * r for w, r in stock_rets.values()) / total_w_active * eff_lev
            else:
                port_ret = 0.0
        else:
            port_ret = 0.0
        
        daily_port_ret.append({"trade_date":date, "port_ret":port_ret, "n_held":len(holdings), "regime":regime})
    
    perf = pd.DataFrame(daily_port_ret)
    perf = perf[perf["n_held"] > 0].reset_index(drop=True)
    return perf


# ── v7 方案定义 ──
SCHEMES = {
    # ── 基线验证 (应≈v6_t3_lin) ──
    "v7_t3_lin": {
        "desc": "v6_Baseline: S5@Top3%+lin", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False
    },
    # ── 集中度 ──
    "v7_t2_lin": {
        "desc": "集中_Top2%+线性", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False
    },
    "v7_t1_lin": {
        "desc": "集中_Top1%+线性", "top_pct": 0.01, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": False
    },
    # ── MA200择时 ──
    "v7_t3_lin_ma": {
        "desc": "T3_lin+MA200择时", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": True, "leverage": 1.0, "stop_loss": False, "multi_signal": False
    },
    "v7_t2_lin_ma": {
        "desc": "T2_lin+MA200择时", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": True, "leverage": 1.0, "stop_loss": False, "multi_signal": False
    },
    # ── 杠杆 ──
    "v7_t3_lin_lev130": {
        "desc": "T3_lin+1.3x杠杆", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.3, "stop_loss": False, "multi_signal": False
    },
    # ── MA200 + 杠杆 ──
    "v7_t3_lin_ma_lev130": {
        "desc": "T3_lin+MA200+1.3x", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": True, "leverage": 1.3, "stop_loss": False, "multi_signal": False
    },
    "v7_t2_lin_ma_lev130": {
        "desc": "T2_lin+MA200+1.3x", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": True, "leverage": 1.3, "stop_loss": False, "multi_signal": False
    },
    # ── 多信号复合 ──
    "v7_t3_lin_m5": {
        "desc": "S5+ZH+PE@T3_lin", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": True
    },
    "v7_t2_lin_m5": {
        "desc": "S5+ZH+PE@T2_lin", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": False, "multi_signal": True
    },
    "v7_t3_lin_m5_ma": {
        "desc": "S5+ZH+PE+MA@T3", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": True, "leverage": 1.0, "stop_loss": False, "multi_signal": True
    },
    # ── 止损 ──
    "v7_t3_lin_sl7": {
        "desc": "T3_lin+止损-7%", "top_pct": 0.03, "horizon": 5, "weighting": "linear",
        "ma200": False, "leverage": 1.0, "stop_loss": True, "multi_signal": False
    },
    # ── 组合方案: 集中+MA200+杠杆+多信号 ──
    "v7_t2_lin_ma_lev125_m5": {
        "desc": "T2+MA+1.25x+M5", "top_pct": 0.02, "horizon": 5, "weighting": "linear",
        "ma200": True, "leverage": 1.25, "stop_loss": False, "multi_signal": True
    },
}

ORDERED_SCHEMES = list(SCHEMES.keys())


def main():
    t_start = time.time()
    print("=" * 100)
    print("  CROSS_BRANCH_BEST_v7 — 收益进阶版 (目标: 年化18-25%)")
    print(f"  内核: v6已验证的compute_s5_factors + 新杠杆")
    print(f"  基线(v6最优): S5@Top3%+lin → 16.03%, Sharpe=0.781")
    print(f"  Pool: {POOL} | Period: {START_DATE} ~ {END_DATE}")
    print("=" * 100)
    print()
    for sk, sv in SCHEMES.items():
        tags = []
        if sv["ma200"]: tags.append("MA")
        if sv["leverage"]!=1.0: tags.append(f"{sv['leverage']}x")
        if sv["stop_loss"]: tags.append("SL")
        if sv["multi_signal"]: tags.append("M5")
        tag_str = f" [{'+'.join(tags)}]" if tags else ""
        print(f"  {sk:30s} {sv['desc']}{tag_str}")
    print()
    
    # ── 1. 数据加载 ──
    print("[STEP 1] Loading universe...")
    universe = load_universe(POOL)
    print(f"  {len(universe)} codes\n")
    
    print("[STEP 2] Loading stock data...")
    panel, _ = load_panel(universe, DATA_STOCKS,
                          cols=["stock_code","trade_date","open","high","low","close","volume","amount"])
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"  {len(panel):,} rows\n")
    
    print("[STEP 3] Merging MoneyFlow + DailyBasic...")
    mf, _ = load_panel(universe, DATA_MF, cols=["stock_code","trade_date","buy_lg_vol","sell_lg_vol"])
    db, _ = load_panel(universe, DATA_DB, cols=["stock_code","trade_date","pe","turnover_rate_f"])
    panel = panel.merge(mf, on=["stock_code","trade_date"], how="left")
    panel = panel.merge(db, on=["stock_code","trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")
    
    print("[STEP 4] Loading CSI500 benchmark...")
    benchmark = load_benchmark()
    print(f"  {len(benchmark)} days\n")
    
    # ── 2. 因子计算: 使用v6已验证的compute_s5_factors ──
    print("[STEP 5] Computing S5 factors (v6 engine)...")
    from strategies.bt_cross_branch_best_v6 import compute_s5_factors
    panel, _ = compute_s5_factors(panel)
    print(f"  Panel cols: {len(panel.columns)}\n")
    
    print("[STEP 6] Computing extra signals (ZH+PE)...")
    panel = compute_extra_signals(panel)
    print(f"  Panel cols: {len(panel.columns)}\n")
    # ── 数据质量检查 ──
    panel2020 = panel[panel["trade_date"] >= "2020-01-01"]
    for col in ["r_S5_equal","r_F15_raw","r_F7_raw","r_F3_raw","r_F1_raw","r_F2_raw","r_ZH","r_PE"]:
        if col in panel2020.columns:
            v = panel2020[col].dropna()
            print(f"  {col:15s}: n={len(v):>8,d} mean={v.mean():.4f} nan={panel2020[col].isna().mean():.1%}")
    
    # ── 3. 运行回测 ──
    print(f"\n[STEP 7] Running {len(SCHEMES)} schemes...\n")
    
    results = {}
    for sk, sv in SCHEMES.items():
        desc = sv["desc"]
        print(f"  {sk:30s} {desc}...", end=" ", flush=True)
        t0 = time.time()
        perf = build_portfolio_ext(panel, sk, sv, benchmark=benchmark)
        results[sk] = perf
        m = compute_metrics(perf["port_ret"])
        print(f"Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  MDD={m['max_dd_pct']:.1f}%  ({time.time()-t0:.1f}s)")
    
    # ── 4. 结果汇总 ──
    comparison = {}
    for sk in ORDERED_SCHEMES:
        comparison[sk] = compute_metrics(results[sk]["port_ret"])
    
    print(f"\n{'='*110}")
    print(f"  CROSS_BRANCH_BEST_v7 — 多方案对比 (目标18-25%)")
    print(f"{'='*110}")
    h = (f"  {'方案':<30s} {'Top':>4s} {'加权':>6s} {'杠杆':>5s} {'MA':>4s} "
         f"{'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>9s} {'Calmar':>7s}")
    print(h)
    print(f"  {'─'*90}")
    
    sorted_sk = sorted(comparison.keys(), key=lambda k: comparison[k]['annual_ret_pct'], reverse=True)
    best_ret = -999
    best_sk = None
    
    for sk in sorted_sk:
        m = comparison[sk]
        sv = SCHEMES[sk]
        ma_str = "Y" if sv["ma200"] else "N"
        line = (f"  {sv['desc']:<30s} {sv['top_pct']*100:>3.0f}% "
                f"{sv['weighting'][:4]:>6s} {sv['leverage']:>4.1f}x {ma_str:>4s} "
                f"{m['sharpe']:>8.3f} {m['annual_ret_pct']:>7.2f}% "
                f"{m['annual_vol_pct']:>7.2f}% {m['max_dd_pct']:>8.2f}% {m['calmar']:>7.3f}")
        print(line)
        if m['annual_ret_pct'] > best_ret:
            best_ret = m['annual_ret_pct']
            best_sk = sk
    
    # ── Top 3 详情 ──
    print(f"\n  {'─'*60}")
    print(f"  【Top 3 方案分段表现】")
    print(f"  {'─'*60}")
    for rank, sk in enumerate(sorted_sk[:3], 1):
        m = comparison[sk]
        perf = results[sk]
        print(f"\n  {rank}. {SCHEMES[sk]['desc']} — Sharpe={m['sharpe']:.3f} 年化={m['annual_ret_pct']:+.1f}%")
        segs = []
        for label, mask in [("IS 2020-24", perf["trade_date"] <= IS_CUT),
                            ("OOS 2025", (perf["trade_date"] > IS_CUT) & (perf["trade_date"] < "2026-01-01")),
                            ("OOS 2026", perf["trade_date"] >= "2026-01-01")]:
            sub = perf[mask]
            if len(sub) >= 5:
                s2 = compute_metrics(sub["port_ret"])
                segs.append((label, s2))
        for lb, s2 in segs:
            print(f"     {lb:<12s}: Sharpe={s2['sharpe']:.3f}  Ret={s2['annual_ret_pct']:+.1f}%  "
                  f"Vol={s2['annual_vol_pct']:.1f}%  DD={s2['max_dd_pct']:.1f}%")
    
    # ── v5/v6/v7对比 ──
    print(f"\n{'='*110}")
    print(f"  【三代对比】")
    v5_base = {"sharpe":0.617,"ret":12.36,"vol":20.05,"mdd":-32.11,"calmar":0.385}
    v6_base = {"sharpe":0.781,"ret":16.03,"vol":20.53,"mdd":-22.55,"calmar":0.711}
    
    rows = [("v5 S5@Top10_eq", v5_base),
            ("v6 S5@Top3_lin", v6_base)]
    for sk in sorted_sk[:3]:
        m = comparison[sk]
        rows.append((f"v7 {SCHEMES[sk]['desc'][:20]}", m))
    
    print(f"  {'指标':<20s}", end="")
    for lab, _ in rows:
        print(f" {lab:>22s}", end="")
    print()
    print(f"  {'─'*20}", end="")
    for _ in rows:
        print(f" {'─'*22}", end="")
    print()
    for mk, ml in [("sharpe","Sharpe"),("annual_ret_pct","年化%"),("annual_vol_pct","波动%"),
                    ("max_dd_pct","MDD%"),("calmar","Calmar")]:
        print(f"  {ml:<20s}", end="")
        for _, m in rows:
            print(f" {m.get(mk,0):>21.2f}", end="")
        print()
    
    # ── 保存 ──
    out = {
        "strategy":"CROSS_BRANCH_BEST_v7",
        "version":7,
        "description":"收益进阶版 — 从v6内核出发, 强化MA200择时+集中+杠杆+多信号+止损",
        "config":{"pool":POOL,"start":START_DATE,"end":END_DATE,"is_cut":str(IS_CUT)},
        "baseline_v5":{"sharpe":0.617,"annual_ret_pct":12.36,"max_dd_pct":-32.11},
        "baseline_v6":{"sharpe":0.781,"annual_ret_pct":16.03,"max_dd_pct":-22.55,"scheme":"S5@Top3%+lin"},
        "schemes":{sk:{"desc":sv["desc"],"top_pct":sv["top_pct"],"horizon":sv["horizon"],
                       "weighting":sv["weighting"],"ma200":sv["ma200"],"leverage":sv["leverage"],
                       "stop_loss":sv["stop_loss"],"multi_signal":sv["multi_signal"]}
                   for sk,sv in SCHEMES.items()},
        "comparison":comparison,
        "top3": [{"scheme":sk,"perf":comparison[sk],"desc":SCHEMES[sk]["desc"]} for sk in sorted_sk[:3]],
        "best_return":best_sk,
        "best_return_perf":comparison[best_sk] if best_sk else None,
        "generated_at":datetime.now().isoformat(),
    }
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v7_results.json")
    with open(out_path,"w") as f:
        json.dump(out,f,indent=2,ensure_ascii=False,default=str)
    print(f"\n  Saved to {out_path}")
    total_time = time.time()-t_start
    print(f"\n  Done in {total_time:.1f}s ({total_time/60:.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
