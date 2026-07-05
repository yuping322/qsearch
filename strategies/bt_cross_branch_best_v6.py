#!/usr/bin/env python3
"""bt_cross_branch_best_v6.py — 收益优化版

目标: 年化15%+ (从S5的12.36%提升)
杠杆(按IC排序):
  1. 集中度: TopPct 10%→5%/3%   (最强杠杆: 更少但更强的信号)
  2. 持仓加权: 等权→按信号强度线性/指数加权 (提升信号利用率)
  3. 因子权重优化: S5等权→IC加权 (让强因子多出力)
  4. 持仓周期: 5d → 3d/10d   (调整动量/反转窗口)
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF     = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB     = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

POOL = "csi500"
START_DATE = "2020-01-01"
END_DATE = "2026-06-18"
IS_CUT = "2024-12-31"

SCHEMES = {
    # ── 集中度扫描 (TopPct) ──
    "v6_t5":    {"desc": "S5_orig @ Top5%",  "top_pct": 0.05, "horizon": 5, "weighting": "equal"},
    "v6_t3":    {"desc": "S5_orig @ Top3%",  "top_pct": 0.03, "horizon": 5, "weighting": "equal"},
    "v6_t7":    {"desc": "S5_orig @ Top7%",  "top_pct": 0.07, "horizon": 5, "weighting": "equal"},
    "v6_t10":   {"desc": "S5_orig @ Top10%", "top_pct": 0.10, "horizon": 5, "weighting": "equal"},
    # ── 秩加权 (Rank-weighted) ──
    "v6_t10_lin": {"desc": "S5_orig @ Top10% 线性加权", "top_pct": 0.10, "horizon": 5, "weighting": "linear"},
    "v6_t5_lin":  {"desc": "S5_orig @ Top5% 线性加权",  "top_pct": 0.05, "horizon": 5, "weighting": "linear"},
    "v6_t3_lin":  {"desc": "S5_orig @ Top3% 线性加权",  "top_pct": 0.03, "horizon": 5, "weighting": "linear"},
    # ── 指数加权 (更极端) ──
    "v6_t10_exp2":{"desc": "S5_orig @ Top10% 指数加权(2x)", "top_pct": 0.10, "horizon": 5, "weighting": "exp2"},
    "v6_t5_exp2": {"desc": "S5_orig @ Top5% 指数加权(2x)",  "top_pct": 0.05, "horizon": 5, "weighting": "exp2"},
    # ── 持仓周期扫描 ──
    "v6_t10_h3": {"desc": "S5_orig @ Top10% hold3d", "top_pct": 0.10, "horizon": 3, "weighting": "equal"},
    "v6_t10_h10":{"desc": "S5_orig @ Top10% hold10d","top_pct": 0.10, "horizon": 10, "weighting": "equal"},
    # ── S5因子权重优化 ──
    "v6_s5_icw": {"desc": "S5_IC加权: F15(20%)+F7(7%)+F3(30%)+F1(18%)+F2(25%)",
                  "top_pct": 0.10, "horizon": 5, "weighting": "equal", "s5_weights": [0.20, 0.07, 0.30, 0.18, 0.25]},
    "v6_s5_icw_t5":{"desc": "S5_IC加权 @ Top5%",
                  "top_pct": 0.05, "horizon": 5, "weighting": "equal", "s5_weights": [0.20, 0.07, 0.30, 0.18, 0.25]},
}

ORDERED_SCHEMES = list(SCHEMES.keys())

# ── 工具函数 ──
def load_universe(pool="csi500", ref_date="2026-06"):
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
        mkt,sym = code.split(".")
        path = os.path.join(data_dir, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path): continue
        df = pd.read_parquet(path)
        if cols: df = df[cols]
        frames.append(df)
    if not frames: return pd.DataFrame(), 0
    return pd.concat(frames, ignore_index=True), len(frames)

def compute_metrics(daily_returns, freq=252):
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe":0,"annual_ret_pct":0,"annual_vol_pct":0,"max_dd_pct":0,"calmar":0,"n_days":0}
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


# ── 简化: 复用S5因子计算 (同v5) ──
def compute_s5_factors(panel):
    """计算S5所需的因子 + F1/F2动量"""
    panel = panel.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()
    
    # F15: money flow intensity
    panel["F15_raw"] = np.nan
    for code, g in panel.groupby("stock_code"):
        num = g["buy_lg_vol"].values
        den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
        panel.loc[g.index, "F15_raw"] = np.where(den>0, num/(den+1e-10), 0.5)
    
    # F7: 52-week high proximity
    panel["F7_raw"] = np.nan
    for code, g in panel.groupby("stock_code"):
        mh = g["high"].rolling(252, min_periods=60).max()
        panel.loc[g.index, "F7_raw"] = (g["close"]/(mh+1e-10)).values
    
    # F3: low volatility (20d)
    panel["F3_raw"] = np.nan
    for code, g in panel.groupby("stock_code"):
        vol = -g["returns"].rolling(20, min_periods=5).std()
        panel.loc[g.index, "F3_raw"] = vol.values
    
    # F1, F2: momentum
    panel["F1_raw"] = panel.groupby("stock_code")["close"].pct_change(5)
    panel["F2_raw"] = panel.groupby("stock_code")["close"].pct_change(10)
    
    # Rank all factors per date
    rank_cols = []
    for fc in ["F15_raw","F7_raw","F3_raw","F1_raw","F2_raw"]:
        rc = f"r_{fc}"
        panel[rc] = panel.groupby("trade_date")[fc].rank(pct=True)
        rank_cols.append(rc)
    
    # S5 composite (supporting different weights)
    panel["S5_equal"] = sum(panel[rc].values for rc in rank_cols) / 5
    panel["r_S5_equal"] = panel.groupby("trade_date")["S5_equal"].rank(pct=True)
    
    return panel, rank_cols

def build_portfolio(panel, scheme_name, scheme_config):
    """Build overlapping portfolio for a single scheme."""
    sc = scheme_config
    top_pct = sc["top_pct"]
    horizon = sc["horizon"]
    weighting = sc["weighting"]
    s5_weights = sc.get("s5_weights", None)
    
    # Build S5 signal
    rank_cols = ["r_F15_raw","r_F7_raw","r_F3_raw","r_F1_raw","r_F2_raw"]
    if s5_weights:
        assert len(s5_weights) == 5
        s5_signal = sum(w * panel[rc].values for w, rc in zip(s5_weights, rank_cols))
    else:
        s5_signal = sum(panel[rc].values for rc in rank_cols) / 5
    
    panel[f"sig_{scheme_name}"] = s5_signal
    panel[f"rsig_{scheme_name}"] = panel.groupby("trade_date")[f"sig_{scheme_name}"].rank(pct=True)
    
    # Forward returns
    fwd = panel[["trade_date","stock_code","close"]].drop_duplicates().copy()
    fwd = fwd.sort_values(["stock_code","trade_date"])
    fwd["fwd_1d"] = fwd.groupby("stock_code")["close"].shift(-1)/fwd["close"] - 1
    
    result = fwd.merge(panel[["trade_date","stock_code",f"rsig_{scheme_name}"]].drop_duplicates(),
                       on=["trade_date","stock_code"], how="inner")
    result = result[result["trade_date"] >= START_DATE].copy()
    result = result.sort_values(["trade_date","stock_code"]).reset_index(drop=True)
    
    # Per-date selected stocks
    daily_selected = {}
    for d, g in result.groupby("trade_date"):
        g_sorted = g.sort_values(f"rsig_{scheme_name}", ascending=False)
        n_sel = max(1, int(len(g_sorted) * top_pct))
        sel = g_sorted.head(n_sel)
        daily_selected[d] = sel
    
    daily_data = {d: dict(zip(g["stock_code"], g["fwd_1d"])) for d, g in result.groupby("trade_date")}
    sorted_dates = sorted(daily_data.keys())
    
    # Overlapping portfolio with weighting
    daily_port_ret = []
    for di, date in enumerate(sorted_dates):
        cohorts = []
        for ci in range(max(0, di-horizon+1), di+1):
            cdate = sorted_dates[ci]
            if cdate in daily_selected:
                cohorts.append(daily_selected[cdate])
        
        # Build holdings with weights
        holdings = {}  # stock_code -> weight
        for cohort_df in cohorts:
            n_in_cohort = len(cohort_df)
            if n_in_cohort == 0: continue
            for idx, (_, row) in enumerate(cohort_df.iterrows()):
                code = row["stock_code"]
                rank_val = row[f"rsig_{scheme_name}"]
                
                if weighting == "equal":
                    w = 1.0
                elif weighting == "linear":
                    # Linear: best stock = n weight, worst = 1 weight
                    pos = idx  # 0 = best
                    w = float(n_in_cohort - pos)
                elif weighting == "exp2":
                    pos = idx
                    w = 2.0 ** (-pos / (n_in_cohort * 0.3))  # exponential decay
                else:
                    w = 1.0
                holdings[code] = holdings.get(code, 0) + w
        
        total_weight = sum(holdings.values())
        if total_weight > 0:
            for code in holdings:
                holdings[code] /= total_weight
        
        # Portfolio return
        if di + 1 < len(sorted_dates) and holdings:
            next_date = sorted_dates[di+1]
            nh = daily_data.get(next_date, {})
            port_ret = sum(w * nh.get(c, 0.0) for c, w in holdings.items() if np.isfinite(nh.get(c, np.nan)))
            denom = sum(w for c, w in holdings.items() if np.isfinite(nh.get(c, np.nan)))
            port_ret = port_ret / denom if denom > 0 else 0.0
        else:
            port_ret = 0.0
        
        daily_port_ret.append({"trade_date":date, "port_ret":port_ret, "n_held":len(holdings)})
    
    perf = pd.DataFrame(daily_port_ret)
    perf = perf[perf["n_held"] > 0].reset_index(drop=True)
    return perf


def main():
    t_start = time.time()
    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v6 — 收益优化版 (目标: 年化15%+)")
    print(f"  杠杆: 集中度+权重方案+持有期+因子权重的系统扫描")
    print(f"  当前最佳基线: S5_orig Sharpe=0.617, 年化=12.36%, 波动=20.05%")
    print(f"  Pool: {POOL} | Period: {START_DATE} ~ {END_DATE}")
    print("=" * 90)
    print()
    for sk, sv in SCHEMES.items():
        print(f"  {sk}: {sv['desc']}")
    print()
    
    # ── Load data ──
    print("[STEP 1] Loading universe...")
    universe = load_universe(POOL)
    print(f"  {len(universe)} codes\n")
    
    print("[STEP 2] Loading stock data...")
    panel, _ = load_panel(universe, DATA_STOCKS, cols=["stock_code","trade_date","open","high","low","close","volume","amount"])
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"  {len(panel):,} rows\n")
    
    print("[STEP 3] Merging MoneyFlow + DailyBasic...")
    mf, _ = load_panel(universe, DATA_MF, cols=["stock_code","trade_date","buy_lg_vol","sell_lg_vol"])
    db, _ = load_panel(universe, DATA_DB, cols=["stock_code","trade_date","pe","turnover_rate_f"])
    panel = panel.merge(mf, on=["stock_code","trade_date"], how="left")
    panel = panel.merge(db, on=["stock_code","trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")
    
    # ── Compute S5 factors ──
    print("[STEP 4] Computing S5 factors...")
    panel, _ = compute_s5_factors(panel)
    print(f"  Done. Panel cols: {len(panel.columns)}\n")
    
    # ── Run all schemes ──
    print(f"[STEP 5] Running {len(SCHEMES)} scheme simulations...\n")
    
    results = {}
    for sk, sv in SCHEMES.items():
        print(f"  Running {sk} ({sv['desc']})...", end=" ", flush=True)
        t0 = time.time()
        perf = build_portfolio(panel, sk, sv)
        results[sk] = perf
        m = compute_metrics(perf["port_ret"])
        print(f"Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  MDD={m['max_dd_pct']:.1f}%  ({time.time()-t0:.1f}s)")
    
    # ── Comparison table ──
    print(f"\n{'='*90}")
    print(f"  CROSS_BRANCH_BEST_v6 — 多方案对比 (目标15%+)")
    print(f"{'='*90}")
    print(f"\n  {'─'*100}")
    h = f"  {'方案':<45s} {'TopPct':>6s} {'加权':>8s} {'H':>3s} {'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>8s} {'Calmar':>7s} {'总收益%':>8s}"
    print(h)
    print(f"  {'─'*100}")
    
    best_sharpe = -999
    best_ret = -999
    best_row_ret = None
    best_row_sharpe = None
    
    comparison = {}
    for sk in ORDERED_SCHEMES:
        m = compute_metrics(results[sk]["port_ret"])
        sv = SCHEMES[sk]
        comparison[sk] = m
        wgt_label = sv["weighting"]
        line = (f"  {sv['desc']:<45s} {sv['top_pct']*100:>5.0f}% {wgt_label:>8s} {sv['horizon']:>3d} "
                f"{m['sharpe']:>8.3f} {m['annual_ret_pct']:>7.2f}% {m['annual_vol_pct']:>7.2f}% "
                f"{m['max_dd_pct']:>7.2f}% {m['calmar']:>7.3f} {m['total_ret_pct']:>7.1f}%")
        print(line)
        
        if m['sharpe'] > best_sharpe and m['annual_ret_pct'] >= 15:
            best_sharpe = m['sharpe']
            best_row_sharpe = (sk, m)
        if m['annual_ret_pct'] > best_ret:
            best_ret = m['annual_ret_pct']
            best_row_ret = (sk, m)
    
    print()
    
    # ── Best ret scheme details ──
    if best_row_ret and best_row_ret[1]['annual_ret_pct'] >= 15:
        best_sk, best_m = best_row_ret
        print(f"  🏆 最高收益方案: {best_sk} ({SCHEMES[best_sk]['desc']})")
        print(f"     Sharpe={best_m['sharpe']:.3f}  年化={best_m['annual_ret_pct']:+.1f}%  "
              f"波动={best_m['annual_vol_pct']:.1f}%  MDD={best_m['max_dd_pct']:.1f}%")
        best_perf = results[best_sk]
        
        print(f"\n  {'─'*65}")
        print(f"  【组合收益 - 分段】")
        print(f"  {'─'*65}")
        for label, mask in [("IS (2020-2024)", best_perf["trade_date"] <= IS_CUT),
                            ("OOS-2025", (best_perf["trade_date"] > IS_CUT) & (best_perf["trade_date"] < "2026-01-01")),
                            ("OOS-2026", best_perf["trade_date"] >= "2026-01-01"),
                            ("Full", slice(None))]:
            sub = best_perf.iloc[mask] if isinstance(mask, slice) else best_perf[mask]
            if len(sub) < 5: continue
            m2 = compute_metrics(sub["port_ret"])
            print(f"    {label:<12s}: Sharpe={m2['sharpe']:.3f}  Ret={m2['annual_ret_pct']:+.1f}%  "
                  f"Vol={m2['annual_vol_pct']:.1f}%  DD={m2['max_dd_pct']:.1f}%")
        
        print(f"\n  {'─'*65}")
        print(f"  【年度收益明细】")
        print(f"  {'─'*65}")
        best_perf["year"] = best_perf["trade_date"].dt.year
        for yr, g in best_perf.groupby("year"):
            m2 = compute_metrics(g["port_ret"])
            print(f"    {yr}: Sharpe={m2['sharpe']:.3f}  Ret={m2['annual_ret_pct']:+.1f}%  "
                  f"Vol={m2['annual_vol_pct']:.1f}%  DD={m2['max_dd_pct']:.1f}%  N={m2['n_days']}")
    else:
        print("  ⚠️ 没有方案达到15%+年化收益")
        # Show best overall
        all_m = [(sk, compute_metrics(results[sk]["port_ret"])) for sk in ORDERED_SCHEMES]
        best_by_ret = max(all_m, key=lambda x: x[1]['annual_ret_pct'])
        print(f"  最佳收益方案: {best_by_ret[0]} → {best_by_ret[1]['annual_ret_pct']:.1f}% 年化")
    
    # ── Comparison with v5 baseline ──
    print(f"\n  {'─'*65}")
    print(f"  【v5基线 vs v6最优】")
    print(f"  {'─'*65}")
    v5_base = {"sharpe":0.617,"ret":12.36,"vol":20.05,"mdd":-32.11,"calmar":0.385}
    if best_row_ret and best_row_ret[1]['annual_ret_pct'] >= 15:
        v6_best = best_row_ret[1]
        print(f"    {'指标':<12s} {'v5 S5_orig':>12s} {'v6最优':>12s} {'改善':>10s}")
        print(f"    {'─'*12} {'─'*12} {'─'*12} {'─'*10}")
        for label, key in [("Sharpe","sharpe"),("年化%","annual_ret_pct"),("波动%","annual_vol_pct"),
                           ("MDD%","max_dd_pct"),("Calmar","calmar")]:
            v5v = v5_base.get(key, "N/A")
            v6v = v6_best.get(key, "N/A")
            impr = f"{v6v-v5v:>+.1f}" if isinstance(v5v,(int,float)) and isinstance(v6v,(int,float)) else ""
            print(f"    {label:<12s} {str(v5v):>12s} {str(v6v):>12s} {str(impr):>10s}")
    
    # ── Save ──
    all_m = {sk: compute_metrics(results[sk]["port_ret"]) for sk in ORDERED_SCHEMES}
    out = {
        "strategy":"CROSS_BRANCH_BEST_v6",
        "version":6,
        "description":"收益优化版 — 集中度+权重+因子权重+持有期扫描",
        "config":{"pool":POOL,"start":START_DATE,"end":END_DATE,"is_cut":IS_CUT},
        "baseline_v5":{"sharpe":0.617,"annual_ret_pct":12.36,"max_dd_pct":-32.11},
        "schemes":{sk:{"desc":sv["desc"],"top_pct":sv["top_pct"],"horizon":sv["horizon"],
                       "weighting":sv["weighting"]} for sk,sv in SCHEMES.items()},
        "comparison":all_m,
        "best_return":best_row_ret[0] if best_row_ret else None,
        "best_return_perf":best_row_ret[1] if best_row_ret else None,
        "target_achieved":best_row_ret[1]['annual_ret_pct'] >= 15 if best_row_ret else False,
        "generated_at":datetime.now().isoformat(),
    }
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v6_results.json")
    with open(out_path,"w") as f:
        json.dump(out,f,indent=2,ensure_ascii=False,default=str)
    print(f"\n  Saved to {out_path}")
    total_time = time.time()-t_start
    print(f"\n  Done in {total_time:.1f}s ({total_time/60:.1f} min)")
    print("[DONE]")

if __name__ == "__main__":
    main()
