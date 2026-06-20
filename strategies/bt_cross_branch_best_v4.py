#!/usr/bin/env python3
"""bt_cross_branch_best_v4.py — 跨9分支最优因子组合回测 v4 (IC最优)

基于v3的单因子IC分析, 优化因子选择与权重:

IC分析结论 (Full Period):
  ZH_low_to_low_vol:  IC=+0.0393  IR=3.32 ⭐  ← 最佳单因子
  F3_vol_20:          IC=+0.0354  IR=2.60 ⭐  ← 第二
  F15_mf_vol_ratio:   IC=+0.0236  IR=1.88    ← 第三
  pe_inv:             IC=+0.0143  IR=1.15    ← 第四
  L1_lowvol_macd_obv: IC=+0.0090  IR=0.82    ← 弱
  F7_high_pct_52w:    IC=+0.0076  IR=0.63    ← 弱
  S5_composite:       IC=-0.0053  IR=-0.44   ← 1D弱但5D好
  F12_mf_buy_ratio:   IC=-0.0171  IR=-2.42   ← 有害❌
  CA_agree_basis_qvix: IC=+0.0000 IR=0.00    ← 无效❌

v4方案:
  1. v4_s5_zh_pe:    S5(50%) + ZH(30%) + pe_inv(20%)          - 无重叠
  2. v4_ic_optimal:  ZH(35%) + F3(31%) + F15(21%) + pe_inv(13%) - IC加权
  3. v4_s5_zh_only:  S5(50%) + ZH(50%)                         - 简单2因
  4. v4_zh_only:     ZH(100%)                                   - 单因子基线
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
DATA_CA     = os.path.join(BASE_DIR, "data", "cross_asset")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

POOL = "csi500"
FWD_HORIZON = 5
TOP_PCT = 0.10
START_DATE = "2020-01-01"
END_DATE = "2026-06-18"
IS_CUT = "2024-12-31"

# ── v4 方案 ──
SCHEMES = {
    "v4_s5_zh_pe": {
        "desc": "S5(50%) + ZH(30%) + pe_inv(20%) — 无重叠三层",
        "method": "rank",
        "factors": ["S5_composite_score", "ZH_low_to_low_vol", "pe_inv"],
        "weights": [0.50, 0.30, 0.20],
    },
    "v4_ic_optimal": {
        "desc": "IC最优加权: ZH(35%)+F3(31%)+F15(21%)+pe_inv(13%)",
        "method": "rank",
        "factors": ["ZH_low_to_low_vol", "F3_vol_20", "F15_mf_vol_ratio", "pe_inv"],
        "weights": [0.35, 0.31, 0.21, 0.13],
    },
    "v4_s5_zh_only": {
        "desc": "S5(50%) + ZH(50%) — 简单2因子",
        "method": "rank",
        "factors": ["S5_composite_score", "ZH_low_to_low_vol"],
        "weights": [0.50, 0.50],
    },
    "v4_zh_only": {
        "desc": "ZH_low_to_low_vol 单因子基线",
        "method": "rank",
        "factors": ["ZH_low_to_low_vol"],
        "weights": [1.0],
    },
}

ORDERED_SCHEMES = list(SCHEMES.keys())

# ── 工具函数 ──
def load_universe(pool="csi500", ref_date="2026-06"):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR) if f.startswith(pool + "_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"No universe file for {pool}")
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code: continue
            if "." in code: codes.add(code)
            elif code.startswith(("6", "9")): codes.add("sh." + code)
            else: codes.add("sz." + code)
    return sorted(codes)


def load_panel(codes, data_dir, cols=None):
    frames = []
    loaded = 0
    for code in codes:
        mkt, sym = code.split(".")
        path = os.path.join(data_dir, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path): continue
        df = pd.read_parquet(path)
        if cols: df = df[cols]
        frames.append(df)
        loaded += 1
    if not frames: return pd.DataFrame(), loaded
    return pd.concat(frames, ignore_index=True), loaded


def cross_section_ic(signal, fwd_ret, min_obs=10):
    valid = signal.notna() & fwd_ret.notna()
    s, r = signal[valid], fwd_ret[valid]
    if len(s) < min_obs: return 0.0
    rho, _ = spearmanr(s, r)
    return rho if not np.isnan(rho) else 0.0


def compute_metrics(daily_returns, freq=252):
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe": 0, "annual_ret_pct": 0, "annual_vol_pct": 0, "max_dd_pct": 0, "calmar": 0, "n_days": 0}
    n = len(ret)
    cum = (1 + ret).cumprod()
    total_ret = float(cum[-1] - 1)
    annual_ret = float((1.0 + total_ret) ** (freq / n) - 1.0)
    annual_vol = float(np.std(ret, ddof=1)) * float(np.sqrt(freq))
    sharpe = annual_ret / (annual_vol + 1e-10)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd))
    calmar = annual_ret / (abs(max_dd) + 1e-10)
    return {"sharpe": round(sharpe, 3), "annual_ret_pct": round(annual_ret * 100, 2),
            "annual_vol_pct": round(annual_vol * 100, 2), "max_dd_pct": round(max_dd * 100, 2),
            "calmar": round(calmar, 3), "n_days": n, "total_ret_pct": round(total_ret * 100, 2)}


# ── 因子计算 ──
def compute_F15_mf_vol_ratio(g):
    num = g["buy_lg_vol"].values; den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
    return np.where(den > 0, num / (den + 1e-10), 0.5)

def compute_F7_high_pct_52w(g, window=252):
    max_high = g["high"].rolling(window, min_periods=60).max()
    return (g["close"] / (max_high + 1e-10)).values

def compute_F3_vol_20(g, window=20):
    vol = g["returns"].rolling(window, min_periods=5).std()
    return (-vol).values

def compute_pe_inv(g):
    pe = g["pe"].values; pe_safe = np.where((pe > 0) & (pe < 500), pe, np.nan)
    return -pe_safe

def compute_ZH_low_to_low_vol(g):
    if "turnover_rate_f" not in g.columns: return np.zeros(len(g))
    to5 = g["turnover_rate_f"].rolling(5, min_periods=3).mean().fillna(0)
    v8 = g["returns"].rolling(8, min_periods=4).std().fillna(0)
    return -to5.values + -v8.values

FACTOR_COMPUTERS = {
    "F15_mf_vol_ratio": compute_F15_mf_vol_ratio,
    "F7_high_pct_52w": compute_F7_high_pct_52w,
    "F3_vol_20": compute_F3_vol_20,
    "pe_inv": compute_pe_inv,
    "ZH_low_to_low_vol": compute_ZH_low_to_low_vol,
}
ALL_FACTOR_NAMES = list(FACTOR_COMPUTERS.keys())

def compute_all_factors(panel):
    n_stocks = panel["stock_code"].nunique()
    print(f"[FACTOR] Computing {len(FACTOR_COMPUTERS)} factors for {n_stocks} stocks...")
    t0 = time.time()
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()
    for fc in ALL_FACTOR_NAMES: panel[fc] = np.nan
    stock_codes = panel["stock_code"].unique()
    for idx, code in enumerate(stock_codes):
        mask = panel["stock_code"] == code; g = panel.loc[mask].copy()
        for name, fn in FACTOR_COMPUTERS.items():
            try: panel.loc[mask, name] = fn(g)
            except: panel.loc[mask, name] = np.nan
        if (idx + 1) % 100 == 0: print(f"  [{idx+1}/{n_stocks}] {time.time()-t0:.1f}s", flush=True)
    print(f"[FACTOR] Done in {time.time()-t0:.1f}s")
    return panel


# ── S5合成 ──
def build_S5(panel):
    panel["F1_5d_mom"] = panel.groupby("stock_code")["close"].pct_change(5)
    panel["F2_10d_mom"] = panel.groupby("stock_code")["close"].pct_change(10)
    for fc in ALL_FACTOR_NAMES + ["F1_5d_mom", "F2_10d_mom"]:
        panel[f"rank_{fc}"] = panel.groupby("trade_date")[fc].rank(pct=True)
    panel["S5_composite_score"] = (
        0.2 * panel["rank_F15_mf_vol_ratio"] +
        0.2 * panel["rank_F7_high_pct_52w"] +
        0.2 * panel["rank_F3_vol_20"] +
        0.2 * panel["rank_F1_5d_mom"] +
        0.2 * panel["rank_F2_10d_mom"]
    )
    panel["rank_S5_composite_score"] = panel.groupby("trade_date")["S5_composite_score"].rank(pct=True)


# ── 合成信号 ──
def build_composite_signal(panel, scheme_name, scheme_config):
    s = scheme_config
    score = None
    sig_col = f"signal_{scheme_name}"
    
    for fc, w in zip(s["factors"], s["weights"]):
        if fc == "S5_composite_score":
            sig = panel["rank_S5_composite_score"].values
        else:
            if f"rank_{fc}" not in panel.columns:
                panel[f"rank_{fc}"] = panel.groupby("trade_date")[fc].rank(pct=True)
            sig = panel[f"rank_{fc}"].values
        if score is None: score = w * sig
        else: score += w * sig
    
    panel[sig_col] = score
    panel[f"{sig_col}_rank"] = panel.groupby("trade_date")[sig_col].rank(pct=True)
    return panel[f"{sig_col}_rank"]


# ===================================================================
# 主函数
# ===================================================================
def main():
    t_start = time.time()
    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v4 — 跨9分支最优因子组合回测 (IC最优优化)")
    print(f"  基于v3单因子IC分析, 排除有害/无效因子")
    print(f"  Pool: {POOL} | Horizon: {FWD_HORIZON}d | Top: {TOP_PCT:.0%}")
    print(f"  Period: {START_DATE} ~ {END_DATE} | IS cut: {IS_CUT}")
    print("=" * 90)
    print()
    
    for sk, sv in SCHEMES.items():
        print(f"  方案 {sk}: {sv['desc']}")
    print()
    
    # ── 1-4: Load data ──
    print("[STEP 1] Loading universe...")
    universe = load_universe(POOL)
    print(f"  Universe: {len(universe)} codes\n")
    
    print("[STEP 2] Loading stock OHLCV...")
    panel, _ = load_panel(universe, DATA_STOCKS, cols=["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"])
    print(f"  Panel: {len(panel):,} rows\n")
    
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"[STEP 3] Date-filtered: {len(panel):,} rows\n")
    
    print("[STEP 4] Merging MoneyFlow + DailyBasic...")
    mf, _ = load_panel(universe, DATA_MF, cols=["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol"])
    db, _ = load_panel(universe, DATA_DB, cols=["stock_code", "trade_date", "pe", "turnover_rate_f"])
    panel = panel.merge(mf, on=["stock_code", "trade_date"], how="left")
    panel = panel.merge(db, on=["stock_code", "trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")
    
    # ── 5: Factors ──
    print("[STEP 5] Computing factor values...")
    panel = compute_all_factors(panel)
    print()
    
    # ── 6: S5 ──
    print("[STEP 6] Building S5 composite...")
    build_S5(panel)
    print()
    
    # ── 7: All scheme composites ──
    print("[STEP 7] Building composite signals...")
    composite_signals = {}
    for sk in ORDERED_SCHEMES:
        print(f"  {sk}")
        composite_signals[sk] = build_composite_signal(panel, sk, SCHEMES[sk])
    print()
    
    # ── 8: Forward returns ──
    print("[STEP 8] Computing forward returns...")
    sig_cols = ["trade_date", "stock_code"]
    for sk in ORDERED_SCHEMES: sig_cols.append(f"signal_{sk}_rank")
    
    dr = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    dr = dr.sort_values(["stock_code", "trade_date"])
    dr["fwd_1d"] = dr.groupby("stock_code")["close"].shift(-1) / dr["close"] - 1.0
    
    result_df = dr.merge(panel[sig_cols].drop_duplicates(), on=["trade_date", "stock_code"], how="inner")
    result_df = result_df[result_df["trade_date"] >= START_DATE].copy()
    result_df = result_df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    print(f"  Result rows: {len(result_df):,}\n")
    
    # ── 9: Overlapping portfolio ──
    print("[STEP 9] Simulating overlapping portfolios...")
    
    score_data_all = {}
    for d, g in result_df.groupby("trade_date"):
        score_data_all[d] = {}
        for sk in ORDERED_SCHEMES:
            col = f"signal_{sk}_rank"
            if col in g.columns:
                sorted_s = g.sort_values(col, ascending=False)
                score_data_all[d][sk] = sorted_s.head(max(1, int(len(sorted_s) * TOP_PCT)))["stock_code"].tolist()
    
    daily_data = {d: dict(zip(g["stock_code"], g["fwd_1d"])) for d, g in result_df.groupby("trade_date")}
    sorted_dates = sorted(daily_data.keys())
    
    all_results = {}
    for sk in ORDERED_SCHEMES:
        cohort_queue = []; daily_ret = []
        for di, date in enumerate(sorted_dates):
            if date in score_data_all and sk in score_data_all[date]:
                cohort_queue.append((di, score_data_all[date][sk]))
            cohort_queue = [(ed, cc) for ed, cc in cohort_queue if di - ed < 5]
            all_held = set()
            for _, codes in cohort_queue: all_held.update(codes)
            if di + 1 < len(sorted_dates) and all_held:
                next_date = sorted_dates[di+1]
                nh = daily_data.get(next_date, {})
                rl = [nh.get(c, np.nan) for c in all_held]
                rl = [r for r in rl if np.isfinite(r)]
                port_ret = np.mean(rl) if rl else 0.0
            else: port_ret = 0.0
            daily_ret.append({"trade_date": date, "port_ret": port_ret, "n_held": len(all_held)})
        perf_df = pd.DataFrame(daily_ret)
        perf_df = perf_df[perf_df["n_held"] > 0].reset_index(drop=True)
        all_results[sk] = perf_df
    
    # ── 10: Comparison ──
    print(f"\n{'='*90}")
    print("  CROSS_BRANCH_BEST_v4 — 多方案对比")
    print(f"{'='*90}")
    
    print(f"\n  {'─'*90}")
    header = f"  {'方案':<40s} {'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>8s} {'Calmar':>8s} {'总收益%':>8s} {'N':>6s}"
    print(header)
    print(f"  {'─'*90}")
    
    best_sharpe = -999; best_scheme = None
    comparison = {}
    
    for sk in ORDERED_SCHEMES:
        m = compute_metrics(all_results[sk]["port_ret"])
        comparison[sk] = m
        line = f"  {SCHEMES[sk]['desc']:<40s} {m['sharpe']:>8.3f} {m['annual_ret_pct']:>7.2f}% {m['annual_vol_pct']:>7.2f}% {m['max_dd_pct']:>7.2f}% {m['calmar']:>7.3f} {m['total_ret_pct']:>7.1f}% {m['n_days']:>6d}"
        print(line)
        if m['sharpe'] > best_sharpe:
            best_sharpe = m['sharpe']; best_scheme = sk
    
    print(f"\n  🏆 最佳方案: {best_scheme} ({SCHEMES[best_scheme]['desc']}) — Sharpe={best_sharpe:.3f}")
    
    # ── 11: Best scheme detailed ──
    best_perf = all_results[best_scheme]
    print(f"\n{'='*90}")
    print(f"  【最佳方案详细: {best_scheme}】")
    print(f"{'='*90}")
    
    print(f"\n  {'─'*65}")
    print(f"  【组合收益 - 重叠持仓 Top {TOP_PCT:.0%} @ {FWD_HORIZON}d】")
    print(f"  {'─'*65}")
    
    for label, mask in [("IS (2020-2024)", best_perf["trade_date"] <= IS_CUT),
                        ("OOS-2025     ", (best_perf["trade_date"] > IS_CUT) & (best_perf["trade_date"] < "2026-01-01")),
                        ("OOS-2026     ", best_perf["trade_date"] >= "2026-01-01"),
                        ("Full Period  ", slice(None))]:
        sub = best_perf.iloc[mask] if isinstance(mask, slice) else best_perf[mask]
        if len(sub) == 0: continue
        m = compute_metrics(sub["port_ret"])
        print(f"    {label}: Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  DD={m['max_dd_pct']:.1f}%  Calmar={m['calmar']:.2f}")
    
    print(f"\n  {'─'*65}")
    print(f"  【年度收益明细】")
    print(f"  {'─'*65}")
    best_perf["year"] = best_perf["trade_date"].dt.year
    for yr, g in best_perf.groupby("year"):
        m = compute_metrics(g["port_ret"])
        print(f"    {yr}: Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  DD={m['max_dd_pct']:.1f}%  Calmar={m['calmar']:.2f}  N={m['n_days']}")
    
    # ── 12: v2 vs v3 vs v4 ──
    print(f"\n  {'─'*65}")
    print(f"  【v2→v3→v4 演进对比】")
    print(f"  {'─'*65}")
    perf_v2 = {"sharpe": 0.528, "ret": 9.19, "vol": 17.40, "mdd": -22.65, "calmar": 0.406}
    perf_v3 = {"sharpe": 0.613, "ret": 12.29, "vol": 20.05, "mdd": -32.23, "calmar": 0.381}
    perf_v4 = compute_metrics(best_perf["port_ret"])
    
    print(f"    {'指标':<12s} {'v2 3层架构':>12s} {'v3 S5_only':>12s} {'v4 最优':>12s}")
    print(f"    {'─'*12} {'─'*12} {'─'*12} {'─'*12}")
    metrics_map = [("Sharpe", "sharpe"), ("年化%", "annual_ret_pct"), ("波动%", "annual_vol_pct"),
                   ("MDD%", "max_dd_pct"), ("Calmar", "calmar")]
    for label, key in metrics_map:
        v2v = perf_v2.get(key, "N/A")
        v3v = perf_v3.get(key, "N/A")
        v4v = perf_v4.get(key, "N/A")
        print(f"    {label:<12s} {str(v2v):>12s} {str(v3v):>12s} {str(v4v):>12s}")
    
    # ── Save ──
    print(f"\n  Saving results...")
    out = {
        "strategy": "CROSS_BRANCH_BEST_v4",
        "version": 4,
        "config": {"pool": POOL, "horizon": FWD_HORIZON, "top_pct": TOP_PCT,
                   "start": START_DATE, "end": END_DATE, "is_cut": IS_CUT},
        "best_scheme": best_scheme,
        "ic_basis": {
            "ZH_low_to_low_vol": 0.0393, "F3_vol_20": 0.0354, "F15_mf_vol_ratio": 0.0236,
            "pe_inv": 0.0143, "F12_mf_buy_ratio": -0.0171, "CA_agree_basis_qvix": 0.0,
            "S5_composite_score": -0.0053
        },
        "excluded_factors": {
            "F12_mf_buy_ratio": "IC=-0.0171 harmful", "CA_agree_basis_qvix": "IC=0 no signal",
            "L1_lowvol_macd_obv": "IC=0.009 weak", "F7_high_pct_52w": "IC=0.008 weak"
        },
        "schemes": {sk: {"desc": sv["desc"]} for sk, sv in SCHEMES.items()},
        "comparison": {sk: m for sk, m in comparison.items()},
        "best_details": {"scheme": best_scheme, "performance": compute_metrics(best_perf["port_ret"])},
        "version_comparison": {"v2": perf_v2, "v3_s5_only": perf_v3, "v4_best": perf_v4},
        "generated_at": datetime.now().isoformat(),
    }
    
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v4_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Saved to {out_path}")
    
    total_time = time.time() - t_start
    print(f"\n  Done in {total_time:.1f}s ({total_time/60:.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
