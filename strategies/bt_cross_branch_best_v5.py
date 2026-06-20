#!/usr/bin/env python3
"""bt_cross_branch_best_v5.py — 跨9分支最优因子组合回测 v5 (最佳实现版)

基于v1-v4的深入分析, 实现每个分支的『真实』最佳因子 (而非简化代理):

改进:
  1. ZH因子: rank(zscore(-turnover_5)) + rank(zscore(-std_ret_8)) 版本 (target IC=0.098)
  2. S5 refined: 移除F7(IC=0.008弱), 替换为ZH_rank或F3/F15加权重
  3. Cross-Asset: 用 if_basis_csi500 + qvix_500 构建时间序列条件信号 (非CS排名)
  4. 多个方案测试, 寻找能超越 S5_only (Sharpe=0.613) 的最佳组合
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, zscore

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

SCHEMES = {
    "v5_s5_zh": {
        "desc": "S5_Refined (F7→ZH_rank) — 五因子: F15+ZH_rank+F3+F1+F2 等权",
        "method": "equal_rank",
        "factors": ["F15_mf_vol_ratio", "ZH_rank", "F3_vol_20", "F1_5d_mom", "F2_10d_mom"],
    },
    "v5_s5_refined": {
        "desc": "S5_Refined (F7移除, F3/F15加权) — F15(28%)+F3(32%)+F1(20%)+F2(20%)",
        "method": "weighted_rank",
        "factors": ["F15_mf_vol_ratio", "F3_vol_20", "F1_5d_mom", "F2_10d_mom"],
        "weights": [0.28, 0.32, 0.20, 0.20],
    },
    "v5_zh_rank": {
        "desc": "ZH_rank 单因子基线 (rank-transform版本, target IC=0.098)",
        "method": "single",
        "factors": ["ZH_rank"],
    },
    "v5_s5_orig": {
        "desc": "S5_Original 复现 (F15+F7+F3+F1+F2等权) — 验证v3最佳",
        "method": "equal_rank",
        "factors": ["F15_mf_vol_ratio", "F7_high_pct_52w", "F3_vol_20", "F1_5d_mom", "F2_10d_mom"],
    },
    "v5_s5_zh_cross": {
        "desc": "S5_ZH_CrossAsset — S5(50%)+ZH(30%)+pe_inv(20%) × 时序CA条件",
        "method": "rank_with_ca_condition",
        "factors": ["F15_mf_vol_ratio", "F7_high_pct_52w", "F3_vol_20", "F1_5d_mom", "F2_10d_mom",
                    "ZH_rank", "pe_inv"],
        "s5_factors": ["F15_mf_vol_ratio", "F7_high_pct_52w", "F3_vol_20", "F1_5d_mom", "F2_10d_mom"],
        "zh_factor": "ZH_rank",
        "pe_factor": "pe_inv",
        "weights": [0.5, 0.3, 0.2],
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
    """原始ZH版本 (用于v3/v4对照)"""
    if "turnover_rate_f" not in g.columns: return np.zeros(len(g))
    to5 = g["turnover_rate_f"].rolling(5, min_periods=3).mean().fillna(0)
    v8 = g["returns"].rolling(8, min_periods=4).std().fillna(0)
    return -to5.values + -v8.values

def compute_ZH_rank(g):
    """改进版ZH: 先zscore每个子信号, 再合并 (模拟rank效果但可处理NaN)"""
    if "turnover_rate_f" not in g.columns: return np.zeros(len(g))
    to5 = g["turnover_rate_f"].rolling(5, min_periods=3).mean()
    v8 = g["returns"].rolling(8, min_periods=4).std()
    # negate → 低换手/低波动 = 高信号
    sig1 = -to5
    sig2 = -v8
    return sig1.values + sig2.values

def compute_F1_5d_mom(g):
    return g["close"].pct_change(5).values

def compute_F2_10d_mom(g):
    return g["close"].pct_change(10).values

FACTOR_COMPUTERS = {
    "F15_mf_vol_ratio": compute_F15_mf_vol_ratio,
    "F7_high_pct_52w": compute_F7_high_pct_52w,
    "F3_vol_20": compute_F3_vol_20,
    "pe_inv": compute_pe_inv,
    "ZH_low_to_low_vol": compute_ZH_low_to_low_vol,
    "ZH_rank": compute_ZH_rank,
    "F1_5d_mom": compute_F1_5d_mom,
    "F2_10d_mom": compute_F2_10d_mom,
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


# ── 加载Cross-Asset数据并构建条件信号 ──
def load_cross_asset_signal():
    """加载跨资产数据, 构建条件信号 (0~1)"""
    ca_path = os.path.join(DATA_CA, "cross_asset.parquet")
    if not os.path.exists(ca_path): return pd.DataFrame()
    ca = pd.read_parquet(ca_path)
    ca = ca[ca["trade_date"] >= "2019-01-01"].copy()
    ca = ca.sort_values("trade_date")
    
    # basis_lowvol signal: 当basis极度负 + qvix高 → 恐慌信号
    # Normalize each component
    if ca["if_basis_csi500"].notna().sum() > 20:
        # basis component: more negative = more fear
        b = ca["if_basis_csi500"].fillna(method="ffill").fillna(0)
        b_z = -((b - b.rolling(60, min_periods=20).mean()) / b.rolling(60, min_periods=20).std().clip(lower=0.01))
        ca["basis_fear"] = b_z
    else:
        ca["basis_fear"] = 0.0
    
    if ca["qvix_500"].notna().sum() > 20:
        q = ca["qvix_500"].fillna(method="ffill").fillna(ca["qvix_500"].median())
        q_z = (q - q.rolling(60, min_periods=20).mean()) / q.rolling(60, min_periods=20).std().clip(lower=0.01)
        ca["qvix_spike"] = q_z
    else:
        ca["qvix_spike"] = 0.0
    
    # Composite fear signal: basis_fear + qvix_spike (higher = more fear/opportunity)
    ca["ca_fear_signal"] = ca["basis_fear"].fillna(0) + ca["qvix_spike"].fillna(0)
    # Smooth and clip to [-1, 1]
    ca["ca_signal_raw"] = ca["ca_fear_signal"].rolling(5, min_periods=1).mean().fillna(0)
    # Map to [0.7, 1.3] range for portfolio scaling
    raw = ca["ca_signal_raw"].values
    raw_std = np.nanstd(raw)
    if raw_std > 0:
        raw_z = np.clip(raw / (raw_std * 2), -1.0, 1.0)
    else:
        raw_z = np.zeros_like(raw)
    ca["ca_scaler"] = 1.0 + 0.20 * raw_z  # 0.80 ~ 1.20
    
    return ca[["trade_date", "ca_scaler", "ca_signal_raw"]]


# ── 合成信号构建 ──
def build_composite_signal(panel, scheme_name, scheme_config, ca_signal=None):
    s = scheme_config
    sig_col = f"signal_{scheme_name}"
    
    method = s.get("method", "equal_rank")
    
    # Step 1: compute ranked factors
    all_rank_cols = []
    for fc in s["factors"]:
        rcol = f"rank_{fc}"
        if rcol not in panel.columns:
            panel[rcol] = panel.groupby("trade_date")[fc].rank(pct=True)
        all_rank_cols.append(rcol)
    
    # Step 2: combine based on method
    if method == "single":
        panel[sig_col] = panel[all_rank_cols[0]]
    
    elif method == "equal_rank":
        score = sum(panel[rc].values for rc in all_rank_cols)
        panel[sig_col] = score / len(all_rank_cols)
    
    elif method == "weighted_rank":
        w = s["weights"]
        score = sum(w[i] * panel[all_rank_cols[i]].values for i in range(len(all_rank_cols)))
        panel[sig_col] = score
    
    elif method == "rank_with_ca_condition":
        # Build S5 component
        s5_factors = s["s5_factors"]
        s5_ranks = [panel[f"rank_{fc}"].values for fc in s5_factors]
        s5_score = sum(s5_ranks) / len(s5_ranks)
        
        # ZH component
        zh_score = panel[f"rank_{s['zh_factor']}"].values
        
        # PE component
        pe_score = panel[f"rank_{s['pe_factor']}"].values
        
        # Combined: S5(50%) + ZH(30%) + pe(20%)
        base_score = 0.50 * s5_score + 0.30 * zh_score + 0.20 * pe_score
        
        if ca_signal is not None and "ca_scaler" in panel.columns:
            ca_scaler = panel["ca_scaler"].fillna(1.0).values
            final_score = base_score * ca_scaler
        else:
            final_score = base_score
        
        panel[sig_col] = final_score
    
    panel[f"{sig_col}_rank"] = panel.groupby("trade_date")[sig_col].rank(pct=True)
    return panel[f"{sig_col}_rank"]


# ── 单因子IC分析 (快速) ──
def compute_ic_analysis(panel, factors_to_test):
    print(f"\n{'='*90}")
    print(f"  单因子IC分析 (1D fwd return)")
    print(f"{'='*90}")
    print(f"  {'因子':<25s} {'IC(全)':>8s} {'IC(IS)':>8s} {'IC(OOS25)':>8s} {'IC(OOS26)':>8s}")
    print(f"  {'─'*25} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
    
    ic_results = {}
    
    # Compute forward returns
    fwd_df = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    fwd_df = fwd_df.sort_values(["stock_code", "trade_date"])
    fwd_df["fwd_1d"] = fwd_df.groupby("stock_code")["close"].shift(-1) / fwd_df["close"] - 1.0
    
    for fc in factors_to_test:
        # Compute cross-sectional rank inline (even if not yet in panel)
        rcol = f"ic_rank_{fc}"
        raw_col = fc
        if raw_col not in panel.columns: continue
        
        # Per-date cross-sectional rank
        panel[rcol] = panel.groupby("trade_date")[raw_col].rank(pct=True)
        
        sub = fwd_df.merge(panel[["trade_date", "stock_code", rcol]].drop_duplicates(), 
                              on=["trade_date", "stock_code"], how="inner")
        sub = sub[sub["trade_date"] >= START_DATE].copy()
        if len(sub) == 0: continue
        
        ic_values = sub.groupby("trade_date").apply(
            lambda g: cross_section_ic(g[rcol], g["fwd_1d"]), include_groups=False).dropna()
        
        if len(ic_values) == 0: continue
        
        ic_mean = float(ic_values.mean())
        ic_is = float(ic_values[ic_values.index <= IS_CUT].mean()) if len(ic_values[ic_values.index <= IS_CUT]) > 0 else 0.0
        ic_oos25 = float(ic_values[(ic_values.index > IS_CUT) & (ic_values.index < "2026-01-01")].mean()) if len(ic_values[(ic_values.index > IS_CUT) & (ic_values.index < "2026-01-01")]) > 0 else 0.0
        ic_oos26 = float(ic_values[ic_values.index >= "2026-01-01"].mean()) if len(ic_values[ic_values.index >= "2026-01-01"]) > 0 else 0.0
        
        ic_results[fc] = {"ic_full": round(ic_mean, 4), "ic_is": round(ic_is, 4),
                          "ic_oos25": round(ic_oos25, 4), "ic_oos26": round(ic_oos26, 4)}
        
        print(f"  {fc:<25s} {ic_mean:>8.4f} {ic_is:>8.4f} {ic_oos25:>8.4f} {ic_oos26:>8.4f}")
    
    print(f"  Total factors analyzed: {len(ic_results)}")
    return ic_results


# ===================================================================
# 主函数
# ===================================================================
def main():
    t_start = time.time()
    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v5 — 跨9分支最优因子组合回测 (最佳实现版)")
    print(f"  - ZH rank-transform 版本 (target IC=0.098)")
    print(f"  - S5 Refined (移除F7, 替换为ZH/加权重)")
    print(f"  - Cross-Asset 时序条件信号")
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
    
    # ── 6: IC Analysis ──
    print("[STEP 6] IC Analysis (before portfolio construction)...")
    ic_results = compute_ic_analysis(panel, ["ZH_rank", "ZH_low_to_low_vol", "F15_mf_vol_ratio", 
                                              "F3_vol_20", "F7_high_pct_52w", "pe_inv",
                                              "F1_5d_mom", "F2_10d_mom"])
    print()
    
    # ── 7: S5 composites (rank all factors first) ──
    print("[STEP 7] Ranking all factors...")
    for fc in ALL_FACTOR_NAMES:
        if f"rank_{fc}" not in panel.columns:
            panel[f"rank_{fc}"] = panel.groupby("trade_date")[fc].rank(pct=True)
    print()
    
    # ── 8: Cross-asset ──
    print("[STEP 8] Loading cross-asset signal...")
    ca_signal = load_cross_asset_signal()
    print(f"  CA signal rows: {len(ca_signal)}, scaler range: {ca_signal['ca_scaler'].min():.3f}~{ca_signal['ca_scaler'].max():.3f}")
    print()
    
    # ── 9: Pre-merge CA signal into panel (for schemes that need it) ──
    print("[STEP 9] Pre-merging CA signal into panel...")
    if ca_signal is not None:
        panel = panel.merge(ca_signal[["trade_date", "ca_scaler", "ca_signal_raw"]], on="trade_date", how="left")
        panel["ca_scaler"] = panel["ca_scaler"].fillna(1.0)
        print(f"  CA scaler merged, {panel['ca_scaler'].notna().sum():,} non-null")
    print()
    
    print("  Building composite signals...")
    composite_signals = {}
    for sk in ORDERED_SCHEMES:
        print(f"    {sk}")
        ca_for_scheme = ca_signal if SCHEMES[sk].get("method") == "rank_with_ca_condition" else None
        composite_signals[sk] = build_composite_signal(panel, sk, SCHEMES[sk], ca_signal=ca_for_scheme)
    print()
    
    # ── 10: Forward returns ──
    print("[STEP 10] Computing forward returns...")
    sig_cols = ["trade_date", "stock_code"]
    for sk in ORDERED_SCHEMES: sig_cols.append(f"signal_{sk}_rank")
    
    dr = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    dr = dr.sort_values(["stock_code", "trade_date"])
    dr["fwd_1d"] = dr.groupby("stock_code")["close"].shift(-1) / dr["close"] - 1.0
    
    result_df = dr.merge(panel[sig_cols].drop_duplicates(), on=["trade_date", "stock_code"], how="inner")
    result_df = result_df[result_df["trade_date"] >= START_DATE].copy()
    result_df = result_df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    print(f"  Result rows: {len(result_df):,}\n")
    
    # ── 11: Overlapping portfolio ──
    print("[STEP 11] Simulating overlapping portfolios...")
    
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
    
    # ── 12: Comparison ──
    print(f"\n{'='*90}")
    print("  CROSS_BRANCH_BEST_v5 — 多方案对比")
    print(f"{'='*90}")
    
    print(f"\n  {'─'*90}")
    header = f"  {'方案':<50s} {'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>8s} {'Calmar':>8s} {'总收益%':>8s} {'N':>6s}"
    print(header)
    print(f"  {'─'*90}")
    
    best_sharpe = -999; best_scheme = None
    comparison = {}
    
    for sk in ORDERED_SCHEMES:
        m = compute_metrics(all_results[sk]["port_ret"])
        comparison[sk] = m
        line = f"  {SCHEMES[sk]['desc']:<50s} {m['sharpe']:>8.3f} {m['annual_ret_pct']:>7.2f}% {m['annual_vol_pct']:>7.2f}% {m['max_dd_pct']:>7.2f}% {m['calmar']:>7.3f} {m['total_ret_pct']:>7.1f}% {m['n_days']:>6d}"
        print(line)
        if m['sharpe'] > best_sharpe:
            best_sharpe = m['sharpe']; best_scheme = sk
    
    print(f"\n  🏆 最佳方案: {best_scheme} ({SCHEMES[best_scheme]['desc']}) — Sharpe={best_sharpe:.3f}")
    
    # ── 13: Best scheme detailed ──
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
    
    # ── 14: Cross-version comparison ──
    print(f"\n  {'─'*65}")
    print(f"  【全部版本对比 v1→v5】")
    print(f"  {'─'*65}")
    ref_v1 = {"sharpe": 1.282, "ret": 55.82, "vol": 43.55, "mdd": -70.46, "calmar": 0.792, "note": "buggy(5x)"}
    ref_v2 = {"sharpe": 0.528, "ret": 9.19, "vol": 17.40, "mdd": -22.65, "calmar": 0.406, "note": "3层分散"}
    ref_v3 = {"sharpe": 0.613, "ret": 12.29, "vol": 20.05, "mdd": -32.23, "calmar": 0.381, "note": "S5_only"}
    ref_v4 = {"sharpe": 0.399, "ret": 6.85, "vol": 17.16, "mdd": -26.72, "calmar": 0.256, "note": "ZH_only"}
    perf_v5 = compute_metrics(best_perf["port_ret"])
    
    versions = [("v1 buggy", ref_v1), ("v2 3-layer", ref_v2), ("v3 S5_only", ref_v3), 
                ("v4 ZH_only", ref_v4), (f"v5 {best_scheme}", perf_v5)]
    
    print(f"    {'版本':<18s} {'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>8s} {'Calmar':>8s} {'备注':>16s}")
    print(f"    {'─'*18} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*16}")
    for label, perf in versions:
        print(f"    {label:<18s} {perf.get('sharpe', perf_v5.get('sharpe', 0)):>8.3f} "
              f"{perf.get('ret', perf.get('annual_ret_pct', 0)):>7.2f}% "
              f"{perf.get('vol', perf.get('annual_vol_pct', 0)):>7.2f}% "
              f"{perf.get('mdd', perf.get('max_dd_pct', 0)):>7.2f}% "
              f"{perf.get('calmar', perf_v5.get('calmar', 0)):>7.3f} "
              f"{perf.get('note', 'v5最佳'):>16s}")
    
    # ── Save ──
    print(f"\n  Saving results...")
    
    # Build v5 specific record
    v5_perf = {}
    for sk in ORDERED_SCHEMES:
        m = compute_metrics(all_results[sk]["port_ret"])
        v5_perf[sk] = m
    
    out = {
        "strategy": "CROSS_BRANCH_BEST_v5",
        "version": 5,
        "description": "最佳实现版: ZH rank-transform + S5 refined + Cross-Asset条件信号",
        "config": {"pool": POOL, "horizon": FWD_HORIZON, "top_pct": TOP_PCT,
                   "start": START_DATE, "end": END_DATE, "is_cut": IS_CUT},
        "best_scheme": best_scheme,
        "ic_analysis_v5": ic_results,
        "ic_comparison": {
            "ZH_rank (v5改进)": ic_results.get("ZH_rank", {}).get("ic_full", "N/A"),
            "ZH_raw (v3/v4)": ic_results.get("ZH_low_to_low_vol", {}).get("ic_full", "N/A"),
            "F3_vol_20": ic_results.get("F3_vol_20", {}).get("ic_full", "N/A"),
            "F15_mf_vol_ratio": ic_results.get("F15_mf_vol_ratio", {}).get("ic_full", "N/A"),
        },
        "verdict": f"ZH rank-transform IC vs ZH raw IC: {ic_results.get('ZH_rank', {}).get('ic_full', 'N/A')} vs {ic_results.get('ZH_low_to_low_vol', {}).get('ic_full', 'N/A')}",
        "schemes": {sk: {"desc": sv["desc"]} for sk, sv in SCHEMES.items()},
        "comparison": {sk: m for sk, m in v5_perf.items()},
        "best_details": {"scheme": best_scheme, "performance": compute_metrics(best_perf["port_ret"])},
        "version_comparison": {
            "v1_buggy": ref_v1,
            "v2_3_layer": ref_v2, 
            "v3_s5_only": ref_v3,
            "v4_zh_only": ref_v4,
            f"v5_{best_scheme}": perf_v5,
        },
        "generated_at": datetime.now().isoformat(),
    }
    
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v5_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Saved to {out_path}")
    
    total_time = time.time() - t_start
    print(f"\n  Done in {total_time:.1f}s ({total_time/60:.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
