#!/usr/bin/env python3
"""bt_cross_branch_best_v3.py — 跨9分支最优因子组合回测 v3 (优化版)

v2问题分析与v3改进:
  问题1: 3层层级架构导致信号经过2次截面排序, 信息损失大
  问题2: S5与F15/F7重叠, 造成~43%权重集中于2个因子
  问题3: 截面IC极弱(+0.01), 但IC IR尚可(0.81)

v3改进:
  1. 去掉层级架构, 直接因子排名等权聚合
  2. 不用S5合成因子(避免重叠), 只用8个底层因子
  3. 同时测试Z-score法和Percentile Rank法
  4. 同时测试多个组合方案, 自动选最优
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, zscore

# ── 路径 ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF     = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB     = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
DATA_CA     = os.path.join(BASE_DIR, "data", "cross_asset")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 配置 ──
POOL = "csi500"
FWD_HORIZON = 5
TOP_PCT = 0.10
START_DATE = "2020-01-01"
END_DATE = "2026-06-18"
IS_CUT = "2024-12-31"

# ── v3 各组合方案 ──
SCHEMES = {
    "v3_equal_rank": {
        "desc": "等权排名聚合(8因子, 无S5)",
        "factors": [
            "F15_mf_vol_ratio", "F7_high_pct_52w", "pe_inv",
            "ZH_low_to_low_vol", "F12_mf_buy_ratio", "F3_vol_20",
            "L1_lowvol_macd_obv", "CA_agree_basis_qvix"
        ],
        "method": "rank"  # percentile rank, then equal-weight
    },
    "v3_equal_zscore": {
        "desc": "等权Z-score聚合(8因子, 无S5)",
        "factors": [
            "F15_mf_vol_ratio", "F7_high_pct_52w", "pe_inv",
            "ZH_low_to_low_vol", "F12_mf_buy_ratio", "F3_vol_20",
            "L1_lowvol_macd_obv", "CA_agree_basis_qvix"
        ],
        "method": "zscore"  # cross-sectional z-score, then equal-weight
    },
    "v3_core_enhanced": {
        "desc": "核心(rank)+增强(zscore)混合: F15+F7+ZH+PE等权rank + 其余zscore",
        "core_factors": ["F15_mf_vol_ratio", "F7_high_pct_52w", "pe_inv", "ZH_low_to_low_vol"],
        "enhance_factors": ["F12_mf_buy_ratio", "F3_vol_20", "L1_lowvol_macd_obv", "CA_agree_basis_qvix"],
        "method": "hybrid",
        "core_weight": 0.70,
        "enhance_weight": 0.30
    },
    "v3_s5_only": {
        "desc": "仅S5合成(不含底层因子, 去重叠)",
        "factors": ["S5_composite_score"],
        "method": "rank"
    },
}

ORDERED_SCHEMES = ["v3_equal_rank", "v3_equal_zscore", "v3_core_enhanced", "v3_s5_only"]

# ===================================================================
# 工具函数
# ===================================================================
def load_universe(pool="csi500", ref_date="2026-06"):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR)
                        if f.startswith(pool + "_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"No universe file for {pool}")
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code:
                continue
            if "." in code:
                codes.add(code)
            elif code.startswith(("6", "9")):
                codes.add("sh." + code)
            else:
                codes.add("sz." + code)
    return sorted(codes)


def load_panel(codes, data_dir, cols=None):
    frames = []
    loaded = 0
    for code in codes:
        mkt, sym = code.split(".")
        path = os.path.join(data_dir, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path)
        if cols:
            df = df[cols]
        frames.append(df)
        loaded += 1
    if not frames:
        return pd.DataFrame(), loaded
    full = pd.concat(frames, ignore_index=True)
    return full, loaded


def cross_section_ic(signal, fwd_ret, min_obs=10):
    valid = signal.notna() & fwd_ret.notna()
    s, r = signal[valid], fwd_ret[valid]
    if len(s) < min_obs:
        return 0.0
    rho, _ = spearmanr(s, r)
    return rho if not np.isnan(rho) else 0.0


def compute_metrics(daily_returns, freq=252):
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe": 0, "annual_ret_pct": 0, "annual_vol_pct": 0,
                "max_dd_pct": 0, "calmar": 0, "n_days": 0}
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
    return {
        "sharpe": round(sharpe, 3),
        "annual_ret_pct": round(annual_ret * 100, 2),
        "annual_vol_pct": round(annual_vol * 100, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "calmar": round(calmar, 3),
        "n_days": n,
        "total_ret_pct": round(total_ret * 100, 2),
    }


# ===================================================================
# 因子计算函数
# ===================================================================
def compute_F15_mf_vol_ratio(g):
    num = g["buy_lg_vol"].values
    den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
    return np.where(den > 0, num / (den + 1e-10), 0.5)


def compute_F7_high_pct_52w(g, window=252):
    max_high = g["high"].rolling(window, min_periods=60).max()
    return (g["close"] / (max_high + 1e-10)).values


def compute_F3_vol_20(g, window=20):
    vol = g["returns"].rolling(window, min_periods=5).std()
    return (-vol).values


def compute_F12_mf_buy_ratio(g):
    total = g["volume"].values
    buy = g["buy_lg_vol"].values
    return np.where(total > 0, buy / (total + 1e-10), 0.0)


def compute_pe_inv(g):
    pe = g["pe"].values
    pe_safe = np.where((pe > 0) & (pe < 500), pe, np.nan)
    return -pe_safe


def compute_ZH_low_to_low_vol(g):
    if "turnover_rate_f" not in g.columns:
        return np.zeros(len(g))
    turnover_5 = g["turnover_rate_f"].rolling(5, min_periods=3).mean().fillna(0)
    vol_8 = g["returns"].rolling(8, min_periods=4).std().fillna(0)
    return -turnover_5.values + -vol_8.values


def compute_L1_lowvol_macd_obv(g):
    close = g["close"].values
    volume = g["volume"].values
    n = len(g)
    result = np.zeros(n)
    for i in range(n):
        if i >= 26:
            s12 = pd.Series(close[max(0, i-25):i+1]).ewm(span=12, adjust=False).mean().iloc[-1]
            s26 = pd.Series(close[max(0, i-12):i+1]).ewm(span=26, adjust=False).mean().iloc[-1]
            macd_signal = 1 if (s12 - s26) > 0 else -1
        else:
            macd_signal = 0
        if i >= 20:
            obv_sum = 0
            for j in range(i-19, i+1):
                if j > 0:
                    obv_sum += volume[j] if close[j] > close[j-1] else -volume[j]
            obv_signal = 1 if obv_sum > 0 else -1
        else:
            obv_signal = 0
        if i >= 20:
            vol = np.std(close[i-19:i+1] / np.maximum(close[i-20:i], 1))
            vol_z = -((vol - 1) / 0.01)
        else:
            vol_z = 0
        result[i] = macd_signal * 0.3 + obv_signal * 0.3 + vol_z * 0.4
    return result


def compute_CA_agree_basis_qvix(g, mkt_series=None):
    if mkt_series is None:
        return np.zeros(len(g))
    dates = g["trade_date"].values
    amounts = g["amount"].values
    result = np.zeros(len(dates))
    for i, d in enumerate(dates):
        mkt_signal = mkt_series.get(d, 0)
        result[i] = mkt_signal * amounts[i]
    return result


FACTOR_COMPUTERS = {
    "F15_mf_vol_ratio":     compute_F15_mf_vol_ratio,
    "F7_high_pct_52w":      compute_F7_high_pct_52w,
    "F3_vol_20":            compute_F3_vol_20,
    "F12_mf_buy_ratio":     compute_F12_mf_buy_ratio,
    "pe_inv":               compute_pe_inv,
    "ZH_low_to_low_vol":    compute_ZH_low_to_low_vol,
    "L1_lowvol_macd_obv":   compute_L1_lowvol_macd_obv,
}

ALL_FACTOR_NAMES = list(FACTOR_COMPUTERS.keys()) + ["CA_agree_basis_qvix"]


def compute_all_factors(panel, mkt_signal=None):
    n_stocks = panel["stock_code"].nunique()
    print(f"[FACTOR] Computing {len(FACTOR_COMPUTERS)} factors for {n_stocks} stocks...")
    t0 = time.time()
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()
    factor_cols = ALL_FACTOR_NAMES
    for fc in factor_cols:
        panel[fc] = np.nan
    stock_codes = panel["stock_code"].unique()
    for idx, code in enumerate(stock_codes):
        mask = panel["stock_code"] == code
        g = panel.loc[mask].copy()
        for name, fn in FACTOR_COMPUTERS.items():
            try:
                panel.loc[mask, name] = fn(g)
            except Exception:
                panel.loc[mask, name] = np.nan
        if mkt_signal is not None:
            try:
                panel.loc[mask, "CA_agree_basis_qvix"] = compute_CA_agree_basis_qvix(g, mkt_signal)
            except Exception:
                panel.loc[mask, "CA_agree_basis_qvix"] = 0.0
        if (idx + 1) % 100 == 0:
            print(f"  [{idx+1}/{n_stocks}] {time.time()-t0:.1f}s", flush=True)
    print(f"[FACTOR] Done in {time.time()-t0:.1f}s")
    return panel


# ===================================================================
# 合成信号构建函数
# ===================================================================
def build_composite_signal(panel, scheme_name, scheme_config):
    """构建组合信号, 返回{date: {code: signal}}字典和排名后的signal_col"""
    s = scheme_config
    method = s["method"]
    
    if method == "rank":
        factors = s["factors"]
        score = None
        for fc in factors:
            if fc not in panel.columns:
                print(f"  WARNING: {fc} not found, skipping")
                continue
            rank_col = f"rank_{fc}"
            panel[rank_col] = panel.groupby("trade_date")[fc].rank(pct=True)
            if score is None:
                score = panel[rank_col]
            else:
                score += panel[rank_col]
        signal_col = f"composite_{scheme_name}"
        panel[signal_col] = score / len(factors) if score is not None else 0.5
        panel[f"{signal_col}_rank"] = panel.groupby("trade_date")[signal_col].rank(pct=True)
        return panel[f"{signal_col}_rank"]
    
    elif method == "zscore":
        factors = s["factors"]
        score = None
        for fc in factors:
            if fc not in panel.columns:
                continue
            # Cross-sectional z-score
            zcol = f"z_{fc}"
            panel[zcol] = panel.groupby("trade_date")[fc].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-10)
            )
            if score is None:
                score = panel[zcol]
            else:
                score += panel[zcol]
        signal_col = f"composite_{scheme_name}"
        panel[signal_col] = score / len(factors) if score is not None else 0.0
        panel[f"{signal_col}_rank"] = panel.groupby("trade_date")[signal_col].rank(pct=True)
        return panel[f"{signal_col}_rank"]
    
    elif method == "hybrid":
        core_factors = s["core_factors"]
        enhance_factors = s["enhance_factors"]
        core_w = s["core_weight"]
        enhance_w = s["enhance_weight"]
        
        core_score = None
        for fc in core_factors:
            if fc not in panel.columns:
                continue
            rank_col = f"rank_{fc}"
            panel[rank_col] = panel.groupby("trade_date")[fc].rank(pct=True)
            if core_score is None:
                core_score = panel[rank_col]
            else:
                core_score += panel[rank_col]
        if core_score is not None:
            core_score /= len(core_factors)
        
        enhance_score = None
        for fc in enhance_factors:
            if fc not in panel.columns:
                continue
            zcol = f"z_{fc}"
            panel[zcol] = panel.groupby("trade_date")[fc].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-10)
            )
            if enhance_score is None:
                enhance_score = panel[zcol]
            else:
                enhance_score += panel[zcol]
        if enhance_score is not None:
            enhance_score /= len(enhance_factors)
        
        signal_col = f"composite_{scheme_name}"
        panel[signal_col] = core_w * core_score + enhance_w * enhance_score
        panel[f"{signal_col}_rank"] = panel.groupby("trade_date")[signal_col].rank(pct=True)
        return panel[f"{signal_col}_rank"]
    
    else:
        raise ValueError(f"Unknown method: {method}")


# ===================================================================
# 主函数
# ===================================================================
def main():
    t_start = time.time()
    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v3 — 跨9分支最优因子组合回测 (优化版)")
    print(f"  测试 {len(SCHEMES)} 种组合方案, 自动对比")
    print(f"  Pool: {POOL} | Horizon: {FWD_HORIZON}d | Top: {TOP_PCT:.0%}")
    print(f"  Period: {START_DATE} ~ {END_DATE} | IS cut: {IS_CUT}")
    print("=" * 90)
    print()

    for sk, sv in SCHEMES.items():
        print(f"  方案 {sk}: {sv['desc']}")
    print()

    # ── 1. Universe ──
    print("[STEP 1] Loading universe csi500...")
    universe = load_universe(POOL)
    print(f"  Universe: {len(universe)} codes\n")

    # ── 2. Stock OHLCV ──
    print("[STEP 2] Loading stock OHLCV data...")
    stock_cols = ["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"]
    panel, n_loaded = load_panel(universe, DATA_STOCKS, cols=stock_cols)
    print(f"  Stock files loaded: {n_loaded}/{len(universe)}")
    print(f"  Panel: {len(panel):,} rows\n")

    # ── 3. Date filter ──
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"[STEP 3] Date-filtered: {len(panel):,} rows\n")

    # ── 4. MoneyFlow ──
    print("[STEP 4] Merging MoneyFlow data...")
    mf_cols = ["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol"]
    mf, n_mf = load_panel(universe, DATA_MF, cols=mf_cols)
    print(f"  MoneyFlow files loaded: {n_mf}/{len(universe)}")
    panel = panel.merge(mf, on=["stock_code", "trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")

    # ── 5. Daily_Basic ──
    print("[STEP 5] Merging daily_basic data (PE, turnover_rate_f)...")
    db_cols = ["stock_code", "trade_date", "pe", "turnover_rate_f"]
    db, n_db = load_panel(universe, DATA_DB, cols=db_cols)
    print(f"  DailyBasic files loaded: {n_db}/{len(universe)}")
    panel = panel.merge(db, on=["stock_code", "trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")

    # ── 6. CrossAsset ──
    print("[STEP 6] Loading CrossAsset data...")
    ca_path = os.path.join(DATA_CA, "cross_asset.parquet")
    mkt_signal = None
    if os.path.exists(ca_path):
        ca = pd.read_parquet(ca_path)
        ca["trade_date"] = pd.to_datetime(ca["trade_date"])
        ca = ca[(ca["trade_date"] >= "2019-01-01") & (ca["trade_date"] <= END_DATE)]
        ca["mkt_panic"] = -ca["if_basis_csi500"].fillna(0) * ca["qvix_500"].fillna(1)
        mkt_signal = dict(zip(ca["trade_date"], ca["mkt_panic"]))
        print(f"  CrossAsset: {len(ca)} days\n")
    else:
        print(f"  CrossAsset: NOT FOUND\n")

    # ── 7. Factor computation ──
    print("[STEP 7] Computing factor values...")
    panel = compute_all_factors(panel, mkt_signal)
    print()

    # ── 8. Compute F1/F2 for S5 ──
    print("[STEP 8] Computing S5 composite (for v3_s5_only scheme)...")
    panel["F1_5d_mom"] = panel.groupby("stock_code")["close"].pct_change(5)
    panel["F2_10d_mom"] = panel.groupby("stock_code")["close"].pct_change(10)
    
    # Rank F1, F2
    for fc in ["F1_5d_mom", "F2_10d_mom"]:
        panel[f"rank_{fc}"] = panel.groupby("trade_date")[fc].rank(pct=True)
    
    # Rank all factor columns
    for fc in ALL_FACTOR_NAMES:
        panel[f"rank_{fc}"] = panel.groupby("trade_date")[fc].rank(pct=True)
    
    # Build S5
    panel["S5_composite_score"] = (
        0.2 * panel["rank_F15_mf_vol_ratio"] +
        0.2 * panel["rank_F7_high_pct_52w"] +
        0.2 * panel["rank_F3_vol_20"] +
        0.2 * panel["rank_F1_5d_mom"] +
        0.2 * panel["rank_F2_10d_mom"]
    )
    panel["rank_S5_composite_score"] = panel.groupby("trade_date")["S5_composite_score"].rank(pct=True)
    print("  S5 ready\n")

    # ── 9. Build all scheme composites ──
    print("[STEP 9] Building composite signals for all schemes...")
    composite_signals = {}
    for sk, sv in SCHEMES.items():
        print(f"  Building {sk}: {sv['desc']}")
        if sk == "v3_s5_only":
            # S5 already computed as rank_S5_composite_score
            composite_signals[sk] = panel["rank_S5_composite_score"]
        else:
            composite_signals[sk] = build_composite_signal(panel, sk, sv)
    print()

    # ── 10. Individual factor IC analysis ──
    print("[STEP 10] Computing individual factor ICs...")
    
    # Build forward returns
    dr = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    dr = dr.sort_values(["stock_code", "trade_date"])
    dr["fwd_1d"] = dr.groupby("stock_code")["close"].shift(-1) / dr["close"] - 1.0
    
    sig_cols = ["trade_date", "stock_code"]
    # Add all factor ranks and scheme composites
    for fc in ALL_FACTOR_NAMES:
        sig_cols.append(f"rank_{fc}")
    sig_cols.append("rank_S5_composite_score")
    for sk in SCHEMES:
        sig_cols.append(f"composite_{sk}_rank" if sk != "v3_s5_only" else "rank_S5_composite_score")
    
    # De-duplicate sig_cols
    sig_cols = list(dict.fromkeys(sig_cols))
    
    result_df = dr.merge(panel[sig_cols].drop_duplicates(), on=["trade_date", "stock_code"], how="inner")
    result_df = result_df[result_df["trade_date"] >= START_DATE].copy()
    result_df = result_df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    
    # Compute daily IC for each factor and scheme
    ic_records = {fc: [] for fc in ALL_FACTOR_NAMES}
    ic_records["S5_composite_score"] = []
    for sk in SCHEMES:
        ic_records[sk] = []
    
    for d, g in result_df.groupby("trade_date"):
        for fc in ALL_FACTOR_NAMES:
            ic = cross_section_ic(g[f"rank_{fc}"], g["fwd_1d"])
            ic_records[fc].append(ic)
        ic = cross_section_ic(g["rank_S5_composite_score"], g["fwd_1d"])
        ic_records["S5_composite_score"].append(ic)
        for sk in SCHEMES:
            col = f"composite_{sk}_rank" if sk != "v3_s5_only" else "rank_S5_composite_score"
            if col in g.columns:
                ic = cross_section_ic(g[col], g["fwd_1d"])
                ic_records[sk].append(ic)
    
    print(f"\n  {'─'*60}")
    print(f"  【单因子IC统计 (Full Period)】")
    print(f"  {'─'*60}")
    ic_summary = {}
    for name, ic_list in ic_records.items():
        ic_arr = np.array(ic_list)
        ic_mean = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1))
        icir = ic_mean / (ic_std + 1e-10) * np.sqrt(252)
        print(f"    {name:30s}: IC={ic_mean:+.4f}  IR={icir:.2f}  Std={ic_std:.4f}")
        ic_summary[name] = {"ic": round(ic_mean, 4), "ir": round(icir, 2), "std": round(ic_std, 4)}
    print()

    # ── 11. Overlapping portfolio simulation for each scheme ──
    print("[STEP 11] Simulating overlapping portfolios for all schemes...")
    
    # Pre-process score data for all schemes
    score_data_all = {}
    for d, g in result_df.groupby("trade_date"):
        score_data_all[d] = {}
        for sk in SCHEMES:
            col = f"composite_{sk}_rank" if sk != "v3_s5_only" else "rank_S5_composite_score"
            if col in g.columns:
                sorted_stocks = g.sort_values(col, ascending=False)
                top_codes = sorted_stocks.head(max(1, int(len(sorted_stocks) * TOP_PCT)))["stock_code"].tolist()
                score_data_all[d][sk] = top_codes
    
    daily_data = {}
    for d, g in result_df.groupby("trade_date"):
        daily_data[d] = dict(zip(g["stock_code"], g["fwd_1d"]))
    
    sorted_dates = sorted(daily_data.keys())
    
    all_results = {}
    for sk in SCHEMES:
        print(f"  Simulating {sk}...")
        
        cohort_queue = []
        daily_ret = []
        daily_ics = []
        
        for di, date in enumerate(sorted_dates):
            if date in score_data_all and sk in score_data_all[date]:
                cohort_queue.append((di, score_data_all[date][sk]))
            
            cohort_queue = [(ed, cc) for ed, cc in cohort_queue if di - ed < 5]
            
            all_held = set()
            for _, codes in cohort_queue:
                all_held.update(codes)
            
            if di + 1 < len(sorted_dates) and all_held:
                next_date = sorted_dates[di + 1]
                next_day_holdings = daily_data.get(next_date, {})
                returns_list = [next_day_holdings.get(code, np.nan) for code in all_held]
                returns_list = [r for r in returns_list if np.isfinite(r)]
                port_ret = np.mean(returns_list) if returns_list else 0.0
            else:
                port_ret = 0.0
            
            # Daily IC for this scheme
            if date in score_data_all and sk in score_data_all[date]:
                day_df = result_df[result_df["trade_date"] == date]
                col = f"composite_{sk}_rank" if sk != "v3_s5_only" else "rank_S5_composite_score"
                if col in day_df.columns and len(day_df) > 10:
                    ic = cross_section_ic(day_df[col], day_df["fwd_1d"])
                else:
                    ic = 0.0
            else:
                ic = 0.0
            daily_ics.append(ic)
            
            daily_ret.append({
                "trade_date": date,
                "port_ret": port_ret,
                "n_held": len(all_held),
                "ic": ic,
            })
        
        perf_df = pd.DataFrame(daily_ret)
        perf_df = perf_df[perf_df["n_held"] > 0].reset_index(drop=True)
        all_results[sk] = perf_df
    
    # ── 12. Results comparison ──
    print(f"\n{'='*90}")
    print("  CROSS_BRANCH_BEST_v3 — 多方案对比结果")
    print(f"{'='*90}")
    
    is_mask_f = result_df["trade_date"].drop_duplicates()
    is_mask_f = is_mask_f <= IS_CUT
    
    print(f"\n  {'─'*90}")
    print(f"  【Full Period 全方案对比】")
    print(f"  {'─'*90}")
    
    header = f"  {'方案':<25s} {'Sharpe':>8s} {'年化%':>8s} {'波动%':>8s} {'MDD%':>8s} {'Calmar':>8s} {'IC':>8s} {'IC_IR':>8s} {'N':>6s}"
    print(header)
    print(f"  {'─'*90}")
    
    best_sharpe = -999
    best_scheme = None
    comparison_data = {}
    
    for sk in SCHEMES:
        perf_df = all_results[sk]
        m = compute_metrics(perf_df["port_ret"])
        ic_mean = np.mean(daily_ics if False else [])
        # Actually compute IC for full period
        ic_values = all_results[sk]["ic"].values
        ic_m = float(np.mean(ic_values))
        ic_s = float(np.std(ic_values, ddof=1))
        ic_ir = ic_m / (ic_s + 1e-10) * np.sqrt(252)
        
        comparison_data[sk] = {"metrics": m, "ic_mean": ic_m, "ic_ir": ic_ir}
        
        sharpe_str = f"{m['sharpe']:.3f}" if m['sharpe'] != 0 else "N/A"
        line = f"  {SCHEMES[sk]['desc']:<25s} {sharpe_str:>8s} {m['annual_ret_pct']:>7.2f}% {m['annual_vol_pct']:>7.2f}% {m['max_dd_pct']:>7.2f}% {m['calmar']:>7.3f} {ic_m:>+7.4f} {ic_ir:>6.2f} {m['n_days']:>6d}"
        print(line)
        
        if m['sharpe'] > best_sharpe:
            best_sharpe = m['sharpe']
            best_scheme = sk
    
    print(f"\n  🏆 最佳方案: {best_scheme} ({SCHEMES[best_scheme]['desc']}) — Sharpe={best_sharpe:.3f}")
    
    # ── 13. Best scheme detailed report ──
    print(f"\n{'='*90}")
    print(f"  【最佳方案详细报告: {best_scheme}】")
    print(f"{'='*90}")
    
    best_perf = all_results[best_scheme]
    
    # IC stats
    print(f"\n  {'─'*65}")
    print(f"  【截面1日IC统计】")
    print(f"  {'─'*65}")
    dates_arr = best_perf["trade_date"].values
    for label, mask_def in [("IS (2020-2024)", dates_arr <= np.datetime64(IS_CUT)),
                            ("OOS-2025     ", (dates_arr > np.datetime64(IS_CUT)) & (dates_arr < np.datetime64("2026-01-01"))),
                            ("OOS-2026     ", dates_arr >= np.datetime64("2026-01-01")),
                            ("Full Period  ", slice(None))]:
        if isinstance(mask_def, slice):
            ic_slice = best_perf["ic"].values
        else:
            ic_slice = best_perf["ic"].values[mask_def]
        if len(ic_slice) == 0:
            continue
        ic_m = ic_slice.mean()
        ic_s = ic_slice.std()
        ic_ir = ic_m / (ic_s + 1e-10) * np.sqrt(252)
        ic_pos = (ic_slice > 0).mean()
        print(f"    {label}: IC={ic_m:+.4f}  IR={ic_ir:.2f}  Std={ic_s:.4f}  Win%={ic_pos:.0%}  N={len(ic_slice)}")
    
    # Portfolio
    print(f"\n  {'─'*65}")
    print(f"  【组合收益 - 重叠持仓 Top {TOP_PCT:.0%} @ {FWD_HORIZON}d】")
    print(f"  {'─'*65}")
    
    is_mask_best = best_perf["trade_date"] <= IS_CUT
    oos25_best = (best_perf["trade_date"] > IS_CUT) & (best_perf["trade_date"] < "2026-01-01")
    oos26_best = best_perf["trade_date"] >= "2026-01-01"
    
    for label, mask in [("IS (2020-2024)", is_mask_best),
                        ("OOS-2025     ", oos25_best),
                        ("OOS-2026     ", oos26_best),
                        ("Full Period  ", slice(None))]:
        sub = best_perf.iloc[mask] if isinstance(mask, slice) else best_perf[mask]
        if len(sub) == 0:
            continue
        m = compute_metrics(sub["port_ret"])
        print(f"    {label}:")
        print(f"      Sharpe:       {m['sharpe']:.3f}")
        print(f"      Annual Ret:   {m['annual_ret_pct']:.2f}%")
        print(f"      Annual Vol:   {m['annual_vol_pct']:.2f}%")
        print(f"      Max DD:       {m['max_dd_pct']:.2f}%")
        print(f"      Calmar:       {m['calmar']:.3f}")
        print(f"      Total Ret:    {m['total_ret_pct']:.1f}%")
        print(f"      N Days:       {m['n_days']}")
    
    # Yearly
    print(f"\n  {'─'*65}")
    print(f"  【年度收益明细】")
    print(f"  {'─'*65}")
    best_perf["year"] = best_perf["trade_date"].dt.year
    for yr, g in best_perf.groupby("year"):
        m = compute_metrics(g["port_ret"])
        print(f"    {yr}: Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  DD={m['max_dd_pct']:.1f}%  "
              f"Calmar={m['calmar']:.2f}  N={m['n_days']}")
    
    # ── 14. Save results ──
    print(f"\n  Saving results...")
    
    # Build full output
    out = {
        "strategy": "CROSS_BRANCH_BEST_v3",
        "version": 3,
        "config": {"pool": POOL, "horizon": FWD_HORIZON, "top_pct": TOP_PCT,
                   "start": START_DATE, "end": END_DATE, "is_cut": IS_CUT},
        "methodology": "overlapping_5_cohort_daily_pnl",
        "best_scheme": best_scheme,
        "schemes": {sk: {"desc": sv["desc"]} for sk, sv in SCHEMES.items()},
        "individual_factor_ic": ic_summary,
        "comparison": {},
        "best_details": {},
        "generated_at": datetime.now().isoformat(),
    }
    
    for sk in SCHEMES:
        cd = comparison_data[sk]
        out["comparison"][sk] = {
            "sharpe": cd["metrics"]["sharpe"],
            "annual_ret_pct": cd["metrics"]["annual_ret_pct"],
            "annual_vol_pct": cd["metrics"]["annual_vol_pct"],
            "max_dd_pct": cd["metrics"]["max_dd_pct"],
            "calmar": cd["metrics"]["calmar"],
            "total_ret_pct": cd["metrics"]["total_ret_pct"],
            "ic_mean": round(cd["ic_mean"], 4),
            "ic_ir": round(cd["ic_ir"], 2),
            "n_days": cd["metrics"]["n_days"],
        }
    
    # Best scheme detailed IC
    best_ic = {}
    for label, mask_def in [("is", dates_arr <= np.datetime64(IS_CUT)),
                            ("oos25", (dates_arr > np.datetime64(IS_CUT)) & (dates_arr < np.datetime64("2026-01-01"))),
                            ("oos26", dates_arr >= np.datetime64("2026-01-01")),
                            ("full", [])]:
        if isinstance(mask_def, list):
            ic_slice = best_perf["ic"].values
        else:
            ic_slice = best_perf["ic"].values[mask_def]
        if len(ic_slice) > 0:
            best_ic[label] = {
                "mean": float(ic_slice.mean()),
                "ir": float(ic_slice.mean() / (ic_slice.std() + 1e-10) * np.sqrt(252)),
                "std": float(ic_slice.std()),
                "win_rate": float((ic_slice > 0).mean()),
                "n": int(len(ic_slice)),
            }
    out["best_details"] = {
        "scheme": best_scheme,
        "description": SCHEMES[best_scheme]["desc"],
        "ic": best_ic,
        "performance": {
            label: compute_metrics(sub["port_ret"])
            for label, mask in [("is", is_mask_best), ("oos25", oos25_best),
                                ("oos26", oos26_best), ("full", slice(None))]
            if len(best_perf.iloc[mask] if not isinstance(mask, slice) else best_perf) > 0
        },
    }
    
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v3_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Saved to {out_path}")
    
    print(f"\n  Done in {time.time()-t_start:.1f}s ({((time.time()-t_start)/60):.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
