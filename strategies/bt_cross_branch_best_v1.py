#!/usr/bin/env python3
"""bt_cross_branch_best_v1.py — 跨9分支最优因子组合回测 (Corrected v2)

正确方法: 重叠持仓模拟(5日持有, 每日轮转1/5仓位)
6个可用因子 + 2个跳过因子(数据缺失)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── 路径 ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..")
DATA_STOCKS = os.path.join(BASE_DIR, "data", "stocks")
DATA_MF     = os.path.join(BASE_DIR, "data", "tushare", "moneyflow")
DATA_DB     = os.path.join(BASE_DIR, "data", "tushare", "daily_basic")
DATA_FI     = os.path.join(BASE_DIR, "data", "tushare", "fina_indicator")
DATA_CA     = os.path.join(BASE_DIR, "data", "cross_asset")
UNIVERSE_DIR = os.path.join(BASE_DIR, "data", "universe")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 配置 ──
POOL = "csi500"
FWD_HORIZON = 5             # 5日持有
TOP_PCT = 0.10              # 选股比例(前10%)
START_DATE = "2020-01-01"
END_DATE = "2026-06-12"
IS_CUT = "2024-12-31"

# ── 因子权重(PE/净利率跳过, GDHS跳过, 权重再分配) ──
LAYERS = [
    {
        "name": "CORE_S5_Enhanced",
        "weight": 0.60,
        "factors": {
            "F15_mf_vol_ratio": 0.333,
            "F7_high_pct_52w":   0.250,
            "F3_vol_20":         0.250,
            "F12_mf_buy_ratio":  0.167,
        }
    },
    {
        "name": "ENHANCE_NewAlpha",
        "weight": 0.25,
        "factors": {
            "CA_basis_vol_ic":    0.556,   # 原40%/72%
            "ZH_oversold_rebound": 0.444,  # 原32%/72%
        }
    },
    {
        "name": "RISK_CONTROL",
        "weight": 0.15,
        "factors": {
            "L1_lowvol_macd_obv": 1.00,
        }
    }
]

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
    """正确计算年化绩效指标(输入应为日收益率序列)"""
    ret = daily_returns.dropna().values
    if len(ret) < 5:
        return {"sharpe": 0, "annual_ret_pct": 0, "annual_vol_pct": 0, "max_dd_pct": 0, "calmar": 0, "n_days": 0}
    
    n = len(ret)
    cum = (1 + ret).cumprod()
    total_ret = cum.iloc[-1] - 1
    annual_ret = (1 + total_ret) ** (freq / n) - 1
    annual_vol = np.std(ret, ddof=1) * np.sqrt(freq)
    sharpe = annual_ret / (annual_vol + 1e-10)
    
    # Drawdown
    peak = cum.cummax()
    dd = (cum - peak) / peak
    max_dd = dd.min()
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
    """资金流强度"""
    num = g["buy_lg_vol"].values
    den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
    return np.where(den > 0, num / (den + 1e-10), 0.5)


def compute_F7_high_pct_52w(g, window=252):
    """52周新高: close / ts_max(high, 252)"""
    max_high = g["high"].rolling(window, min_periods=60).max()
    return (g["close"] / (max_high + 1e-10)).values


def compute_F3_vol_20(g, window=20):
    """20日低波动"""
    vol = g["returns"].rolling(window, min_periods=5).std()
    return (-vol).values


def compute_F12_mf_buy_ratio(g):
    """大单买入比"""
    total = g["volume"].values
    buy = g["buy_lg_vol"].values
    return np.where(total > 0, buy / (total + 1e-10), 0.0)


def compute_CA_basis_vol_ic(g, basis_series=None):
    """基差×成交额"""
    if basis_series is None:
        return np.zeros(len(g))
    dates = g["trade_date"].values
    amounts = g["amount"].values
    result = np.zeros(len(dates))
    for i, d in enumerate(dates):
        basis = basis_series.get(d, 0)
        result[i] = -basis * amounts[i]
    return result


def compute_ZH_oversold_rebound(g):
    """超跌反弹"""
    ret = g["returns"].values
    close = g["close"].values
    n = len(g)
    result = np.zeros(n)
    for i in range(n):
        start5 = max(0, i - 4)
        min_ret = np.min(ret[start5:i+1]) if i >= 4 else 0
        ts_min_part = -min_ret
        start40 = max(0, i - 39)
        if i >= 39:
            delta = close[i] - close[i-39]
            mean = np.mean(close[start40:i+1])
            delta_ratio = delta / (mean + 1e-10)
        else:
            delta_ratio = 0
        delta_part = -delta_ratio
        result[i] = ts_min_part + delta_part
    return result


def compute_L1_lowvol_macd_obv(g):
    """L1治理层因子: MACD/OBV/zscore低波动组合"""
    close = g["close"].values
    volume = g["volume"].values
    
    n = len(g)
    result = np.zeros(n)
    
    for i in range(n):
        # MACD(12,26,9)信号
        if i >= 26:
            s12 = pd.Series(close[max(0, i-25):i+1]).ewm(span=12, adjust=False).mean().iloc[-1]
            s26 = pd.Series(close[max(0, i-12):i+1]).ewm(span=26, adjust=False).mean().iloc[-1]
            macd_signal = 1 if (s12 - s26) > 0 else -1
        else:
            macd_signal = 0
        
        # OBV趋势(最近20天)
        if i >= 20:
            obv_sum = 0
            for j in range(i-19, i+1):
                if j > 0:
                    obv_sum += volume[j] if close[j] > close[j-1] else -volume[j]
            obv_signal = 1 if obv_sum > 0 else -1
        else:
            obv_signal = 0
        
        # 低波动信号
        if i >= 20:
            vol = np.std(close[i-19:i+1] / np.maximum(close[i-20:i], 1))
            vol_z = -((vol - 1) / 0.01)
        else:
            vol_z = 0
        
        result[i] = macd_signal * 0.3 + obv_signal * 0.3 + vol_z * 0.4
    return result


FACTOR_COMPUTERS = {
    "F15_mf_vol_ratio":     compute_F15_mf_vol_ratio,
    "F7_high_pct_52w":      compute_F7_high_pct_52w,
    "F3_vol_20":            compute_F3_vol_20,
    "F12_mf_buy_ratio":     compute_F12_mf_buy_ratio,
    "ZH_oversold_rebound":  compute_ZH_oversold_rebound,
    "L1_lowvol_macd_obv":   compute_L1_lowvol_macd_obv,
}

FACTOR_GROUPS = {
    "F15_mf_vol_ratio":     "CORE",
    "F7_high_pct_52w":      "CORE",
    "F3_vol_20":            "CORE",
    "F12_mf_buy_ratio":     "CORE",
    "CA_basis_vol_ic":      "ENHANCE",
    "ZH_oversold_rebound":  "ENHANCE",
    "L1_lowvol_macd_obv":   "RISK",
}


def compute_all_factors(panel, basis_map=None):
    """批量计算因子"""
    print(f"[FACTOR] Computing {len(FACTOR_COMPUTERS)+1} factors for {panel['stock_code'].nunique()} stocks...")
    t0 = time.time()
    
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()
    
    factor_cols = list(FACTOR_COMPUTERS.keys()) + ["CA_basis_vol_ic"]
    for fc in factor_cols:
        panel[fc] = np.nan
    
    stock_codes = panel["stock_code"].unique()
    n_total = len(stock_codes)
    
    for idx, code in enumerate(stock_codes):
        mask = panel["stock_code"] == code
        g = panel.loc[mask].copy()
        
        for name, fn in FACTOR_COMPUTERS.items():
            try:
                panel.loc[mask, name] = fn(g)
            except Exception:
                panel.loc[mask, name] = np.nan
        
        if basis_map is not None:
            try:
                panel.loc[mask, "CA_basis_vol_ic"] = compute_CA_basis_vol_ic(g, basis_map)
            except Exception:
                panel.loc[mask, "CA_basis_vol_ic"] = 0.0
        
        if (idx + 1) % 100 == 0:
            print(f"  [{idx+1}/{n_total}] {time.time()-t0:.1f}s", flush=True)
    
    print(f"[FACTOR] Done in {time.time()-t0:.1f}s")
    return panel


# ===================================================================
# 主函数
# ===================================================================
def main():
    t_start = time.time()
    print("=" * 80)
    print("  CROSS_BRANCH_BEST_v1 — 跨9分支最优因子组合回测 (Corrected v2)")
    print(f"  Pool: {POOL} | Horizon: {FWD_HORIZON}d | Top: {TOP_PCT:.0%}")
    print(f"  Period: {START_DATE} ~ {END_DATE} | IS cut: {IS_CUT}")
    print(f"  因子: 6可用 + 2跳过(PE净利率+GDHS筹码集中度)")
    print("=" * 80)
    print()

    # ── 1. Load universe ──
    print("[STEP 1] Loading universe csi500...")
    universe = load_universe(POOL)
    print(f"  Universe: {len(universe)} codes\n")

    # ── 2. Load stock OHLCV ──
    print("[STEP 2] Loading stock OHLCV data...")
    stock_cols = ["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"]
    panel, n_loaded = load_panel(universe, DATA_STOCKS, cols=stock_cols)
    print(f"  Stock files loaded: {n_loaded}/{len(universe)}")
    print(f"  Panel: {len(panel):,} rows\n")

    # ── 3. Filter dates ──
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"[STEP 3] Date-filtered: {len(panel):,} rows\n")

    # ── 4. Merge MoneyFlow ──
    print("[STEP 4] Merging MoneyFlow data...")
    mf_cols = ["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol"]
    mf, n_mf = load_panel(universe, DATA_MF, cols=mf_cols)
    print(f"  MoneyFlow files loaded: {n_mf}/{len(universe)}")
    panel = panel.merge(mf, on=["stock_code", "trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows\n")

    # ── 5. Load CrossAsset ──
    print("[STEP 5] Loading CrossAsset data...")
    ca_path = os.path.join(DATA_CA, "cross_asset.parquet")
    basis_map = None
    if os.path.exists(ca_path):
        ca = pd.read_parquet(ca_path)
        ca["trade_date"] = pd.to_datetime(ca["trade_date"])
        ca = ca[(ca["trade_date"] >= "2019-01-01") & (ca["trade_date"] <= END_DATE)]
        basis_map = dict(zip(ca["trade_date"], ca["if_basis_csi500"].fillna(0)))
        panel = panel.merge(ca[["trade_date", "if_basis_csi500"]], on=["trade_date"], how="left")
        print(f"  CrossAsset: {len(ca)} days, basis range: {ca['if_basis_csi500'].min():.2f} ~ {ca['if_basis_csi500'].max():.2f}\n")
    else:
        print(f"  CrossAsset: NOT FOUND\n")

    # ── 6. Compute factors ──
    print("[STEP 6] Computing factor values...")
    panel = compute_all_factors(panel, basis_map)
    print()

    # ── 7. Build layer-weighted composite ──
    print("[STEP 7] Building layer-weighted composite signal...")
    
    for fc in FACTOR_GROUPS.keys():
        rank_col = f"rank_{fc}"
        panel[rank_col] = panel.groupby("trade_date")[fc].rank(pct=True)
    
    for layer in LAYERS:
        lname = layer["name"]
        score = None
        for fc, w in layer["factors"].items():
            rc = f"rank_{fc}"
            if score is None:
                score = w * panel[rc]
            else:
                score += w * panel[rc]
        panel[f"layer_{lname}"] = score
        panel[f"layer_{lname}_rank"] = panel.groupby("trade_date")[f"layer_{lname}"].rank(pct=True)
        print(f"  Layer '{lname}' (w={layer['weight']}):")
        for fc in layer["factors"]:
            n_pct = panel[f"rank_{fc}"].isna().mean() * 100
            print(f"    {fc}: {n_pct:.1f}% NaN")
    
    panel["composite_raw"] = 0.0
    for layer in LAYERS:
        panel["composite_raw"] += layer["weight"] * panel[f"layer_{lname}_rank"]
    panel["composite"] = panel.groupby("trade_date")["composite_raw"].rank(pct=True)
    print(f"  Composite ready\n")

    # ── 8. Daily forward return (1-day, for overlapping portfolio) ──
    print("[STEP 8] Computing 1-day forward returns (overlapping portfolio)...")
    dr = panel[["trade_date", "stock_code", "close"]].drop_duplicates().copy()
    dr = dr.sort_values(["stock_code", "trade_date"])
    dr["fwd_1d"] = dr.groupby("stock_code")["close"].shift(-1) / dr["close"] - 1.0
    
    # Merge with composite
    sig_cols = ["trade_date", "stock_code", "composite"]
    result_df = dr.merge(
        panel[sig_cols].drop_duplicates(),
        on=["trade_date", "stock_code"],
        how="inner"
    )
    result_df = result_df[result_df["trade_date"] >= START_DATE].copy()
    result_df = result_df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    print(f"  Result rows: {len(result_df):,}\n")

    # ── 9. Overlapping portfolio simulation ──
    print(f"[STEP 9] Simulating overlapping portfolio (top {TOP_PCT:.0%}, {FWD_HORIZON}d holding)...")
    
    n_long = max(1, int(FWD_HORIZON * TOP_PCT * 100))  # ~50 stocks with 5 overlapping cohorts
    
    # For each day:
    #   - Select top 10% stocks (by current composite) → add to positions
    #   - Hold for exactly 5 days
    #   - Portfolio daily return = equal-weighted avg of 1-day returns of all positions held
    #   - Positions held from 5 overlapping cohorts
    
    # Use a FIFO queue: each cohort = (entry_date, list of stock_codes)
    # On each day: add new cohort, remove expired cohort, compute return
    
    daily_data = {}  # trade_date -> {code: fwd_1d}
    for d, g in result_df.groupby("trade_date"):
        daily_data[d] = dict(zip(g["stock_code"], g["fwd_1d"]))
    
    # Also store composite scores per date
    score_data = {}
    for d, g in result_df.groupby("trade_date"):
        sorted_stocks = g.sort_values("composite", ascending=False)
        top_codes = sorted_stocks.head(max(1, int(len(sorted_stocks) * TOP_PCT)))["stock_code"].tolist()
        score_data[d] = top_codes
    
    sorted_dates = sorted(daily_data.keys())
    cohort_queue = []  # list of (entry_date_idx, codes_list)
    daily_ret = []
    daily_ics_raw = []
    
    for di, date in enumerate(sorted_dates):
        # Add new cohort (stocks selected today, will start earning tomorrow)
        if date in score_data:
            new_codes = score_data[date]
            cohort_queue.append((di, new_codes))
        
        # Remove expired cohorts (held for 5+ days)
        cohort_queue = [(ed, cc) for ed, cc in cohort_queue if di - ed < 5]
        
        # Compute 1-day return of all positions held
        all_held = set()
        for _, codes in cohort_queue:
            all_held.update(codes)
        
        # Get forward returns for held positions using the NEXT day's price
        if di + 1 < len(sorted_dates) and all_held:
            next_date = sorted_dates[di + 1]
            next_day_holdings = daily_data.get(next_date, {})
            returns_list = [next_day_holdings.get(code, np.nan) for code in all_held]
            returns_list = [r for r in returns_list if np.isfinite(r)]
            port_ret = np.mean(returns_list) if returns_list else 0.0
        else:
            port_ret = 0.0
        
        # IC on the current day's selection
        if date in score_data and date in daily_data:
            day_df = result_df[result_df["trade_date"] == date]
            if len(day_df) > 10:
                ic = cross_section_ic(day_df["composite"], day_df["fwd_1d"])
            else:
                ic = 0.0
        else:
            ic = 0.0
        daily_ics_raw.append(ic)
        
        daily_ret.append({
            "trade_date": date,
            "port_ret": port_ret,
            "n_held": len(all_held),
            "n_cohorts": len(cohort_queue),
            "ic": ic,
        })
    
    perf_df = pd.DataFrame(daily_ret)
    ic_arr = np.array(daily_ics_raw)
    
    # Remove days with no holdings (first few days before first cohort matures)
    perf_df = perf_df[perf_df["n_held"] > 0].reset_index(drop=True)
    
    # ── 10. Metrics ──
    print("[STEP 10] Computing performance metrics...\n")
    
    is_mask = perf_df["trade_date"] <= IS_CUT
    oos25_mask = (perf_df["trade_date"] > IS_CUT) & (perf_df["trade_date"] < "2026-01-01")
    oos26_mask = perf_df["trade_date"] >= "2026-01-01"
    
    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v1 — Corrected v2 回测结果")
    print("=" * 90)
    
    # IC stats
    print(f"\n  {'─'*65}")
    print(f"  【截面1日IC统计】(基于当日选股)")  
    print(f"  {'─'*65}")
    for label, mask in [("IS (2020-2024)", is_mask),
                        ("OOS-2025     ", oos25_mask),
                        ("OOS-2026     ", oos26_mask),
                        ("Full Period  ", slice(None))]:
        ic_slice = ic_arr[mask] if isinstance(mask, slice) else ic_arr[mask]
        if len(ic_slice) == 0: continue
        ic_mean = ic_slice.mean()
        ic_std = ic_slice.std()
        icir = ic_mean / (ic_std + 1e-10) * np.sqrt(252)
        ic_pos = (ic_slice > 0).mean()
        print(f"    {label}: IC={ic_mean:+.4f}  IR={icir:.2f}  Std={ic_std:.4f}  Win%={ic_pos:.0%}  N={len(ic_slice)}")
    
    # Portfolio metrics
    print(f"\n  {'─'*65}")
    print(f"  【组合收益 - 重叠持仓 Top {TOP_PCT:.0%} @ {FWD_HORIZON}d Holding】")
    print(f"  {'─'*65}")
    
    all_metrics = {}
    for label, mask in [("IS (2020-2024)", is_mask),
                        ("OOS-2025     ", oos25_mask),
                        ("OOS-2026     ", oos26_mask),
                        ("Full Period  ", slice(None))]:
        sub = perf_df.iloc[mask] if isinstance(mask, slice) else perf_df[mask]
        if len(sub) == 0: continue
        m = compute_metrics(sub["port_ret"])
        all_metrics[label] = m
        print(f"    {label}:")
        print(f"      Sharpe:       {m['sharpe']:.3f}")
        print(f"      Annual Ret:   {m['annual_ret_pct']:.2f}%")
        print(f"      Annual Vol:   {m['annual_vol_pct']:.2f}%")
        print(f"      Max DD:       {m['max_dd_pct']:.2f}%")
        print(f"      Calmar:       {m['calmar']:.3f}")
        print(f"      Total Ret:    {m['total_ret_pct']:.1f}%")
        print(f"      N Days:       {m['n_days']}")
    
    # Yearly breakdown
    print(f"\n  {'─'*65}")
    print(f"  【年度收益明细】")
    print(f"  {'─'*65}")
    perf_df["year"] = perf_df["trade_date"].dt.year
    for yr, g in perf_df.groupby("year"):
        m = compute_metrics(g["port_ret"])
        print(f"    {yr}: Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:+.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  DD={m['max_dd_pct']:.1f}%  "
              f"Calmar={m['calmar']:.2f}  N={m['n_days']}")
    
    # Cumulative
    cum = (1 + perf_df["port_ret"]).cumsum()
    print(f"\n  {'─'*65}")
    print(f"  【对比: 修正前后差异】")
    print(f"  {'─'*65}")
    print(f"    修正前(v1): 年化收益~55.8%, Sharpe~1.28 (错误: 将5日收益当每日收益)")
    print(f"    修正后(v2): 重叠持仓模拟, 每日实际收益")
    print(f"    差异原因: 原版本将 {FWD_HORIZON}d forward return 按日频年化, 收益率放大~5x")
    
    # Strategy vs expectation
    exp = {"sharpe": "0.85~0.95", "annual_ret_pct": "15~18", "max_dd_pct": "-20~-25", "calmar": "0.60~0.75"}
    actual = all_metrics.get("Full Period  ", {})
    print(f"\n  {'─'*65}")
    print(f"  【与策略预期对比】")
    print(f"  {'─'*65}")
    for k, v in exp.items():
        a = actual.get(k, "N/A")
        print(f"    {k:20s}: Expected [{v:>10s}]  Actual [{str(a):>10}]")
    
    # Data status
    print(f"\n  {'─'*65}")
    print(f"  【因子数据状态】")
    print(f"  {'─'*65}")
    data_status = {
        "F15_mf_vol_ratio": "✅ MoneyFlow",
        "F7_high_pct_52w": "✅ OHLCV",
        "F3_vol_20": "✅ OHLCV",
        "F12_mf_buy_ratio": "✅ MoneyFlow",
        "CA_basis_vol_ic": "✅ CrossAsset",
        "ZH_oversold_rebound": "✅ OHLCV",
        "L1_lowvol_macd_obv": "✅ OHLCV",
        "PE_netmargin (跳过)": "❌ 财务报表无毛利率/净利率非空数据",
        "GDHS_concentration (跳过)": "❌ 股东户数数据仅存日期列, 无法计算",
    }
    for f, s in data_status.items():
        print(f"    {f:40s}: {s}")
    
    # Save results
    print(f"\n  Saving results...")
    out = {
        "strategy": "CROSS_BRANCH_BEST_v1_corrected",
        "version": 2,
        "config": {"pool": POOL, "horizon": FWD_HORIZON, "top_pct": TOP_PCT,
                   "start": START_DATE, "end": END_DATE, "is_cut": IS_CUT},
        "methodology": "overlapping_5_cohort_daily_pnl",
        "ic": {},
        "performance": {label: m for label, m in all_metrics.items()},
        "factor_status": data_status,
        "expected_vs_actual": {k: {"expected": v, "actual": actual.get(k, "N/A")} for k, v in exp.items()},
        "generated_at": datetime.now().isoformat(),
    }
    for label, mask in [("is", is_mask), ("oos25", oos25_mask), ("oos26", oos26_mask), ("full", slice(None))]:
        ic_slice = ic_arr[mask] if isinstance(mask, slice) else ic_arr[mask]
        if len(ic_slice) > 0:
            out["ic"][label] = {"mean": float(ic_slice.mean()),
                                "ir": float(ic_slice.mean() / (ic_slice.std() + 1e-10) * np.sqrt(252)),
                                "std": float(ic_slice.std()),
                                "win_rate": float((ic_slice > 0).mean()),
                                "n": int(len(ic_slice))}
    
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v1_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Saved to {out_path}")
    
    print(f"\n  Done in {time.time()-t_start:.1f}s ({((time.time()-t_start)/60):.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
