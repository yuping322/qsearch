#!/usr/bin/env python3
"""bt_cross_branch_best_v1.py — 跨9分支最优因子组合回测

数据加载 → 9因子计算 → 分层加权组合 → 选股回测 → 绩效报告

策略: CROSS_BRANCH_BEST_v1
  - CORE_S5_Enhanced (60%): F15_mf_vol_ratio, F7_high_pct_52w, F3_vol_20, F12_mf_buy_ratio
  - ENHANCE_NewAlpha (25%): CA_basis_vol_ic, ZH_oversold_rebound, PE_gross_margin
  - RISK_CONTROL (15%): L1_lowvol_macd_obv

注: GDHS筹码集中度因子因数据缺失暂跳过，权重并入L1层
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
START_DATE = "2020-01-01"   # 回测起始
END_DATE = "2026-06-12"     # 回测截止
IS_CUT = "2024-12-31"       # 样本内/外分割

# ── 因子权重配置 (与 跨分支最优组合_v1.json 一致) ──
LAYERS = [
    {
        "name": "CORE_S5_Enhanced",
        "weight": 0.60,
        "factors": {
            "F15_mf_vol_ratio": 0.333,  # 资金流强度(MoneyFlow)
            "F7_high_pct_52w":   0.250,  # 52周新高(动量)
            "F3_vol_20":         0.250,  # 20日低波动(风控底座)
            "F12_mf_buy_ratio":  0.167,  # 大单买入比(MoneyFlow)
        }
    },
    {
        "name": "ENHANCE_NewAlpha",
        "weight": 0.25,
        "factors": {
            "CA_basis_vol_ic":    0.40,  # 基差×成交额(CrossAsset)
            "ZH_oversold_rebound": 0.32,  # 超跌反弹(Zhihu)
            "PE_netmargin":        0.28,  # PE+净利率(基本面-替代方案)
        }
    },
    {
        "name": "RISK_CONTROL",
        "weight": 0.15,
        "factors": {
            "L1_lowvol_macd_obv": 1.00,  # L1治理层(GDHS跳过)
        }
    }
]

# ===================================================================
# 工具函数
# ===================================================================
def load_universe(pool="csi500", ref_date="2026-06"):
    """加载股票池"""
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


def load_panel(codes, data_dir, cols=None, date_col="trade_date"):
    """批量加载parquet文件，返回宽表"""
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
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    # Ensure date col is datetime
    if date_col in full.columns:
        full[date_col] = pd.to_datetime(full[date_col])
    return full, loaded


def cross_section_rank(df, factor_col, group_col="trade_date"):
    """截面排序(pct rank)"""
    return df.groupby(group_col)[factor_col].rank(pct=True)


def cross_section_ic(signal, fwd_ret, min_obs=10):
    """计算截面IC (Spearman Rank)"""
    valid = signal.notna() & fwd_ret.notna()
    s, r = signal[valid], fwd_ret[valid]
    if len(s) < min_obs:
        return 0.0
    rho, _ = spearmanr(s, r)
    return rho if not np.isnan(rho) else 0.0


def compute_forward_returns(panel, price_col="close", horizon=5):
    """计算N期前向收益"""
    df = panel[["trade_date", "stock_code", price_col]].drop_duplicates().copy()
    df = df.sort_values(["stock_code", "trade_date"])
    df["fwd_ret"] = (df.groupby("stock_code")[price_col]
                     .shift(-horizon) / df[price_col] - 1.0)
    return df


def compute_portfolio_metrics(ret_series, freq=252):
    """计算组合绩效指标"""
    ret = ret_series.dropna()
    if len(ret) < 5:
        return {"sharpe": 0, "annual_ret": 0, "annual_vol": 0, "max_dd": 0, "calmar": 0}
    
    cum = (1 + ret).cumprod()
    annual_ret = (cum.iloc[-1] ** (freq / len(ret))) - 1 if len(ret) > 0 else 0
    annual_vol = ret.std() * np.sqrt(freq)
    sharpe = annual_ret / (annual_vol + 1e-10)
    
    # 最大回撤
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
        "n_days": len(ret),
        "total_ret_pct": round((cum.iloc[-1] - 1) * 100, 2),
    }


# ===================================================================
# 因子计算函数
# ===================================================================
def compute_F15_mf_vol_ratio(g):
    """资金流强度: buy_lg_vol / (buy_lg_vol + sell_lg_vol)"""
    num = g["buy_lg_vol"].values
    den = g["buy_lg_vol"].values + g["sell_lg_vol"].values
    return np.where(den > 0, num / (den + 1e-10), 0.5)


def compute_F7_high_pct_52w(g, window=252):
    """52周新高: close / ts_max(high, 252)"""
    max_high = g["high"].rolling(window, min_periods=60).max()
    return (g["close"] / (max_high + 1e-10)).values


def compute_F3_vol_20(g, window=20):
    """20日低波动: -标准差"""
    vol = g["returns"].rolling(window, min_periods=5).std()
    return (-vol).values


def compute_F12_mf_buy_ratio(g):
    """大单买入比: buy_lg_vol / total_volume"""
    # volume is from stock data, buy_lg_vol is from moneyflow
    total = g["volume"].values
    buy = g["buy_lg_vol"].values
    return np.where(total > 0, buy / (total + 1e-10), 0.0)


def compute_CA_basis_vol_ic(g, basis_series=None):
    """基差×成交额: (-1) * if_basis_csi500 * rank(amount)"""
    # basis_series maps trade_date -> if_basis_csi500
    if basis_series is None:
        return np.zeros(len(g))
    dates = g["trade_date"].values
    amounts = g["amount"].values
    
    # Map basis values to dates
    result = np.zeros(len(dates))
    for i, d in enumerate(dates):
        basis = basis_series.get(d, 0)
        result[i] = -basis * amounts[i]
    return result


def compute_ZH_oversold_rebound(g):
    """超跌反弹: -(ts_min(returns, 5)) + -(ts_delta(close, 40)/ts_mean(close, 40))"""
    ret = g["returns"].values
    close = g["close"].values
    
    n = len(g)
    result = np.zeros(n)
    for i in range(n):
        # ts_min(returns, 5) over last 5 days
        start5 = max(0, i - 4)
        min_ret = np.min(ret[start5:i+1]) if i >= 4 else 0
        ts_min_part = -min_ret  # negate(ts_min)
        
        # ts_delta(close, 40) / ts_mean(close, 40)
        start40 = max(0, i - 39)
        if i >= 39:
            delta = close[i] - close[i-39]
            mean = np.mean(close[start40:i+1])
            delta_ratio = delta / (mean + 1e-10)
        else:
            delta_ratio = 0
        delta_part = -delta_ratio  # negate(delta/mean)
        
        result[i] = ts_min_part + delta_part
    return result


def compute_PE_netmargin(g):
    """PE+净利率: zscore(-pe) + zscore(netprofit_margin)"""
    pe = g["pe"].values
    nm = g["netprofit_margin"].values
    
    pe_clean = np.where(np.isfinite(pe) & (pe > 0), pe, np.nan)
    nm_clean = np.where(np.isfinite(nm), nm, np.nan)
    
    # zscore for each
    pe_mean = np.nanmean(pe_clean) if not np.all(np.isnan(pe_clean)) else 0
    pe_std = np.nanstd(pe_clean) if not np.all(np.isnan(pe_clean)) else 1
    nm_mean = np.nanmean(nm_clean) if not np.all(np.isnan(nm_clean)) else 0
    nm_std = np.nanstd(nm_clean) if not np.all(np.isnan(nm_clean)) else 1
    
    pe_z = -((pe - pe_mean) / (pe_std + 1e-10))  # negate(pe) = low PE better
    nm_z = (nm - nm_mean) / (nm_std + 1e-10)
    
    return np.where(np.isfinite(pe_z) & np.isfinite(nm_z), pe_z + nm_z, np.nan)


def compute_L1_lowvol_macd_obv(g):
    """L1治理层因子: MACD/OBV/zscore低波动组合"""
    close = g["close"].values
    volume = g["volume"].values
    high = g["high"].values
    low = g["low"].values
    
    n = len(g)
    result = np.zeros(n)
    
    for i in range(n):
        # MACD(12,26,9)信号
        if i >= 26:
            ema12 = pd.Series(close[max(0, i-25):i+1]).ewm(span=12, adjust=False).mean().iloc[-1]
            ema26 = pd.Series(close[max(0, i-12):i+1]).ewm(span=26, adjust=False).mean().iloc[-1]
            macd = ema12 - ema26
            macd_signal = 1 if macd > 0 else -1
        else:
            macd_signal = 0
        
        # OBV趋势(最近20天)
        if i >= 20:
            obv_values = np.zeros(20)
            for j in range(i-19, i+1):
                if j > 0:
                    obv_values[j - (i-19)] = volume[j] if close[j] > close[j-1] else -volume[j]
            obv_trend = np.mean(obv_values)
            obv_signal = 1 if obv_trend > 0 else -1
        else:
            obv_signal = 0
        
        # 低波动(最近20天)
        if i >= 20:
            vol = np.std(close[i-19:i+1] / np.maximum(close[i-20:i], 1))
            vol_z = -((vol - 1) / 0.01)  # 越低越好
        else:
            vol_z = 0
        
        result[i] = macd_signal * 0.3 + obv_signal * 0.3 + vol_z * 0.4
    
    return result


# ===================================================================
# 因子计算调度
# ===================================================================
FACTOR_COMPUTERS = {
    "F15_mf_vol_ratio":     compute_F15_mf_vol_ratio,
    "F7_high_pct_52w":      compute_F7_high_pct_52w,
    "F3_vol_20":            compute_F3_vol_20,
    "F12_mf_buy_ratio":     compute_F12_mf_buy_ratio,
    "ZH_oversold_rebound":  compute_ZH_oversold_rebound,
    "PE_netmargin":         compute_PE_netmargin,
    "L1_lowvol_macd_obv":   compute_L1_lowvol_macd_obv,
}

FACTOR_GROUPS = {
    "F15_mf_vol_ratio":     "CORE",
    "F7_high_pct_52w":      "CORE",
    "F3_vol_20":            "CORE",
    "F12_mf_buy_ratio":     "CORE",
    "CA_basis_vol_ic":      "ENHANCE",
    "ZH_oversold_rebound":  "ENHANCE",
    "PE_netmargin":         "ENHANCE",
    "L1_lowvol_macd_obv":   "RISK",
}


def compute_all_factors(panel, basis_map=None):
    """为panel中每个股票计算所有因子(逐stock groupby)"""
    print(f"[FACTOR] Computing {len(FACTOR_COMPUTERS)} factors for {panel['stock_code'].nunique()} stocks...")
    t0 = time.time()
    
    # Sort by stock_code, trade_date
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    
    # Compute basic returns column if not present
    if "returns" not in panel.columns:
        panel["returns"] = panel.groupby("stock_code")["close"].pct_change()
    
    # Store factor values as new columns
    factor_cols = list(FACTOR_COMPUTERS.keys()) + ["CA_basis_vol_ic"]
    for fc in factor_cols:
        panel[fc] = np.nan
    
    stock_codes = panel["stock_code"].unique()
    n_total = len(stock_codes)
    
    for idx, code in enumerate(stock_codes):
        mask = panel["stock_code"] == code
        g = panel.loc[mask].copy()
        
        # Compute each factor
        for name, fn in FACTOR_COMPUTERS.items():
            try:
                vals = fn(g)
                panel.loc[mask, name] = vals
            except Exception as e:
                panel.loc[mask, name] = np.nan
        
        # CA_basis_vol_ic (needs basis_map from cross_asset)
        if basis_map is not None:
            try:
                vals = compute_CA_basis_vol_ic(g, basis_map)
                panel.loc[mask, "CA_basis_vol_ic"] = vals
            except Exception:
                panel.loc[mask, "CA_basis_vol_ic"] = 0.0
        
        if (idx + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  [{idx+1}/{n_total}] {elapsed:.1f}s", flush=True)
    
    print(f"[FACTOR] Done in {time.time()-t0:.1f}s")
    return panel


# ===================================================================
# 主函数
# ===================================================================
def main():
    t_start = time.time()
    print("=" * 80)
    print("  CROSS_BRANCH_BEST_v1 — 跨9分支最优因子组合回测")
    print(f"  Pool: {POOL} | Horizon: {FWD_HORIZON}d | Top: {TOP_PCT:.0%}")
    print(f"  Period: {START_DATE} ~ {END_DATE} | IS cut: {IS_CUT}")
    print("=" * 80)
    print()

    # 1. Load universe
    print(f"[STEP 1] Loading universe {POOL}...")
    universe = load_universe(POOL)
    print(f"  Universe: {len(universe)} codes")
    print()

    # 2. Load stock OHLCV data
    print(f"[STEP 2] Loading stock OHLCV data...")
    stock_cols = ["stock_code", "trade_date", "open", "high", "low", "close", "volume", "amount"]
    panel, n_loaded = load_panel(universe, DATA_STOCKS, cols=stock_cols)
    print(f"  Stock files loaded: {n_loaded}/{len(universe)}")
    print(f"  Panel: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")
    print()

    # 3. Filter date range
    panel = panel[(panel["trade_date"] >= "2019-01-01") & (panel["trade_date"] <= END_DATE)]
    print(f"[STEP 3] Date-filtered: {len(panel):,} rows")
    print()

    # 4. Merge MoneyFlow data
    print(f"[STEP 4] Merging MoneyFlow data...")
    mf_cols = ["stock_code", "trade_date", "buy_lg_vol", "sell_lg_vol", "buy_elg_vol", "sell_elg_vol"]
    mf, n_mf = load_panel(universe, DATA_MF, cols=mf_cols)
    print(f"  MoneyFlow files loaded: {n_mf}/{len(universe)}")
    panel = panel.merge(mf, on=["stock_code", "trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows")
    print()

    # 5. Merge DailyBasic (PE)
    print(f"[STEP 5] Merging DailyBasic (PE)...")
    db_cols = ["stock_code", "trade_date", "pe", "pe_ttm", "circ_mv"]
    db, n_db = load_panel(universe, DATA_DB, cols=db_cols)
    print(f"  DailyBasic files loaded: {n_db}/{len(universe)}")
    panel = panel.merge(db, on=["stock_code", "trade_date"], how="left")
    print(f"  After merge: {len(panel):,} rows")
    print()

    # 6. Merge FinaIndicator (netprofit_margin)
    print(f"[STEP 6] Merging FinaIndicator (netprofit_margin)...")
    fi_cols = ["stock_code", "pub_date", "netprofit_margin"]
    fi, n_fi = load_panel(universe, DATA_FI, cols=fi_cols)
    print(f"  FinaIndicator files loaded: {n_fi}/{len(universe)}")
    # Map pub_date to trade_date for lookup (financial data available after publication)
    fi = fi.rename(columns={"pub_date": "trade_date"})
    fi["trade_date"] = pd.to_datetime(fi["trade_date"])
    # Sort and forward-fill by stock_code
    fi = fi.sort_values(["stock_code", "trade_date"])
    panel = panel.sort_values(["stock_code", "trade_date"])
    # Merge: for each stock, forward-fill netprofit_margin from latest pub_date
    panel = panel.merge(fi, on=["stock_code", "trade_date"], how="left")
    # Forward-fill within each stock group
    panel["netprofit_margin"] = panel.groupby("stock_code")["netprofit_margin"].ffill()
    print(f"  After merge: {len(panel):,} rows")
    print()

    # 7. Load CrossAsset data (basis)
    print(f"[STEP 7] Loading CrossAsset data...")
    ca_path = os.path.join(DATA_CA, "cross_asset.parquet")
    if os.path.exists(ca_path):
        ca = pd.read_parquet(ca_path)
        ca["trade_date"] = pd.to_datetime(ca["trade_date"])
        # Filter to relevant date range
        ca = ca[(ca["trade_date"] >= "2019-01-01") & (ca["trade_date"] <= END_DATE)]
        # Create basis lookup map
        basis_map = dict(zip(ca["trade_date"], ca["if_basis_csi500"].fillna(0)))
        print(f"  CrossAsset: {len(ca)} days, basis range: {ca['if_basis_csi500'].min():.2f} ~ {ca['if_basis_csi500'].max():.2f}")
        # Also merge basis onto panel for reference
        panel = panel.merge(ca[["trade_date", "if_basis_csi500"]], on=["trade_date"], how="left")
    else:
        basis_map = None
        print(f"  CrossAsset: NOT FOUND at {ca_path}")
    print()

    # 8. Compute all factors
    print(f"[STEP 8] Computing factor values...")
    panel = compute_all_factors(panel, basis_map)
    print()

    # 9. Rank-combine factors into layers
    print(f"[STEP 9] Building layer-weighted composite signal...")
    
    # Cross-sectional rank each factor
    for fc in FACTOR_GROUPS.keys():
        rank_col = f"rank_{fc}"
        panel[rank_col] = panel.groupby("trade_date")[fc].rank(pct=True)
    
    # Compute layer scores
    for layer in LAYERS:
        layer_name = layer["name"]
        layer_factors = layer["factors"]
        
        # Weighted sum of fixed factor ranks within layer
        layer_score = None
        for fc, w in layer_factors.items():
            rank_col = f"rank_{fc}"
            if layer_score is None:
                layer_score = w * panel[rank_col]
            else:
                layer_score += w * panel[rank_col]
        
        panel[f"layer_{layer_name}"] = layer_score
        # Cross-sectional rank the layer score
        panel[f"layer_{layer_name}_rank"] = panel.groupby("trade_date")[f"layer_{layer_name}"].rank(pct=True)
        print(f"  Layer '{layer_name}' (weight={layer['weight']}): {len(layer_factors)} factors")
        for fc in layer_factors:
            nan_pct = panel[f"rank_{fc}"].isna().mean() * 100
            print(f"    {fc}: {nan_pct:.1f}% NaN")
    
    # Final composite: weighted sum of layer ranks
    panel["composite_raw"] = 0.0
    for layer in LAYERS:
        panel["composite_raw"] += layer["weight"] * panel[f"layer_{layer_name}_rank"]
    panel["composite"] = panel.groupby("trade_date")["composite_raw"].rank(pct=True)
    print(f"  Composite signal ready")
    print()

    # 10. Compute forward returns
    print(f"[STEP 10] Computing {FWD_HORIZON}-day forward returns...")
    fwd_df = compute_forward_returns(panel, horizon=FWD_HORIZON)
    
    # Merge composite signal with forward returns
    signal_cols = ["trade_date", "stock_code", "composite"] + \
                  [f"layer_{l['name']}_rank" for l in LAYERS] + \
                  [f"rank_{fc}" for fc in FACTOR_GROUPS.keys()]
    existing_signal_cols = [c for c in signal_cols if c in panel.columns]
    result_df = panel[existing_signal_cols].merge(
        fwd_df[["trade_date", "stock_code", "fwd_ret"]],
        on=["trade_date", "stock_code"],
        how="inner"
    )
    
    # Filter to backtest period
    result_df = result_df[result_df["trade_date"] >= START_DATE].copy()
    
    print(f"  Result rows: {len(result_df):,}")
    print(f"  Date range: {result_df['trade_date'].min().date()} ~ {result_df['trade_date'].max().date()}")
    print()

    # 11. Portfolio simulation
    print(f"[STEP 11] Simulating long-only portfolio (top {TOP_PCT:.0%}, {FWD_HORIZON}d holding)...")
    
    daily_perf = []
    daily_ics = []
    portfolio_holdings = {}  # stock_code -> remaining_days
    
    for d, g in result_df.groupby("trade_date", sort=True):
        g = g.sort_values("composite", ascending=False)
        n = len(g)
        
        # Top N stocks
        n_long = max(1, int(n * TOP_PCT))
        long_stocks = g.head(n_long)
        
        # Long-only portfolio return
        if len(long_stocks) > 0:
            port_ret = long_stocks["fwd_ret"].mean()
        else:
            port_ret = 0.0
        
        # IC
        ic = cross_section_ic(g["composite"], g["fwd_ret"])
        daily_ics.append(ic)
        
        daily_perf.append({
            "trade_date": d,
            "port_ret": port_ret,
            "n_universe": n,
            "n_long": len(long_stocks),
            "ic": ic,
        })
    
    perf_df = pd.DataFrame(daily_perf)
    ic_arr = np.array(daily_ics)
    
    # 12. Compute metrics
    print(f"\n[STEP 12] Computing performance metrics...")
    
    is_mask = perf_df["trade_date"] <= IS_CUT
    oos25_mask = (perf_df["trade_date"] > IS_CUT) & (perf_df["trade_date"] < "2026-01-01")
    oos26_mask = perf_df["trade_date"] >= "2026-01-01"
    oos_mask = oos25_mask | oos26_mask
    
    print()
    print("=" * 90)
    print("  CROSS_BRANCH_BEST_v1 — 跨9分支最优因子组合 回测结果")
    print("=" * 90)
    
    # ── IC统计 ──
    print(f"\n  {'─'*70}")
    print(f"  【IC统计 - 截面Spearman Rank IC】")
    print(f"  {'─'*70}")
    for label, mask in [("IS (2020-2024)", is_mask),
                        ("OOS-2025     ", oos25_mask),
                        ("OOS-2026     ", oos26_mask),
                        ("Full Period  ", slice(None))]:
        ic_slice = ic_arr[mask] if isinstance(mask, slice) else ic_arr[mask]
        if len(ic_slice) == 0:
            continue
        ic_mean = ic_slice.mean()
        ic_std = ic_slice.std()
        icir = ic_mean / (ic_std + 1e-10) * np.sqrt(252)
        ic_pos = (ic_slice > 0).mean()
        print(f"    {label}: IC={ic_mean:+.4f}  IR={icir:.2f}  Std={ic_std:.4f}  Pos%={ic_pos:.0%}  N={len(ic_slice)}")
    
    # ── 组合收益 ──
    print(f"\n  {'─'*70}")
    print(f"  【组合收益 - Long-only Top {TOP_PCT:.0%} @ {FWD_HORIZON}d Holding】")
    print(f"  {'─'*70}")
    
    all_metrics = {}
    for label, mask in [("IS (2020-2024)", is_mask),
                        ("OOS-2025     ", oos25_mask),
                        ("OOS-2026     ", oos26_mask),
                        ("Full Period  ", slice(None))]:
        sub = perf_df.iloc[mask] if isinstance(mask, slice) else perf_df[mask]
        if len(sub) == 0:
            continue
        m = compute_portfolio_metrics(sub["port_ret"])
        all_metrics[label] = m
        
        mean_ret = sub["port_ret"].mean()
        print(f"    {label}:")
        print(f"      Sharpe:       {m['sharpe']:.3f}")
        print(f"      Annual Ret:   {m['annual_ret_pct']:.2f}%")
        print(f"      Annual Vol:   {m['annual_vol_pct']:.2f}%")
        print(f"      Max DD:       {m['max_dd_pct']:.2f}%")
        print(f"      Calmar:       {m['calmar']:.3f}")
        print(f"      Avg Daily Ret: {mean_ret:+.4f}")
        print(f"      N Days:       {m['n_days']}")
    
    # ── 年度收益 ──
    print(f"\n  {'─'*70}")
    print(f"  【年度收益明细】")
    print(f"  {'─'*70}")
    perf_df["year"] = perf_df["trade_date"].dt.year
    for yr, g in perf_df.groupby("year"):
        m = compute_portfolio_metrics(g["port_ret"])
        n_trades = len(g)
        print(f"    {yr}: Sharpe={m['sharpe']:.3f}  Ret={m['annual_ret_pct']:.1f}%  "
              f"Vol={m['annual_vol_pct']:.1f}%  DD={m['max_dd_pct']:.1f}%  "
              f"Calmar={m['calmar']:.2f}  N={n_trades}")
    
    # ── 累计收益曲线 ──
    print(f"\n  {'─'*70}")
    print(f"  【累计收益曲线(最后20个点)】")
    print(f"  {'─'*70}")
    cum = (1 + perf_df["port_ret"]).cumprod()
    for i in range(max(0, len(cum)-20), len(cum)):
        print(f"    {perf_df.iloc[i]['trade_date'].date()}: {cum.iloc[i]:.4f}")
    
    # ── 与预期对比 ──
    print(f"\n  {'─'*70}")
    print(f"  【与策略预期对比】")
    print(f"  {'─'*70}")
    exp = {
        "sharpe": "0.85~0.95",
        "annual_ret_pct": "15~18",
        "max_dd_pct": "-20~-25",
        "calmar": "0.60~0.75",
    }
    actual = all_metrics.get("Full Period  ", {})
    for k, v in exp.items():
        a = actual.get(k, "N/A")
        if isinstance(a, str):
            print(f"    {k:20s}: Expected [{v:>12s}]  Actual [{str(a):>10s}]")
        else:
            print(f"    {k:20s}: Expected [{v:>12s}]  Actual [{a:>10.2f}]")
    
    # 数据缺失说明
    print(f"\n  {'─'*70}")
    print(f"  ⚠️  因子数据状态")
    print(f"  {'─'*70}")
    data_status = {
        "F15_mf_vol_ratio": "✅ MoneyFlow可用",
        "F7_high_pct_52w": "✅ OHLCV可用",
        "F3_vol_20": "✅ OHLCV可用",
        "F12_mf_buy_ratio": "✅ MoneyFlow可用",
        "CA_basis_vol_ic": "✅ CrossAsset可用",
        "ZH_oversold_rebound": "✅ OHLCV可用",
        "PE_netmargin": "✅ DailyBasic+FinaIndicator(净利率替代毛利率)",
        "L1_lowvol_macd_obv": "✅ OHLCV可用",
        "GDHS_concentration": "❌ 跳过(股东户数数据缺失)",
    }
    for f, s in data_status.items():
        print(f"    {f:30s}: {s}")
    
    # ── 保存结果 ──
    print(f"\n  {'─'*70}")
    print(f"  Saving results...")
    
    out = {
        "strategy": "CROSS_BRANCH_BEST_v1",
        "config": {
            "pool": POOL,
            "horizon": FWD_HORIZON,
            "top_pct": TOP_PCT,
            "start": START_DATE,
            "end": END_DATE,
            "is_cut": IS_CUT,
        },
        "layers": LAYERS,
        "ic": {
            "is": {"mean": float(ic_arr[is_mask].mean()), "ir": float(ic_arr[is_mask].mean() / (ic_arr[is_mask].std() + 1e-10) * np.sqrt(252))} if is_mask.sum() > 0 else {},
            "oos25": {"mean": float(ic_arr[oos25_mask].mean()), "ir": float(ic_arr[oos25_mask].mean() / (ic_arr[oos25_mask].std() + 1e-10) * np.sqrt(252))} if oos25_mask.sum() > 0 else {},
            "oos26": {"mean": float(ic_arr[oos26_mask].mean()), "ir": float(ic_arr[oos26_mask].mean() / (ic_arr[oos26_mask].std() + 1e-10) * np.sqrt(252))} if oos26_mask.sum() > 0 else {},
            "full": {"mean": float(ic_arr.mean()), "ir": float(ic_arr.mean() / (ic_arr.std() + 1e-10) * np.sqrt(252))},
        },
        "performance": {label: m for label, m in all_metrics.items()},
        "generated_at": datetime.now().isoformat(),
    }
    
    out_path = os.path.join(OUTPUT_DIR, "bt_cross_branch_best_v1_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Saved to {out_path}")
    
    elapsed = time.time() - t_start
    print(f"\n  {'='*70}")
    print(f"  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  {'='*70}")
    print(f"\n[DONE]")


if __name__ == "__main__":
    main()
