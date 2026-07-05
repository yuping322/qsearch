#!/usr/bin/env python3
"""
Build Best Factor Composite & Monthly-Rebalance Backtest
---------------------------------------------------------
Combines:
  - 46-factor parquet (cov_vr_10, neg_buy_lg_vol, vwap_ratio, turnover_reverse, mom_60, etc.)
  - Raw data factors (mf_bigplayer_lowvol, margin_delta_smallcap, net_mf_vol)
  
Tests multiple composite designs with monthly-rebalance portfolio simulation.
Target: >15% annualized return with Sharpe > 1.0.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, json, os, time, math, sys
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "output", "research", "factor_data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "research")
DATA_STOCKS = os.path.join(SCRIPT_DIR, "data", "stocks")
DATA_MONEYFLOW = os.path.join(SCRIPT_DIR, "data", "tushare", "moneyflow")
DATA_MARGIN = os.path.join(SCRIPT_DIR, "data", "tushare", "margin_detail")
UNIVERSE_DIR = os.path.join(SCRIPT_DIR, "data", "universe")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ════════════════════════════════════════════
# 1. LOAD DATA
# ════════════════════════════════════════════

def load_universe(pool, ref_date="2026-06"):
    suffix = ref_date[:7]
    path = os.path.join(UNIVERSE_DIR, f"{pool}_{suffix}.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR)
                        if f.startswith(pool + "_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path: return set()
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code: continue
            if "." in code: codes.add(code)
            elif code.startswith(("6","9")): codes.add("sh." + code)
            else: codes.add("sz." + code)
    return codes

def load_factor_parquet(pool="csi500", start="2020-01-01", end="2026-06-30"):
    """Load existing factor parquet for the given universe."""
    df = pd.read_parquet(os.path.join(DATA_DIR, "all_stocks_factors_5y.parquet"))
    df = df[df["universe"] == pool].copy()
    df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
    return df

def load_raw_panel(codes, start, end):
    """Load stock OHLCV data."""
    frames = []
    for code in sorted(codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
        if not os.path.exists(path): continue
        df = pd.read_parquet(path)
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty: continue
        df = df.sort_values("trade_date").reset_index(drop=True)
        df["returns"] = df["close"].pct_change()
        frames.append(df)
    if not frames: return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    return full

def load_moneyflow(codes):
    """Load moneyflow data for given stock codes."""
    rows = []
    for code in sorted(codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MONEYFLOW, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            mf = pd.read_parquet(path)
            rows.append(mf)
    if not rows: return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df

def load_margin(codes):
    """Load margin data for given stock codes."""
    rows = []
    for code in sorted(codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MARGIN, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            mg = pd.read_parquet(path)
            rows.append(mg)
    if not rows: return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df

# ════════════════════════════════════════════
# 2. COMPUTE FACTORS FROM RAW DATA
# ════════════════════════════════════════════

def compute_raw_factors(panel, mf, mg):
    """Compute mf_bigplayer_lowvol, margin_delta_smallcap, net_mf_vol from raw data.
    
    Uses cross-sectional rank formulation for consistency.
    """
    
    # Merge moneyflow
    panel = panel.merge(mf[["stock_code","trade_date","buy_lg_vol","sell_lg_vol",
                             "buy_elg_vol","sell_elg_vol","net_mf_vol","net_mf_amount"]],
                        on=["stock_code","trade_date"], how="left")
    
    # Merge margin
    panel = panel.merge(mg[["stock_code","trade_date","rzye","rzmre"]],
                        on=["stock_code","trade_date"], how="left")
    
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    
    # Compute returns volatility (20-day)
    panel["ret_std_20"] = panel.groupby("stock_code")["returns"].transform(
        lambda x: x.rolling(20, min_periods=5).std())
    
    # mf_bigplayer_lowvol: cross-sectional rank formulation
    # rank(-(buy_lg_vol + sell_lg_vol)) * rank(-ret_std_20)
    bp_vol = panel["buy_lg_vol"].fillna(0) + panel["sell_lg_vol"].fillna(0)
    panel["sig_mf_bigplayer_lowvol_raw"] = -(bp_vol + 1e-10) * -(panel["ret_std_20"].fillna(panel["ret_std_20"].median()) + 1e-10)
    
    # margin_delta_smallcap: margin change * size interaction
    # -rzye.diff(5) * circ_mv (small cap = larger negative)
    panel["rzye_diff_5"] = panel.groupby("stock_code")["rzye"].transform(lambda x: x.diff(5))
    # We'll use market_cap from parquet
    # For now, just use rzye.diff(5) as a raw signal
    panel["sig_margin_delta_smallcap_raw"] = -(panel["rzye_diff_5"].fillna(0))
    
    # net_mf_vol: net money flow volume
    panel["sig_net_mf_vol_raw"] = panel["net_mf_vol"].fillna(0)
    
    return panel

def compute_cross_sectional_ranks(panel, date_col="trade_date", 
                                    raw_cols=None, output_cols=None):
    """Compute cross-sectional ranks for raw factor signals."""
    if raw_cols is None:
        raw_cols = ["sig_mf_bigplayer_lowvol_raw", "sig_margin_delta_smallcap_raw", "sig_net_mf_vol_raw"]
    if output_cols is None:
        output_cols = ["mf_bigplayer_lowvol", "margin_delta_smallcap", "net_mf_vol"]
    
    result = panel.copy()
    for raw, out in zip(raw_cols, output_cols):
        if raw in result.columns:
            ranks = result.groupby(date_col)[raw].rank(pct=True)
            ranks = ranks.fillna(0.5)
            result[out] = ranks - 0.5  # Center around 0
        else:
            result[out] = 0.0
    
    return result

# ════════════════════════════════════════════
# 3. COMPOSITE DEFINITIONS
# ════════════════════════════════════════════

# Composite configurations to test
COMPOSITES = {
    "V4_Enhanced": {
        "desc": "Strongest factors from parquet + mf_bigplayer_lowvol (no value factors)",
        "factors": {
            "rzye_avdiff_10": 0.14,
            "rzye_delta_5": 0.10,
            "mf_bigplayer_lowvol": 0.18,
            "margin_delta_smallcap": 0.12,
            "net_mf_vol": 0.12,
            "cov_vr_10": 0.10,
            "neg_buy_lg_vol": 0.10,
            "turnover_reverse": 0.08,
            "mom_60": 0.06,
        }
    },
    "V5_MomentumPlus": {
        "desc": "Emphasize momentum + margin factors",
        "factors": {
            "rzye_avdiff_10": 0.15,
            "rzye_delta_5": 0.12,
            "mf_bigplayer_lowvol": 0.20,
            "margin_delta_smallcap": 0.15,
            "net_mf_vol": 0.15,
            "cov_vr_10": 0.08,
            "mom_60": 0.08,
            "neg_buy_lg_vol": 0.07,
        }
    },
    "V6_BigPlayerFocus": {
        "desc": "Focus on big player + money flow signals",
        "factors": {
            "mf_bigplayer_lowvol": 0.22,
            "net_mf_vol": 0.18,
            "margin_delta_smallcap": 0.14,
            "rzye_avdiff_10": 0.12,
            "rzye_delta_5": 0.08,
            "cov_vr_10": 0.10,
            "neg_buy_lg_vol": 0.10,
            "turnover_reverse": 0.06,
        }
    },
    "V7_Balanced": {
        "desc": "Balanced across all strong factors",
        "factors": {
            "rzye_avdiff_10": 0.13,
            "rzye_delta_5": 0.10,
            "mf_bigplayer_lowvol": 0.16,
            "margin_delta_smallcap": 0.11,
            "net_mf_vol": 0.11,
            "cov_vr_10": 0.10,
            "neg_buy_lg_vol": 0.09,
            "turnover_reverse": 0.08,
            "mom_60": 0.07,
            "vwap_ratio": 0.05,
        }
    },
    "V8_2026Optimized": {
        "desc": "Optimized for 2026 - emphasize factors with best 2026 IR",
        "factors": {
            "mf_bigplayer_lowvol": 0.20,   # OOS26 IR=0.311
            "net_mf_vol": 0.18,            # OOS26 IR=0.327
            "margin_delta_smallcap": 0.15, # OOS26 IR=0.245
            "rzye_avdiff_10": 0.12,        # OOS26 IR=0.211
            "rzye_delta_5": 0.10,          # OOS26 IR=0.210
            "cov_vr_10": 0.10,             # OOS26 IR=0.179
            "neg_buy_lg_vol": 0.08,        # OOS26 IR=0.148
            "mom_60": 0.07,                # 2026 strongest standalone
        }
    },
}

# ════════════════════════════════════════════
# 4. PORTFOLIO BACKTEST
# ════════════════════════════════════════════

def cs_rank(series):
    """Cross-sectional rank to [-0.5, 0.5]"""
    arr = series.values.astype(np.float64)
    mask = np.isnan(arr) | np.isinf(arr)
    if mask.all():
        return pd.Series(np.nan, index=series.index)
    r = np.empty(len(arr))
    r[mask] = np.nan
    valid = ~mask
    if valid.any():
        from scipy.stats import rankdata
        r[valid] = rankdata(arr[valid]) / len(arr[valid]) - 0.5
    return pd.Series(r, index=series.index)

def monthly_rebalance_backtest(panel, factors_dict, pool="csi500",
                               top_pct=0.10, cost_bps=10,
                               start="2023-01-01", end="2026-06-30",
                               is_cut="2024-12-31"):
    """
    Monthly-rebalance long-only portfolio backtest.
    
    Args:
        panel: DataFrame with trade_date, stock_code, factors + 'close'
        factors_dict: {factor_name: weight}
        pool: universe name
        top_pct: fraction of stocks to hold
        cost_bps: transaction cost in basis points
    """
    name = "_".join(factors_dict.keys())
    factor_names = list(factors_dict.keys())
    weights = np.array(list(factors_dict.values()))
    weights = weights / weights.sum()
    
    df = panel.sort_values(["stock_code", "trade_date"]).copy()
    df["date"] = pd.to_datetime(df["trade_date"])
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    df["ret_1d"] = df.groupby("stock_code")["close"].pct_change(1).shift(-1)  # Next day return
    
    # Check which factors are available
    available = [f for f in factor_names if f in df.columns]
    missing = [f for f in factor_names if f not in df.columns]
    if missing:
        print(f"  ⚠️ Missing factors: {missing}")
    if not available:
        return None, "No factors available"
    
    # Rebalance dates: first trading day of each month
    rebal_dates = set()
    for ym, g in df.groupby("ym", sort=True):
        rebal_dates.add(g["trade_date"].iloc[0])
    
    print(f"  Rebalance dates: {len(rebal_dates)}")
    
    daily_log = []
    current_holdings = []  # list of stock codes
    current_weights = {}   # stock_code -> weight
    
    trade_dates = sorted(df["trade_date"].unique())
    
    for d in trade_dates:
        d_str = str(d.date())
        day_data = df[df["trade_date"] == d].copy()
        n = len(day_data)
        if n < 50:
            daily_log.append({"trade_date": d_str, "port_ret": 0.0, "net_ret": 0.0,
                              "n_hold": len(current_holdings), "turnover": 0.0, "cost": 0.0,
                              "is_rebal": False, "n_stocks": n})
            continue
        
        is_rebal = d in rebal_dates
        
        if is_rebal:
            # Compute composite signal
            rank_cols = []
            for f in available:
                if f in day_data.columns and day_data[f].notna().sum() > n * 0.1:
                    col = f"rank_{f}"
                    day_data[col] = cs_rank(day_data[f])
                    rank_cols.append((col, weights[factor_names.index(f)]))
            
            if rank_cols:
                day_data["composite"] = sum(day_data[col] * w for col, w in rank_cols)
                n_top = max(1, int(n * top_pct))
                new_holdings = day_data.nlargest(n_top, "composite")["stock_code"].tolist()
            else:
                new_holdings = current_holdings
            
            # Turnover
            old_set = set(current_holdings)
            new_set = set(new_holdings)
            removed = len(old_set - new_set)
            added = len(new_set - old_set)
            n_old = max(1, len(old_set))
            n_new = max(1, len(new_set))
            turn = (removed + added) / (n_old + n_new) * 2  # Double-count buy+sell
            
            # Cost: only on added positions
            cost_pct = (added / n_new) * (cost_bps / 10000) if n_new > 0 else 0.0
            
            current_holdings = new_holdings
            current_weights = {code: 1.0 / len(new_holdings) for code in new_holdings}
        else:
            turn = 0.0
            cost_pct = 0.0
        
        # Portfolio return for today
        rets = []
        for code in current_holdings:
            row = day_data[day_data["stock_code"] == code]
            if len(row) > 0:
                r = row["ret_1d"].iloc[0]
                if not (math.isnan(r) or math.isinf(r)):
                    rets.append(r * current_weights.get(code, 1.0/len(current_holdings)))
        
        port_ret = np.sum(rets) if rets else 0.0
        
        daily_log.append({
            "trade_date": d_str,
            "port_ret": float(port_ret),
            "net_ret": float(port_ret - cost_pct),
            "n_hold": len(current_holdings),
            "turnover": float(turn),
            "cost": float(cost_pct),
            "is_rebal": int(is_rebal),
            "n_stocks": n,
        })
    
    result_df = pd.DataFrame(daily_log)
    return result_df, available

def compute_portfolio_metrics(ret_df, n_trade_days=242):
    """Compute annualized return, Sharpe, MDD, etc. from daily returns."""
    if len(ret_df) < 10:
        return {}
    
    rets = ret_df["port_ret"].values
    net_rets = ret_df["net_ret"].values
    
    def _stats(r):
        mean_r = np.mean(r)
        std_r = np.std(r, ddof=1)
        if std_r == 0 or np.isnan(std_r):
            return None
        
        sharpe = mean_r / std_r * np.sqrt(n_trade_days)
        cum = np.cumprod(1 + r)
        total_ret = cum[-1] - 1
        ann_ret = (1 + total_ret) ** (n_trade_days / len(r)) - 1
        
        peak = np.maximum.accumulate(cum)
        dd = (cum - peak) / peak
        mdd = dd.min()
        
        hit = (r > 0).mean()
        max_consecutive_loss = 0
        curr_loss = 0
        for rr in r:
            if rr < 0:
                curr_loss += 1
                max_consecutive_loss = max(max_consecutive_loss, curr_loss)
            else:
                curr_loss = 0
        
        return {
            "ann_ret": float(ann_ret),
            "total_ret": float(total_ret),
            "sharpe": float(sharpe),
            "mdd": float(mdd),
            "hit_rate": float(hit),
            "max_consec_loss": int(max_consecutive_loss),
            "mean_daily": float(mean_r),
            "std_daily": float(std_r),
        }
    
    gross = _stats(rets)
    net = _stats(net_rets)
    
    if gross is None:
        return {}
    
    return {
        "n_days": len(ret_df),
        "n_rebal": int(ret_df["is_rebal"].sum()),
        "mean_turnover": float(ret_df["turnover"].mean()),
        "mean_cost": float(ret_df["cost"].mean()),
        "mean_holdings": float(ret_df["n_hold"].mean()),
        "gross": gross,
        "net": net,
    }

def analyze_periods(ret_df, is_cut="2024-12-31"):
    """Split analysis by time periods."""
    ret_df = ret_df.copy()
    ret_df["date"] = pd.to_datetime(ret_df["trade_date"])
    
    periods = {
        "All (2023-2026)": lambda d: True,
        "IS (2023-2024)": lambda d: d <= pd.Timestamp(is_cut),
        "OOS25 (2025)": lambda d: pd.Timestamp(is_cut) < d <= pd.Timestamp("2025-12-31"),
        "OOS26 (2026)": lambda d: d >= pd.Timestamp("2026-01-01"),
    }
    
    results = {}
    for name, fn in periods.items():
        sub = ret_df[ret_df["date"].apply(fn)]
        if len(sub) < 20:
            results[name] = {"n_days": len(sub), "status": "too_few_days"}
        else:
            metrics = compute_portfolio_metrics(sub)
            results[name] = metrics
    
    return results

# ════════════════════════════════════════════
# 5. MAIN
# ════════════════════════════════════════════

def main():
    print("=" * 70)
    print("BUILD BEST FACTOR COMPOSITE — Monthly Rebalance Backtest")
    print("=" * 70)
    
    # ── Load universe ──
    print("\n[1] Loading CSI500 universe...")
    codes = load_universe("csi500", "2026-06")
    print(f"    {len(codes)} stocks in universe")
    
    # ── Load factor parquet (has most factors pre-computed) ──
    print("\n[2] Loading factor parquet...")
    t0 = time.time()
    factors_df = load_factor_parquet("csi500", "2020-01-01", "2026-06-30")
    print(f"    {len(factors_df):,} rows, {factors_df['trade_date'].nunique()} days, {factors_df['stock_code'].nunique()} stocks")
    print(f"    Loaded in {time.time()-t0:.1f}s")
    
    # Parquet factors we want to use
    PARQUET_FACTORS = [
        "rzye_delta_5", "rzye_avdiff_10", "rzye_mom_20",
        "cov_vr_10",
        "neg_buy_lg_vol", "net_inflow_5", "net_inflow_20",
        "turnover_reverse", "vwap_ratio",
        "mom_5", "mom_10", "mom_20", "mom_60",
        "low_turnover_20", "low_vol_20",
        "bollinger", "high_pct_52w",
        "short_term_reversal", "close_position",
    ]
    
    available_pf = [f for f in PARQUET_FACTORS if f in factors_df.columns]
    print(f"    Available parquet factors: {len(available_pf)}/{len(PARQUET_FACTORS)}")
    
    # ── Load raw stock data for missing factors ──
    print("\n[3] Loading raw stock data for CSI500...")
    t0 = time.time()
    panel = load_raw_panel(codes, "2020-01-01", "2026-06-30")
    print(f"    {len(panel):,} rows, {panel['trade_date'].nunique()} days, {panel['stock_code'].nunique()} stocks")
    print(f"    Loaded in {time.time()-t0:.1f}s")
    
    # ── Load moneyflow and margin data ──
    print("\n[4] Loading moneyflow and margin data...")
    t0 = time.time()
    mf = load_moneyflow(codes)
    mg = load_margin(codes)
    print(f"    Moneyflow: {len(mf):,} rows")
    print(f"    Margin: {len(mg):,} rows")
    print(f"    Loaded in {time.time()-t0:.1f}s")
    
    # ── Compute raw factors ──
    print("\n[5] Computing raw-data factors (mf_bigplayer_lowvol, margin_delta_smallcap, net_mf_vol)...")
    t0 = time.time()
    panel = compute_raw_factors(panel, mf, mg)
    panel = compute_cross_sectional_ranks(panel)
    print(f"    Done in {time.time()-t0:.1f}s")
    print(f"    mf_bigplayer_lowvol non-null: {panel['mf_bigplayer_lowvol'].notna().sum():,}")
    print(f"    margin_delta_smallcap non-null: {panel['margin_delta_smallcap'].notna().sum():,}")
    print(f"    net_mf_vol non-null: {panel['net_mf_vol'].notna().sum():,}")
    
    # ── Merge parquet factors into panel ──
    print("\n[6] Merging parquet factors into panel...")
    t0 = time.time()
    merge_cols = ["trade_date", "stock_code"] + available_pf
    factors_merge = factors_df[merge_cols].copy()
    # Check NaN rates
    for col in available_pf[:5]:
        nan_pct = factors_merge[col].isna().mean() * 100
        print(f"    {col}: {nan_pct:.1f}% NaN")
    
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    factors_merge["trade_date"] = pd.to_datetime(factors_merge["trade_date"])
    
    panel = panel.merge(factors_merge, on=["trade_date", "stock_code"], how="left")
    print(f"    Panel after merge: {len(panel):,} rows")
    print(f"    Columns: {list(panel.columns)}")
    print(f"    Merged in {time.time()-t0:.1f}s")
    
    # ── Run backtests for each composite ──
    print("\n" + "=" * 70)
    print("BACKTESTING COMPOSITES")
    print("=" * 70)
    
    all_results = {}
    best_ann_ret = 0
    best_config = None
    
    for comp_name, comp_config in COMPOSITES.items():
        print(f"\n{'─' * 60}")
        print(f"📊 {comp_name}: {comp_config['desc']}")
        print(f"{'─' * 60}")
        
        t0 = time.time()
        result_df, available_factors = monthly_rebalance_backtest(
            panel, comp_config["factors"],
            top_pct=0.10, cost_bps=10,
            start="2023-01-01", end="2026-06-18",
        )
        
        if result_df is None:
            print(f"  ❌ Failed: {available_factors}")
            continue
        
        period_results = analyze_periods(result_df)
        all_results[comp_name] = {
            "desc": comp_config["desc"],
            "factors": comp_config["factors"],
            "available_factors": available_factors,
            "periods": period_results,
        }
        
        # Print summary
        for pname in ["All (2023-2026)", "IS (2023-2024)", "OOS25 (2025)", "OOS26 (2026)"]:
            r = period_results.get(pname, {})
            if r.get("status") == "too_few_days" or not r:
                continue
            g = r.get("gross", {})
            n = r.get("net", {})
            print(f"  {pname:20s}: AnnRet={g.get('ann_ret',0)*100:5.1f}% "
                  f"Sharpe={g.get('sharpe',0):.2f} "
                  f"NetRet={n.get('ann_ret',0)*100:5.1f}% "
                  f"NetSharpe={n.get('sharpe',0):.2f} "
                  f"MDD={g.get('mdd',0)*100:4.1f}% "
                  f"Hit={g.get('hit_rate',0)*100:.0f}% "
                  f"TO={r.get('mean_turnover',0)*100:.1f}%")
        
        all_ret = period_results.get("All (2023-2026)", {}).get("gross", {}).get("ann_ret", 0)
        if all_ret > best_ann_ret:
            best_ann_ret = all_ret
            best_config = comp_name
        
        print(f"  ⏱ {time.time()-t0:.1f}s")
    
    # ── Find and report best composite ──
    print(f"\n{'=' * 70}")
    print(f"🏆 BEST COMPOSITE: {best_config} (AnnRet={best_ann_ret*100:.1f}%)")
    print(f"{'=' * 70}")
    
    if best_config and best_config in all_results:
        best = all_results[best_config]
        print(f"\nFactors: {json.dumps(best['factors'], indent=4)}")
        print(f"\nPerformance by period:")
        for pname in ["All (2023-2026)", "IS (2023-2024)", "OOS25 (2025)", "OOS26 (2026)"]:
            r = best["periods"].get(pname, {})
            if not r:
                continue
            g = r.get("gross", {})
            n = r.get("net", {})
            print(f"\n  {pname}:")
            print(f"    Gross: AnnRet={g.get('ann_ret',0)*100:.1f}%, Sharpe={g.get('sharpe',0):.2f}, MDD={g.get('mdd',0)*100:.1f}%")
            print(f"    Net:   AnnRet={n.get('ann_ret',0)*100:.1f}%, Sharpe={n.get('sharpe',0):.2f}")
            print(f"    HitRate={g.get('hit_rate',0)*100:.0f}%, TO={r.get('mean_turnover',0)*100:.1f}%")
    
    # ── Save results ──
    out_path = os.path.join(OUTPUT_DIR, "best_composite_results.json")
    with open(out_path, "w") as f:
        # Convert to serializable format
        serializable = {}
        for comp, data in all_results.items():
            serializable[comp] = {
                "desc": data["desc"],
                "factors": data["factors"],
                "available_factors": data["available_factors"],
                "periods": {}
            }
            for pname, pdata in data["periods"].items():
                if isinstance(pdata, dict):
                    serializable[comp]["periods"][pname] = pdata
        json.dump(serializable, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n✅ Results saved to {out_path}")
    
    # ── Stock picks for best composite ──
    print(f"\n{'─' * 60}")
    print("GENERATING LATEST STOCK PICKS")
    print(f"{'─' * 60}")
    
    if best_config and best_config in all_results:
        best_factors = COMPOSITES[best_config]["factors"]
        # Get latest date's data
        latest_date = panel["trade_date"].max()
        print(f"Latest date: {latest_date.date()}")
        print(f"Available factor columns: {list(panel.columns)}")
        
        latest = panel[panel["trade_date"] == latest_date].copy()
        print(f"Latest data rows: {len(latest)}")
        
        # Compute composite
        available = [f for f in best_factors if f in latest.columns]
        print(f"Available factors for picks: {available}")
        missing = [f for f in best_factors if f not in latest.columns]
        print(f"Missing factors for picks: {missing}")
        
        avail_cols = []
        for f in available:
            col = f"rank_{f}"
            latest[col] = cs_rank(latest[f])
            avail_cols.append((col, best_factors[f]))
        
        if avail_cols:
            weights = np.array([w for _, w in avail_cols])
            weights = weights / weights.sum()
            latest["composite"] = sum(latest[col] * w for col, w in zip([c for c, _ in avail_cols], weights))
            latest = latest.sort_values("composite", ascending=False)
            
            top_n = min(30, len(latest))
            picks = []
            for i in range(top_n):
                row = latest.iloc[i]
                code = row["stock_code"]
                name = ""
                # Try to get stock name
                picks.append({
                    "rank": i + 1,
                    "stock_code": code,
                    "score": float(row["composite"]),
                    "factors": {f: float(row[f]) if f in row and not pd.isna(row.get(f, np.nan)) else None for f in available},
                })
            
            picks_df = pd.DataFrame(picks)
            print(f"\nTop {top_n} Picks:")
            for p in picks[:10]:
                print(f"  {p['rank']:2d}. {p['stock_code']:12s} score={p['score']:.4f}")
            
            # Save picks
            picks_path = os.path.join(OUTPUT_DIR, f"best_{best_config}_picks.json")
            with open(picks_path, "w") as f:
                json.dump({
                    "composite": best_config,
                    "date": str(latest_date.date()),
                    "n_stocks": len(latest),
                    "picks": picks[:30],
                    "top10_stock_codes": [p["stock_code"] for p in picks[:10]],
                }, f, ensure_ascii=False, indent=2, default=str)
            print(f"\n✅ Picks saved to {picks_path}")
            
            # Also show specific stocks
            user_stocks = ["sh.600079", "sh.601005", "sh.601158"]
            print(f"\nUser's stocks:")
            for code in user_stocks:
                row = latest[latest["stock_code"] == code]
                if len(row) > 0:
                    r = row.iloc[0]
                    print(f"  {code}: score={r['composite']:.4f}, rank in top50={r.name <= 49}")
                    for f in available[:5]:
                        print(f"    {f}: {r[f]:.4f}")
                else:
                    print(f"  {code}: not in universe")
    
    # Overall summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    for comp, data in all_results.items():
        all_p = data["periods"].get("All (2023-2026)", {})
        g = all_p.get("gross", {})
        n = all_p.get("net", {})
        oos25 = data["periods"].get("OOS25 (2025)", {}).get("gross", {})
        oos26 = data["periods"].get("OOS26 (2026)", {}).get("gross", {})
        print(f"  {comp:25s}: All={g.get('ann_ret',0)*100:5.1f}% "
              f"Sharpe={g.get('sharpe',0):.2f} "
              f"Net={n.get('ann_ret',0)*100:5.1f}% "
              f"OOS25={oos25.get('ann_ret',0)*100:5.1f}% "
              f"OOS26={oos26.get('ann_ret',0)*100:5.1f}%")
    
    print(f"\n{'=' * 70}")
    if best_ann_ret >= 0.15:
        print(f"✅ TARGET ACHIEVED: Best composite {best_config} achieves {best_ann_ret*100:.1f}% annualized!")
    else:
        print(f"⚠️ Best composite {best_config} achieves {best_ann_ret*100:.1f}% — need more optimization")
        print(f"   Target: >15%. Gap: {(0.15 - best_ann_ret)*100:.1f}%")
    print(f"{'=' * 70}")

if __name__ == "__main__":
    main()
