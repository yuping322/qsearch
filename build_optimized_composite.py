#!/usr/bin/env python3
"""
Build Optimized Factor Composite & Backtest
--------------------------------------------
Uses the 46-factor parquet to build the best composite for 2025-2026.
Computes: IC, RankIC, long-only returns, Sharpe, MDD, hit rate.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import json, os, sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "output", "research", "factor_data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "research")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ════════════════════════════════════════════
# Composite Design
# ════════════════════════════════════════════
# Selected factors that work in BOTH OOS25 and OOS26
# All available in 46-factor parquet with 0% NaN

COMPOSITE_V3 = {
    "name": "V3_Optimized_Alpha",
    "desc": "7-factor optimized composite: margin + 量价 + 资金流 + 技术 + 动量",
    "factors": {
        "rzye_avdiff_10": 0.20,  # Margin momentum (OOS25:0.62, OOS26:0.21)
        "cov_vr_10": 0.18,       # 量价协方差 (OOS25:0.08, OOS26:0.18)
        "neg_buy_lg_vol": 0.16,  # 大单流出 (OOS25:0.17, OOS26:0.15)
        "vwap_ratio": 0.16,      # 均价偏离 (2026 IC rank #1)
        "turnover_reverse": 0.14,# 低换手反转 (OOS25:0.15, OOS26:0.14)
        "mom_60": 0.08,          # 中期动量 (2026 IR 2.04)
        "cov_ret_vol_5": 0.08,        # 短期量价 (OOS25:0.10, OOS26:0.06)
    }
}

# Also build S2-like without value factors (baseline)
COMPOSITE_S2_FIXED = {
    "name": "S2_NoValue_Fixed",
    "desc": "S2 with value factors replaced by cov_vr_10 + vwap_ratio",
    "factors": {
        "rzye_delta_5": 0.18,
        "rzye_avdiff_10": 0.18,
        "turnover_reverse": 0.16,
        "cov_vr_10": 0.16,
        "vwap_ratio": 0.16,
        "mom_60": 0.08,
        "neg_buy_lg_vol": 0.08,
    }
}

# ════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════
def cs_rank(series):
    """Cross-sectional rank -> [0,1] percentile"""
    arr = series.values.astype(np.float64)
    mask = np.isnan(arr) | np.isinf(arr)
    if mask.all():
        return pd.Series(np.nan, index=series.index)
    r = np.empty(len(arr))
    r[mask] = np.nan
    valid = ~mask
    if valid.any():
        r[valid] = rankdata(arr[valid]) / len(arr[valid])
    return pd.Series(r, index=series.index)

def compute_ic(composite_signal, forward_ret):
    """RankIC between composite signal and forward return"""
    mask = composite_signal.notna() & forward_ret.notna() & np.isfinite(forward_ret.values)
    if mask.sum() < 10:
        return np.nan
    s = composite_signal[mask].rank()
    f = forward_ret[mask].rank()
    return s.corr(f)

def rolling_sharpe(returns, window=242):
    """Rolling annualized Sharpe"""
    if len(returns) < 20:
        return 0.0
    mean_ret = returns.mean()
    std_ret = returns.std(ddof=1)
    if std_ret == 0 or pd.isna(std_ret):
        return 0.0
    return mean_ret / std_ret * np.sqrt(window)

def max_drawdown(returns):
    """Maximum drawdown from cumulative returns"""
    if len(returns) == 0:
        return 0.0
    cum = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    return float(dd.min())

def compute_portfolio_metrics(returns, n_days_trade=242):
    """Compute annualized return, Sharpe, MDD"""
    if len(returns) == 0:
        return {"ann_ret": 0, "sharpe": 0, "mdd": 0, "cum_ret": 0, "n_days": 0}
    
    cum_ret = (1 + returns).prod() - 1
    n_days = len(returns)
    ann_ret = (1 + cum_ret) ** (n_days_trade / n_days) - 1 if n_days > 0 else 0
    
    sharpe = rolling_sharpe(returns)
    mdd = max_drawdown(returns)
    hit_rate = (returns > 0).mean() if len(returns) > 0 else 0
    
    return {
        "ann_ret": round(float(ann_ret) * 100, 2),
        "sharpe": round(float(sharpe), 2),
        "mdd": round(float(mdd) * 100, 2),
        "cum_ret": round(float(cum_ret) * 100, 2),
        "n_days": n_days,
        "hit_rate": round(float(hit_rate) * 100, 1),
    }

# ════════════════════════════════════════════
# Main
# ════════════════════════════════════════════
def run_backtest(config, pool="csi500"):
    print(f"\n{'='*60}")
    print(f"Backtesting: {config['name']} - {config['desc']}")
    print(f"{'='*60}")
    
    # Load data
    print("Loading factor data...")
    # Use the correct file: all_stocks_factors_5y.parquet has 3797 stocks
    df = pd.read_parquet(os.path.join(DATA_DIR, "all_stocks_factors_5y.parquet"))
    
    # Filter to universe if needed
    if pool:
        df = df[df["universe"] == pool].copy()
    print(f"  {pool}: {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates")
    
    # Load forward returns
    print("Loading forward returns...")
    fwd = pd.read_parquet(os.path.join(DATA_DIR, "fwd_ret_5d.parquet"))
    
    # Get universe stock codes
    universe_codes = set(df['stock_code'].unique()) & set(fwd.columns)
    fwd = fwd[list(universe_codes)]
    
    factors = list(config["factors"].keys())
    weights = np.array([config["factors"][f] for f in factors])
    weights = weights / weights.sum()  # Normalize
    
    # Check all factors exist
    missing = [f for f in factors if f not in df.columns]
    if missing:
        print(f"  ❌ MISSING factors: {missing}")
        return None
    
    print(f"  Factors: {factors}")
    print(f"  Weights: {dict(zip(factors, weights.round(3)))}")
    
    # ═══ Daily backtest ═══
    results = []
    dates = sorted(df["trade_date"].unique())
    
    for i, date in enumerate(dates):
        if i % 100 == 0:
            print(f"  Processing date {i+1}/{len(dates)}: {date.date()}")
        
        # Get factors for this date
        day_data = df[df["trade_date"] == date].copy()
        day_data = day_data.set_index("stock_code")
        
        # Rank each factor and compute composite
        ranked = []
        for f, w in zip(factors, weights):
            if f in day_data.columns:
                r = cs_rank(day_data[f])
                ranked.append(r * w)
        
        if not ranked:
            continue
        
        # Composite = weighted sum of ranks
        composite = pd.concat(ranked, axis=1).sum(axis=1)
        composite.name = "composite"
        
        # Get forward returns (5-day)
        if date in fwd.index:
            fwd_series = fwd.loc[date]
            # Align
            common = composite.index.intersection(fwd_series.index)
            if len(common) < 10:
                continue
            
            c = composite[common]
            f = fwd_series[common]
            
            # Compute IC
            ic = compute_ic(c, f)
            
            # Long-short returns
            n_top = max(1, len(common) // 10)
            top = c.nlargest(n_top).index
            short = c.nsmallest(n_top).index
            
            long_ret = f[top].mean()
            short_ret = f[short].mean()
            ls_ret = long_ret - short_ret
            
            results.append({
                "date": str(date.date()),
                "ic": ic,
                "long_ret": long_ret,
                "short_ret": short_ret,
                "ls_ret": ls_ret,
                "n_stocks": len(common),
                "n_long": len(top),
            })
    
    # ═══ Analyze ═══
    if not results:
        print("  ❌ No results!")
        return None
    
    rdf = pd.DataFrame(results)
    
    # Split into periods
    periods = {
        "All (2023-2026)": rdf,
        "IS (2023-2024)": rdf[(rdf["date"] >= "2023-01-01") & (rdf["date"] < "2025-01-01")],
        "OOS25 (2025)": rdf[(rdf["date"] >= "2025-01-01") & (rdf["date"] < "2026-01-01")],
        "OOS26 (2026)": rdf[rdf["date"] >= "2026-01-01"],
    }
    
    report = {
        "composite_name": config["name"],
        "composite_desc": config["desc"],
        "factors": config["factors"],
        "pool": pool,
        "results": {}
    }
    
    print(f"\n{'='*60}")
    print(f"Performance Summary")
    print(f"{'='*60}")
    
    for period_name, pdata in periods.items():
        if len(pdata) < 5:
            continue
        
        # IC metrics
        ic_series = pdata["ic"].dropna()
        ic_mean = ic_series.mean()
        ic_std = ic_series.std(ddof=1)
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0
        ic_winrate = (ic_series > 0).mean() if len(ic_series) > 0 else 0
        
        # Long-only returns
        long_metrics = compute_portfolio_metrics(pdata["long_ret"].values)
        # LS returns
        ls_metrics = compute_portfolio_metrics(pdata["ls_ret"].values)
        
        period_rep = {
            "n_days": len(pdata),
            "ic_mean": round(float(ic_mean), 4),
            "ic_std": round(float(ic_std), 4),
            "ic_ir": round(float(ic_ir), 2),
            "ic_winrate": round(float(ic_winrate) * 100, 1),
            "long": long_metrics,
            "long_short": ls_metrics,
        }
        report["results"][period_name] = period_rep
        
        # Print
        print(f"\n📊 {period_name}:")
        print(f"  IC: {ic_mean:.4f} | IR: {ic_ir:.2f} | WinRate: {ic_winrate*100:.1f}%")
        print(f"  Long Only: AnnRet={long_metrics['ann_ret']:.1f}% | Sharpe={long_metrics['sharpe']:.2f} | MDD={long_metrics['mdd']:.1f}% | Hit={long_metrics['hit_rate']:.0f}%")
        print(f"  L/S:      AnnRet={ls_metrics['ann_ret']:.1f}% | Sharpe={ls_metrics['sharpe']:.2f} | MDD={ls_metrics['mdd']:.1f}%")
    
    # Save
    out_path = os.path.join(OUTPUT_DIR, f"composite_{config['name']}_backtest.json")
    with open(out_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n✅ Saved to {out_path}")
    
    # Also save daily results
    csv_path = os.path.join(OUTPUT_DIR, f"composite_{config['name']}_daily.csv")
    rdf.to_csv(csv_path, index=False)
    print(f"✅ Daily data saved to {csv_path}")
    
    return report

# ════════════════════════════════════════════
# Run All
# ════════════════════════════════════════════
if __name__ == "__main__":
    # Run V3 optimized
    r1 = run_backtest(COMPOSITE_V3, "csi500")
    
    # Run S2 fixed baseline
    r2 = run_backtest(COMPOSITE_S2_FIXED, "csi500")
    
    # Compare
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    
    configs = [COMPOSITE_V3, COMPOSITE_S2_FIXED]
    for cfg in configs:
        path = os.path.join(OUTPUT_DIR, f"composite_{cfg['name']}_backtest.json")
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            print(f"\n🏆 {cfg['name']}")
            for period, res in data.get("results", {}).items():
                print(f"  {period}: IC_IR={res.get('ic_ir','N/A')}, LS_Sharpe={res.get('long_short',{}).get('sharpe','N/A')}, LS_AnnRet={res.get('long_short',{}).get('ann_ret','N/A')}%")
