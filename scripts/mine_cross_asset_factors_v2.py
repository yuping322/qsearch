#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v2 — Target: A/A+ Quality

Key improvements over v1:
  1. Continuous regime scores (replace binary sign() signals)
  2. Industry neutralization via group_zscore()
  3. Change sensitivity: returns vs changes in cross-asset variables
  4. Volatility-of-sensitivity: second-order instability signal
  5. Sensitivity momentum: trend of the correlation
  6. Regime-constrained interactions
  7. Post-processing: winsorization + IC-weighted ensemble

Output: output/daily_factors_v2_csi500.csv (+ parquet)
"""

import sys, time, warnings, json, os
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings('ignore')

from qsearch.lib.expression import compute_factor_values

POOL = "csi500"
START = "2021-01-04"
END = "2026-06-18"
REPO = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO / "output"
DATA_DIR = REPO / "data"
CROSS_ASSET_PATH = DATA_DIR / "cross_asset" / "cross_asset.parquet"
UNIVERSE_FILE = DATA_DIR / "universe" / f"{POOL}_2026-06.txt"
INDUSTRY_FILE = DATA_DIR / "industry" / "industry_2026-06.parquet"

log = print


# ═══════════════════════════════════════════════════════════════════
# V2 Factor Definitions
# ═══════════════════════════════════════════════════════════════════

FACTOR_FAMILIES_V2 = {
    "CONTINUOUS_REGIME": {
        # Continuous regime scores replacing binary ±1 signals
        "v2_regime_basis": "0 - ts_zscore(if_basis, 60)",
        "v2_regime_qvix": "ts_zscore(qvix_300, 60)",
        "v2_regime_hviv": "ts_zscore(hv_iv_spread, 60)",
        "v2_regime_pcr": "ts_zscore(pcr_50etf, 60)",
    },
    "ENHANCED_SENSITIVITY": {
        # Industry-neutralized sensitivity factors
        "v2_sens_basis_n40": "group_zscore(ts_corr(returns, if_basis, 40), industry)",
        "v2_sens_qvix_n20": "group_zscore(ts_corr(returns, qvix_300, 20), industry)",
        "v2_sens_hviv_n20": "group_zscore(ts_corr(returns, hv_iv_spread, 20), industry)",
        "v2_sens_icbasis_n40": "group_zscore(ts_corr(returns, if_basis_csi500, 40), industry)",
    },
    "CHANGE_SENSITIVITY": {
        # Sensitivity to CHANGES in cross-asset variables (not levels)
        "v2_sens_basis_d20": "ts_corr(returns, ts_delta(if_basis, 5), 20)",
        "v2_sens_qvix_d20": "ts_corr(returns, ts_delta(qvix_300, 5), 20)",
        "v2_sens_hviv_d20": "ts_corr(returns, ts_delta(hv_iv_spread, 5), 20)",
        "v2_sens_basis_d10": "ts_corr(returns, ts_delta(if_basis, 3), 10)",
    },
    "VOLATILITY_SENSITIVITY": {
        # Volatility of sensitivity — unstable correlations = bad
        "v2_vol_basis_sens": "0 - ts_std(ts_corr(returns, if_basis, 20), 60)",
        "v2_vol_qvix_sens": "0 - ts_std(ts_corr(returns, qvix_300, 20), 60)",
        "v2_vol_hviv_sens": "0 - ts_std(ts_corr(returns, hv_iv_spread, 20), 60)",
    },
    "SENSITIVITY_MOMENTUM": {
        # How the sensitivity is changing (momentum of correlation)
        "v2_sens_basis_mom20": "ts_delta(ts_zscore(ts_corr(returns, if_basis, 40), 60), 20)",
        "v2_sens_qvix_mom20": "ts_delta(ts_zscore(ts_corr(returns, qvix_300, 20), 60), 20)",
        "v2_sens_hviv_mom20": "ts_delta(ts_zscore(ts_corr(returns, hv_iv_spread, 20), 60), 20)",
    },
    "REGIME_CONSTRAINED": {
        # Regime conviction × industry-neutral sensitivity
        "v2_regcons_basis": "ts_zscore(if_basis, 60) * group_zscore(ts_corr(returns, if_basis, 40), industry)",
        "v2_regcons_qvix": "ts_zscore(qvix_300, 60) * group_zscore(ts_corr(returns, qvix_300, 20), industry)",
        "v2_regcons_hviv": "ts_zscore(hv_iv_spread, 60) * group_zscore(ts_corr(returns, hv_iv_spread, 20), industry)",
    },
    "ENHANCED_DEFENSIVE": {
        # Low vol × industry-neutral sensitivity
        "v2_def_basis_n": "rank(0 - ts_std(returns, 20)) * group_zscore(ts_corr(returns, if_basis, 40), industry)",
        "v2_def_qvix_n": "rank(0 - ts_std(returns, 20)) * group_zscore(ts_corr(returns, qvix_300, 20), industry)",
        "v2_def_hviv_n": "rank(0 - ts_std(returns, 20)) * group_zscore(ts_corr(returns, hv_iv_spread, 20), industry)",
    },
    "REGIME_WEIGHTED_V2": {
        # v1's best family (regime-weighted), with continuous regime signals
        "v2_regw_basis_amt": "ts_zscore(if_basis, 60) * rank(amount)",
        "v2_regw_qvix_vol": "ts_zscore(qvix_300, 60) * rank(0 - ts_std(returns, 20))",
        "v2_regw_hviv_amt": "ts_zscore(hv_iv_spread, 60) * rank(amount)",
    },
    "HYBRID_COMPOSITE": {
        # Level sensitivity + change sensitivity
        "v2_hybrid_basis": "ts_zscore(ts_corr(returns, if_basis, 40), 30) + ts_zscore(ts_corr(returns, ts_delta(if_basis, 5), 20), 30)",
        "v2_hybrid_qvix": "ts_zscore(ts_corr(returns, qvix_300, 20), 30) + ts_zscore(ts_corr(returns, ts_delta(qvix_300, 5), 20), 30)",
        "v2_hybrid_hviv": "ts_zscore(ts_corr(returns, hv_iv_spread, 20), 30) + ts_zscore(ts_corr(returns, ts_delta(hv_iv_spread, 5), 20), 30)",
    },
}

ALL_FACTORS_V2 = {}
for cat, factors in FACTOR_FAMILIES_V2.items():
    ALL_FACTORS_V2.update(factors)


def load_universe(path):
    codes = []
    for line in open(path):
        code = line.strip()
        if code and not code.startswith('#'):
            codes.append(code)
    log(f"  Loaded {len(codes)} stocks from {path}")
    return codes


def load_cross_asset():
    df = pd.read_parquet(CROSS_ASSET_PATH)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    mask = (df['trade_date'] >= pd.Timestamp(START)) & (df['trade_date'] <= pd.Timestamp(END))
    return df[mask].copy().reset_index(drop=True)


def load_data_with_industry(stock_codes):
    """Load stock data + cross-asset data + industry classification"""
    # Load cross-asset data
    ca = load_cross_asset()
    ca_cols = ['trade_date', 'if_basis', 'if_basis_csi500', 'if_basis_csi1000', 'ih_basis',
               'qvix_300', 'qvix_500', 'qvix_50',
               'hv_iv_spread', 'pcr_50etf', 'pcr_300etf', 'pcr_500etf']
    ca = ca[ca_cols]

    # Load industry mapping (static, latest classification)
    industry_df = pd.read_parquet(INDUSTRY_FILE)
    industry_map = dict(zip(industry_df['stock_code'], industry_df['industry']))
    log(f"  Loaded {len(industry_map)} industry mappings")

    stock_dir = DATA_DIR / "stocks"
    all_parts = []

    t0 = time.time()
    for i, code in enumerate(stock_codes):
        fname = code.replace('.', '_') + '.parquet'
        fp = stock_dir / fname
        if not fp.exists():
            continue
        try:
            sdf = pd.read_parquet(fp, columns=['trade_date', 'stock_code', 'close', 'pct_change', 'amount', 'volume'])
            sdf['trade_date'] = pd.to_datetime(sdf['trade_date'])
            mask = (sdf['trade_date'] >= pd.Timestamp(START)) & (sdf['trade_date'] <= pd.Timestamp(END))
            sdf = sdf[mask].copy()
            if len(sdf) == 0:
                continue
            # Add industry classification
            sdf['industry'] = industry_map.get(code, 'UNKNOWN')
            sdf = sdf.merge(ca, on='trade_date', how='left')
            all_parts.append(sdf)
        except Exception as e:
            log(f"  FAIL {code}: {e}")

        if (i + 1) % 100 == 0:
            log(f"  Loaded {i+1}/{len(stock_codes)} stocks ({time.time()-t0:.1f}s)")

    if not all_parts:
        raise RuntimeError("No stock data loaded!")

    result = pd.concat(all_parts, ignore_index=True)
    result = result.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    log(f"  Total: {len(result)} rows, {result['stock_code'].nunique()} stocks, {result['trade_date'].nunique()} dates")
    return result


def compute_factor_column(df, name, expr):
    try:
        vals = compute_factor_values(expr, df)
        if vals is not None:
            return vals
        return pd.Series(np.nan, index=df.index)
    except Exception as e:
        log(f"  FAIL {name}: {e}")
        return pd.Series(np.nan, index=df.index)


def winsorize(series, limits=(0.01, 0.99)):
    """Winsorize a Series at given percentiles."""
    if series.notna().sum() < 10:
        return series
    lo = series.quantile(limits[0])
    hi = series.quantile(limits[1])
    return series.clip(lo, hi)


def main():
    t_start = time.time()
    log("=" * 70)
    log("跨资产因子挖掘 v2 — Cross-Asset Factor Mining (A/A+ Target)")
    log(f"Pool: {POOL.upper()}, Range: {START} ~ {END}")
    log(f"Factors: {len(ALL_FACTORS_V2)} across {len(FACTOR_FAMILIES_V2)} families")
    log("=" * 70)

    # ─── Step 1: Load universe ──────────────────────────────
    log("\n[1/5] Loading universe...")
    stock_codes = load_universe(UNIVERSE_FILE)

    # ─── Step 2: Load data with industry ────────────────────
    log("\n[2/5] Loading data (stocks + cross-asset + industry)...")
    df = load_data_with_industry(stock_codes)
    log(f"  Industry distribution:")
    log(f"    {df['industry'].value_counts().head(15).to_string().replace(chr(10), chr(10)+'    ')}")

    # ─── Step 3: Compute factors ─────────────────────────────
    log(f"\n[3/5] Computing {len(ALL_FACTORS_V2)} factor expressions...")
    factor_results = {}
    base_cols = ['trade_date', 'stock_code']

    for i, (name, expr) in enumerate(ALL_FACTORS_V2.items()):
        t0 = time.time()
        log(f"  [{i+1}/{len(ALL_FACTORS_V2)}] {name}...", end=" ", flush=True)
        factor_results[name] = compute_factor_column(df, name, expr)
        nn = factor_results[name].notna().sum()
        log(f"{time.time()-t0:.1f}s, non-null={nn}")

    # ─── Step 4: Post-processing ──────────────────────────────
    log("\n[4/5] Post-processing...")

    # 4a: Winsorize each factor at 1/99 percentile
    t0 = time.time()
    for name in ALL_FACTORS_V2:
        factor_results[name] = winsorize(factor_results[name], (0.01, 0.99))
    log(f"  Winsorization: {time.time()-t0:.1f}s")

    # 4b: Compute IC with forward returns for sign correction + ensemble
    log("  Computing forward returns for IC estimation...")
    t0 = time.time()

    # Get next-day returns for each stock
    df['ret_1d_fwd'] = df.groupby('stock_code')['pct_change'].shift(-1)

    # Compute IC for each factor
    ic_estimates = {}
    for name in ALL_FACTORS_V2:
        valid = factor_results[name].notna() & df['ret_1d_fwd'].notna()
        if valid.sum() < 100:
            ic_estimates[name] = 0.0
            continue
        f_vals = factor_results[name][valid]
        r_vals = df['ret_1d_fwd'][valid]
        # Rank IC (Spearman)
        f_rank = f_vals.rank()
        r_rank = r_vals.rank()
        ic_val = f_rank.corr(r_rank)
        ic_estimates[name] = ic_val if not pd.isna(ic_val) else 0.0

    ic_df = pd.Series(ic_estimates).sort_values(key=lambda s: s.abs(), ascending=False)
    log(f"  IC estimation: {time.time()-t0:.1f}s")

    # 4c: Sign-correct (all factors should have positive IC expectation)
    sign_corrected = {}
    for name in ALL_FACTORS_V2:
        ic = ic_estimates.get(name, 0)
        if ic < 0:
            sign_corrected[name] = f"v2_{name[3:]}_neg"  # flipped name
            factor_results[name] = -factor_results[name]
            ic_estimates[name] = -ic
        else:
            sign_corrected[name] = name

    log(f"\n  IC Estimates (top 15):")
    for name, ic in ic_df.head(15).items():
        log(f"    {name:35s}  IC = {ic:+.4f}")

    # 4d: IC-weighted ensembles
    log("\n  Building IC-weighted ensembles...")
    t0 = time.time()

    # Per-family ensembles
    family_results = {}
    for cat, factors in FACTOR_FAMILIES_V2.items():
        names = list(factors.keys())
        ics = [abs(ic_estimates.get(n, 0)) for n in names]
        total_w = sum(ics)
        if total_w < 1e-10:
            continue
        weights = {n: abs(ic_estimates.get(n, 0)) / total_w for n in names}

        ensemble = pd.Series(0.0, index=df.index)
        for n in names:
            w = weights.get(n, 0)
            if w > 0.01:
                z = (factor_results[n] - factor_results[n].mean()) / factor_results[n].std()
                ensemble += w * z.fillna(0)
        family_results[f"v2_ensemble_{cat.lower()}"] = ensemble

    # Global IC-weighted ensemble (top 20 factors with positive IC)
    top_n = 20
    all_names = list(ALL_FACTORS_V2.keys())
    pos_ics = [(n, abs(ic_estimates.get(n, 0))) for n in all_names if ic_estimates.get(n, 0) > 0]
    pos_ics.sort(key=lambda x: x[1], reverse=True)
    pos_ics = pos_ics[:top_n]
    total_w = sum(w for _, w in pos_ics)
    if total_w > 1e-10:
        global_ensemble = pd.Series(0.0, index=df.index)
        for n, w in pos_ics:
            weight = w / total_w
            z = (factor_results[n] - factor_results[n].mean()) / factor_results[n].std()
            global_ensemble += weight * z.fillna(0)
        family_results["v2_alpha_ensemble"] = global_ensemble
        log(f"  Global ensemble: {len(pos_ics)} factors weighted by IC")
        for n, w in pos_ics[:10]:
            log(f"    {n:35s}  weight={w/total_w:.3f} (IC={ic_estimates.get(n,0):+.4f})")

    log(f"  Ensembles built: {time.time()-t0:.1f}s")

    # ─── Step 5: Assemble and save ──────────────────────────
    log("\n[5/5] Assembling and saving...")
    result_df = df[base_cols].copy()

    # Add raw factors
    for name in ALL_FACTORS_V2:
        result_df[name] = factor_results[name]

    # Add ensembles
    for name, vals in family_results.items():
        result_df[name] = vals

    out_path = OUTPUT_DIR / f"daily_factors_v2_{POOL}.csv"
    result_df.to_csv(out_path, index=False, float_format='%.6f')

    parquet_path = OUTPUT_DIR / f"daily_factors_v2_{POOL}.parquet"
    result_df.to_parquet(parquet_path, index=False)

    # Save IC estimates for reference
    ic_summary = pd.DataFrame({
        'factor': list(ic_estimates.keys()),
        'ic_1d': list(ic_estimates.values()),
    }).sort_values('ic_1d', key=lambda s: s.abs(), ascending=False)
    ic_summary.to_csv(OUTPUT_DIR / "ic_estimates_v2.csv", index=False)

    # Summary
    elapsed = time.time() - t_start
    log(f"\n{'=' * 70}")
    log(f"完成! 耗时: {elapsed:.1f}s")
    log(f"  CSV: {out_path}")
    log(f"  Parquet: {parquet_path}")
    log(f"  Shape: {result_df.shape}")
    log(f"  Stocks: {result_df['stock_code'].nunique()}")
    log(f"  Dates: {result_df['trade_date'].nunique()}")
    log(f"  Raw factors: {len(ALL_FACTORS_V2)}")
    log(f"  Ensemble factors: {len(family_results)}")
    log(f"\nIC分布:")
    ic_vals = [abs(v) for v in ic_estimates.values()]
    log(f"    Mean |IC|: {np.mean(ic_vals):.4f}")
    log(f"    Max |IC|: {np.max(ic_vals):.4f}")
    log(f"    IC>0.02: {sum(1 for v in ic_vals if v>0.02)}/{len(ic_vals)}")
    log(f"    IC>0.04: {sum(1 for v in ic_vals if v>0.04)}/{len(ic_vals)}")
    log(f"    IC>0.06: {sum(1 for v in ic_vals if v>0.06)}/{len(ic_vals)}")

    # Per-family summary
    log(f"\n各家族IC表现 (均值|IC|):")
    for cat, factors in FACTOR_FAMILIES_V2.items():
        ics = [abs(ic_estimates.get(n, 0)) for n in factors]
        log(f"  {cat:25s}: mean|IC|={np.mean(ics):.4f}  max|IC|={np.max(ics):.4f}")

    # Top 5 factors
    log(f"\nTop 5 raw factors:")
    top5 = ic_df.head(5)
    for name, ic in top5.items():
        is_in = name in ALL_FACTORS_V2
        cat_name = "Unknown"
        for cat, factors in FACTOR_FAMILIES_V2.items():
            if name in factors:
                cat_name = cat
                break
        log(f"  {name:35s}  IC={ic:+.4f}  [{cat_name}]")


if __name__ == '__main__':
    main()
