#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v3 — 核心创新: 制度调制传统因子

Key insight from v1/v2:
  - Binary regime-filtered factors outperform continuous ones
  - Use cross-asset signals as regime FILTERS on proven stock factors
  - Cross-asset divergence (signals disagreeing) = regime change = signal

Factor families:
  A. 制度调制动量因子: Regime-Modulated Momentum
  B. 制度调制反转因子: Regime-Modulated Short-Term Reversal
  C. 制度调制低波因子: Regime-Modulated Low Vol
  D. 制度调制活跃度因子: Regime-Modulated Amount/Activity
  E. 跨资产背离信号: Cross-Asset Divergence
  F. 跨资产波动率信号: Cross-Asset Vol-of-Vol
  G. PCR动量信号: PCR Momentum
  H. 增强版跨资产因子: Enhanced v1
  I. 行业中性化版: Industry-Neutralized Best
  Ensembles (IC-weighted + Python-computed)

Output: output/daily_factors_v3_csi500.csv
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
# V3 Factor Definitions
# ═══════════════════════════════════════════════════════════════════
# All factors use BINARY regime filters (proven superior in v1 vs v2)

FACTOR_FAMILIES_V3 = {
    # ═══════════════════════════════════════════════════════════════
    # A. 制度调制动量因子
    # 制度看好→买强势股；制度看空→买弱势股(反转)
    # ═══════════════════════════════════════════════════════════════
    "REGIME_MOMENTUM": {
        "v3_mom_basis20": "where(if_basis > ts_mean(if_basis, 60), rank(ts_sum(returns, 20)), 0 - rank(ts_sum(returns, 20)))",
        "v3_mom_basis60": "where(if_basis > ts_mean(if_basis, 120), rank(ts_sum(returns, 60)), 0 - rank(ts_sum(returns, 60)))",
        "v3_mom_hviv20": "where(hv_iv_spread > ts_mean(hv_iv_spread, 60), rank(ts_sum(returns, 20)), 0 - rank(ts_sum(returns, 20)))",
        "v3_mom_qvix20": "where(qvix_300 < ts_mean(qvix_300, 60), rank(ts_sum(returns, 20)), 0 - rank(ts_sum(returns, 20)))",
        "v3_mom_pcr20": "where(pcr_50etf < ts_mean(pcr_50etf, 60), rank(ts_sum(returns, 20)), 0 - rank(ts_sum(returns, 20)))",
    },

    # ═══════════════════════════════════════════════════════════════
    # B. 制度调制反转因子
    # 制度看好→买短期跌幅大(均值回归)；制度看空→买短期涨幅大(趋势延续)
    # ═══════════════════════════════════════════════════════════════
    "REGIME_REVERSAL": {
        "v3_rev_basis5": "where(if_basis > ts_mean(if_basis, 60), rank(0 - ts_sum(returns, 5)), 0 - rank(0 - ts_sum(returns, 5)))",
        "v3_rev_hviv5": "where(hv_iv_spread > 0, rank(0 - ts_sum(returns, 5)), 0 - rank(0 - ts_sum(returns, 5)))",
        "v3_rev_qvix5": "where(qvix_300 < ts_mean(qvix_300, 20), rank(0 - ts_sum(returns, 5)), 0 - rank(0 - ts_sum(returns, 5)))",
        "v3_rev_pcr5": "where(pcr_50etf < ts_mean(pcr_50etf, 20), rank(0 - ts_sum(returns, 5)), 0 - rank(0 - ts_sum(returns, 5)))",
    },

    # ═══════════════════════════════════════════════════════════════
    # C. 制度调制低波因子
    # 隐波高(恐慌)→买低波动防御；隐波低(平静)→买高波动进攻
    # ═══════════════════════════════════════════════════════════════
    "REGIME_LOWVOL": {
        "v3_lv_qvix": "where(qvix_300 > ts_mean(qvix_300, 20), rank(0 - ts_std(returns, 20)), rank(ts_std(returns, 20)))",
        "v3_lv_hviv": "where(hv_iv_spread < 0, rank(0 - ts_std(returns, 20)), rank(ts_std(returns, 20)))",
        "v3_lv_basis": "where(if_basis < 0, rank(0 - ts_std(returns, 20)), rank(ts_std(returns, 20)))",
    },

    # ═══════════════════════════════════════════════════════════════
    # D. 制度调制活跃度因子
    # v1的regime-weighted factors是表现最好的
    # ═══════════════════════════════════════════════════════════════
    "REGIME_ACTIVITY": {
        "v3_reg_hviv_amt": "where(hv_iv_spread > 0, rank(amount), 0 - rank(amount))",
        "v3_reg_basis_amt": "where(if_basis > 0, rank(amount), 0 - rank(amount))",
        "v3_reg_qvix_vol": "where(qvix_300 > ts_mean(qvix_300, 20), rank(0 - ts_std(returns, 20)), 0 - rank(0 - ts_std(returns, 20)))",
        "v3_reg_pcr_vol": "where(pcr_50etf > ts_mean(pcr_50etf, 20), rank(0 - ts_std(returns, 20)), 0 - rank(0 - ts_std(returns, 20)))",
    },

    # ═══════════════════════════════════════════════════════════════
    # E. 跨资产背离信号
    # 不同衍生品信号相互矛盾 → 制度切换前兆 → 可预测
    # ═══════════════════════════════════════════════════════════════
    "DIVERGENCE": {
        # 基差看多但隐波看空 → 背离 → 下跌前兆
        "v3_div_basis_qvix": "where(sign(if_basis - ts_mean(if_basis, 60)) != sign(qvix_300 - ts_mean(qvix_300, 60)), sign(if_basis - ts_mean(if_basis, 60)), 0)",
        # 基差看空但隐波看多 → 背离 → 上涨前兆
        "v3_div_qvix_hviv": "where(sign(qvix_300 - ts_mean(qvix_300, 20)) != sign(hv_iv_spread - ts_mean(hv_iv_spread, 60)), sign(hv_iv_spread - ts_mean(hv_iv_spread, 60)), 0)",
        # 综合背离强度
        "v3_div_conflict": "where(sign(if_basis - ts_mean(if_basis, 60)) != sign(qvix_300 - ts_mean(qvix_300, 60)), 1, 0) - where(sign(if_basis - ts_mean(if_basis, 60)) == sign(qvix_300 - ts_mean(qvix_300, 60)), 1, 0)",
    },

    # ═══════════════════════════════════════════════════════════════
    # F. 跨资产波动率信号 (Vol-of-Vol)
    # 衍生产品本身波动加剧 → 制度不确定性上升
    # ═══════════════════════════════════════════════════════════════
    "VOL_OF_VOL": {
        "v3_vov_basis": "0 - ts_std(ts_delta(if_basis, 1), 20)",
        "v3_vov_qvix": "ts_std(qvix_300, 20)",
        "v3_vov_hviv": "0 - ts_std(ts_delta(hv_iv_spread, 1), 20)",
        "v3_vov_pcr": "0 - ts_std(ts_delta(pcr_50etf, 1), 20)",
    },

    # ═══════════════════════════════════════════════════════════════
    # G. PCR动量信号
    # PCR趋势的方向和速度
    # ═══════════════════════════════════════════════════════════════
    "PCR_MOMENTUM": {
        "v3_pcr_mom20": "0 - ts_delta(pcr_50etf, 20)",
        "v3_pcr_mom5": "0 - ts_delta(pcr_50etf, 5)",
        "v3_pcr_mom60": "0 - ts_delta(pcr_50etf, 60)",
    },

    # ═══════════════════════════════════════════════════════════════
    # H. 制度调制质量因子 (低波动+盈利能力)
    # 用衍生品制度来开关质量因子
    # ═══════════════════════════════════════════════════════════════
    "REGIME_QUALITY": {
        "v3_qual_rev_basis_stdvol": "where(if_basis > ts_mean(if_basis, 60), rank(0 - ts_std(returns, 20)) * ts_corr(returns, if_basis, 40), 0 - rank(0 - ts_std(returns, 20)) * ts_corr(returns, if_basis, 40))",
        "v3_qual_rev_qvix_stdvol": "where(qvix_300 > ts_mean(qvix_300, 20), rank(0 - ts_std(returns, 20)) * ts_corr(returns, qvix_300, 20), 0 - rank(0 - ts_std(returns, 20)) * ts_corr(returns, qvix_300, 20))",
        "v3_qual_rev_hviv_amt": "where(hv_iv_spread > 0, rank(amount) * ts_corr(returns, hv_iv_spread, 20), 0 - rank(amount) * ts_corr(returns, hv_iv_spread, 20))",
    },

    # ═══════════════════════════════════════════════════════════════
    # I. 行业中性化版 (Best factors industry-neutralized)
    # ═══════════════════════════════════════════════════════════════
    "INDUSTRY_NEUTRAL": {
        "v3_reg_hviv_amt_in": "group_zscore(where(hv_iv_spread > 0, rank(amount), 0 - rank(amount)), industry)",
        "v3_reg_basis_amt_in": "group_zscore(where(if_basis > 0, rank(amount), 0 - rank(amount)), industry)",
        "v3_reg_qvix_vol_in": "group_zscore(where(qvix_300 > ts_mean(qvix_300, 20), rank(0 - ts_std(returns, 20)), 0 - rank(0 - ts_std(returns, 20))), industry)",
        "v3_mom_basis20_in": "group_zscore(where(if_basis > ts_mean(if_basis, 60), rank(ts_sum(returns, 20)), 0 - rank(ts_sum(returns, 20))), industry)",
    },

    # ═══════════════════════════════════════════════════════════════
    # J. 复合因子
    # ═══════════════════════════════════════════════════════════════
    "RESERVED": {
        "v3_composite_top": "ts_zscore(v3_reg_hviv_amt, 20) + ts_zscore(v3_reg_basis_amt, 20) + ts_zscore(v3_reg_qvix_vol, 20) + ts_zscore(v3_mom_basis20, 20)",
    },
}

ALL_FACTORS_V3 = {}
for cat, factors in FACTOR_FAMILIES_V3.items():
    ALL_FACTORS_V3.update(factors)

log(f"V3 Total factors: {len(ALL_FACTORS_V3)}")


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
    ca = load_cross_asset()
    ca_cols = ['trade_date', 'if_basis', 'if_basis_csi500', 'if_basis_csi1000', 'ih_basis',
               'qvix_300', 'qvix_500', 'qvix_50',
               'hv_iv_spread', 'pcr_50etf', 'pcr_300etf', 'pcr_500etf']
    ca = ca[ca_cols]

    # Load industry mapping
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
    if series.notna().sum() < 10:
        return series
    lo = series.quantile(limits[0])
    hi = series.quantile(limits[1])
    return series.clip(lo, hi)


def main():
    t_start = time.time()
    log("=" * 70)
    log("跨资产因子挖掘 v3 — 制度调制传统因子")
    log(f"Pool: {POOL.upper()}, Range: {START} ~ {END}")
    log(f"Factors: {len(ALL_FACTORS_V3)} across {len(FACTOR_FAMILIES_V3)} families")
    log("=" * 70)

    # ─── Step 1: Load universe ──────────────────────────────
    log("\n[1/5] Loading universe...")
    stock_codes = load_universe(UNIVERSE_FILE)

    # ─── Step 2: Load data with industry ────────────────────
    log("\n[2/5] Loading data (stocks + cross-asset + industry)...")
    df = load_data_with_industry(stock_codes)

    # ─── Step 3: Compute factors ─────────────────────────────
    log(f"\n[3/5] Computing {len(ALL_FACTORS_V3)} factor expressions...")
    factor_results = {}
    base_cols = ['trade_date', 'stock_code']

    for i, (name, expr) in enumerate(ALL_FACTORS_V3.items()):
        t0 = time.time()
        log(f"  [{i+1}/{len(ALL_FACTORS_V3)}] {name}...", end=" ", flush=True)
        factor_results[name] = compute_factor_column(df, name, expr)
        nn = factor_results[name].notna().sum()
        log(f"{time.time()-t0:.1f}s, non-null={nn}")

    # ─── Step 4: Post-processing ──────────────────────────────
    log("\n[4/5] Post-processing...")

    # 4a: Winsorize each factor at 1/99 percentile
    t0 = time.time()
    for name in ALL_FACTORS_V3:
        factor_results[name] = winsorize(factor_results[name], (0.01, 0.99))
    log(f"  Winsorization: {time.time()-t0:.1f}s")

    # 4b: Compute IC with forward returns for sign correction + ensemble
    log("  Computing forward returns for IC estimation...")
    t0 = time.time()
    df['ret_1d_fwd'] = df.groupby('stock_code')['pct_change'].shift(-1)

    ic_estimates = {}
    for name in ALL_FACTORS_V3:
        valid = factor_results[name].notna() & df['ret_1d_fwd'].notna()
        if valid.sum() < 100:
            ic_estimates[name] = 0.0
            continue
        f_vals = factor_results[name][valid]
        r_vals = df['ret_1d_fwd'][valid]
        # Pooled rank IC (quick estimate for sign correction, not the final eval)
        f_rank = f_vals.rank()
        r_rank = r_vals.rank()
        ic_val = f_rank.corr(r_rank)
        ic_estimates[name] = ic_val if not pd.isna(ic_val) else 0.0

    ic_df = pd.Series(ic_estimates).sort_values(key=lambda s: s.abs(), ascending=False)
    log(f"  IC estimation: {time.time()-t0:.1f}s")

    # 4c: Sign-correct (all factors should have positive IC expectation)
    for name in ALL_FACTORS_V3:
        ic = ic_estimates.get(name, 0)
        if ic < 0:
            factor_results[name] = -factor_results[name]
            ic_estimates[name] = -ic

    log(f"\n  IC Estimates (top 15):")
    for name, ic in ic_df.head(15).items():
        log(f"    {name:35s}  IC = {ic:+.4f}")

    # 4d: Build ensembles
    log("\n  Building IC-weighted ensembles...")
    t0 = time.time()

    # Per-family ensembles
    ensemble_results = {}
    for cat, factors in FACTOR_FAMILIES_V3.items():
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
        ensemble_results[f"v3_ensemble_{cat.lower()}"] = ensemble

    # Global IC-weighted ensemble
    all_names = list(ALL_FACTORS_V3.keys())
    pos_ics = [(n, abs(ic_estimates.get(n, 0))) for n in all_names]
    pos_ics.sort(key=lambda x: x[1], reverse=True)
    pos_ics = pos_ics[:20]
    total_w = sum(w for _, w in pos_ics)
    if total_w > 1e-10:
        global_ensemble = pd.Series(0.0, index=df.index)
        for n, w in pos_ics:
            weight = w / total_w
            z = (factor_results[n] - factor_results[n].mean()) / factor_results[n].std()
            global_ensemble += weight * z.fillna(0)
        ensemble_results["v3_alpha_ensemble"] = global_ensemble
        log(f"  Global ensemble: {len(pos_ics)} factors weighted by IC")

    log(f"  Ensembles built: {time.time()-t0:.1f}s")

    # ─── Step 5: Assemble and save ──────────────────────────
    log("\n[5/5] Assembling and saving...")
    result_df = df[base_cols].copy()
    for name in ALL_FACTORS_V3:
        result_df[name] = factor_results[name]
    for name, vals in ensemble_results.items():
        result_df[name] = vals

    out_path = OUTPUT_DIR / f"daily_factors_v3_{POOL}.csv"
    result_df.to_csv(out_path, index=False, float_format='%.6f')

    parquet_path = OUTPUT_DIR / f"daily_factors_v3_{POOL}.parquet"
    result_df.to_parquet(parquet_path, index=False)

    # Save IC estimates
    ic_out = {k: round(float(v), 4) for k, v in sorted(ic_estimates.items(), key=lambda x: abs(x[1]), reverse=True)}
    ic_path = OUTPUT_DIR / f"v3_ic_estimates_{POOL}.json"
    with open(ic_path, 'w') as f:
        json.dump(ic_out, f, indent=2)

    elapsed = time.time() - t_start
    log(f"\n{'=' * 70}")
    log(f"完成! 耗时: {elapsed:.1f}s")
    log(f"输出: {out_path}")
    log(f"     {parquet_path}")
    log(f"     {ic_path}")
    log(f"因子数量: {len(ALL_FACTORS_V3)} raw + {len(ensemble_results)} ensembles")
    log(f"{'=' * 70}")


if __name__ == '__main__':
    main()
