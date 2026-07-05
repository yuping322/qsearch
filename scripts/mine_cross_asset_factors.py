#!/usr/bin/env python3
"""
Cross-Asset Factor Mining — 生成天级别跨资产因子数据

挖掘方向:
  A. 市场制度因子 (β-timing): 基差/QVIX/PCR趋势信号
  B. 股票敏感性因子: 个股对衍生品变化的敏感度
  C. 防御型交互因子: 低波动 × 衍生品信号
  D. 制度加权因子: 衍生品制度 × 个股特征
  E. 复合因子: 上述的合成信号

Output: output/daily_factors_cross_asset_csi500.csv
"""

import sys, time, warnings, os
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings('ignore')

from qsearch.lib.expression import compute_factor_values

# ── Config ──────────────────────────────────────────────────────
POOL = "csi500"
START = "2021-01-04"
END = "2026-06-18"
REPO = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO / "output"
DATA_DIR = REPO / "data"
CROSS_ASSET_PATH = DATA_DIR / "cross_asset" / "cross_asset.parquet"
UNIVERSE_FILE = DATA_DIR / "universe" / f"{POOL}_2026-06.txt"

log = print


# ═══════════════════════════════════════════════════════════════════
# A. 市场制度因子 (β-timing, 全市场统一值)
# ═══════════════════════════════════════════════════════════════════
MARKET_REGIME_EXPRESSIONS = {
    # 基差趋势: 基差高 → 市场过热 → 看空
    "ca_basis_trend": "0 - sign(if_basis - ts_mean(if_basis, 60))",
    # QVIX趋势: 隐波上升 → 风险上升 → 看空
    "ca_qvix_trend": "sign(qvix_300 - ts_mean(qvix_300, 60))",
    # HV-IV spread趋势: spread扩大 → 风险溢价上升 → 看空  
    "ca_hviv_trend": "sign(hv_iv_spread - ts_mean(hv_iv_spread, 60))",
    # PCR趋势: 认沽比上升 → 避险情绪 → 看空 (仅50ETF)
    "ca_pcr_trend": "sign(pcr_50etf - ts_mean(pcr_50etf, 60))",
    # 综合制度分数
    "ca_comb_regime": "ts_zscore(0 - sign(if_basis - ts_mean(if_basis, 60)) + sign(qvix_300 - ts_mean(qvix_300, 60)) + sign(hv_iv_spread - ts_mean(hv_iv_spread, 60)), 20)",
}

# ═══════════════════════════════════════════════════════════════════
# B. 股票敏感性因子 (Cross-sectional, 需要个股收益率)
# ═══════════════════════════════════════════════════════════════════
SENSITIVITY_EXPRESSIONS = {
    # 个股收益率 vs IF基差的40日滚动相关性
    "ca_basis_sens_40": "ts_corr(returns, if_basis, 40)",
    # 个股收益率 vs IF基差的20日滚动相关性
    "ca_basis_sens_20": "ts_corr(returns, if_basis, 20)",
    # 个股收益率 vs QVIX(300ETF隐波)的20日相关性
    "ca_qvix_sens_20": "ts_corr(returns, qvix_300, 20)",
    # 个股收益率 vs QVIX一阶差分的20日相关性 (对隐波变化的敏感度)
    "ca_qvix_delta_sens": "ts_corr(returns, ts_delta(qvix_300, 1), 20)",
    # 个股收益率 vs HV-IV spread的20日相关性
    "ca_hviv_sens_20": "ts_corr(returns, hv_iv_spread, 20)",
    # 个股收益率 vs IC基差 (中证500对应期货)的40日相关性
    "ca_icbasis_sens_40": "ts_corr(returns, if_basis_csi500, 40)",
    # 个股收益率 vs IF基差的40日滚动协方差
    "ca_basis_cov_40": "ts_cov(returns, if_basis, 40)",
}

# ═══════════════════════════════════════════════════════════════════
# C. 防御型交互因子 (Low Vol × Derivative Signal)
# ═══════════════════════════════════════════════════════════════════
DEFENSIVE_EXPRESSIONS = {
    # 低波动 × 基差敏感性: 防御型股票在基差变化时的表现
    "ca_def_basis": "rank(0 - ts_std(returns, 20)) * ts_corr(returns, if_basis, 40)",
    # 低波动 × QVIX敏感性
    "ca_def_qvix": "rank(0 - ts_std(returns, 20)) * ts_corr(returns, qvix_300, 20)",
    # 低波动 × HV-IV spread敏感性
    "ca_def_hviv": "rank(0 - ts_std(returns, 20)) * ts_corr(returns, hv_iv_spread, 20)",
    # 低波动 × IF基差 × IC基差组合
    "ca_def_comb": "ts_zscore(rank(0 - ts_std(returns, 20)) * ts_corr(returns, if_basis, 40), 30) + ts_zscore(rank(0 - ts_std(returns, 20)) * ts_corr(returns, qvix_300, 20), 30)",
}

# ═══════════════════════════════════════════════════════════════════
# D. 制度加权因子 (Regime × Characteristic)
# ═══════════════════════════════════════════════════════════════════
REGIME_EXPRESSIONS = {
    # 基差为正 → 看涨制度 → 买入活跃股
    "ca_reg_basis_amt": "where(if_basis > 0, rank(amount), 0 - rank(amount))",
    # 隐波高 → 避险模式 → 买入低波动股
    "ca_reg_qvix_stdvol": "where(qvix_300 > ts_mean(qvix_300, 20), rank(0 - ts_std(returns, 20)), 0 - rank(0 - ts_std(returns, 20)))",
    # HV-IV spread为正 → 市场平静 → 买入活跃股
    "ca_reg_hviv_amt": "where(hv_iv_spread > 0, rank(amount), 0 - rank(amount))",
    # PCR趋势: 看空 → 买入低波动 (防御)
    "ca_reg_pcr_stdvol": "where(pcr_50etf > ts_mean(pcr_50etf, 20), rank(0 - ts_std(returns, 20)), 0 - rank(0 - ts_std(returns, 20)))",
}

# ═══════════════════════════════════════════════════════════════════
# E. 复合因子
# ═══════════════════════════════════════════════════════════════════
COMPOSITE_EXPRESSIONS = {
    # 综合敏感性: 基差敏感度 + QVIX变化敏感度
    "ca_sens_composite": "ts_zscore(ts_corr(returns, if_basis, 40), 30) + ts_zscore(ts_corr(returns, ts_delta(qvix_300, 1), 20), 30)",
    # 综合风险: QVIX zscore + HV-IV zscore
    "ca_risk_combined": "ts_zscore(qvix_300, 60) + ts_zscore(hv_iv_spread, 60)",
    # 动量 × 基差制度: 动量股在基差为正时加强
    "ca_mom_basis": "rank(ts_delta(close, 5)) * sign(if_basis - ts_mean(if_basis, 60))",
    # 双衍生品信号变化: IF基差方向 × QVIX变化方向
    "ca_dual_signal": "sign(if_basis) * sign(ts_delta(qvix_300, 1))",
    # 基差 × PCR 联合信号
    "ca_basis_pcr": "sign(if_basis - ts_mean(if_basis, 60)) * sign(pcr_50etf - ts_mean(pcr_50etf, 60))",
    # 复合Alpha: 防御型基差 + 制度活跃 + QVIX敏感
    "ca_composite_alpha": "ts_zscore(rank(0 - ts_std(returns, 20)) * ts_corr(returns, if_basis, 40), 30) + ts_zscore(where(if_basis > 0, rank(amount), 0 - rank(amount)), 30) + ts_zscore(ts_corr(returns, qvix_300, 20), 30)",
}

ALL_EXPRESSIONS = {}
ALL_EXPRESSIONS.update(MARKET_REGIME_EXPRESSIONS)
ALL_EXPRESSIONS.update(SENSITIVITY_EXPRESSIONS)
ALL_EXPRESSIONS.update(DEFENSIVE_EXPRESSIONS)
ALL_EXPRESSIONS.update(REGIME_EXPRESSIONS)
ALL_EXPRESSIONS.update(COMPOSITE_EXPRESSIONS)

FACTOR_CATEGORIES = {
    "MARKET_REGIME": list(MARKET_REGIME_EXPRESSIONS.keys()),
    "SENSITIVITY": list(SENSITIVITY_EXPRESSIONS.keys()),
    "DEFENSIVE": list(DEFENSIVE_EXPRESSIONS.keys()),
    "REGIME_WEIGHTED": list(REGIME_EXPRESSIONS.keys()),
    "COMPOSITE": list(COMPOSITE_EXPRESSIONS.keys()),
}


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


def load_stock_data(stock_codes):
    """Load stock data for universe, merge with cross-asset data"""
    ca = load_cross_asset()
    ca_cols = ['trade_date', 'if_basis', 'if_basis_csi500', 'if_basis_csi1000', 'ih_basis',
               'qvix_300', 'qvix_500', 'qvix_50',
               'hv_iv_spread', 'pcr_50etf', 'pcr_300etf', 'pcr_500etf']
    ca = ca[ca_cols]
    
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
            sdf = sdf.merge(ca, on='trade_date', how='left')
            all_parts.append(sdf)
        except Exception as e:
            log(f"  FAIL {code}: {e}")
        
        if (i+1) % 100 == 0:
            log(f"  Loaded {i+1}/{len(stock_codes)} stocks ({time.time()-t0:.1f}s)")
    
    if not all_parts:
        raise RuntimeError("No stock data loaded!")
    
    result = pd.concat(all_parts, ignore_index=True)
    result = result.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    log(f"  Total: {len(result)} rows, {result['stock_code'].nunique()} stocks, {result['trade_date'].nunique()} dates")
    return result


def compute_factor_column(df, name, expr):
    """Compute a single factor expression and return as Series"""
    try:
        vals = compute_factor_values(expr, df)
        if vals is not None:
            return vals
        return pd.Series(np.nan, index=df.index)
    except Exception as e:
        log(f"  FAIL {name}: {e}")
        return pd.Series(np.nan, index=df.index)


def main():
    t_start = time.time()
    log("=" * 70)
    log("跨资产因子挖掘 — Cross-Asset Factor Mining")
    log(f"Pool: {POOL.upper()}, Range: {START} ~ {END}")
    log("=" * 70)
    
    # ─── Step 1: Load universe ──────────────────────────────
    log("\n[1/4] Loading universe...")
    stock_codes = load_universe(UNIVERSE_FILE)
    
    # ─── Step 2: Load data ──────────────────────────────────
    log("\n[2/4] Loading stock data + cross-asset data...")
    df = load_stock_data(stock_codes)
    
    # ─── Step 3: Compute factors ────────────────────────────
    log(f"\n[3/4] Computing {len(ALL_EXPRESSIONS)} factor expressions...")
    factor_results = {}
    
    # Always include base columns
    base_cols = ['trade_date', 'stock_code']
    
    for i, (name, expr) in enumerate(ALL_EXPRESSIONS.items()):
        t0 = time.time()
        log(f"  [{i+1}/{len(ALL_EXPRESSIONS)}] {name}: {expr[:60]}...")
        factor_results[name] = compute_factor_column(df, name, expr)
        log(f"    → {time.time()-t0:.1f}s, non-null={factor_results[name].notna().sum()}")
    
    # ─── Step 4: Assemble and save ──────────────────────────
    log("\n[4/4] Assembling and saving...")
    result_df = df[base_cols].copy()
    for name in ALL_EXPRESSIONS:
        result_df[name] = factor_results[name]
    
    out_path = OUTPUT_DIR / f"daily_factors_cross_asset_{POOL}.csv"
    result_df.to_csv(out_path, index=False, float_format='%.6f')
    
    # Also save as parquet for faster loading
    parquet_path = OUTPUT_DIR / f"daily_factors_cross_asset_{POOL}.parquet"
    result_df.to_parquet(parquet_path, index=False)
    
    # Summary
    elapsed = time.time() - t_start
    log(f"\n{'=' * 70}")
    log(f"完成! 耗时: {elapsed:.1f}s")
    log(f"  CSV: {out_path}")
    log(f"  Parquet: {parquet_path}")
    log(f"  Shape: {result_df.shape}")
    log(f"  Stocks: {result_df['stock_code'].nunique()}")
    log(f"  Dates: {result_df['trade_date'].nunique()}")
    log(f"  Date range: {result_df['trade_date'].min()} ~ {result_df['trade_date'].max()}")
    log(f"  Factors: {len(ALL_EXPRESSIONS)}")
    
    # Per-category summary
    log(f"\n因子分布:")
    for cat, names in FACTOR_CATEGORIES.items():
        exists = [n for n in names if n in result_df.columns]
        coverage = sum(1 for n in exists if result_df[n].notna().sum() > 0)
        log(f"  {cat:20s}: {coverage}/{len(names)} factors computed")
    
    # Factor summary stats
    log(f"\n因子空值率:")
    for name in ALL_EXPRESSIONS:
        nn = result_df[name].notna().sum()
        total = len(result_df)
        pct = nn / total * 100
        log(f"  {name:30s}: {nn:>8,}/{total:<8,} ({pct:5.1f}%)")


if __name__ == '__main__':
    main()
