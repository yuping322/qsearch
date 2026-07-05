#!/usr/bin/env python3
"""
Cross-Asset Factor Mining V8 — Target: A/A+ Quality

Design principles:
  1. CA-gated stock signals (sigmoid × proven alpha factors)
  2. Multi-CA consensus (if_basis + qvix + pcr combination gates)
  3. Regime-switching (where conditions to flip alpha styles)
  4. CA sensitivity (ts_corr between stock returns and CA data)
  5. Second-order CA (conviction-weighted sensitivity, sensitivity momentum)
  6. CA mega composites (weighted ensembles)

Output: output/daily_factors_v8_csi500.csv (5 years daily panel)
"""

import sys, time, warnings, os, gc
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings('ignore')

from qsearch.lib.expression import compute_factor_values
from qsearch.data.provider import DataProvider

POOL = "csi500"
START = "2021-01-04"
END = "2026-06-20"
REPO = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO / "output"
DATA_DIR = REPO / "data"

log = print


# ═══════════════════════════════════════════════════════════════════
# V8 Factor Definitions — 30 carefully designed factor expressions
# ═══════════════════════════════════════════════════════════════════

V8_FACTORS = [
    # ── Family 1: Pure Stock Baseline (4 factors) ──
    ("v8_mom20", "rank(ts_mean(returns,20))", "20日动量排序", "BASELINE"),
    ("v8_value", "rank(-pe_ttm)", "低估值排序", "BASELINE"),
    ("v8_lowvol", "rank(-ts_std(returns,20))", "低波动排序", "BASELINE"),
    ("v8_stock_composite", "(rank(ts_mean(returns,20))+rank(-pe_ttm)+rank(-ts_std(returns,20)))/3", "动量+价值+低波组合", "BASELINE"),

    # ── Family 2: CA-Gated Stock Alpha (5 factors) ──
    ("v8_basis_mom", "sigmoid(ts_zscore(-if_basis,20))*rank(ts_mean(returns,20))", "基差门控动量", "CA_GATED"),
    ("v8_basis_value", "sigmoid(ts_zscore(-if_basis,20))*rank(-pe_ttm)", "基差门控价值", "CA_GATED"),
    ("v8_basis_lowvol", "sigmoid(ts_zscore(-if_basis,20))*rank(-ts_std(returns,20))", "基差门控低波", "CA_GATED"),
    ("v8_basis_liquidity", "sigmoid(ts_zscore(-if_basis,20))*rank(adv20)", "基差门控流动性", "CA_GATED"),
    ("v8_basis_composite", "(sigmoid(ts_zscore(-if_basis,20))*rank(ts_mean(returns,20))+sigmoid(ts_zscore(-if_basis,20))*rank(-pe_ttm)+sigmoid(ts_zscore(-if_basis,20))*rank(-ts_std(returns,20)))/3", "基差门控三因子组合", "CA_GATED"),

    # ── Family 3: Multi-CA Gating (4 factors) ──
    ("v8_dual_ca_mom", "sigmoid(ts_zscore(-if_basis,20))*sigmoid(ts_zscore(-qvix_300,20))*rank(ts_mean(returns,20))", "双CA门控动量", "MULTI_CA"),
    ("v8_triple_ca_liq", "(sigmoid(ts_zscore(-if_basis,20))+sigmoid(ts_zscore(-qvix_300,20))+sigmoid(ts_zscore(-pcr_50etf,20)))/3*rank(adv20)", "三CA共识流动性", "MULTI_CA"),
    ("v8_dual_ca_value", "sigmoid(ts_zscore(-if_basis,20))*sigmoid(ts_zscore(-qvix_300,20))*rank(-pe_ttm)", "双CA门控价值", "MULTI_CA"),
    ("v8_ca_mom_ensemble", "(sigmoid(ts_zscore(-if_basis,20))*rank(ts_mean(returns,20))+sigmoid(ts_zscore(-qvix_300,20))*rank(ts_mean(returns,20)))/2", "CA等权动量集成", "MULTI_CA"),

    # ── Family 4: Regime-Switching (4 factors) ──
    ("v8_regime_mom_value", "where(ts_zscore(if_basis,20)>0, rank(ts_mean(returns,20)), rank(-pe_ttm))", "基差区制:正向→动量,负向→价值", "REGIME"),
    ("v8_regime_lowvol_mom", "where(ts_zscore(qvix_300,20)>0, rank(-ts_std(returns,20)), rank(ts_mean(returns,20)))", "隐波区制:高位→低波,低位→动量", "REGIME"),
    ("v8_regime_ideal", "where(ts_zscore(if_basis,20)>0 and ts_zscore(qvix_300,20)<0, rank(ts_mean(returns,20)), rank(-pe_ttm))", "理想区制:基差正+隐波低→动量,否则价值", "REGIME"),
    ("v8_regime_crisis", "where(ts_zscore(if_basis,20)<0 and ts_zscore(qvix_300,20)>0, rank(-ts_std(returns,20)), rank(ts_mean(returns,20)))", "危机区制:基差负+隐波高→低波,否则动量", "REGIME"),

    # ── Family 5: CA Sensitivity (ts_corr) (5 factors) ──
    ("v8_sens_basis_20", "rank(ts_corr(returns, if_basis, 20))", "股票-基差相关性", "CA_SENS"),
    ("v8_sens_qvix_20", "rank(ts_corr(returns, qvix_300, 20))", "股票-隐波相关性", "CA_SENS"),
    ("v8_sens_basis_delta", "rank(ts_corr(returns, ts_delta(if_basis, 5), 20))", "股票-基差变化相关性", "CA_SENS"),
    ("v8_sens_basis_indneu", "group_zscore(ts_corr(returns, if_basis, 40), industry)", "行业中性基差敏感性", "CA_SENS"),
    ("v8_sens_basis_longneg", "(-1)*rank(ts_corr(returns, if_basis, 60))", "长周期负基差相关性", "CA_SENS"),

    # ── Family 6: Second-Order CA (4 factors) ──
    ("v8_conviction_sens", "sigmoid(ts_zscore(-if_basis,20))*rank(ts_corr(returns, if_basis, 20))", "基差置信度×敏感性", "SECOND_ORDER"),
    ("v8_fear_qvix_sens", "ts_zscore(qvix_300,20)*rank(ts_corr(returns, qvix_300, 20))", "恐慌水平×隐波敏感性", "SECOND_ORDER"),
    ("v8_sens_momentum", "rank(ts_delta(ts_corr(returns, if_basis, 40), 20))", "基差敏感性动量", "SECOND_ORDER"),
    ("v8_sens_stability", "(-1)*rank(ts_std(ts_corr(returns, if_basis, 20), 60))", "基差敏感性稳定度", "SECOND_ORDER"),

    # ── Family 7: CA Mega Composites (4 factors) ──
    ("v8_sens_composite", "(rank(ts_corr(returns, if_basis, 20))+rank(ts_corr(returns, qvix_300, 20))+rank(-ts_corr(returns, ts_delta(if_basis, 5), 20)))/3", "CA敏感性等权组合", "MEGA_COMPOSITE"),
    ("v8_ca_multistyle", "(sigmoid(ts_zscore(-if_basis,20))*rank(ts_mean(returns,20))+sigmoid(ts_zscore(-qvix_300,20))*rank(-pe_ttm)+sigmoid(ts_zscore(-pcr_50etf,20))*rank(-ts_std(returns,20)))/3", "三CA门控多风格组合", "MEGA_COMPOSITE"),
    ("v8_sens_mom_combo", "(rank(ts_corr(returns, if_basis, 20))+rank(ts_corr(returns, qvix_300, 20))+rank(ts_mean(returns,20)))/3", "CA敏感性+动量组合", "MEGA_COMPOSITE"),
    ("v8_ca_vol_mom_val", "(sigmoid(ts_zscore(-if_basis,20))*rank(adv20)+sigmoid(ts_zscore(-if_basis,20))*rank(ts_mean(returns,20))+sigmoid(ts_zscore(-if_basis,20))*rank(-pe_ttm))/3", "基差门控量-动-价组合", "MEGA_COMPOSITE"),
]


def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load and merge all data sources needed for V8 factors."""
    dp = DataProvider(cache_dir=str(DATA_DIR))

    log("Loading price data...")
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    log(f"  Base price: {len(df):,} rows, {df['stock_code'].nunique()} stocks, "
        f"{df['trade_date'].nunique()} dates ({time.time()-t0:.1f}s)")

    # Merge daily_basic
    log("Merging daily_basic...")
    t0 = time.time()
    basic_df = _load_tushare_data("daily_basic", start_date, end_date)
    basic_cols = ['stock_code', 'trade_date', 'pe', 'pe_ttm', 'pb', 'ps_ttm',
                  'total_mv', 'circ_mv', 'turnover_rate_f', 'volume_ratio']
    have_basic = [c for c in basic_cols if c in basic_df.columns]
    df = df.merge(basic_df[have_basic], on=['stock_code', 'trade_date'], how='left')
    log(f"  Merged {len(have_basic)} cols ({time.time()-t0:.1f}s)")

    # Compute big_order_net_pct from moneyflow
    log("Merging moneyflow & computing big_order_net_pct...")
    t0 = time.time()
    flow_df = _load_tushare_data("moneyflow", start_date, end_date)
    if len(flow_df) > 0:
        flow_cols = ['stock_code', 'trade_date',
                     'buy_lg_amount', 'sell_lg_amount',
                     'buy_elg_vol', 'sell_elg_vol']
        have_flow = [c for c in flow_cols if c in flow_df.columns]
        if len(have_flow) >= 4:
            flow_subset = flow_df[have_flow].copy()
            big_net = (flow_subset['buy_lg_amount'].fillna(0) - flow_subset['sell_lg_amount'].fillna(0))
            if 'buy_elg_vol' in flow_subset and 'sell_elg_vol' in flow_subset:
                big_net += flow_subset['buy_elg_vol'].fillna(0) - flow_subset['sell_elg_vol'].fillna(0)
            flow_subset['big_order_net_pct'] = big_net / flow_subset['buy_lg_amount'].abs().clip(lower=1e6) * 100
            flow_subset['big_order_net_pct'] = flow_subset['big_order_net_pct'].clip(-100, 100)
            df = df.merge(flow_subset[['stock_code', 'trade_date', 'big_order_net_pct']],
                         on=['stock_code', 'trade_date'], how='left')
            log(f"  big_order_net_pct computed")
    log(f"  Moneyflow: {time.time()-t0:.1f}s")

    # Cross-asset data is auto-merged by DataProvider.load_price_data
    # But let's verify
    ca_check = [c for c in ['if_basis', 'qvix_300', 'pcr_50etf', 'hv_iv_spread']
                if c in df.columns]
    log(f"  Cross-asset cols: {ca_check}")

    # Sort for group operations
    df = df.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)

    # Forward 5d return (for evaluation)
    df['ret_5d'] = df.groupby('stock_code')['close'].pct_change(periods=-5).shift(-5)

    log(f"  Final: {df.shape[0]:,} rows, {len(df.columns)} columns")
    return df


def _load_tushare_data(api_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load tushare cache parquet files for a given API."""
    data_dir = DATA_DIR / "tushare" / api_name
    if not data_dir.exists():
        return pd.DataFrame()
    parts = []
    for fpath in sorted(data_dir.glob("*.parquet")):
        try:
            pdf = pd.read_parquet(fpath)
            if pdf.empty:
                continue
            if 'trade_date' in pdf.columns:
                pdf['trade_date'] = pd.to_datetime(pdf['trade_date'])
                if start_date:
                    pdf = pdf[pdf['trade_date'] >= pd.Timestamp(start_date)]
                if end_date:
                    pdf = pdf[pdf['trade_date'] <= pd.Timestamp(end_date)]
            if len(pdf) > 0:
                parts.append(pdf)
        except Exception:
            pass
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def compute_all_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all V8 factor values."""
    result = pd.DataFrame({
        'trade_date': df['trade_date'].dt.strftime('%Y-%m-%d'),
        'stock_code': df['stock_code'],
        'ret_5d': df['ret_5d'],
    })

    total = len(V8_FACTORS)
    success = 0
    meta_rows = []

    for idx, (name, expr, desc, family) in enumerate(V8_FACTORS):
        t0 = time.time()
        try:
            vals = compute_factor_values(expr, df)
            if vals is None or not isinstance(vals, pd.Series):
                log(f"  [{idx+1:2d}/{total}] {name:25s} ⚠️  no output")
                continue
            if vals.nunique() <= 1:
                log(f"  [{idx+1:2d}/{total}] {name:25s} ⚠️  constant")
                continue

            result[name] = vals.values
            dt = time.time() - t0
            cov = vals.notna().mean() * 100
            log(f"  [{idx+1:2d}/{total}] {name:25s} ✅  {dt:.1f}s  cov={cov:.0f}%")
            meta_rows.append({
                'name': name, 'expression': expr, 'family': family,
                'description': desc, 'compute_time_s': round(dt, 2),
                'coverage_pct': round(cov, 1),
            })
            success += 1
        except Exception as e:
            log(f"  [{idx+1:2d}/{total}] {name:25s} ❌  {e}")

    log(f"\n  Computed: {success}/{total} factors")
    return result, meta_rows


def save_results(result: pd.DataFrame, meta_rows: list):
    """Save V8 factor panel."""
    out_path = OUTPUT_DIR / 'daily_factors_v8_csi500.csv'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False, float_format='%.6f')
    size_mb = out_path.stat().st_size / 1024 / 1024
    log(f"\nSaved: {out_path} ({size_mb:.1f} MB)")
    log(f"  Shape: {result.shape[0]:,} rows × {result.shape[1]} columns")

    meta_path = OUTPUT_DIR / 'daily_factors_v8_meta.csv'
    pd.DataFrame(meta_rows).to_csv(meta_path, index=False)
    log(f"Meta:  {meta_path}")


def main():
    t_start = time.time()

    log("=" * 70)
    log("V8 Cross-Asset Factor Mining")
    log(f"  Pool: {POOL}")
    log(f"  Date: {START} ~ {END}")
    log(f"  Factors: {len(V8_FACTORS)}")
    log("=" * 70)

    # Load data
    df = load_data(POOL, START, END)
    if len(df) < 100:
        log("Insufficient data!")
        return

    # Compute all factors
    result, meta = compute_all_factors(df)

    # Save
    save_results(result, meta)

    # Quick stats for each factor
    print(f"\n  {'Name':28s} {'Mean':>8s} {'Std':>8s} {'P1':>8s} {'P99':>8s} {'Cov%':>6s}")
    print(f"  {'-'*28} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
    for name, _, _, _ in V8_FACTORS:
        if name in result.columns:
            s = result[name].dropna()
            if len(s) > 0:
                print(f"  {name:28s} {s.mean():>8.4f} {s.std():>8.4f} "
                      f"{s.quantile(0.01):>8.4f} {s.quantile(0.99):>8.4f} {s.notna().mean()*100:5.0f}%")

    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed:.0f}s")
    print(f"Output: {OUTPUT_DIR / 'daily_factors_v8_csi500.csv'}")


if __name__ == '__main__':
    main()
