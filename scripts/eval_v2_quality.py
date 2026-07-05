#!/usr/bin/env python3
"""
Focused evaluation for v2 cross-asset factors — compare with v1
"""
import sys, time, json, warnings
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, '/Users/yuping/Downloads/git/analysis_v2')
warnings.filterwarnings('ignore')

STOCK_DIR = Path('/Users/yuping/Downloads/git/qsearch/data/stocks')
FACTOR_CSV = Path('/Users/yuping/Downloads/git/qsearch/output/daily_factors_v2_csi500.csv')
REPORT_DIR = Path('/Users/yuping/Downloads/git/qsearch/output/evaluation_v2_report')
REPORT_DIR.mkdir(exist_ok=True)

log = print

def load_stock_pct_ts(symbol):
    parts = symbol.split('.')
    fp = STOCK_DIR / f'{parts[0]}_{parts[1]}.parquet'
    if not fp.exists():
        return None
    try:
        df = pd.read_parquet(fp, columns=['trade_date', 'stock_code', 'pct_change'])
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return symbol, df[['trade_date', 'pct_change']].sort_values('trade_date')
    except Exception as ex:
        return None

def compute_forward_returns(pct_panel, period=1):
    if period == 1:
        fwd = pct_panel.shift(-1)
    else:
        fwd = pct_panel.shift(-1).rolling(period, min_periods=period).sum().shift(-(period-1))
    return fwd.dropna(how='all')

def main():
    t_start = time.time()
    log("=" * 70)
    log("跨资产因子 v2 质量评估 — 对比 v1")
    log(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 70)

    # ─── 1. Load factor data ──────────────────────────────
    log("\n[1/5] 加载 v2 因子数据...")
    factor_df = pd.read_csv(FACTOR_CSV)
    factor_df['trade_date'] = pd.to_datetime(factor_df['trade_date'])
    
    # Separate raw factors from ensembles
    all_cols = [c for c in factor_df.columns if c not in ('trade_date', 'stock_code')]
    raw_cols = [c for c in all_cols if not c.startswith('v2_ensemble_') and c != 'v2_alpha_ensemble']
    ensemble_cols = [c for c in all_cols if c.startswith('v2_ensemble_') or c == 'v2_alpha_ensemble']
    
    n_stocks = factor_df['stock_code'].nunique()
    n_dates = factor_df['trade_date'].nunique()
    stocks = sorted(factor_df['stock_code'].unique())
    dates = sorted(factor_df['trade_date'].unique())
    log(f"  股票: {n_stocks}, 日期: {n_dates}, 因子: {len(raw_cols)}, 组合: {len(ensemble_cols)}")
    log(f"  日期范围: {dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}")

    # ─── 2. Load stock data ──────────────────────────────
    log("\n[2/5] 加载个股数据...")
    t0 = time.time()
    stock_data = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(load_stock_pct_ts, s): s for s in stocks}
        for f in as_completed(futs):
            r = f.result()
            if r is not None:
                stock_data[r[0]] = r[1]
    log(f"  已加载 {len(stock_data)}/{n_stocks} 只 ({time.time()-t0:.1f}s)")

    # ─── 3. Build panels ──────────────────────────────────
    log("\n[3/5] 构建面板...")
    factor_panels = {}
    for col in all_cols:
        panel = factor_df.pivot_table(index='trade_date', columns='stock_code', values=col, aggfunc='first')
        factor_panels[col] = panel.sort_index()

    # Build pct panel
    pct_panel = pd.concat(
        [sdf.set_index('trade_date')['pct_change'].rename(sym) for sym, sdf in sorted(stock_data.items())],
        axis=1
    ).sort_index()
    log(f"  收益面板: {pct_panel.shape[0]}d × {pct_panel.shape[1]} stocks")

    periods = [1, 5, 10, 20]
    returns_panels = {p: compute_forward_returns(pct_panel, p) for p in periods}

    # ─── 4. IC Analysis ──────────────────────────────────
    log("\n[4/5] IC 分析 (cross_sectional_ic)...")
    from analysis_v2.core.ic_core import cross_sectional_ic

    alld = sorted(set(factor_panels[raw_cols[0]].index) & set(returns_panels[1].index))
    alls = sorted(set(factor_panels[raw_cols[0]].columns) & set(returns_panels[1].columns))
    log(f"  Aligned: {len(alld)} dates × {len(alls)} stocks")

    t0 = time.time()
    ic_records = []
    for col in all_cols:
        fp = factor_panels[col].reindex(index=alld, columns=alls)
        ic_s = {}
        for p in periods:
            rp = returns_panels[p].reindex(index=alld, columns=alls)
            ic_series = cross_sectional_ic(fp, rp, method='rank', min_stocks=10)
            v = ic_series.dropna()
            if len(v) >= 20:
                ic_s[p] = v
        ic_records.append((col, ic_s))
    log(f"  IC 计算完成: {time.time()-t0:.1f}s")

    ic_results = []
    for col, ic_d in ic_records:
        row = {'factor': col, 'family': 'UNKNOWN'}
        for p in periods:
            v = ic_d.get(p)
            if v is not None and len(v) > 0:
                row[f'ic_{p}d'] = float(v.mean())
                row[f'ir_{p}d'] = float(v.mean() / v.std()) if v.std() > 1e-10 else 0.0
                row[f'pr_{p}d'] = float((v > 0).mean())
            else:
                row[f'ic_{p}d'] = np.nan
                row[f'ir_{p}d'] = np.nan
                row[f'pr_{p}d'] = np.nan
        row['ic_mean'] = row.get('ic_1d', np.nan)
        row['ic_ir'] = row.get('ir_1d', np.nan)
        ic_results.append(row)

    ic_df = pd.DataFrame(ic_results).set_index('factor')
    
    # Separate raw vs ensemble
    raw_ic = ic_df.loc[[c for c in raw_cols if c in ic_df.index]]
    ensemble_ic = ic_df.loc[[c for c in ensemble_cols if c in ic_df.index]]
    
    ranking = raw_ic.reindex(raw_ic['ic_ir'].abs().sort_values(ascending=False).index)

    # ─── Print Results ────────────────────────────────────
    log(f"\n{'='*70}")
    log("V2 因子 IC 排名 (按 |IR_1d|)")
    log(f"{'='*70}")
    log(f"  {'Factor':35s} {'IC_1d':>8s} {'IR_1d':>7s} {'PR_1d':>6s} {'IC_5d':>8s} {'IC_10d':>8s} {'IC_20d':>8s}")
    log(f"  {'─'*35} {'─'*8} {'─'*7} {'─'*6} {'─'*8} {'─'*8} {'─'*8}")
    for col, r in ranking.iterrows():
        log(f"  {col[:35]:35s} {r.get('ic_1d',0):>+8.4f} {r.get('ir_1d',0):>7.3f} "
            f"{r.get('pr_1d',0):>6.1%} {r.get('ic_5d',0):>+8.4f} {r.get('ic_10d',0):>+8.4f} {r.get('ic_20d',0):>+8.4f}")

    # Ensemble specific
    if len(ensemble_ic) > 0:
        log(f"\n{'='*70}")
        log("组合因子 (Ensemble) 表现")
        log(f"{'='*70}")
        log(f"  {'Factor':35s} {'IC_1d':>8s} {'IR_1d':>7s} {'PR_1d':>6s} {'IC_5d':>8s} {'IC_10d':>8s} {'IC_20d':>8s}")
        log(f"  {'─'*35} {'─'*8} {'─'*7} {'─'*6} {'─'*8} {'─'*8} {'─'*8}")
        for col, r in ensemble_ic.iterrows():
            log(f"  {col[:35]:35s} {r.get('ic_1d',0):>+8.4f} {r.get('ir_1d',0):>7.3f} "
                f"{r.get('pr_1d',0):>6.1%} {r.get('ic_5d',0):>+8.4f} {r.get('ic_10d',0):>+8.4f} {r.get('ic_20d',0):>+8.4f}")

    # ─── Family Summary ──────────────────────────────────
    families = {
        'CONTINUOUS_REGIME': [c for c in raw_cols if c.startswith('v2_regime_') and 'regime_' in c],
        'ENHANCED_SENSITIVITY': [c for c in raw_cols if c.startswith('v2_sens_') and 'n40' in c or 'n20' in c],
        'CHANGE_SENSITIVITY': [c for c in raw_cols if c.startswith('v2_sens_') and ('d20' in c or 'd10' in c)],
        'VOLATILITY_SENSITIVITY': [c for c in raw_cols if c.startswith('v2_vol_')],
        'SENSITIVITY_MOMENTUM': [c for c in raw_cols if c.startswith('v2_sens_') and 'mom' in c],
        'REGIME_CONSTRAINED': [c for c in raw_cols if c.startswith('v2_regcons_')],
        'ENHANCED_DEFENSIVE': [c for c in raw_cols if c.startswith('v2_def_')],
        'REGIME_WEIGHTED_V2': [c for c in raw_cols if c.startswith('v2_regw_')],
        'HYBRID_COMPOSITE': [c for c in raw_cols if c.startswith('v2_hybrid_')],
    }

    log(f"\n{'='*70}")
    log("各家族 IC/IR 汇总")
    log(f"{'='*70}")
    log(f"  {'Family':25s} {'Best Factor':30s} {'IC_1d':>8s} {'IR_1d':>7s}")
    log(f"  {'─'*25} {'─'*30} {'─'*8} {'─'*7}")
    for cat, names in families.items():
        best_ir = -999
        best_name = ''
        best_row = {}
        for name in names:
            if name in ic_df.index:
                ir = abs(ic_df.loc[name, 'ic_ir']) if not pd.isna(ic_df.loc[name, 'ic_ir']) else -999
                if ir > best_ir:
                    best_ir = ir
                    best_name = name
                    best_row = ic_df.loc[name]
        if best_name:
            log(f"  {cat:25s} {best_name[:30]:30s} {best_row.get('ic_1d',0):>+8.4f} {best_row.get('ir_1d',0):>7.3f}")

    # ─── Quality Summary ──────────────────────────────────
    log(f"\n{'='*70}")
    log("质量评级")
    log(f"{'='*70}")
    
    # Raw factor IC/IR distribution
    ir_vals = [r.get('ic_ir', 0) for r in ic_results if r['factor'] in raw_cols]
    n_strong = sum(1 for ir in ir_vals if abs(ir) > 0.30)
    n_med = sum(1 for ir in ir_vals if 0.20 < abs(ir) <= 0.30)
    n_weak = sum(1 for ir in ir_vals if 0.10 < abs(ir) <= 0.20)
    n_noise = sum(1 for ir in ir_vals if abs(ir) <= 0.10)
    log(f"\n  原始因子 IR 分布:")
    log(f"    |IR|>0.30 (A+) : {n_strong}")
    log(f"    0.20<|IR|≤0.30 (A) : {n_med}")
    log(f"    0.10<|IR|≤0.20 (B) : {n_weak}")
    log(f"    |IR|≤0.10 (噪声) : {n_noise}")

    # Best factors
    top5 = ranking.head(5)
    log(f"\n  Top 5 因子:")
    for col, r in top5.iterrows():
        ir = r.get('ir_1d', 0)
        grade = 'A+' if abs(ir) > 0.30 else ('A' if abs(ir) > 0.20 else ('B' if abs(ir) > 0.10 else 'C'))
        log(f"    {grade} {col[:35]:35s} IC={r.get('ic_1d',0):+.4f} IR={r.get('ir_1d',0):.3f} PR={r.get('pr_1d',0):.1%}")

    # Ensemble grades
    if len(ensemble_ic) > 0:
        log(f"\n  组合因子评级:")
        for col, r in ensemble_ic.iterrows():
            ir = r.get('ir_1d', 0)
            grade = 'A+' if abs(ir) > 0.30 else ('A' if abs(ir) > 0.20 else ('B' if abs(ir) > 0.10 else 'C'))
            log(f"    {grade} {col[:40]:40s} IC={r.get('ic_1d',0):+.4f} IR={r.get('ir_1d',0):.3f} PR={r.get('pr_1d',0):.1%}")

    # Cross-period consistency
    log(f"\n  跨周期一致性 (Top 10 因子):")
    for col, r in top10 if 'top10' in dir() else ranking.head(10).iterrows():
        ic1 = r.get('ic_1d', np.nan)
        ic5 = r.get('ic_5d', np.nan)
        ic20 = r.get('ic_20d', np.nan)
        consistent = (ic1 > 0 and ic5 > 0 and ic20 > 0) or (ic1 < 0 and ic5 < 0 and ic20 < 0)
        log(f"    {'✓' if consistent and not pd.isna(ic20) else '✗'} {col[:35]:35s} "
            f"1d={ic1:+.4f} 5d={ic5:+.4f} 20d={ic20:+.4f}")

    # ─── Save ──────────────────────────────────────────────
    ic_df.to_csv(REPORT_DIR / 'v2_ic_results.csv')
    summary = {
        'evaluation_time': datetime.now().isoformat(),
        'n_factors_raw': len(raw_cols),
        'n_factors_ensemble': len(ensemble_cols),
        'date_range': f"{dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}",
        'ir_distribution': {'strong_A+': n_strong, 'A': n_med, 'B': n_weak, 'noise': n_noise},
        'top5': [
            {'name': col, 'ic_1d': round(r.get('ic_1d', 0), 4),
             'ir_1d': round(r.get('ir_1d', 0), 3),
             'pr_1d': round(r.get('pr_1d', 0), 3)}
            for col, r in top5.iterrows()
        ],
    }
    with open(REPORT_DIR / 'v2_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log(f"\n{'='*70}")
    log(f"评估完成! 耗时: {time.time()-t_start:.1f}s")
    log(f"结果: {REPORT_DIR}")
    log(f"{'='*70}")

if __name__ == '__main__':
    main()
