#!/usr/bin/env python3
"""
Cross-Asset Factor Quality Evaluation
利用 analysis_v2 框架对 26 个跨资产因子进行多维度质量评估

Includes: IC/IR, 相关性分析(冗余度), 覆盖率, 分布特征, 年度稳定性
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
FACTOR_CSV = Path('/Users/yuping/Downloads/git/qsearch/output/daily_factors_cross_asset_csi500.csv')
REPORT_DIR = Path('/Users/yuping/Downloads/git/qsearch/output/evaluation_report')
REPORT_DIR.mkdir(exist_ok=True)

log = print


def load_stock_pct_ts(symbol):
    """Thread-safe stock loader"""
    parts = symbol.split('.')
    fp = STOCK_DIR / f'{parts[0]}_{parts[1]}.parquet'
    if not fp.exists():
        return None
    try:
        df = pd.read_parquet(fp, columns=['trade_date', 'stock_code', 'pct_change'])
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return symbol, df[['trade_date', 'pct_change']].sort_values('trade_date')
    except Exception as ex:
        log(f"  FAILED {symbol}: {ex}")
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
    log("跨资产因子数据质量评估报告")
    log(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 70)

    # ─── 1. Load factor data ──────────────────────────────
    log("\n[1/5] 加载因子数据...")
    factor_df = pd.read_csv(FACTOR_CSV)
    factor_df['trade_date'] = pd.to_datetime(factor_df['trade_date'])
    factor_cols = [c for c in factor_df.columns if c not in ('trade_date', 'stock_code')]
    n_stocks = factor_df['stock_code'].nunique()
    n_dates = factor_df['trade_date'].nunique()
    stocks = sorted(factor_df['stock_code'].unique())
    dates = sorted(factor_df['trade_date'].unique())
    log(f"  股票: {n_stocks}, 日期: {n_dates}, 因子: {len(factor_cols)}, "
        f"日期范围: {dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}")

    # ─── 2. Load stock price data ──────────────────────────
    log("\n[2/5] 加载股票日线数据...")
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
    log("\n[3/5] 构建因子面板和收益面板...")
    t0 = time.time()

    # Factor panels: one DataFrame per factor (date × symbol)
    factor_panels = {}
    for col in factor_cols:
        panel = factor_df.pivot_table(index='trade_date', columns='stock_code', values=col, aggfunc='first')
        factor_panels[col] = panel.sort_index()
    log(f"  构建 {len(factor_panels)} 个因子面板 ({time.time()-t0:.1f}s)")

    # Pct change panel
    t0 = time.time()
    pct_list = []
    for sym, sdf in sorted(stock_data.items()):
        sdf = sdf.set_index('trade_date')
        pct_list.append(sdf['pct_change'].rename(sym))
    pct_panel = pd.concat(pct_list, axis=1).sort_index()
    log(f"  收益面板: {pct_panel.shape[0]}d × {pct_panel.shape[1]} stocks ({time.time()-t0:.1f}s)")

    # Forward returns for each period
    t0 = time.time()
    periods = [1, 5, 10, 20]
    returns_panels = {p: compute_forward_returns(pct_panel, p) for p in periods}
    log(f"  多周期前移收益: {time.time()-t0:.1f}s")
    for k, v in returns_panels.items():
        log(f"    ret_{k:2d}d: {v.shape}")

    # ═══════════════════════════════════════════════════════
    # PART A: DATA QUALITY
    # ═══════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("A. 数据基础质量")
    log("=" * 70)

    log("\n  A1. 覆盖率与完整性:")
    quality_rows = []
    for col in factor_cols:
        panel = factor_panels[col]
        nn = panel.notna()
        total = panel.size
        non_null = nn.sum().sum()
        cov = non_null / total * 100
        dc = nn.sum(axis=1)
        vd = panel.index[nn.any(axis=1)]
        quality_rows.append({
            'factor': col, 'coverage_pct': cov,
            'avg_daily': dc.mean(), 'min_daily': dc.min(),
            'time_cov': len(vd) / len(panel),
            'first': vd[0].strftime('%Y-%m-%d') if len(vd) else '',
            'last': vd[-1].strftime('%Y-%m-%d') if len(vd) else '',
        })

    cov_df = pd.DataFrame(quality_rows).sort_values('coverage_pct', ascending=False)
    log(f"  {'Factor':35s} {'覆盖%':>7s} {'日均':>6s} {'时域':>7s}")
    log(f"  {'─'*35} {'─'*7} {'─'*6} {'─'*7}")
    for _, r in cov_df.iterrows():
        log(f"  {r['factor']:35s} {r['coverage_pct']:6.1f}% {r['avg_daily']:5.0f} {r['time_cov']:6.1%}")

    log("\n  A2. 因子分布统计:")
    dist_rows = []
    for col in factor_cols:
        vals = factor_panels[col].stack().dropna()
        if len(vals) == 0:
            continue
        dist_rows.append({
            'factor': col, 'n': len(vals), 'mean': float(vals.mean()),
            'std': float(vals.std()),
            'p5': float(vals.quantile(0.05)), 'p50': float(vals.quantile(0.50)),
            'p95': float(vals.quantile(0.95)),
            'skew': float(vals.skew()), 'kurt': float(vals.kurtosis()),
        })
    dist_df = pd.DataFrame(dist_rows).set_index('factor')
    log(f"  {'Factor':30s} {'mean':>8s} {'p5':>8s} {'p50':>8s} {'p95':>8s} {'skew':>7s}")
    log(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*7}")
    for _, r in dist_df.iterrows():
        log(f"  {r.name[:30]:30s} {r['mean']:>8.4f} {r['p5']:>8.4f} {r['p50']:>8.4f} {r['p95']:>8.4f} {r['skew']:>7.3f}")

    # ═══════════════════════════════════════════════════════
    # PART B: IC ANALYSIS (using analysis_v2)
    # ═══════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("B. IC分析 (cross_sectional_ic)")
    log("=" * 70)

    from analysis_v2.core.ic_core import cross_sectional_ic

    # Common alignment: use set operations to get intersection
    all_dates_set = set(factor_panels[factor_cols[0]].index) & set(returns_panels[1].index)
    all_stocks_set = set(factor_panels[factor_cols[0]].columns) & set(returns_panels[1].columns)
    alld = sorted(all_dates_set)
    alls = sorted(all_stocks_set)
    log(f"  Aligned: {len(alld)} dates × {len(alls)} stocks")

    # IC computation
    log("\n  计算 IC 序列...")
    t0 = time.time()
    ic_records = []
    for col in factor_cols:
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
        row = {'factor': col}
        for p in periods:
            v = ic_d.get(p)
            if v is not None and len(v) > 0:
                row[f'ic_{p}d'] = float(v.mean())
                row[f'ir_{p}d'] = float(v.mean() / v.std()) if v.std() > 1e-10 else 0.0
                row[f'pr_{p}d'] = float((v > 0).mean())
                row[f't_{p}d'] = float(np.sqrt(len(v)) * v.mean() / v.std()) if v.std() > 1e-10 else 0.0
            else:
                row[f'ic_{p}d'] = np.nan
                row[f'ir_{p}d'] = np.nan
                row[f'pr_{p}d'] = np.nan
                row[f't_{p}d'] = np.nan
        row['ic_mean'] = row.get('ic_1d', np.nan)
        row['ic_ir'] = row.get('ir_1d', np.nan)
        row['ic_pr'] = row.get('pr_1d', np.nan)
        ic_results.append(row)

    ic_df = pd.DataFrame(ic_results).set_index('factor')
    ranking = ic_df.reindex(ic_df['ic_ir'].abs().sort_values(ascending=False).index)

    log(f"\n  IC排名 (按 |IR_1d| 降序):")
    log(f"  {'Factor':30s} {'IC_1d':>8s} {'IR_1d':>7s} {'PR_1d':>6s} {'t_1d':>7s} "
        f"{'IC_5d':>8s} {'IC_10d':>8s} {'IC_20d':>8s}")
    log(f"  {'─'*30} {'─'*8} {'─'*7} {'─'*6} {'─'*7} {'─'*8} {'─'*8} {'─'*8}")
    for col, r in ranking.iterrows():
        log(f"  {col[:30]:30s} {r.get('ic_1d',0):>+8.4f} {r.get('ir_1d',0):>7.3f} "
            f"{r.get('pr_1d',0):>6.1%} {r.get('t_1d',0):>7.2f} "
            f"{r.get('ic_5d',0):>+8.4f} {r.get('ic_10d',0):>+8.4f} {r.get('ic_20d',0):>+8.4f}")

    # ═══════════════════════════════════════════════════════
    # PART C: FACTOR CORRELATION (冗余度)
    # ═══════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("C. 因子相关性分析 (冗余度)")
    log("=" * 70)

    t0 = time.time()
    # Find common stocks across all factor panels
    stock_sets = [set(fp.columns) for fp in factor_panels.values()]
    all_stocks2 = sorted(set.intersection(*stock_sets)) if stock_sets else []
    log(f"  Common stocks: {len(all_stocks2)}")

    corr_matrix = pd.DataFrame(index=factor_cols, columns=factor_cols, dtype=float)
    pairs = []
    for i, f1 in enumerate(factor_cols):
        corr_matrix.loc[f1, f1] = 1.0
        p1 = factor_panels[f1].reindex(columns=all_stocks2).stack().dropna()
        for f2 in factor_cols[i + 1:]:
            p2 = factor_panels[f2].reindex(columns=all_stocks2).stack().dropna()
            ci = p1.index.intersection(p2.index)
            if len(ci) > 100:
                c = float(p1.loc[ci].corr(p2.loc[ci]))
            else:
                c = np.nan
            corr_matrix.loc[f1, f2] = c
            corr_matrix.loc[f2, f1] = c
            pairs.append({'f1': f1, 'f2': f2, 'r': c})
    log(f"  相关性矩阵: {time.time()-t0:.1f}s")

    pairs_df = pd.DataFrame(pairs)
    pairs_df['abs_r'] = pairs_df['r'].abs()
    high = pairs_df[pairs_df['abs_r'] > 0.85].sort_values('abs_r', ascending=False)

    log(f"\n  高相关对 (|r| > 0.85): {len(high)} 对")
    if len(high) > 0:
        for _, r in high.iterrows():
            log(f"    {r['f1'][:28]:28s} × {r['f2'][:28]:28s}  r={r['r']:+.4f}")

    # Effective independent signals
    eigvals = np.linalg.eigvalsh(corr_matrix.fillna(0).values)
    enb = (eigvals.sum())**2 / (eigvals**2).sum() if (eigvals**2).sum() > 0 else 0
    log(f"\n  有效独立信号数 (ENB): {enb:.1f} / {len(factor_cols)}")

    # ═══════════════════════════════════════════════════════
    # PART D: ANNUAL STABILITY
    # ═══════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("D. IC年度稳定性")
    log("=" * 70)

    # Get IC series for 1d
    ic_by_col = {}
    for col, ic_d in ic_records:
        if 1 in ic_d:
            ic_by_col[col] = ic_d[1]

    years = sorted(set(d.year for d in alld))
    annual_ic = {}
    for col, ic_s in ic_by_col.items():
        ay = {}
        for yr in years:
            mask = ic_s.index.year == yr
            vals = ic_s[mask].dropna()
            if len(vals) > 20:
                ay[yr] = float(vals.mean())
        annual_ic[col] = ay

    log(f"\n  Top 10 factors annual IC:")
    top10 = ranking.head(10).index.tolist()
    header = f"  {'Factor':28s}"
    for yr in years:
        header += f" {yr:>8d}"
    log(header)
    log(f"  {'─'*28}{'─'*9*len(years)}")
    for col in top10:
        line = f"  {col[:28]:28s}"
        for yr in years:
            val = annual_ic.get(col, {}).get(yr)
            line += f" {val:>+8.4f}" if val is not None else f" {'N/A':>8s}"
        log(line)

    # ═══════════════════════════════════════════════════════
    # PART E: SUMMARY
    # ═══════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("E. 综合评价")
    log("=" * 70)

    ir_vals = [r.get('ic_ir', 0) for r in ic_results]
    n_strong = sum(1 for ir in ir_vals if abs(ir) > 0.20)
    n_medium = sum(1 for ir in ir_vals if 0.15 < abs(ir) <= 0.20)
    n_weak = sum(1 for ir in ir_vals if abs(ir) <= 0.15)
    log(f"\n  IC质量分布 (|IR|): 强(>0.20): {n_strong}  中(0.15~0.20): {n_medium}  弱(<0.15): {n_weak}")

    log(f"\n  推荐因子 (Top 5):")
    top = ranking.head(5)
    for col, r in top.iterrows():
        log(f"    {col[:30]:30s} IC_1d={r.get('ic_1d',0):+.4f} IR={r.get('ir_1d',0):.3f} "
            f"PR={r.get('pr_1d',0):.1%} IC_20d={r.get('ic_20d',0):+.4f}")

    # Issues
    log(f"\n  主要问题:")
    high_redun = [r for _, r in pairs_df.iterrows() if r['abs_r'] > 0.95]
    if high_redun:
        log(f"    ⚠ {len(high_redun)} 对因子相关性 > 0.95 (基本可替换)")
    for col in factor_cols:
        row = {r['factor']: r for r in ic_results}.get(col, {})
        ir = row.get('ic_ir', 0)
        if abs(ir) < 0.10 and col not in [r['factor'] for r in ic_results if r['factor'] == col]:
            pass
    for _, r in cov_df.iterrows():
        if r['coverage_pct'] < 90:
            log(f"    ⚠ {r['factor']}: 覆盖率仅 {r['coverage_pct']:.1f}%")

    # Category summary
    categories = {
        'MARKET_REGIME': ['ca_basis_trend', 'ca_qvix_trend', 'ca_hviv_trend', 'ca_pcr_trend', 'ca_comb_regime'],
        'SENSITIVITY': ['ca_basis_sens_40', 'ca_basis_sens_20', 'ca_qvix_sens_20', 'ca_qvix_delta_sens', 'ca_hviv_sens_20', 'ca_icbasis_sens_40', 'ca_basis_cov_40'],
        'DEFENSIVE': ['ca_def_basis', 'ca_def_qvix', 'ca_def_hviv', 'ca_def_comb'],
        'REGIME_WEIGHTED': ['ca_reg_basis_amt', 'ca_reg_qvix_stdvol', 'ca_reg_hviv_amt', 'ca_reg_pcr_stdvol'],
        'COMPOSITE': ['ca_sens_composite', 'ca_risk_combined', 'ca_mom_basis', 'ca_dual_signal', 'ca_basis_pcr', 'ca_composite_alpha'],
    }
    log(f"\n  各家族IC表现:")
    log(f"  {'Category':20s} {'Best Factor':30s} {'IC_1d':>8s} {'IR_1d':>7s}")
    log(f"  {'─'*20} {'─'*30} {'─'*8} {'─'*7}")
    for cat, names in categories.items():
        best_ic = -999
        best_name = ''
        best_row = {}
        for name in names:
            for r in ic_results:
                if r['factor'] == name:
                    ic_val = r.get('ic_ir', -999) if r.get('ic_1d') else -999
                    if ic_val > best_ic:
                        best_ic = ic_val
                        best_name = name
                        best_row = r
                    break
        log(f"  {cat:20s} {best_name[:30]:30s} {best_row.get('ic_1d',0):>+8.4f} {best_row.get('ir_1d',0):>7.3f}")

    # ─── Save results ──────────────────────────────────────
    log(f"\n  保存结果到: {REPORT_DIR}")
    ic_df.to_csv(REPORT_DIR / 'cross_asset_ic_results.csv')
    cov_df.set_index('factor').to_csv(REPORT_DIR / 'cross_asset_coverage.csv')
    dist_df.to_csv(REPORT_DIR / 'cross_asset_distribution.csv')
    corr_matrix.to_csv(REPORT_DIR / 'cross_asset_correlation_matrix.csv')
    high.to_csv(REPORT_DIR / 'cross_asset_high_corr_pairs.csv', index=False)

    summary = {
        'evaluation_time': datetime.now().isoformat(),
        'n_factors': len(factor_cols),
        'n_stocks': n_stocks,
        'n_dates': n_dates,
        'date_range': f"{dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}",
        'en_bets': round(enb, 1),
        'n_high_corr_pairs': len(high),
        'ir_strong': n_strong,
        'ir_medium': n_medium,
        'ir_weak': n_weak,
        'top5': [
            {'name': col, 'ic_1d': round(r.get('ic_1d', 0), 4),
             'ic_20d': round(r.get('ic_20d', 0), 4),
             'ir_1d': round(r.get('ir_1d', 0), 3)}
            for col, r in top.iterrows()
        ],
    }
    with open(REPORT_DIR / 'cross_asset_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t_start
    log(f"\n{'=' * 70}")
    log(f"评估完成! 总耗时: {elapsed:.1f}s")
    log(f"结果保存在: {REPORT_DIR}")
    log(f"{'=' * 70}")

    # Print files
    log("\n文件列表:")
    for f in sorted(REPORT_DIR.iterdir()):
        if f.name.startswith('cross_asset'):
            log(f"  {f.name}")


if __name__ == '__main__':
    main()
