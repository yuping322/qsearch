#!/usr/bin/env python3
"""v3 cross-asset factor evaluation using analysis_v2 cross_sectional_ic"""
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
FACTOR_CSV = Path('/Users/yuping/Downloads/git/qsearch/output/daily_factors_v3_csi500.csv')
REPORT_DIR = Path('/Users/yuping/Downloads/git/qsearch/output/evaluation_v3_report')
REPORT_DIR.mkdir(exist_ok=True)
log = print

GRADE_A = 0.30; GRADE_B = 0.15; GRADE_C = 0.10; GRADE_A_IC = 0.05

def load_stock_pct_ts(symbol):
    parts = symbol.split('.')
    fp = STOCK_DIR / f'{parts[0]}_{parts[1]}.parquet'
    if not fp.exists(): return None
    try:
        df = pd.read_parquet(fp, columns=['trade_date','stock_code','pct_change'])
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return symbol, df[['trade_date','pct_change']].sort_values('trade_date')
    except: return None

def compute_forward_returns(pct_panel, period=1):
    if period == 1: fwd = pct_panel.shift(-1)
    else: fwd = pct_panel.shift(-1).rolling(period, min_periods=period).sum().shift(-(period-1))
    return fwd.dropna(how='all')

def assign_grade(ir, ic):
    if ir >= GRADE_A and ic >= GRADE_A_IC: return 'A'
    elif ir >= GRADE_B: return 'B'
    elif ir >= GRADE_C: return 'C'
    return 'D'

def main():
    t_start = time.time()
    log("="*70)
    log("Cross-asset Factor v3 Quality Evaluation")
    log(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("="*70)

    log("\n[1/5] Loading v3 factor data...")
    factor_df = pd.read_csv(FACTOR_CSV)
    factor_df['trade_date'] = pd.to_datetime(factor_df['trade_date'])
    all_cols = [c for c in factor_df.columns if c not in ('trade_date','stock_code')]
    raw_cols = [c for c in all_cols if not c.startswith('v3_ensemble_') and c != 'v3_alpha_ensemble']
    ensemble_cols = [c for c in all_cols if c.startswith('v3_ensemble_') or c == 'v3_alpha_ensemble']
    stocks = sorted(factor_df['stock_code'].unique())
    dates = sorted(factor_df['trade_date'].unique())
    log(f"  Stocks: {len(stocks)}, Dates: {len(dates)}, Raw: {len(raw_cols)}, Ensembles: {len(ensemble_cols)}")
    log(f"  Range: {dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}")

    log("\n[2/5] Loading stock return data...")
    t0 = time.time()
    stock_data = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(load_stock_pct_ts, s): s for s in stocks}
        for f in as_completed(futs):
            r = f.result()
            if r is not None: stock_data[r[0]] = r[1]
    log(f"  Loaded {len(stock_data)} stocks ({time.time()-t0:.1f}s)")

    log("\n[3/5] Building panels...")
    factor_panels = {}
    for col in all_cols:
        panel = factor_df.pivot_table(index='trade_date', columns='stock_code', values=col, aggfunc='first')
        factor_panels[col] = panel.sort_index()

    pct_panel = pd.concat(
        [sdf.set_index('trade_date')['pct_change'].rename(sym) for sym, sdf in sorted(stock_data.items())],
        axis=1).sort_index()

    periods = [1, 5, 10, 20]
    returns_panels = {p: compute_forward_returns(pct_panel, p) for p in periods}

    log("\n[4/5] IC Analysis (cross_sectional_ic)...")
    from analysis_v2.core.ic_core import cross_sectional_ic

    alld = sorted(set(factor_panels[raw_cols[0]].index) & set(returns_panels[1].index))
    alls = sorted(set(factor_panels[raw_cols[0]].columns) & set(returns_panels[1].columns))
    log(f"  Aligned: {len(alld)} dates x {len(alls)} stocks")

    t0 = time.time()
    ic_records = []
    for col in all_cols:
        fp = factor_panels[col].reindex(index=alld, columns=alls)
        ic_s = {}
        for p in periods:
            rp = returns_panels[p].reindex(index=alld, columns=alls)
            try:
                ic_series = cross_sectional_ic(fp, rp, method='rank', min_stocks=10)
                v = ic_series.dropna()
                if len(v) >= 20: ic_s[p] = v
            except: pass
        ic_records.append((col, ic_s))
    log(f"  IC computed ({time.time()-t0:.1f}s)")

    ic_results = []
    for col, ic_d in ic_records:
        row = {'factor': col}
        for p in periods:
            v = ic_d.get(p)
            if v is not None and len(v) > 0:
                row[f'ic_{p}d'] = float(v.mean())
                row[f'ir_{p}d'] = float(v.mean()/v.std()) if v.std()>1e-10 else 0.0
                row[f'pr_{p}d'] = float((v>0).mean())
            else:
                row[f'ic_{p}d'] = np.nan; row[f'ir_{p}d'] = np.nan; row[f'pr_{p}d'] = np.nan
        row['ic_ir'] = row.get('ir_1d', np.nan)
        ic_results.append(row)

    ic_df = pd.DataFrame(ic_results).set_index('factor')
    ranking = ic_df.reindex(ic_df['ic_ir'].abs().sort_values(ascending=False).index)

    print("\n  IC Ranking (sorted by |IR_1d|):")
    print(f"  {'Factor':30s} {'IC_1d':>8s} {'IR_1d':>7s} {'PR_1d':>6s} {'Grade':>5s}")
    print(f"  {'-'*30} {'-'*8} {'-'*7} {'-'*6} {'-'*5}")

    grades = {}
    for col, r in ranking.iterrows():
        ic_val = r.get('ic_1d', 0)
        ir_val = r.get('ir_1d', 0)
        grade = assign_grade(abs(ir_val), abs(ic_val))
        grades[col] = grade
        print(f"  {col[:30]:30s} {ic_val:>+8.4f} {ir_val:>7.3f} {r.get('pr_1d',0):>6.1%} {grade:>5s}")

    print(f"\n  Grade Distribution:")
    gc = {'A':0,'B':0,'C':0,'D':0}
    for g in grades.values(): gc[g] += 1
    print(f"    A (IR>={GRADE_A}, IC>={GRADE_A_IC}): {gc['A']}")
    print(f"    B (IR>={GRADE_B}): {gc['B']}")
    print(f"    C (IR>={GRADE_C}): {gc['C']}")
    print(f"    D: {gc['D']}")

    print(f"\n  Top 10:")
    for col, r in ranking.head(10).iterrows():
        print(f"    {col[:35]:35s} IC={r.get('ic_1d',0):+.4f} IR={r.get('ir_1d',0):.3f} Grade={grades[col]}")

    # Save
    ic_df.to_csv(REPORT_DIR/'v3_ic_results.csv')
    ranking.to_csv(REPORT_DIR/'v3_ic_ranking.csv')
    summary = {
        'time': datetime.now().isoformat(),
        'n_factors': len(all_cols), 'grade_counts': gc,
        'top10': [{'name':col,'ic_1d':round(r.get('ic_1d',0),4),'ir_1d':round(r.get('ir_1d',0),3),'grade':grades[col]}
                  for col,r in ranking.head(10).iterrows()],
        'best_factor': {'name':ranking.index[0],'ic_1d':round(ranking.iloc[0].get('ic_1d',0),4),'ir_1d':round(ranking.iloc[0].get('ir_1d',0),3),'grade':grades.get(ranking.index[0],'D')}
    }
    with open(REPORT_DIR/'v3_summary.json','w') as f: json.dump(summary,f,indent=2)
    log(f"\nDone! {time.time()-t_start:.1f}s. Results in {REPORT_DIR}")

if __name__ == '__main__':
    main()
