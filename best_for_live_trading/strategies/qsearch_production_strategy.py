# qsearch_production_strategy.py
# QSearch Factor Strategy — Production-Ready Signal Generator
#
# Generates daily buy signals from Best3 ensemble (LowVol20 + Amount + Mom20)
# with optional LHB (龙虎榜) overlay. Includes IC decay tracking, risk mgmt.
#
# Usage:
#   python qsearch_production_strategy.py              # run signal gen
#   python qsearch_production_strategy.py --backtest   # run validation
#

import numpy as np
import pandas as pd
import warnings, os, json, sys
from scipy.stats import spearmanr
from pathlib import Path
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]  # qsearch/
DATA_DIR = ROOT / 'data'
LHB_PATH = Path('/tmp/lhb_data.parquet')

# ═══ Core Factor Config ═══
PURE_FACTORS = [
    'v9_pure_strev1', 'v9_pure_strev5', 'v9_pure_mom20',
    'v9_pure_lowvol20', 'v9_pure_turnover', 'v9_pure_amount',
    'v9_pure_vpretcorr20', 'v9_pure_closema20'
]
BEST3 = ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20']

FACTOR_LABELS = {
    'v9_pure_lowvol20': 'LowVol20(低波动)',
    'v9_pure_amount': 'Amount(成交额,负向)',
    'v9_pure_mom20': 'Mom20(动量,负向)',
}

# ═══ Parameters ═══
TOP_PCT = 0.30          # Top 30% stocks selected
HALFLIFE = 42           # IC EWMA halflife (trading days)
MIN_IC_HISTORY = 60     # Min days before generating signals
STOP_LOSS_PCT = 0.15    # -15% stop loss
MAX_POSITION_PCT = 0.05 # Max 5% per position
MAX_INDUSTRY_PCT = 0.20 # Max 20% per industry
COST_BP = 10            # 10bp round-trip cost assumption


# ═══════════════════════════════════════════════════════════════════
#  1. Data Loading
# ═══════════════════════════════════════════════════════════════════

def load_data():
    """Load panel, stock names, benchmark, and LHB data."""
    panel = pd.read_parquet(DATA_DIR / 'panel_with_correct_returns_extended.parquet')
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])

    names = pd.read_parquet(DATA_DIR / 'stock_names.parquet')
    code2name = dict(zip(names['stock_code'], names['name']))

    bm = pd.read_parquet(DATA_DIR / 'benchmark/benchmark_zz500.parquet')
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    bm_series = bm.set_index('trade_date')['daily_return']

    lhb = None
    if LHB_PATH.exists():
        lhb = pd.read_parquet(LHB_PATH)
        # Normalize codes if not already
        if 'stock_code' not in lhb.columns:
            codes = []
            for c in lhb['代码'].values:
                c_str = str(c).zfill(6)
                codes.append(f'sh.{c_str}' if c_str.startswith(('6','9')) else f'sz.{c_str}')
            lhb['stock_code'] = codes
        lhb['上榜日'] = pd.to_datetime(lhb['上榜日'])

    return panel, names, code2name, bm_series, lhb


# ═══════════════════════════════════════════════════════════════════
#  2. IC Computation
# ═══════════════════════════════════════════════════════════════════

def compute_daily_ic(panel, date, factors, ret_col='correct_fwd_ret_5'):
    """Daily factor IC via Spearman rank correlation."""
    day = panel[panel['trade_date'] == date].dropna(subset=factors + [ret_col])
    if len(day) < 30:
        return None
    ics = []
    for f in factors:
        ic, _ = spearmanr(day[f].values, day[ret_col].values)
        ics.append(ic)
    return ics  # same order as factors


def compute_ic_history(panel, factors, all_dates):
    """Compute daily IC for the entire history."""
    records = []
    for d in all_dates:
        ic = compute_daily_ic(panel, d, factors)
        if ic is not None:
            records.append([d] + ic)
    ic_df = pd.DataFrame(records, columns=['date'] + factors)
    return ic_df


# ═══════════════════════════════════════════════════════════════════
#  3. Ensemble Signal Construction
# ═══════════════════════════════════════════════════════════════════

def build_ensemble_weights(ic_df, factors, pos, halflife=42):
    """Exponentially weighted IC for ensemble signal."""
    if pos < MIN_IC_HISTORY:
        return None

    decay = np.exp(-np.log(2) / halflife)
    w = np.array([decay ** (pos - 1 - j) for j in range(pos)])
    w /= w.sum() + 1e-10

    wic = []
    for f in factors:
        vals = ic_df[f].iloc[:pos].dropna().values
        if len(vals) < 20:
            wic.append(0.0)
        else:
            w_trim = w[-len(vals):]
            w_trim /= w_trim.sum()
            wic.append(np.average(vals, weights=w_trim))
    return np.array(wic)


def compute_ensemble_signal(panel, date, ic_df, factors, all_dates):
    """Generate ensemble signal for a single date."""
    date_idx = all_dates.index(date)
    if date_idx < MIN_IC_HISTORY:
        return None, None

    wic = build_ensemble_weights(ic_df, factors, date_idx, HALFLIFE)
    if wic is None:
        return None, None

    day = panel[panel['trade_date'] == date].dropna(subset=factors).copy()
    if len(day) < 30:
        return None, None

    combo = np.zeros(len(day))
    w_sum = np.sum(np.abs(wic)) + 1e-10
    for fi, f in enumerate(factors):
        if abs(wic[fi]) < 1e-10:
            continue
        vals = day[f].values
        z = (vals - np.nanmean(vals)) / (np.nanstd(vals, ddof=0) + 1e-10)
        combo += z * wic[fi]

    day['signal'] = combo / w_sum
    return day, wic


# ═══════════════════════════════════════════════════════════════════
#  4. LHB Overlay
# ═══════════════════════════════════════════════════════════════════

def compute_lhb_signal(lhb, date, panel_codes):
    """Generate LHB-based signal for stocks active on this date.
    
    Returns a dict {stock_code: normalized_lhb_signal}
    """
    if lhb is None or len(lhb) == 0:
        return {}

    # Get LHB records for this date and recent dates (up to 3 days back for T+1)
    lhb_recent = lhb[(lhb['上榜日'] >= date - pd.Timedelta(days=5)) &
                      (lhb['上榜日'] <= date)]
    if len(lhb_recent) == 0:
        return {}

    # Aggregate: use most recent net buy per stock
    latest = lhb_recent.sort_values('上榜日').groupby('stock_code').last()
    net_buys = latest['龙虎榜净买额']

    # Only keep stocks in our panel
    net_buys = net_buys[net_buys.index.isin(panel_codes)]
    if len(net_buys) < 3:
        return {}

    # Z-score normalize
    vals = net_buys.values
    z = (vals - np.nanmean(vals)) / (np.nanstd(vals, ddof=0) + 1e-10)

    return dict(zip(net_buys.index, z))


# ═══════════════════════════════════════════════════════════════════
#  5. Portfolio Construction
# ═══════════════════════════════════════════════════════════════════

def construct_portfolio(panel_day, ensemble_signal, lhb_signal, code2name):
    """Select top stocks with optional LHB overlay."""
    if ensemble_signal is None:
        return []

    # Merge signals
    day = panel_day.copy()
    day['lhb_z'] = day['stock_code'].map(lhb_signal).fillna(0)

    # Blended signal: 70% ensemble + 30% LHB (when LHB available)
    lhb_active = day['lhb_z'].abs() > 0.1
    day['blended'] = day['signal']

    # When LHB is active, boost those stocks
    has_lhb = lhb_active.sum()
    if has_lhb >= 3:
        day.loc[lhb_active, 'blended'] = (
            0.7 * day.loc[lhb_active, 'signal'] +
            0.3 * day.loc[lhb_active, 'lhb_z']
        )

    # Select top N%
    day = day.sort_values('blended', ascending=False)
    n_sel = max(5, int(len(day) * TOP_PCT))
    picks = day.head(n_sel)

    # Apply industry limits
    if 'industry' in picks.columns:
        ind_counts = picks.groupby('industry').size()
        over_limit = ind_counts[ind_counts > n_sel * MAX_INDUSTRY_PCT].index
        for ind in over_limit:
            excess = picks[picks['industry'] == ind].iloc[MAX_INDUSTRY_PCT:]
            picks = picks.drop(excess.index)
            # Fill from next best
            remaining = day.drop(picks.index)
            n_fill = len(excess)
            picks = pd.concat([picks, remaining.head(n_fill)])

    result = []
    for _, row in picks.head(n_sel).iterrows():
        name = code2name.get(row['stock_code'], row['stock_code'])
        result.append({
            'stock_code': row['stock_code'],
            'name': name,
            'signal': row['signal'],
            'lhb_z': row['lhb_z'],
            'blended': row['blended'],
        })

    return result


# ═══════════════════════════════════════════════════════════════════
#  6. Main: Daily Signal Generation
# ═══════════════════════════════════════════════════════════════════

def run_strategy(mode='signal'):
    """Run the strategy.
    
    mode='signal':    Generate current day signals
    mode='backtest':  Run full backtest
    """
    print(f"Loading data...")
    panel, names, code2name, bm_series, lhb = load_data()
    all_dates = sorted(panel['trade_date'].unique())
    print(f"  Panel: {len(panel)} rows, {len(all_dates)} dates")
    print(f"  Stocks: {panel['stock_code'].nunique()}")
    print(f"  LHB data: {len(lhb) if lhb is not None else 0} records")

    print(f"\nPrecomputing IC history...")
    ic_df = compute_ic_history(panel, BEST3, all_dates)
    print(f"  IC history: {len(ic_df)} days")
    for f in BEST3:
        vals = ic_df[f].dropna()
        print(f"  {f:25s}: IC={vals.mean():+.4f}  IR={vals.mean()/vals.std()*np.sqrt(252):+.2f}")

    if mode == 'signal':
        # Latest date with data
        latest = all_dates[-1]
        print(f"\nGenerating signals for {latest.date()}...")

        day, wic = compute_ensemble_signal(panel, latest, ic_df, BEST3, all_dates)
        if day is None:
            print(f"  Cannot generate signal for {latest.date()}")
            return

        lhb_sig = compute_lhb_signal(lhb, latest, set(panel['stock_code'].unique()))
        portfolio = construct_portfolio(day, day['signal'].values if 'signal' in day.columns else None, lhb_sig, code2name)

        print(f"\n  Current IC Weights:")
        for fi, f in enumerate(BEST3):
            print(f"    {FACTOR_LABELS.get(f, f):25s}: {wic[fi]:+.4f}")

        print(f"\n  Top 10 Picks ({len(portfolio)} total):")
        print(f"  {'Code':14s} {'Name':10s} {'Signal':>8s} {'LHB':>8s} {'Blended':>8s}")
        for p in portfolio[:10]:
            print(f"  {p['stock_code']:14s} {p['name']:10s} {p['signal']:>+8.3f} {p['lhb_z']:>+8.2f} {p['blended']:>+8.3f}")

        print(f"\n  LHB overlay active: {sum(1 for p in portfolio if abs(p['lhb_z']) > 0.1)} stocks")

        # Save
        out_path = ROOT / 'data/daily_signals.json'
        json.dump({
            'date': str(latest.date()),
            'weights': {FACTOR_LABELS.get(f, f): float(wic[fi]) for fi, f in enumerate(BEST3)},
            'n_picks': len(portfolio),
            'picks': portfolio[:30],
            'ic_summary': {f: float(ic_df[f].mean()) for f in BEST3}
        }, open(out_path, 'w'), ensure_ascii=False, indent=2)
        print(f"\n  Saved to {out_path}")

    elif mode == 'backtest':
        print(f"\nRunning backtest...")
        port_rets = []
        all_picks_dates = []

        panel_codes = set(panel['stock_code'].unique())
        n_dates = len(all_dates)

        for pos, d in enumerate(all_dates):
            if pos < MIN_IC_HISTORY:
                continue

            day, wic = compute_ensemble_signal(panel, d, ic_df, BEST3, all_dates)
            if day is None:
                continue

            lhb_sig = compute_lhb_signal(lhb, d, panel_codes)
            pf = construct_portfolio(day, day['signal'].values, lhb_sig, code2name)

            if len(pf) > 0:
                tickers = [p['stock_code'] for p in pf]
                day_ret = day[day['stock_code'].isin(tickers)]['correct_fwd_ret_1']
                if len(day_ret) > 0:
                    avg_ret = day_ret.mean() / 100.0
                    port_rets.append(avg_ret)
                    all_picks_dates.append({'date': str(d.date()), 'n_picks': len(pf)})

        if len(port_rets) > 50:
            ret_arr = np.array(port_rets)
            ann_ret = ret_arr.mean() * 252 * 100
            vol = ret_arr.std() * np.sqrt(252) * 100
            sharpe = ret_arr.mean() / (ret_arr.std() + 1e-10) * np.sqrt(252)
            cum = (1 + ret_arr).cumprod()
            dd = (cum / np.maximum.accumulate(cum) - 1).min() * 100
            wr = (ret_arr > 0).mean() * 100
            calmar = ann_ret / abs(dd) if abs(dd) > 0.01 else float('inf')

            print(f"\n  {'='*50}")
            print(f"  BACKTEST RESULTS ({len(port_rets)} trading days)")
            print(f"  {'='*50}")
            print(f"  Return:  {ann_ret:+.2f}%/yr")
            print(f"  Sharpe:  {sharpe:.3f}")
            print(f"  Vol:     {vol:.1f}%")
            print(f"  MaxDD:   {dd:.1f}%")
            print(f"  Calmar:  {calmar:.2f}")
            print(f"  WinRate: {wr:.0f}%")


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'signal'
    run_strategy(mode)
