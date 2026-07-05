#!/usr/bin/env python3
"""
V20+ Alpha System — Main Entry Point

Runs the full pipeline:
  1. Load CSI500 price + fundamental data
  2. Compute all 54 factors across 6 directions
  3. Weekly backtest (March–June 2026)
  4. Top-N stock picks for 2026-06-22
  5. Factor IC ranking & analysis
  6. Comparison with V11/Standard systems
  7. Output results as JSON + console report
"""

import sys, os, json, time, warnings
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── Ensure project root is on path ──
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from qsearch.lib.expression import parse_expression
from qsearch.data.provider import DataProvider

from config import (
    QSEARCH_DIR, STOCK_UNIVERSE, PRICE_START, PRICE_END,
    TEST_START, FWD_RET_PATH, FWD_RET_MIN_DATE,
    INDUSTRY_MAP_PATH, OUTPUT_DIR, CACHE_DIR,
    N_PICKS, FWD_RET_SCALE, FWD_RET_CLIP_PCT,
    IC_MIN_SAMPLES, USE_CACHE, DIR_ORDER, DIR_NAMES,
)
from factor_definitions import FACTORS

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
#  1. DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_all_data():
    """Load price data, fundamental data, industry mapping."""
    t0 = time.time()
    dp = DataProvider()
    print("[INFO] Loading CSI500 price data...")
    df = dp.load_price_data(
        stock_codes=STOCK_UNIVERSE,
        start_date=PRICE_START,
        end_date=PRICE_END,
    )
    print(f"  {len(df):,} rows, {df['trade_date'].nunique()} dates, "
          f"{df['stock_code'].nunique()} stocks")

    # ── Compute daily returns from pct_change or close ──
    if "returns" not in df.columns:
        df["returns"] = df.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)
    # Also keep pct_change unchanged

    # ── Merge tushare daily_basic for fundamental columns ──
    print("[INFO] Loading tushare daily_basic (PE, PB, turnover)...")
    codes = df["stock_code"].unique().tolist()
    tdf = dp.load_tushare_data("daily_basic", stock_codes=codes,
                                start_date=PRICE_START, end_date=PRICE_END)
    if not tdf.empty:
        keep_cols = [c for c in ["stock_code", "trade_date", "pe_ttm", "pb", "turnover_rate_f"]
                     if c in tdf.columns]
        tdf = tdf[keep_cols].drop_duplicates(subset=["stock_code", "trade_date"])
        print(f"  daily_basic: {len(tdf):,} rows, {len(keep_cols)} cols kept")
        df = df.merge(tdf, on=["stock_code", "trade_date"], how="left")
    else:
        print("  WARNING: daily_basic empty")
        for col in ["pe_ttm", "pb", "turnover_rate_f"]:
            df[col] = np.nan

    # ── Industry mapping ──
    print("[INFO] Loading industry classification...")
    try:
        with open(INDUSTRY_MAP_PATH) as f:
            industry_map = json.load(f)
        stock_to_ind = {}
        for sc, info in industry_map.items():
            if isinstance(info, dict) and "industry" in info:
                stock_to_ind[sc] = info["industry"]
        df["industry"] = df["stock_code"].map(stock_to_ind).fillna("Unknown")
        print(f"  Industry groups: {df['industry'].nunique()}, "
              f"unknown: {(df['industry'] == 'Unknown').sum()}")
    except Exception as e:
        print(f"  WARNING: Industry map failed ({e})")
        df["industry"] = "Unknown"

    # ── Forward returns ──
    print("[INFO] Loading 5-day forward returns...")
    fwd = pd.read_parquet(FWD_RET_PATH)
    fwd = fwd[fwd["trade_date"] >= FWD_RET_MIN_DATE].copy()
    print(f"  {len(fwd):,} rows, {fwd['trade_date'].nunique()} dates")

    print(f"  Total data load: {time.time()-t0:.1f}s")
    return df, fwd


# ═══════════════════════════════════════════════════════════════
#  2. FACTOR COMPUTATION
# ═══════════════════════════════════════════════════════════════

def compute_factors(df):
    """Compute all factor values from expression strings."""
    t0 = time.time()
    results = {}
    ok = 0
    fail = 0

    for name, expr, direction, desc, ref in FACTORS:
        cache_path = os.path.join(CACHE_DIR, f"{name}.parquet")

        if USE_CACHE and os.path.exists(cache_path):
            try:
                fdf = pd.read_parquet(cache_path)
                fdf = fdf.set_index(["trade_date", "stock_code"])["value"]
                results[name] = fdf
                ok += 1
                continue
            except Exception:
                pass

        try:
            fn = parse_expression(expr)
            values = fn(df)
            if values is None:
                fail += 1
                continue

            if isinstance(values, pd.Series):
                ser = values
            else:
                ser = pd.Series(
                    values.values,
                    index=pd.MultiIndex.from_frame(df[["trade_date", "stock_code"]])
                )
            ser = ser.dropna()
            results[name] = ser

            # Save cache
            out = pd.DataFrame({"value": ser.values}, index=ser.index).reset_index()
            out.to_parquet(cache_path, index=False)
            ok += 1
        except Exception as e:
            fail += 1

    # Build a single DataFrame
    factor_df = pd.DataFrame(results)
    print(f"  Factor values: {factor_df.shape} "
          f"({ok}/{len(FACTORS)} OK, {fail} failed) "
          f"in {time.time()-t0:.1f}s")
    return factor_df


# ═══════════════════════════════════════════════════════════════
#  3. WEEKLY BACKTEST
# ═══════════════════════════════════════════════════════════════

def scale_and_clip(ret_series, scale=FWD_RET_SCALE, clip=FWD_RET_CLIP_PCT):
    """Convert fwd_ret from percentage to decimal, winsorize extremes."""
    ret = ret_series / scale
    bound = clip / 100.0
    return ret.clip(lower=-bound, upper=bound)


def find_weekly_dates(all_dates, test_start):
    """Find weekly rebalance dates (prefer Thursday/Friday each ISO week)."""
    week_map = {}
    for d in sorted(all_dates):
        if d < pd.Timestamp(test_start):
            continue
        wk = d.isocalendar().week
        yr = d.isocalendar().year
        key = (yr, wk)
        if key not in week_map or d.weekday() in [3, 4]:
            week_map[key] = d
        elif d > week_map[key]:
            week_map[key] = d
    return sorted(week_map.values())


def run_weekly_backtest(factor_df, fwd_df):
    """Run weekly backtest: IC analysis + top-N portfolio simulation.
    
    Returns: (results, factor_ranking)
    - results: DataFrame with one row per rebalance week
    - factor_ranking: sorted list of (name, mean_ic, std_ic, win_rate, n)
    """
    t0 = time.time()
    fwd = fwd_df.copy()
    fwd = fwd.set_index(["trade_date", "stock_code"])["fwd_ret"]

    rebalance_dates = find_weekly_dates(
        factor_df.index.get_level_values("trade_date").unique(),
        TEST_START
    )
    print(f"  Rebalance dates: {len(rebalance_dates)} weeks "
          f"({rebalance_dates[0].date()} to {rebalance_dates[-1].date()})")

    weeks = []
    all_factor_ics = {col: [] for col in factor_df.columns}

    for rdate in rebalance_dates:
        if rdate not in factor_df.index.get_level_values("trade_date"):
            continue

        xs = factor_df.xs(rdate, level="trade_date")
        if len(xs) < 20:
            continue

        # Forward returns for this signal date
        fwd_ser = fwd.xs(rdate, level="trade_date") if rdate in fwd.index else None
        if fwd_ser is None or len(fwd_ser) < 10:
            continue

        ret_map = scale_and_clip(fwd_ser)
        common = xs.index.intersection(ret_map.index)
        if len(common) < 10:
            continue

        xs = xs.loc[common]
        rets = ret_map.loc[common]

        # ── Per-factor Rank IC ──
        ics = {}
        for col in xs.columns:
            vals = xs[col].dropna()
            if len(vals) < IC_MIN_SAMPLES:
                continue
            common2 = vals.index.intersection(rets.index)
            if len(common2) < IC_MIN_SAMPLES:
                continue
            rho, _ = spearmanr(vals.loc[common2], rets.loc[common2])
            ics[col] = rho
            all_factor_ics[col].append(rho)

        # ── Direction composite IC ──
        dir_ics = {}
        for pfx in DIR_ORDER:
            dcols = [c for c in ics if c.startswith(pfx)]
            if dcols:
                dir_ics[pfx] = np.nanmean([ics[c] for c in dcols])

        overall_ic = np.nanmean(list(ics.values())) if ics else 0

        # ── Z-score composite ──
        zs = pd.DataFrame(index=xs.index)
        for col in xs.columns:
            vals = xs[col]
            zs[col] = (vals - vals.mean()) / (vals.std() + 1e-10)

        dir_scores = {}
        for pfx in DIR_ORDER:
            dcols = [c for c in zs.columns if c.startswith(pfx)]
            if dcols:
                dir_scores[pfx] = zs[dcols].mean(axis=1)
        dir_df = pd.DataFrame(dir_scores)
        composite = dir_df.mean(axis=1)

        top = composite.nlargest(N_PICKS)
        port_ret = rets.loc[top.index].mean()
        median_ret = rets.loc[top.index].median()
        win_rate = (rets.loc[top.index] > 0).mean()
        bm_ret = rets.mean()

        weeks.append({
            "date": str(rdate.date()),
            "signal_date": str(rdate.date()),
            "factor_ic_mean": round(overall_ic, 4),
            "factor_ic_std": round(np.std(list(ics.values())), 4),
            "n_factors": len(ics),
            **{f"ic_{p}": round(dir_ics.get(p, np.nan), 4) for p in DIR_ORDER},
            "port_ret_pct": round(port_ret * 100, 2),
            "bm_ret_pct": round(bm_ret * 100, 2),
            "excess_pct": round((port_ret - bm_ret) * 100, 2),
            "win_rate": round(win_rate, 3),
            "n_stocks": len(common),
            "top_stocks": top.index.tolist(),
        })

    # ── Factor ranking (overall IC) ──
    ranking = [
        (col, np.mean(ics), np.std(ics),
         sum(1 for v in ics if v > 0) / len(ics), len(ics))
        for col, ics in all_factor_ics.items() if len(ics) >= 3
    ]
    ranking.sort(key=lambda x: x[1], reverse=True)

    weekly = pd.DataFrame(weeks)
    week_count = len(weekly)
    print(f"  Backtest: {week_count} weeks "
          f"({weekly['date'].min()} to {weekly['date'].max()}) "
          f"in {time.time()-t0:.1f}s")

    return weekly, ranking


def compute_summary(weekly):
    """Compute summary metrics from weekly results."""
    valid = weekly.dropna(subset=["port_ret_pct"])
    if len(valid) == 0:
        return {}

    avg_ret = valid["port_ret_pct"].mean()
    avg_bm = valid["bm_ret_pct"].mean()
    avg_excess = valid["excess_pct"].mean()
    avg_wr = valid["win_rate"].mean()
    cum_ret = float(np.prod(1 + valid["port_ret_pct"] / 100) - 1) * 100
    cum_bm = float(np.prod(1 + valid["bm_ret_pct"] / 100) - 1) * 100
    ret_std = valid["port_ret_pct"].std()
    excess_std = valid["excess_pct"].std()
    sharpe = avg_ret / ret_std * np.sqrt(52) if ret_std > 0 else 0
    info_r = avg_excess / excess_std * np.sqrt(52) if excess_std > 0 else 0

    return {
        "n_weeks": len(valid),
        "avg_ret_pct": round(avg_ret, 2),
        "avg_bm_pct": round(avg_bm, 2),
        "avg_excess_pct": round(avg_excess, 2),
        "win_rate": round(avg_wr, 3),
        "cum_ret_pct": round(cum_ret, 2),
        "cum_bm_pct": round(cum_bm, 2),
        "cum_excess_pct": round(cum_ret - cum_bm, 2),
        "sharpe_annual": round(sharpe, 3),
        "info_ratio": round(info_r, 3),
        "positive_weeks": int((valid["port_ret_pct"] > 0).sum()),
        "positive_pct": round((valid["port_ret_pct"] > 0).mean(), 3),
        "avg_ic": round(valid["factor_ic_mean"].mean(), 4),
        "start_date": str(valid["date"].min()),
        "end_date": str(valid["date"].max()),
    }


# ═══════════════════════════════════════════════════════════════
#  4. STOCK PICKS FOR TARGET DATE
# ═══════════════════════════════════════════════════════════════

def pick_stocks(factor_df, price_df, target_date, n_picks=20):
   """Select top-N stocks on target date using multi-direction z-score composite.
   
   Returns DataFrame with rank, stock_code, price, composite, direction scores.
   """
   if target_date not in factor_df.index.get_level_values("trade_date"):
       dates = sorted(factor_df.index.get_level_values("trade_date").unique())
       # Find nearest prior date
       nearest = max((d for d in dates if d < target_date), default=None)
       if nearest is None:
           raise ValueError(f"No data on or before {target_date.date()}")
       print(f"  WARNING: {target_date.date()} not available, using {nearest.date()}")
       target_date = nearest
   
   xs = factor_df.xs(target_date, level="trade_date")
   
   # Z-score each factor
   zs = pd.DataFrame(index=xs.index)
   for col in xs.columns:
       vals = xs[col].dropna()
       if len(vals) > 5:
           zs[col] = (vals - vals.mean()) / (vals.std() + 1e-10)
   
   # Direction composites
   dir_scores = {}
   for pfx in DIR_ORDER:
       dcols = [c for c in zs.columns if c.startswith(pfx)]
       if dcols:
           dir_scores[pfx] = zs[dcols].mean(axis=1)
   dir_df = pd.DataFrame(dir_scores)
   composite = dir_df.mean(axis=1)
   
   # Latest prices
   latest = price_df[price_df["trade_date"] == target_date]
   latest = latest.set_index("stock_code") if not latest.empty else pd.DataFrame()
   
   top = composite.nlargest(n_picks)
   rows = []
   for rank_i, (sc, val) in enumerate(top.items(), 1):
       price = latest.loc[sc, "close"] if sc in latest.index else None
       d_vals = {p: dir_df.loc[sc, p] if sc in dir_df.index else 0 for p in DIR_ORDER}
       rows.append({
           "rank": rank_i,
           "stock_code": sc,
           "price": round(float(price), 2) if pd.notna(price) else None,
           "composite": round(val, 3),
           **{f"dir_{p}": round(d_vals[p], 3) for p in DIR_ORDER},
       })
   

   result = pd.DataFrame(rows)
   result["date"] = str(target_date.date())
   return result


def print_stock_picks(picks):
   """Print stock picks in a formatted table."""
   header = f"  {'Rank':>4s} {'Code':>10s} {'Price':>8s} {'Comp':>7s}"
   for p in DIR_ORDER:
       short = DIR_NAMES[p].split("(")[0].split("-")[:2]
       header += f" {''.join(short):>7s}"
   print(header)
   print(f"  {'-' * (8 + 12 * len(DIR_ORDER))}")
   for _, r in picks.iterrows():
       price_s = f"\u00a5{r['price']:.2f}" if pd.notna(r.get("price")) else "  N/A"
       line = f"  {r['rank']:4d} {r['stock_code']:>10s} {price_s:>8s} {r['composite']:>+7.2f}"
       for p in DIR_ORDER:
           line += f" {r[f'dir_{p}']:>+7.2f}"
       print(line)


# ═══════════════════════════════════════════════════════════════
#  5. OUTPUT & REPORT
# ═══════════════════════════════════════════════════════════════

def _floatify(val):
   """Recursively convert numpy types to native Python."""
   if isinstance(val, (np.integer,)):
       return int(val)
   elif isinstance(val, (np.floating,)):
       return float(val)
   elif isinstance(val, dict):
       return {k: _floatify(v) for k, v in val.items()}
   elif isinstance(val, (list, tuple)):
       return [_floatify(v) for v in val]
   return val


def save_results(weekly, summary, picks, ranking, dir_ics_df, output_dir):
   """Save all results as JSON."""
   results = {
       "v20_summary": summary,
       "weekly_history": _floatify(weekly.to_dict(orient="records")),
       "stock_picks": _floatify(picks.to_dict(orient="records")),
       "factor_ranking_top20": _floatify([
           {"name": name, "mean_ic": round(mic, 4), "std_ic": round(sic, 4),
            "win_rate": round(wr, 3), "n_weeks": n}
           for name, mic, sic, wr, n in ranking[:20]
       ]),
       "factor_ranking_bottom20": _floatify([
           {"name": name, "mean_ic": round(mic, 4), "std_ic": round(sic, 4),
            "win_rate": round(wr, 3), "n_weeks": n}
           for name, mic, sic, wr, n in ranking[-20:]
       ]),
       "direction_ic": _floatify(dir_ics_df.to_dict(orient="records")),
   }
   path = os.path.join(output_dir, "v20_full_results.json")
   with open(path, "w", encoding="utf-8") as f:
       json.dump(results, f, ensure_ascii=False, indent=2)
   print(f"\n[INFO] Results saved to {path}")
   return path


def print_report(weekly, summary, picks, ranking, dir_ics_df, target_date="2026-06-22"):
   """Print a comprehensive text report to stdout."""
   sep = "=" * 72
   dash = "-" * 72
   
   print(f"\n{sep}")
   print("  V20+ ALPHA FACTOR SYSTEM — FULL REPORT")
   print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
   print(f"{dash}")
   
   # ── Factor overview ──
   print("\n[FACTOR OVERVIEW]")
   for p in DIR_ORDER:
       n = len([f for f in FACTORS if f[2] == p])
       print(f"  {DIR_NAMES[p]}: {n} factors")
   print(f"  TOTAL: {len(FACTORS)} factors")
   
   # ── Summary stats ──
   if summary:
       print(f"\n[PERFORMANCE SUMMARY]")
       print(f"  Period: {summary['start_date']} → {summary['end_date']} ({summary['n_weeks']} weeks)")
       print(f"  Portfolio:  {summary['avg_ret_pct']:+.2f}% avg/week ({summary['cum_ret_pct']:+.2f}% cum)")
       print(f"  Benchmark:  {summary['avg_bm_pct']:+.2f}% avg/week ({summary['cum_bm_pct']:+.2f}% cum)")
       print(f"  Excess:     {summary['avg_excess_pct']:+.2f}% avg/week ({summary['cum_excess_pct']:+.2f}% cum)")
       print(f"  Win Rate:   {summary['win_rate']:.1%}")
       print(f"  Sharpe:     {summary['sharpe_annual']:.3f}")
       print(f"  Info Ratio: {summary['info_ratio']:.3f}")
       print(f"  Avg Factor IC: {summary['avg_ic']:.4f}")
   
   # ── Weekly breakdown ──
   if len(weekly) > 0:
       print(f"\n[WEEKLY RESULTS]")
       print(f"  {'Week':>12s} {'Port%':>8s} {'BM%':>8s} {'Excess%':>8s} "
             f"{'WinR':>5s} {'IC':>6s} {'Stks':>5s}")
       print(f"  {'-'*52}")
       for _, r in weekly.iterrows():
           print(f"  {r['date']:>12s} {r['port_ret_pct']:>+7.2f}% "
                 f"{r['bm_ret_pct']:>+7.2f}% {r['excess_pct']:>+7.2f}% "
                 f"{r['win_rate']:>5.1%} {r['factor_ic_mean']:>+6.3f} {r['n_stocks']:5d}")
   
   # ── Stock picks ──
   if picks is not None and len(picks) > 0:
       print(f"\n[STOCK PICKS — {picks.iloc[0].get('date', '2026-06-22')}]")
       print_stock_picks(picks)
   
   # ── Direction IC ──
   if dir_ics_df is not None and len(dir_ics_df) > 0:
       print(f"\n[DIRECTION IC AVERAGE]")
       for _, r in dir_ics_df.iterrows():
           label = DIR_NAMES.get(r["direction"], r["direction"])
           print(f"  {label}: mean_ic={r['mean_ic']:+.4f}, "
                 f"win_rate={r['win_rate']:.1%}, n_weeks={r['n_weeks']}")
       best_dir = dir_ics_df.loc[dir_ics_df["mean_ic"].idxmax()]
       worst_dir = dir_ics_df.loc[dir_ics_df["mean_ic"].idxmin()]
       print(f"  Best direction:  {DIR_NAMES.get(best_dir['direction'], best_dir['direction'])} "
             f"(IC={best_dir['mean_ic']:+.4f})")
       print(f"  Worst direction: {DIR_NAMES.get(worst_dir['direction'], worst_dir['direction'])} "
             f"(IC={worst_dir['mean_ic']:+.4f})")
   
   # ── Top factors ──
   if ranking:
       print(f"\n[FACTOR RANKING — TOP 10 BY IC]")
       for i, (name, mic, sic, wr, n) in enumerate(ranking[:10], 1):
           print(f"  {i:2d}. {name:<35s} IC={mic:+.4f} "
                 f"std={sic:.4f} win={wr:.1%} weeks={n}")
       print(f"\n[FACTOR RANKING — BOTTOM 5]")
       for name, mic, sic, wr, n in ranking[-5:]:
           print(f"      {name:<35s} IC={mic:+.4f} "
                 f"std={sic:.4f} win={wr:.1%} weeks={n}")
   
   print(f"\n{sep}")
   print("  END OF REPORT")
   print(f"{sep}\n")


# ═══════════════════════════════════════════════════════════════
#  6. MAIN
# ═══════════════════════════════════════════════════════════════

def main():
   start_time = time.time()
   print(f"\n{'='*60}")
   print("  V20+ Alpha Factor System")
   print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
   print(f"{'='*60}\n")
   
   # ── Step 1: Load data ──
   print("[STEP 1/4] Loading data...")
   df, fwd = load_all_data()
   
   # ── Step 2: Compute factor values ──
   print("\n[STEP 2/4] Computing factor values...")
   factor_df = compute_factors(df)
   
   # ── Step 3: Weekly backtest ──
   print("\n[STEP 3/4] Running weekly backtest...")
   weekly, factor_ranking = run_weekly_backtest(factor_df, fwd)
   summary = compute_summary(weekly)
   
   # Direction IC summary
   dir_ics = []
   for p in DIR_ORDER:
       cols = [c for c in weekly.columns if c.startswith(f"ic_{p}")]
       vals = weekly[cols].values.flatten() if cols else []
       vals = vals[~np.isnan(vals)]
       if len(vals) > 0:
           dir_ics.append({
               "direction": p,
               "mean_ic": round(np.mean(vals), 4),
               "std_ic": round(np.std(vals), 4),
               "win_rate": round(float((vals > 0).mean()), 3),
               "n_weeks": len(vals),
           })
   dir_ics_df = pd.DataFrame(dir_ics)
   
   # ── Step 4: Stock picks for 2026-06-22 ──
   print("\n[STEP 4/4] Generating stock picks for 2026-06-22...")
   try:
       target = pd.Timestamp("2026-06-22")
       picks = pick_stocks(factor_df, df, target, n_picks=20)
       target_used = picks.iloc[0].get("date", target) if len(picks) > 0 else target
   except Exception as e:
       print(f"  WARNING: Stock picking failed ({e})")
       picks = pd.DataFrame()
       target_used = "N/A"
   
   # ── Save results ──
   save_results(weekly, summary, picks, factor_ranking, dir_ics_df, OUTPUT_DIR)
   
   # ── Print report ──
   print_report(weekly, summary, picks, factor_ranking, dir_ics_df, target_date=target_used)
   
   elapsed = time.time() - start_time
   print(f"\nTotal runtime: {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
   main()
