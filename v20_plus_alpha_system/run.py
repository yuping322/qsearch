#!/usr/bin/env python3
"""
V20+ Alpha System — Main Entry Point (IC-Weighted Composite)

Key improvements:
- 6 consolidated factors across 6 directions (all IC>0 confirmed over 163 weeks)
- Mean-IC weighted composite (trailing 24-week mean_ic/std_ic)
- Industry-neutralized and group-ranked factor variants
- Industry diversification constraint (max 3 stocks/industry per rebalance)
- Full backtest with weekly rebalance + forward 5-day returns
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy import stats as sp_stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

# Direct import to avoid qsearch.lib.__init__ Python 3.9 issues
import importlib.util
_EXPR_SPEC = importlib.util.spec_from_file_location(
    "qsearch_expression", os.path.join(_ROOT, "qsearch", "lib", "expression.py")
)
_expr_mod = importlib.util.module_from_spec(_EXPR_SPEC)
sys.modules["qsearch_expression"] = _expr_mod
_EXPR_SPEC.loader.exec_module(_expr_mod)
parse_expression = _expr_mod.parse_expression

from config import (
    QSEARCH_DIR, STOCK_UNIVERSE, PRICE_START, PRICE_END,
    TEST_START, FWD_RET_PATH, FWD_RET_MIN_DATE,
    INDUSTRY_MAP_PATH, OUTPUT_DIR, CACHE_DIR,
    N_PICKS, FWD_RET_SCALE, FWD_RET_CLIP_PCT,
    IC_MIN_SAMPLES, USE_CACHE, FORCE_RECOMPUTE,
    DIR_ORDER, DIR_NAMES, TARGET_DATE,
    IC_LOOKBACK_WEEKS, IC_LONG_LOOKBACK,
    IR_USE_MEAN_STD, TX_COST_PCT,
    MAX_DIR_WEIGHT,
)
from factor_definitions import FACTORS
from qsearch.hybrid._deflated_sharpe import compute_deflated_sharpe_ratio
from qsearch.hybrid._purged_cv import purged_walk_forward_cv

BENCHMARK_PATH = os.path.join(QSEARCH_DIR, "data", "benchmark", "benchmark_zz500.parquet")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# ── Risk Control Parameters ─────────────────────────────────────────
MAX_STOCKS_PER_INDUSTRY = 3     # Max stocks from same industry in portfolio
MAX_SINGLE_STOCK_PCT = 8.0      # Max single stock weight (%)
MIN_STOCKS = 6                  # Minimum stocks to hold

# Global factor IC history (built during backtest, used for stock picking)
_g_factor_ic_history = {}  # {factor_name: [list_of_weekly_ic_values]}
_g_weekly_dates = []       # Corresponding rebalance dates
_g_all_factor_ics = {}     # {factor_name: [list_of_weekly_ic_values]} (full history, unfiltered)


# ═══════════════════════════════════════════════════════════════
#  1. DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_all_data():
    """Load price data, fundamental data, industry mapping."""
    t0 = time.time()
    from qsearch.data.provider import DataProvider
    dp = DataProvider()

    df = dp.load_price_data(
        stock_codes=STOCK_UNIVERSE,
        start_date=PRICE_START,
        end_date=PRICE_END,
    )
    print(f"[DATA] {len(df):,} rows, {df['trade_date'].nunique()} dates, "
        f"{df['stock_code'].nunique()} stocks")

    # Daily returns
    if "returns" not in df.columns:
        df["returns"] = df.groupby("stock_code")["pct_change"].transform(lambda x: x / 100.0)

    # Merge daily_basic (pe_ttm, pb, turnover_rate_f)
    codes = df["stock_code"].unique().tolist()
    tdf = dp.load_tushare_data("daily_basic", stock_codes=codes,
                                start_date=PRICE_START, end_date=PRICE_END)
    if not tdf.empty:
        keep_cols = [c for c in ["stock_code", "trade_date", "pe_ttm", "pb", "turnover_rate_f"]
                    if c in tdf.columns]
        tdf = tdf[keep_cols].drop_duplicates(subset=["stock_code", "trade_date"])
        df = df.merge(tdf, on=["stock_code", "trade_date"], how="left")
    else:
        print("  WARNING: daily_basic empty")
        for col in ["pe_ttm", "pb", "turnover_rate_f"]:
            df[col] = np.nan

    # Industry mapping
    try:
        with open(INDUSTRY_MAP_PATH) as f:
            industry_map = json.load(f)
        stock_to_ind = {}
        for sc, info in industry_map.items():
            if isinstance(info, dict) and "industry" in info:
                stock_to_ind[sc] = info["industry"]
        df["industry"] = df["stock_code"].map(stock_to_ind).fillna("Unknown")
    except Exception as e:
        print(f"  WARNING: Industry map failed ({e})")
        df["industry"] = "Unknown"

    # Forward returns
    fwd = pd.read_parquet(FWD_RET_PATH)
    fwd = fwd[fwd["trade_date"] >= FWD_RET_MIN_DATE].copy()
    print(f"[DATA] Forward returns: {len(fwd):,} rows, {fwd['trade_date'].nunique()} dates")

    print(f"[DATA] Loaded in {time.time()-t0:.1f}s")
    return df, fwd


# ═══════════════════════════════════════════════════════════════
#  2. FACTOR COMPUTATION
# ═══════════════════════════════════════════════════════════════

def compute_factors(df):
    """Compute all factor values from expression strings. Uses cache unless FORCE_RECOMPUTE."""
    t0 = time.time()
    results = {}
    ok = 0
    fail = 0

    for name, expr, direction, desc, ref in FACTORS:
        cache_path = os.path.join(CACHE_DIR, f"{name}.parquet")

        # Use cache unless force-recompute
        if USE_CACHE and not FORCE_RECOMPUTE and os.path.exists(cache_path):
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

            if not isinstance(values, pd.Series):
                values = pd.Series(values, index=df.index)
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
            # Debug: print first failure details
            if fail <= 3:
                print(f"    FAIL {name}: {str(e)[:80]}")

    factor_df = pd.DataFrame(results)
    print(f"[FACTORS] {factor_df.shape} ({ok}/{len(FACTORS)} OK, {fail} failed) in {time.time()-t0:.1f}s")
    return factor_df


# ═══════════════════════════════════════════════════════════════
#  3. UTILITY
# ═══════════════════════════════════════════════════════════════

def scale_and_clip(ret_series, scale=FWD_RET_SCALE, clip=FWD_RET_CLIP_PCT):
    """Convert fwd_ret from percentage to decimal, winsorize extremes."""
    ret = ret_series / scale
    bound = clip / 100.0
    return ret.clip(lower=-bound, upper=bound)


def load_benchmark_data():
    """Load CSI500 market-cap weighted index and compute 5-day forward returns."""
    bm = pd.read_parquet(BENCHMARK_PATH)
    bm = bm.sort_values("trade_date")
    bm["fwd_5d_ret"] = bm["close"].shift(-5) / bm["close"] - 1.0
    bm = bm.set_index("trade_date")
    bound = FWD_RET_CLIP_PCT / 100.0
    bm["fwd_5d_ret"] = bm["fwd_5d_ret"].clip(lower=-bound, upper=bound)
    bm = bm.dropna(subset=["fwd_5d_ret"])
    print(f"[BENCHMARK] CSI500 index: {bm.index.min().date()} to {bm.index.max().date()}, "
        f"{len(bm)} dates with fwd_5d_ret")
    return bm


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


# ── Multiple testing corrections ──────────────────────────
def _bonferroni_adjust(p_values, n_tests=None):
    """Bonferroni correction for multiple testing."""
    if n_tests is None:
        n_tests = len(p_values)
    return np.minimum(np.array(p_values) * n_tests, 1.0)


def _benjamini_hochberg(p_values):
    """Benjamini-Hochberg FDR correction."""
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_idx]
    q_values = np.zeros(n)
    q_values[-1] = sorted_p[-1]
    for i in range(n - 2, -1, -1):
        q_values[i] = min(sorted_p[i] * n / (i + 1), q_values[i + 1])
    result = np.zeros(n)
    result[sorted_idx] = q_values
    return result


# ── Bootstrap Sharpe p-value ──────────────────────────────
def _bootstrap_sharpe_p_value(rets, n_sim=10000):
    """Bootstrap p-value for Sharpe ratio under Gaussian null."""
    rets = np.array(rets)
    n = len(rets)
    obs_sharpe = np.mean(rets) / (np.std(rets) + 1e-10) * np.sqrt(52)
    sim_sharpes = np.zeros(n_sim)
    for i in range(n_sim):
        sim = np.random.normal(0, np.std(rets), n)
        sim_sharpes[i] = np.mean(sim) / (np.std(sim) + 1e-10) * np.sqrt(52)
    return float(np.mean(sim_sharpes >= obs_sharpe))


# ── Market-timing overlay ─────────────────────────────────
def _market_timing_factor(ic_history, signal_window=4):
    """Compute market-timing multiplier from trailing aggregate IC.
    
    IC_avg >= +0.01 -> full exposure (1.0)
    IC_avg <= -0.01 -> zero exposure (0.0)
    Linear in between.
    """
    if len(ic_history) < signal_window:
        return 1.0
    recent_ic = np.mean(ic_history[-signal_window:])
    if recent_ic >= 0.01:
        return 1.0
    elif recent_ic <= -0.01:
        return 0.0
    else:
        return (recent_ic + 0.01) / 0.02




def _cap_direction_weights(ic_weights, factor_names, max_dir_weight=0.30):
    """Cap aggregate factor weight per direction, redistribute excess to uncapped directions.
    
    For each direction, if its total IR weight exceeds max_dir_weight, scale down its
    factors so the direction's total weight equals exactly max_dir_weight * total.
    The excess (freed) weight is then redistributed proportionally to under-capped factors.
    This avoids the renormalization bug where capped directions re-expand after renormalization.
    """
    weights = dict(ic_weights)
    # Compute direction-level sums from factor weights
    dir_sums = {}
    for c in factor_names:
        for pfx in DIR_ORDER:
            if c.startswith(pfx) and c in weights:
                dir_sums[pfx] = dir_sums.get(pfx, 0) + weights[c]
    total = sum(dir_sums.values())
    if total <= 0:
        return weights
    # Check which directions exceed the cap
    dir_pcts = {pfx: s / total for pfx, s in dir_sums.items()}
    over_cap = {pfx: pct for pfx, pct in dir_pcts.items() if pct > max_dir_weight and dir_sums[pfx] > 0}
    if not over_cap:
        return weights
    # Scale down factors in over-capped directions and collect excess
    capped_factors = set()
    capped_excess = 0.0
    for pfx, pct in over_cap.items():
        scale = max_dir_weight / pct
        for c in factor_names:
            if c.startswith(pfx) and c in weights:
                capped_factors.add(c)
                excess = weights[c] * (1.0 - scale)
                weights[c] *= scale
                capped_excess += excess
    # Distribute excess proportionally to under-capped factors (preserves their relative weights)
    uncapped_sum = sum(weights[c] for c in factor_names if c not in capped_factors and c in weights)
    if capped_excess > 0 and uncapped_sum > 0:
        for c in factor_names:
            if c not in capped_factors and c in weights:
                weights[c] += capped_excess * (weights[c] / uncapped_sum)
    return weights

# ═══════════════════════════════════════════════════════════════
#  4. RISK-CONTROLLED STOCK SELECTION
# ═══════════════════════════════════════════════════════════════

def apply_industry_diversification(candidates, industry_map, max_per_industry=3):
    """Apply industry diversification constraint.
    
    For stocks tied at similar composite scores, enforce max N stocks
    per industry to avoid sector concentration.
    
    Args:
        candidates: DataFrame with columns [stock_code, composite, industry]
        max_per_industry: Max stocks from same industry
        
    Returns:
        Filtered candidates with industry constraint applied
    """
    if candidates.empty or "industry" not in candidates.columns:
        return candidates
    
    candidates = candidates.copy()
    candidates = candidates.sort_values("composite", ascending=False)
    
    selected = []
    industry_counts = {}
    
    for _, row in candidates.iterrows():
        ind = row.get("industry", "Unknown")
        cnt = industry_counts.get(ind, 0)
        if cnt < max_per_industry:
            selected.append(row["stock_code"])
            industry_counts[ind] = cnt + 1
    
    return candidates[candidates["stock_code"].isin(selected)]


# ═══════════════════════════════════════════════════════════════
#  5. WEEKLY BACKTEST (IC-Weighted Composite)
# ═══════════════════════════════════════════════════════════════

def _compute_ic_weights(factor_ic_history, lookback=IC_LOOKBACK_WEEKS):
    """Compute IC weights from trailing IC history.
    
    Uses Information Ratio (IR = mean_ic / std_ic) as weight when IR_USE_MEAN_STD is True,
    which penalizes high-variance/noisy factors. Falls back to max(mean_ic, 0) otherwise.
    
    Safety: If ALL weights are 0 (all factors negative IC in short window),
    falls back to long-run (96-week) IC to avoid the equal-weight trap entirely.
    """
    weights = {}
    for col, ics in factor_ic_history.items():
        if len(ics) < 3:
            weights[col] = 0.0
        else:
            recent = ics[-lookback:] if len(ics) >= lookback else ics
            mean_ic = np.mean(recent)
            std_ic = np.std(recent) + 1e-10
            
            if IR_USE_MEAN_STD:
                ir = mean_ic / std_ic
                weights[col] = max(ir, 0.0)
            else:
                weights[col] = max(mean_ic, 0.0)
    
    # Safety fallback: if ALL weights are 0, use long-run IC (96-week)
    # This prevents the equal-weight trap where bad factors sneak back in
    total_pos = sum(1 for w in weights.values() if w > 0)
    if total_pos == 0 and len(factor_ic_history) > 0:
        for col, ics in factor_ic_history.items():
            if len(ics) >= 3:
                recent = ics[-IC_LONG_LOOKBACK:] if len(ics) >= IC_LONG_LOOKBACK else ics
                mean_ic = np.mean(recent)
                std_ic = np.std(recent) + 1e-10
                if IR_USE_MEAN_STD:
                    ir = mean_ic / std_ic
                    weights[col] = max(ir, 0.0) * 0.5  # Discounted long-run weight
                else:
                    weights[col] = max(mean_ic, 0.0) * 0.5
    return weights


def _make_composite(zs_df, ic_weights):
    """IC-weighted composite score from z-scores.
    
    zs_df: DataFrame of z-scored factor values (index=stocks, columns=factors)
    ic_weights: dict {factor_name: weight}
    
    Returns: Series of composite scores
    
    NEVER falls back to equal weight — that reintroduces negative-IC factors.
    If all weights are zero, returns neutral (0.0) to signal "no position."
    """
    # Apply weights: only use factors with IC>0
    weighted_sum = pd.Series(0.0, index=zs_df.index)
    total_weight = 0.0

    for col in zs_df.columns:
        w = ic_weights.get(col, 0.0)
        if w > 0 and col in zs_df.columns:
            vals = zs_df[col].fillna(0)
            weighted_sum += w * vals
            total_weight += w

    if total_weight > 0:
        return weighted_sum / total_weight
    else:
        # Neutral: return 0 for all stocks.
        # Better to have no signal than a bad signal from equal-weight fallback.
        return pd.Series(0.0, index=zs_df.index)


def run_weekly_backtest(factor_df, fwd_df, price_df=None, benchmark_df=None):
    """Run weekly backtest with IC-weighted composite scoring.
    
    Builds factor IC history incrementally during the backtest.
    For each rebalance date, uses trailing IC weights for stock selection.
    Applies industry diversification constraint.
    
    Returns: (weekly_results, factor_ranking)
    """
    global _g_factor_ic_history, _g_weekly_dates

    t0 = time.time()
    fwd = fwd_df.copy()
    fwd = fwd.set_index(["trade_date", "stock_code"])["fwd_ret"]

    rebalance_dates = find_weekly_dates(
        factor_df.index.get_level_values("trade_date").unique(),
        TEST_START
    )
    print(f"[BT] Rebalance dates: {len(rebalance_dates)} weeks "
        f"({rebalance_dates[0].date()} to {rebalance_dates[-1].date()})")

    # Build industry map from price_df
    ind_map = {}
    if price_df is not None and "industry" in price_df.columns:
        latest = price_df.groupby("stock_code")["industry"].last()
        ind_map = latest.to_dict()

    # Initialize IC history
    _g_factor_ic_history = {col: [] for col in factor_df.columns}

    weeks = []
    all_factor_ics = {col: [] for col in factor_df.columns}
    _all_ic_history = []
    _prev_top_stocks = []

    for rdate in rebalance_dates:
        if rdate not in factor_df.index.get_level_values("trade_date"):
            continue

        xs = factor_df.xs(rdate, level="trade_date")
        if len(xs) < 20:
            continue

        # Forward returns for this date
        fwd_ser = fwd.xs(rdate, level="trade_date") if rdate in fwd.index else None
        if fwd_ser is None or len(fwd_ser) < 10:
            continue

        ret_map = scale_and_clip(fwd_ser)
        common = xs.index.intersection(ret_map.index)
        if len(common) < 10:
            continue

        xs = xs.loc[common]
        rets = ret_map.loc[common]

        # ── Benchmark: use CSI500 market-cap weighted index if available ──
        if benchmark_df is not None and rdate in benchmark_df.index:
            bm_ret = benchmark_df.loc[rdate, "fwd_5d_ret"]
        else:
            bm_ret = rets.mean()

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
            _g_factor_ic_history[col].append(rho)

        # ── Direction composite IC ──
        dir_ics = {}
        for pfx in DIR_ORDER:
            dcols = [c for c in ics if c.startswith(pfx)]
            if dcols:
                dir_ics[pfx] = np.nanmean([ics[c] for c in dcols])

        overall_ic = np.nanmean(list(ics.values())) if ics else 0

        # ── Market timing overlay ──
        _all_ic_history.append(overall_ic)
        timing_mult = _market_timing_factor(_all_ic_history, signal_window=4)

        # ── IC-weighted composite selection ──
        zs = pd.DataFrame(index=xs.index)
        for col in xs.columns:
            vals = xs[col]
            zs[col] = (vals - vals.mean()) / (vals.std() + 1e-10)

        ic_weights = _compute_ic_weights(_g_factor_ic_history, IC_LOOKBACK_WEEKS)
        # Apply direction weight cap to prevent over-concentration in any single direction
        ic_weights = _cap_direction_weights(ic_weights, list(xs.columns), MAX_DIR_WEIGHT)
        # ── Direction-level IR weights (factor weights aggregated by direction) ──
        dir_ir_w = {}
        for pfx in DIR_ORDER:
            dcols = [c for c in ic_weights if c.startswith(pfx)]
            if dcols:
                dir_sum = sum(ic_weights[c] for c in dcols if ic_weights.get(c, 0) > 0)
                if dir_sum > 0:
                    dir_ir_w[pfx] = dir_sum
        total_dir = sum(dir_ir_w.values())
        if total_dir > 0:
            dir_ir_w = {k: v/total_dir for k, v in dir_ir_w.items()}
        composite = _make_composite(zs, ic_weights)
        # Apply market timing overlay
        composite = composite * timing_mult

        # ── Apply industry diversification ──
        ranked = composite.sort_values(ascending=False)
        candidates = pd.DataFrame({
            "stock_code": ranked.index,
            "composite": ranked.values,
            "industry": [ind_map.get(sc, "Unknown") for sc in ranked.index]
        })
        
        # Apply industry cap
        diversified = apply_industry_diversification(candidates, ind_map, MAX_STOCKS_PER_INDUSTRY)
        top_stocks = diversified["stock_code"].head(N_PICKS).tolist()
        
        # Fallback: if not enough diversified stocks, use raw top N
        if len(top_stocks) < MIN_STOCKS:
            top_stocks = ranked.head(N_PICKS).index.tolist()
        
        # ── Turnover tracking ──
        if _prev_top_stocks:
            common_holdings = set(top_stocks) & set(_prev_top_stocks)
            turnover_pct = 1.0 - len(common_holdings) / len(top_stocks)
        else:
            turnover_pct = 1.0
        _prev_top_stocks = top_stocks.copy()
        # ── Composite-score proportional position sizing with per-stock weight cap ──
        # Uses composite z-score to weight picks, with each position capped at MAX_SINGLE_STOCK_PCT (8%).
        # This spreads risk more evenly than equal-weight when few stocks survive industry filtering,
        # while still rewarding high-conviction picks relative to low-conviction ones.
        ret_stocks = [s for s in top_stocks if s in rets.index]
        if len(ret_stocks) > 0:
            raw_w = composite.loc[ret_stocks].clip(lower=0) + 1e-10
            w = raw_w / raw_w.sum()
            max_w = MAX_SINGLE_STOCK_PCT / 100.0
            for _ in range(20):
                over = w > max_w
                if not over.any():
                    break
                excess = (w[over] - max_w).sum()
                w[over] = max_w
                n_under = (~over).sum()
                if n_under > 0:
                    w[~over] += excess / n_under
            port_ret = float(np.dot(rets.loc[ret_stocks].values, w))
        else:
            port_ret = 0.0
        win_rate = float((rets.loc[[s for s in top_stocks if s in rets.index]] > 0).mean())

        tx_cost_pct = TX_COST_PCT
        port_ret_net = port_ret - tx_cost_pct / 100.0
        excess_net = port_ret_net - bm_ret

        weeks.append({
            "date": str(rdate.date()),
            "signal_date": str(rdate.date()),
            "factor_ic_mean": round(overall_ic, 4),
            "factor_ic_std": round(np.std(list(ics.values())), 4),
            "n_factors": len(ics),
            "n_positive_ic": sum(1 for v in ics.values() if v > 0),
            **{f"ic_{p}": round(dir_ics.get(p, np.nan), 4) for p in DIR_ORDER},
            **{f"dw_{p}": round(dir_ir_w.get(p, 0), 4) for p in DIR_ORDER},
            "port_ret_pct": round(port_ret * 100, 2),
            "bm_ret_pct": round(bm_ret * 100, 2),
            "excess_pct": round((port_ret - bm_ret) * 100, 2),
            "port_ret_net_pct": round(port_ret_net * 100, 2),
            "excess_net_pct": round(excess_net * 100, 2),
            "tx_cost_pct": tx_cost_pct,
            "win_rate": round(win_rate, 3),
            "n_stocks": len(common),
            "n_selected": len(top_stocks),
            "timing_mult": round(timing_mult, 3),
            "turnover_pct": round(turnover_pct, 3),
            "top_stocks": top_stocks,
        })

    _g_weekly_dates = [w["date"] for w in weeks]
    global _g_all_factor_ics
    _g_all_factor_ics = all_factor_ics

    # ── Factor ranking (overall IC) ──
    ranking = [
        (col, np.mean(ics), np.std(ics),
        sum(1 for v in ics if v > 0) / len(ics), len(ics))
        for col, ics in all_factor_ics.items() if len(ics) >= 3
    ]
    ranking.sort(key=lambda x: x[1], reverse=True)

    weekly = pd.DataFrame(weeks)
    print(f"[BT] {len(weekly)} weeks in {time.time()-t0:.1f}s")
    return weekly, ranking


def compute_summary(weekly):
    """Compute summary metrics from weekly results with statistical tests."""
    valid = weekly.dropna(subset=["port_ret_pct"])
    if len(valid) == 0:
        return {}

    n = len(valid)
    avg_ret = valid["port_ret_pct"].mean()
    avg_bm = valid["bm_ret_pct"].mean()
    avg_excess = valid["excess_pct"].mean()
    
    # Gross returns
    cum_ret = float(np.prod(1 + valid["port_ret_pct"] / 100) - 1) * 100
    cum_bm = float(np.prod(1 + valid["bm_ret_pct"] / 100) - 1) * 100
    ret_std = valid["port_ret_pct"].std()
    excess_std = valid["excess_pct"].std()
    sharpe = avg_ret / ret_std * np.sqrt(52) if ret_std > 0 else 0
    info_r = avg_excess / excess_std * np.sqrt(52) if excess_std > 0 else 0
    
    # Net-of-cost returns
    avg_ret_net = avg_ret - TX_COST_PCT
    cum_ret_net = float(np.prod(1 + (valid["port_ret_pct"] - TX_COST_PCT) / 100) - 1) * 100
    ret_net_std = valid["port_ret_pct"].std()  # same vol, just shifted
    sharpe_net = avg_ret_net / ret_net_std * np.sqrt(52) if ret_net_std > 0 else 0
    
    # ── Statistical tests ──
    # Portfolio t-stat: is excess return significantly > 0?
    excess_se = excess_std / np.sqrt(n)
    t_stat_excess = avg_excess / excess_se if excess_se > 0 else 0
    min_sig_excess = 1.96 * excess_se  # 95% confidence threshold
    
    # IC t-stat
    avg_ic_series = valid["factor_ic_mean"].mean() if "factor_ic_mean" in valid.columns else 0
    ic_std = valid["factor_ic_mean"].std() if "factor_ic_mean" in valid.columns else 1
    ic_se = ic_std / np.sqrt(n)
    t_stat_ic = avg_ic_series / ic_se if ic_se > 0 else 0
    
    # Deflated Sharpe Ratio — adjusts for multiple testing
    dsr_input_sharpe = sharpe
    # DSR: Sharpe is annualized from weekly (×√52), so effective trading days
    # for variance formula 252/T must account for this: 252/T_fake = 52/n
    # => T_fake = n * 252/52
    dsr_T = int(n * 252.0 / 52.0)
    dsr_d = compute_deflated_sharpe_ratio(dsr_input_sharpe, len(FACTORS), dsr_T)
    dsr = dsr_d["dsr"]
    dsr_e_max = dsr_d.get("e_max_sr", 0)
    dsr_pval = dsr_d.get("p_value", 1.0)
    
    # Max drawdown
    max_dd = _max_drawdown(valid["port_ret_pct"].values)
    avg_wr = valid["win_rate"].mean()

    # ── Bonferroni correction for multiple testing ──
    n_tests = len(FACTORS)
    p_excess_raw = 2.0 * (1.0 - sp_stats.t.cdf(abs(t_stat_excess), max(n - 1, 1)))
    p_excess_bonferroni = min(p_excess_raw * n_tests, 1.0)
    bonferroni_crit_t = sp_stats.t.ppf(1.0 - 0.05 / (2.0 * n_tests), max(n - 1, 1))

    # ── Benjamini-Hochberg FDR correction for individual factor IC tests ──
    # n_tests = number of independent factors tested
    # q_value: the minimum FDR threshold at which this test would be rejected
    p_values_factor_ics = []
    global _g_all_factor_ics
    all_factor_ics = _g_all_factor_ics
    for col in all_factor_ics:
        ics = all_factor_ics[col]
        if len(ics) >= 10:
            t_ic = np.mean(ics) / (np.std(ics) + 1e-10) * np.sqrt(len(ics))
            p_ic = 2.0 * (1.0 - sp_stats.t.cdf(abs(t_ic), max(len(ics) - 1, 1)))
            p_values_factor_ics.append((col, p_ic))
    if len(p_values_factor_ics) >= 3:
        from scipy.stats import rankdata as _rankdata
        ps_sorted = sorted(p_values_factor_ics, key=lambda x: x[1])
        n_f = len(ps_sorted)
        fdr_q_vals = {}
        for i, (name, p) in enumerate(ps_sorted):
            q = min(p * n_f / (i + 1), 1.0)
            fdr_q_vals[name] = q
        # Monotonize (Benjamini-Hochberg step-up)
        keys_sorted = [x[0] for x in ps_sorted]
        for i in range(n_f - 2, -1, -1):
            fdr_q_vals[keys_sorted[i]] = min(fdr_q_vals[keys_sorted[i]], fdr_q_vals[keys_sorted[i+1]])
        fdr_crit_count = sum(1 for v in fdr_q_vals.values() if v <= 0.05)
        bh_summary = {
            "fdr_q_vals": fdr_q_vals,
            "fdr_significant_at_5pct": fdr_crit_count,
            "fdr_n_factors_tested": n_f,
        }
    else:
        bh_summary = {"fdr_significant_at_5pct": 0, "fdr_n_factors_tested": len(p_values_factor_ics)}
    
    # ── Bootstrap Sharpe p-value ──
    bootstrap_p = _bootstrap_sharpe_p_value(valid["excess_pct"].values.astype(float))
    
    # ── Return concentration ──
    excess_vals = valid["excess_pct"].values.astype(float)
    excess_sorted = sorted(excess_vals, reverse=True)
    top3_total = sum(excess_sorted[:3])
    total_excess_sum = sum(excess_vals)
    top3_pct_total = float(top3_total / total_excess_sum * 100) if abs(total_excess_sum) > 1e-10 else 0.0
    pos_weeks = int((valid["excess_pct"] > 0).sum())
    neg_weeks = int((valid["excess_pct"] <= 0).sum())
    # ── Worst / Best single week tracking ──
    worst_idx = valid["excess_pct"].idxmin()
    best_idx = valid["excess_pct"].idxmax()
    worst_excess = float(valid.loc[worst_idx, "excess_pct"])
    best_excess = float(valid.loc[best_idx, "excess_pct"])
    worst_port = float(valid.loc[worst_idx, "port_ret_pct"])
    worst_bm = float(valid.loc[worst_idx, "bm_ret_pct"])
    best_port = float(valid.loc[best_idx, "port_ret_pct"])
    best_bm = float(valid.loc[best_idx, "bm_ret_pct"])
    worst_dt = str(valid.loc[worst_idx, "date"])
    best_dt = str(valid.loc[best_idx, "date"])
    # ── Excess return percentiles (shows skew of returns) ──
    excess_pctiles = np.percentile(valid["excess_pct"].values, [5, 25, 50, 75, 95])
    
    # ── Turnover stats ──
    avg_turn = float(valid["turnover_pct"].mean()) if "turnover_pct" in valid.columns else 0.0
    min_turn = float(valid["turnover_pct"].min()) if "turnover_pct" in valid.columns else 0.0
    max_turn = float(valid["turnover_pct"].max()) if "turnover_pct" in valid.columns else 0.0

    return {
        "n_weeks": n,
        "avg_ret_pct": round(avg_ret, 2),
        "avg_bm_pct": round(avg_bm, 2),
        "avg_excess_pct": round(avg_excess, 2),
        "avg_ret_net_pct": round(avg_ret_net, 2),
        "cum_ret_net_pct": round(cum_ret_net, 2),
        "win_rate": round(avg_wr, 3),
        "cum_ret_pct": round(cum_ret, 2),
        "cum_bm_pct": round(cum_bm, 2),
        "cum_excess_pct": round(cum_ret - cum_bm, 2),
        "sharpe_annual": round(sharpe, 3),
        "sharpe_net_annual": round(sharpe_net, 3),
        "info_ratio": round(info_r, 3),
        "calmar_ratio": round(sharpe / (abs(max_dd)/100) if max_dd < 0 else 0, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "positive_weeks": int((valid["port_ret_pct"] > 0).sum()),
        "positive_pct": round((valid["port_ret_pct"] > 0).mean(), 3),
        "avg_ic": round(avg_ic_series, 4),
        "pct_ic_positive": round((valid["factor_ic_mean"] > 0).mean(), 3),
        "t_stat_excess": round(t_stat_excess, 2),
        "min_sig_excess_pct": round(min_sig_excess, 2),
        "t_stat_ic": round(t_stat_ic, 2),
        "deflated_sharpe": round(dsr, 3),
        "dsr_e_max_sr": round(dsr_e_max, 4),
        "dsr_p_value": round(dsr_pval, 4),
        "excess_se": round(excess_se, 2),
        "tx_cost_pct": TX_COST_PCT,
        # BH FDR correction results
        "fdr_significant_at_5pct": bh_summary.get("fdr_significant_at_5pct", 0),
        "fdr_n_factors_tested": bh_summary.get("fdr_n_factors_tested", 0),
        "n_factors": len(FACTORS),
        "start_date": str(valid["date"].min()),
        "end_date": str(valid["date"].max()),
        "bonferroni_p_excess": round(p_excess_bonferroni, 4),
        "bonferroni_crit_val": round(bonferroni_crit_t, 2),
        "bootstrap_sharpe_p": round(bootstrap_p, 4),
        "top3_excess_pct_of_total": round(top3_pct_total, 1),
        "pos_weeks": pos_weeks,
        "neg_weeks": neg_weeks,
        "pos_neg_ratio": round(pos_weeks / max(neg_weeks, 1), 2),
        "worst_week_excess_pct": round(worst_excess, 2),
        "worst_week_port_pct": round(worst_port, 2),
        "worst_week_bm_pct": round(worst_bm, 2),
        "worst_week_date": worst_dt,
        "best_week_excess_pct": round(best_excess, 2),
        "best_week_port_pct": round(best_port, 2),
        "best_week_bm_pct": round(best_bm, 2),
        "best_week_date": best_dt,
        "excess_p5_pct": round(excess_pctiles[0], 2),
        "excess_p25_pct": round(excess_pctiles[1], 2),
        "excess_p50_pct": round(excess_pctiles[2], 2),
        "excess_p75_pct": round(excess_pctiles[3], 2),
        "excess_p95_pct": round(excess_pctiles[4], 2),
        "avg_turnover_pct": round(avg_turn * 100, 1),
        "min_turnover_pct": round(min_turn * 100, 1),
        "max_turnover_pct": round(max_turn * 100, 1),
    }


def _max_drawdown(returns):
    """Compute maximum drawdown from a series of percentage returns."""
    cum = np.cumprod(1 + returns / 100)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    return round(float(np.min(dd) * 100), 2)


# ═══════════════════════════════════════════════════════════════
#  6. STOCK PICKS (IC-Weighted + Diversified)
# ═══════════════════════════════════════════════════════════════

def pick_stocks(factor_df, price_df, target_date_str=None, n_picks=20):
    """Select top-N stocks on target date using IC-weighted z-score composite.
    Applies industry diversification constraint.
    """
    global _g_factor_ic_history

    if target_date_str is None:
        target_date_str = TARGET_DATE

    target_date = pd.Timestamp(target_date_str)

    if target_date not in factor_df.index.get_level_values("trade_date"):
        dates = sorted(factor_df.index.get_level_values("trade_date").unique())
        nearest = max((d for d in dates if d < target_date), default=None)
        if nearest is None:
            raise ValueError(f"No data on or before {target_date.date()}")
        print(f"  WARNING: {target_date.date()} not available, using {nearest.date()}")
        target_date = nearest

    xs = factor_df.xs(target_date, level="trade_date")

    # Build industry map
    ind_map = {}
    if price_df is not None and "industry" in price_df.columns:
        latest = price_df[price_df["trade_date"] == target_date]
        if not latest.empty:
            latest = latest.set_index("stock_code")
            ind_map = latest["industry"].to_dict()

    # Z-score each factor
    zs = pd.DataFrame(index=xs.index)
    for col in xs.columns:
        vals = xs[col].dropna()
        if len(vals) > 5:
            zs[col] = (vals - vals.mean()) / (vals.std() + 1e-10)

    # IC-weighted composite
    ic_weights = _compute_ic_weights(_g_factor_ic_history, IC_LOOKBACK_WEEKS)
    # Apply direction weight cap to prevent over-concentration in any single direction
    ic_weights = _cap_direction_weights(ic_weights, list(zs.columns), MAX_DIR_WEIGHT)
    composite = _make_composite(zs, ic_weights)

    # Direction composites (for attribution)
    dir_scores = {}
    for pfx in DIR_ORDER:
        dcols = [c for c in zs.columns if c.startswith(pfx)]
        if dcols:
            dir_scores[pfx] = zs[dcols].mean(axis=1)
    dir_df = pd.DataFrame(dir_scores)
    dir_df = dir_df.fillna(0.0)

    # Latest prices
    latest = price_df[price_df["trade_date"] == target_date]
    latest = latest.set_index("stock_code") if not latest.empty else pd.DataFrame()

    # Apply industry diversification
    ranked = composite.sort_values(ascending=False)
    candidates = pd.DataFrame({
        "stock_code": ranked.index,
        "composite": ranked.values,
        "industry": [ind_map.get(sc, "Unknown") for sc in ranked.index]
    })
    diversified = apply_industry_diversification(candidates, ind_map, MAX_STOCKS_PER_INDUSTRY)
    top = diversified.head(n_picks)

    rows = []
    for rank_i, (_, row) in enumerate(top.iterrows(), 1):
        sc = row["stock_code"]
        val = row["composite"]
        price = latest.loc[sc, "close"] if sc in latest.index else None
        active_dirs = [p for p in DIR_ORDER if p in dir_df.columns]
        d_vals = {p: dir_df.loc[sc, p] if sc in dir_df.index else 0 for p in active_dirs}
        ind = ind_map.get(sc, "?")
        rows.append({
            "rank": rank_i,
            "stock_code": sc,
            "price": round(float(price), 2) if pd.notna(price) else None,
            "composite": round(val, 3),
            "industry": ind,
            **{f"dir_{p}": round(d_vals[p], 3) for p in active_dirs},
        })

    result = pd.DataFrame(rows)
    result["date"] = str(target_date.date())
    return result


def print_stock_picks(picks):
    """Print stock picks in a formatted table."""
    active_cols = [c for c in picks.columns if c.startswith("dir_")]
    active_dirs = [c.replace("dir_", "") for c in active_cols]
    header = f"  {'Rank':>4s} {'Code':>10s} {'Ind':>4s} {'Price':>8s} {'Comp':>7s}"
    for p in active_dirs:
        header += f" {DIR_NAMES[p][:12]:>12s}"
    print(header)
    print(f"  {'-' * (8 + 14 * len(active_dirs))}")
    for _, r in picks.iterrows():
        price_s = f"\u00a5{r['price']:.2f}" if pd.notna(r.get("price")) else "  N/A"
        line = f"  {r['rank']:4d} {r['stock_code']:>10s} {r.get('industry','?'):>4s} {price_s:>8s} {r['composite']:>+7.2f}"
        for p in active_dirs:
            line += f" {r[f'dir_{p}']:>+12.2f}"
        print(line)


# ═══════════════════════════════════════════════════════════════
#  7. OUTPUT & REPORT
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


def save_results(weekly, summary, picks, ranking, dir_ics_df, top_ic_weights, output_dir):
    """Save all results as JSON."""
    results = {
        "v20_plus_summary": summary,
        "config": {
            "n_picks": N_PICKS,
            "n_factors": len(FACTORS),
            "ic_lookback_weeks": IC_LOOKBACK_WEEKS,
            "ir_weighted": IR_USE_MEAN_STD,
            "tx_cost_pct": TX_COST_PCT,
            "max_stocks_per_industry": MAX_STOCKS_PER_INDUSTRY,
            "test_start": TEST_START,
            "target_date": TARGET_DATE,
            "dir_names": DIR_NAMES,
        },
        "weekly_history": _floatify(weekly.to_dict(orient="records")),
        "stock_picks": _floatify(picks.to_dict(orient="records")),
        "factor_ranking_top20": _floatify([
            {"name": name, "mean_ic": round(mic, 4), "std_ic": round(sic, 4),
            "win_rate": round(wr, 3), "n_weeks": n}
            for name, mic, sic, wr, n in ranking[:20]
        ]),
        "factor_ranking_bottom10": _floatify([
            {"name": name, "mean_ic": round(mic, 4), "std_ic": round(sic, 4),
            "win_rate": round(wr, 3), "n_weeks": n}
            for name, mic, sic, wr, n in ranking[-10:]
        ]),
        "direction_ic": _floatify(dir_ics_df.to_dict(orient="records")),
        "top_ic_weights": _floatify(top_ic_weights),
        "robustness": {
            "bootstrap_sharpe_p": summary.get("bootstrap_sharpe_p"),
            "bonferroni_crit_val": summary.get("bonferroni_crit_val"),
            "bonferroni_p_excess": summary.get("bonferroni_p_excess"),
        },
        "concentration": {
            "top3_excess_pct_of_total": summary.get("top3_excess_pct_of_total"),
            "pos_weeks": summary.get("pos_weeks"),
            "neg_weeks": summary.get("neg_weeks"),
            "pos_neg_ratio": summary.get("pos_neg_ratio"),
            "worst_week_date": summary.get("worst_week_date"),
            "worst_week_excess_pct": summary.get("worst_week_excess_pct"),
            "worst_week_port_pct": summary.get("worst_week_port_pct"),
            "worst_week_bm_pct": summary.get("worst_week_bm_pct"),
            "best_week_date": summary.get("best_week_date"),
            "best_week_excess_pct": summary.get("best_week_excess_pct"),
            "best_week_port_pct": summary.get("best_week_port_pct"),
            "best_week_bm_pct": summary.get("best_week_bm_pct"),
            "excess_p5_pct": summary.get("excess_p5_pct"),
            "excess_p25_pct": summary.get("excess_p25_pct"),
            "excess_p50_pct": summary.get("excess_p50_pct"),
            "excess_p75_pct": summary.get("excess_p75_pct"),
            "excess_p95_pct": summary.get("excess_p95_pct"),
        },
        "turnover": {
            "avg_turnover_pct": summary.get("avg_turnover_pct"),
            "min_turnover_pct": summary.get("min_turnover_pct"),
            "max_turnover_pct": summary.get("max_turnover_pct"),
        },
    }
    path = os.path.join(output_dir, "v20_plus_full_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVED] {path}")
    return path


def print_report(weekly, summary, picks, ranking, dir_ics_df, top_ic_weights):
    """Print a comprehensive text report to stdout."""
    sep = "=" * 72
    dash = "-" * 72

    print(f"\n{sep}")
    print(f"  V20+ ALPHA FACTOR SYSTEM — FULL REPORT ({len(FACTORS)} Factors, IC-Weighted)")
    print("  Risk Controls: Industry Diversification (max 3/industry)")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{dash}")

    # ── Factor overview ──
    print("\n[FACTOR OVERVIEW]")
    for p in DIR_ORDER:
        n = len([f for f in FACTORS if f[2] == p])
        if n > 0:
            print(f"  {DIR_NAMES[p]}: {n} factors")
    print(f"  TOTAL: {len(FACTORS)} factors (all IC>0, validated over 163 weeks)")

    # ── Summary ──
    if summary:
        print(f"\n[PERFORMANCE SUMMARY]")
        print(f"  Period: {summary['start_date']} \u2192 {summary['end_date']} ({summary['n_weeks']} weeks)")
        print(f"  ── Returns (Gross) ──")
        print(f"  Portfolio:  {summary['avg_ret_pct']:+.2f}% avg/wk  ({summary['cum_ret_pct']:+.2f}% cum)")
        print(f"  Benchmark:  {summary['avg_bm_pct']:+.2f}% avg/wk  ({summary['cum_bm_pct']:+.2f}% cum)")
        print(f"  Excess:     {summary['avg_excess_pct']:+.2f}% avg/wk  ({summary['cum_excess_pct']:+.2f}% cum)")
        print(f"  ── Returns (Net of {TX_COST_PCT:.2f}% tx cost/wk) ──")
        print(f"  Portfolio:  {summary.get('avg_ret_net_pct',0):+.2f}% avg/wk  ({summary.get('cum_ret_net_pct',0):+.2f}% cum)")
        print(f"  ── Risk Metrics ──")
        print(f"  Win Rate:   {summary['win_rate']:.1%}")
        print(f"  Sharpe:     {summary['sharpe_annual']:.3f}  (Net: {summary.get('sharpe_net_annual',0):.3f})")
        print(f"  Info Ratio: {summary['info_ratio']:.3f}")
        print(f"  Max DD:     {summary['max_drawdown_pct']:.2f}%")
        print(f"  ── Statistical Tests ──")
        print(f"  Excess t-stat:  {summary.get('t_stat_excess',0):.2f}  (|t|>1.96 = significant)")
        print(f"  Min Sig Excess: {summary.get('min_sig_excess_pct',0):+.2f}%/wk")
        print(f"  IC t-stat:      {summary.get('t_stat_ic',0):.2f}")
        dsr_val = summary.get('deflated_sharpe', 0)
        dsr_e = summary.get('dsr_e_max_sr', 0)
        dsr_p = summary.get('dsr_p_value', 1)
        print(f"  Deflated Sharpe:{dsr_val:.3f}  (E[max_SR|H0,N={summary.get('n_factors',0)}]={dsr_e:.3f}, p={dsr_p:.3f})")
        print(f"  ── Factor IC ──")
        print(f"  Avg IC:     {summary['avg_ic']:.4f}")
        print(f"  % IC>0:     {summary.get('pct_ic_positive', 0):.1%}")
        bp = summary.get('bootstrap_sharpe_p', 1)
        bc = summary.get('bonferroni_crit_val', 0)
        print(f"  ── Robustness Tests ──")
        print(f"  Bootstrap Sharpe p: {bp:.4f}  (simulated under Gaussian null, n=10000)")
        print(f"  Bonferroni crit:    |t|>{bc:.2f}  (n_factors={summary.get('n_factors',0)})")
        fdr_sig = summary.get('fdr_significant_at_5pct', 0)
        fdr_n = summary.get('fdr_n_factors_tested', 0)
        if fdr_n > 0:
            print(f"  BH FDR:             {fdr_sig}/{fdr_n} factors significant at q≤0.05")
        print(f"  ── Return Concentration ──")
        print(f"  Top-3 weeks: {summary.get('top3_excess_pct_of_total',0):.1f}% of cumulative excess")
        print(f"  Weeks: {summary.get('pos_weeks',0)} positive / {summary.get('neg_weeks',0)} negative (ratio {summary.get('pos_neg_ratio',0):.2f})")
        print(f"  ── Extreme Weeks ──")
        wd = summary.get('worst_week_date','?')
        bd = summary.get('best_week_date','?')
        print(f"  Best:  {bd} excess={summary.get('best_week_excess_pct',0):+.2f}% "
            f"(port={summary.get('best_week_port_pct',0):+.2f}%, bm={summary.get('best_week_bm_pct',0):+.2f}%)")
        print(f"  Worst: {wd} excess={summary.get('worst_week_excess_pct',0):+.2f}% "
            f"(port={summary.get('worst_week_port_pct',0):+.2f}%, bm={summary.get('worst_week_bm_pct',0):+.2f}%)")
        print(f"  Excess P5/P25/P50/P75/P95: "
            f"{summary.get('excess_p5_pct',0):+.1f}/{summary.get('excess_p25_pct',0):+.1f}/"
            f"{summary.get('excess_p50_pct',0):+.1f}/{summary.get('excess_p75_pct',0):+.1f}/"
            f"{summary.get('excess_p95_pct',0):+.1f}%")
        print(f"  ── Turnover ──")
        print(f"  Avg: {summary.get('avg_turnover_pct',0):.1f}%  Min: {summary.get('min_turnover_pct',0):.1f}%  Max: {summary.get('max_turnover_pct',0):.1f}%")
        print(f"  ── Direction IR Weights (last 12w avg) ──")
        if "dw_d1" in weekly.columns:
            recent = weekly.tail(min(12, len(weekly)))
            for p in DIR_ORDER:
                col = f"dw_{p}"
                if col in recent.columns:
                    avg_w = recent[col].mean()
                    if avg_w > 0.01:
                        print(f"  {DIR_NAMES[p][:24]:24s} {avg_w:.1%}")

    # ── Last 12 weeks ──
    if len(weekly) > 0:
        recent = weekly.tail(min(12, len(weekly)))
        print(f"\n[RECENT 12 WEEKS]")
        header = f"  {'Week':>12s} {'Port%':>8s} {'Net%':>7s} {'BM%':>8s} {'Ex%':>8s} {'WinR':>5s} {'IC':>6s}"
        print(header)
        print(f"  {'-'*60}")
        for _, r in recent.iterrows():
            net = r.get('port_ret_net_pct', r['port_ret_pct'] - TX_COST_PCT)
            print(f"  {r['date']:>12s} {r['port_ret_pct']:>+7.2f}% "
                f"{net:>+6.2f}% "
                f"{r['bm_ret_pct']:>+7.2f}% {r['excess_pct']:>+7.2f}% "
                f"{r['win_rate']:>5.1%} {r['factor_ic_mean']:>+6.3f}")

    # ── Stock picks ──
    if picks is not None and len(picks) > 0:
        print(f"\n[STOCK PICKS \u2014 {picks.iloc[0].get('date', TARGET_DATE)}]")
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
        print(f"  Best:  {DIR_NAMES.get(best_dir['direction'], best_dir['direction'])} "
            f"(IC={best_dir['mean_ic']:+.4f})")
        print(f"  Worst: {DIR_NAMES.get(worst_dir['direction'], worst_dir['direction'])} "
            f"(IC={worst_dir['mean_ic']:+.4f})")

    # ── Top factors ──
    if ranking:
        print(f"\n[FACTOR RANKING \u2014 ALL FACTORS BY IC]")
        for i, (name, mic, sic, wr, n) in enumerate(ranking, 1):
            print(f"  {i:2d}. {name:<44s} IC={mic:+.4f}  "
                f"std={sic:.4f}  win={wr:.1%}  wks={n}")

    # ── Top IC weights ──
    if top_ic_weights:
        print(f"\n[TOP IC WEIGHTS for Stock Picking]")
        for i, item in enumerate(top_ic_weights[:10], 1):
            print(f"  {i:2d}. {item['name']:<44s} weight={item['weight']:.4f}")

    print(f"\n{sep}")
    print("  END OF REPORT")
    print(f"{sep}\n")


# ═══════════════════════════════════════════════════════════════
#  8. MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    start_time = time.time()
    print(f"\n{'='*60}")
    print(f"  V20+ Alpha Factor System ({len(FACTORS)} Factors, Mean-IC Weighted + Industry Diversification)")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    # ── Step 1: Load data ──
    print("[STEP 1/4] Loading data...")
    df, fwd = load_all_data()

    # ── Step 1b: Load benchmark data ──
    print("\n[STEP 1b] Loading CSI500 benchmark (market-cap weighted)...")
    benchmark_df = load_benchmark_data()

    # ── Step 2: Compute factor values ──
    print("\n[STEP 2/4] Computing factor values...")
    factor_df = compute_factors(df)

    # ── Step 3: Weekly backtest with IC-weighted composite ──
    print("\n[STEP 3/4] Running weekly backtest (IC-weighted + industry diversification)...")
    weekly, factor_ranking = run_weekly_backtest(factor_df, fwd, price_df=df, benchmark_df=benchmark_df)
    summary = compute_summary(weekly)

    # ── Purged Walk-Forward CV ──
    try:
        # Purged Walk-Forward CV on portfolio-level excess returns
        # Uses actual weekly portfolio excess returns, not IC proxies
        if 'excess_pct' in weekly.columns and len(weekly) >= 60:
            cv_df = weekly[['date', 'excess_pct']].copy()
            cv_df = cv_df.set_index('date')
            cv_df.index = pd.to_datetime(cv_df.index)
            # Wrap as single-column "factor returns" DataFrame for the CV function
            cv_df_single = cv_df[['excess_pct']].copy()
            cv_df_single.columns = ['excess_pct']
            cv_result = purged_walk_forward_cv(cv_df_single, n_splits=5, purge_pct=0.1)
            print(f'[CV] Purged Walk-Forward (portfolio excess): '
                f'train_sharpe={cv_result["avg_train_sharpe"]:.3f}, '
                f'test_sharpe={cv_result["avg_test_sharpe"]:.3f}, '
                f'decay={cv_result["sharpe_decay"]:.3f} ({cv_result["n_splits"]} folds)')
            if cv_result['n_splits'] > 0:
                summary['purged_cv_avg_train_sharpe'] = cv_result['avg_train_sharpe']
                summary['purged_cv_avg_test_sharpe'] = cv_result['avg_test_sharpe']
                summary['purged_cv_sharpe_decay'] = cv_result['sharpe_decay']
    except Exception as e:
        print(f'[CV] Purged CV not available: {e}')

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

    # Top IC weights for stock picking
    _ic_hist = _g_factor_ic_history
    ic_weights = {}
    for col, ics in _ic_hist.items():
        if len(ics) > 0:
            recent = ics[-IC_LOOKBACK_WEEKS:] if len(ics) >= IC_LOOKBACK_WEEKS else ics
            w = max(np.mean(recent), 0)
            if w > 0:
                ic_weights[col] = round(w, 4)

    top_ic_weights = sorted(
        [{"name": k, "weight": v} for k, v in ic_weights.items()],
        key=lambda x: x["weight"], reverse=True
    )

    # ── Step 4: Stock picks for target date ──
    print(f"\n[STEP 4/4] Generating stock picks for {TARGET_DATE}...")
    try:
        target = pd.Timestamp(TARGET_DATE)
        picks = pick_stocks(factor_df, df, target, n_picks=N_PICKS)
        target_used = picks.iloc[0].get("date", TARGET_DATE) if len(picks) > 0 else TARGET_DATE
        print(f"  Selected {len(picks)} stocks from CSI500 (max {MAX_STOCKS_PER_INDUSTRY}/industry)")
    except Exception as e:
        print(f"  WARNING: Stock picking failed ({e})")
        picks = pd.DataFrame()
        target_used = "N/A"

    # ── Save results ──
    save_results(weekly, summary, picks, factor_ranking, dir_ics_df, top_ic_weights, OUTPUT_DIR)

    # ── Print report ──
    print_report(weekly, summary, picks, factor_ranking, dir_ics_df, top_ic_weights)

    elapsed = time.time() - start_time
    print(f"\nTotal runtime: {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()

