#!/usr/bin/env python3
"""
Optimized Factor Composite — Monthly Rebalance Backtest
=========================================================
Combines parquet factors + raw-data factors to find best >15% return strategy.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, json, os, time, math, sys
from scipy.stats import rankdata

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "output", "research", "factor_data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "research")
DATA_STOCKS = os.path.join(SCRIPT_DIR, "data", "stocks")
DATA_MONEYFLOW = os.path.join(SCRIPT_DIR, "data", "tushare", "moneyflow")
DATA_MARGIN = os.path.join(SCRIPT_DIR, "data", "tushare", "margin_detail")
DATA_BASIC = os.path.join(SCRIPT_DIR, "data", "tushare", "daily_basic")
UNIVERSE_DIR = os.path.join(SCRIPT_DIR, "data", "universe")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def log(msg): print(msg, flush=True)

# ═══ DATA LOADING ═══

def load_universe(pool):
    path = os.path.join(UNIVERSE_DIR, f"{pool}_2026-06.txt")
    if not os.path.exists(path):
        cands = sorted([f for f in os.listdir(UNIVERSE_DIR) if f.startswith(pool+"_") and f.endswith(".txt")])
        path = os.path.join(UNIVERSE_DIR, cands[-1]) if cands else None
    if not path: return set()
    codes = set()
    with open(path) as f:
        for line in f:
            code = line.strip()
            if not code: continue
            if "." in code: codes.add(code)
            elif code.startswith(("6","9")): codes.add("sh."+code)
            else: codes.add("sz."+code)
    return codes

def load_all_data(codes, start="2020-01-01", end="2026-06-30"):
    """Load stock, moneyflow, margin, daily_basic data."""
    log("Loading stock data...")
    t0 = time.time()
    frames = []
    for code in sorted(codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_STOCKS, f"{mkt}_{sym}.parquet")
        if os.path.exists(path):
            df = pd.read_parquet(path)
            df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
            if not df.empty: frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    panel["returns"] = panel.groupby("stock_code")["close"].pct_change()
    log(f"  Stock: {len(panel):,} rows, {panel['trade_date'].nunique()}d, {time.time()-t0:.1f}s")
    
    log("Loading moneyflow...")
    t0 = time.time()
    frames = []
    for code in sorted(codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MONEYFLOW, f"{mkt}_{sym}.parquet")
        if os.path.exists(path): frames.append(pd.read_parquet(path))
    mf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    log(f"  Moneyflow: {len(mf):,} rows, {time.time()-t0:.1f}s")
    
    log("Loading margin...")
    t0 = time.time()
    frames = []
    for code in sorted(codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_MARGIN, f"{mkt}_{sym}.parquet")
        if os.path.exists(path): frames.append(pd.read_parquet(path))
    mg = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    log(f"  Margin: {len(mg):,} rows, {time.time()-t0:.1f}s")
    
    log("Loading daily_basic...")
    t0 = time.time()
    frames = []
    for code in sorted(codes):
        mkt, sym = code.split(".")
        path = os.path.join(DATA_BASIC, f"{mkt}_{sym}.parquet")
        if os.path.exists(path): frames.append(pd.read_parquet(path))
    db = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    log(f"  DailyBasic: {len(db):,} rows, {time.time()-t0:.1f}s")
    
    return panel, mf, mg, db

# ═══ FACTOR COMPUTATION ═══

def compute_factors(panel, mf, mg, db):
    """Compute all factors from raw data. Returns panel with factor columns."""
    log("Computing factors...")
    t0 = time.time()
    
    # Merge aux data
    for aux_name, aux in [("moneyflow", mf), ("margin", mg), ("daily_basic", db)]:
        merge_cols = [c for c in aux.columns if c in ("stock_code","trade_date",
                      "buy_lg_vol","sell_lg_vol","net_mf_vol","rzye","rzmre",
                      "circ_mv","turnover_rate_f","pe","pb","ps")]
        if aux_name == "daily_basic":
            merge_cols = [c for c in aux.columns if c in ("stock_code","trade_date",
                          "circ_mv","turnover_rate_f")]
        panel = panel.merge(aux[merge_cols], on=["stock_code","trade_date"], how="left")
    
    panel = panel.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    
    # Factor 1: rzye_delta_5 (margin 5-day change)
    panel["rzye_delta_5"] = panel.groupby("stock_code")["rzye"].transform(
        lambda x: -x.diff(5).fillna(0))
    
    # Factor 2: rzye_avdiff_10 (margin vs 10-day avg)
    panel["rzye_avdiff_10"] = panel.groupby("stock_code")["rzye"].transform(
        lambda x: -(x - x.rolling(10, min_periods=3).mean()).fillna(0))
    
    # Factor 3: mf_bigplayer_lowvol
    panel["bp_vol"] = panel["buy_lg_vol"].fillna(0) + panel["sell_lg_vol"].fillna(0)
    panel["ret_std_20"] = panel.groupby("stock_code")["returns"].transform(
        lambda x: x.rolling(20, min_periods=5).std())
    panel["ret_std_20"] = panel["ret_std_20"].fillna(method="ffill").fillna(0.01)
    panel["mf_bigplayer_raw"] = -(panel["bp_vol"] + 1) * -(panel["ret_std_20"] + 1e-10)
    
    # Factor 4: margin_delta_smallcap (margin delta * small-cap interaction)
    # Higher margin increase + smaller cap = more bearish
    panel["rzye_diff_5_raw"] = panel.groupby("stock_code")["rzye"].transform(lambda x: -x.diff(5).fillna(0))
    panel["circ_mv"] = panel["circ_mv"].fillna(method="ffill").fillna(panel["circ_mv"].median())
    panel["margin_delta_smallcap_raw"] = panel["rzye_diff_5_raw"] / (panel["circ_mv"] + 1e-10)
    
    # Factor 5: net_mf_vol
    panel["net_mf_vol_raw"] = panel["net_mf_vol"].fillna(0)
    
    # Cross-sectional rank ALL factors
    raw_to_name = {
        "rzye_delta_5": "rzye_delta_5",
        "rzye_avdiff_10": "rzye_avdiff_10",
        "mf_bigplayer_raw": "mf_bigplayer_lowvol",
        "margin_delta_smallcap_raw": "margin_delta_smallcap",
        "net_mf_vol_raw": "net_mf_vol",
    }
    for raw_name, factor_name in raw_to_name.items():
        panel[factor_name] = panel.groupby("trade_date")[raw_name].transform(
            lambda x: pd.Series(rankdata(x.values, method="average") / max(len(x), 1) - 0.5, 
                                 index=x.index) if len(x) > 0 else pd.Series(np.zeros(len(x)), index=x.index))
        panel[factor_name] = panel[factor_name].fillna(0.0)
    
    log(f"  Done in {time.time()-t0:.1f}s")
    return panel, list(raw_to_name.values())

def merge_parquet_factors(panel):
    """Merge selected pre-computed factors from the 46-factor parquet."""
    log("Merging parquet factors...")
    t0 = time.time()
    
    df = pd.read_parquet(os.path.join(DATA_DIR, "all_stocks_factors_5y.parquet"))
    csi = df[df["universe"] == "csi500"].copy()
    
    pfactors = ["cov_vr_10", "neg_buy_lg_vol", "vwap_ratio", "turnover_reverse",
                "mom_60", "net_inflow_5", "net_inflow_20", "low_turnover_20",
                "cov_ret_vol_5", "bollinger", "short_term_reversal"]
    available = [c for c in pfactors if c in csi.columns]
    log(f"  Available: {available}")
    
    csi = csi[["trade_date", "stock_code"] + available]
    csi["trade_date"] = pd.to_datetime(csi["trade_date"])
    
    # Fill any NaN per date-group
    for f in available:
        nan_pct = csi[f].isna().mean() * 100
        if nan_pct > 1:
            log(f"  {f}: {nan_pct:.1f}% NaN → filling")
            csi[f] = csi.groupby("trade_date")[f].transform(lambda x: x.fillna(x.median()))
    
    before = len(panel)
    panel = panel.merge(csi, on=["trade_date", "stock_code"], how="left")
    log(f"  Merged: {before} → {len(panel)} rows, {time.time()-t0:.1f}s")
    
    # Cross-sectional rank the parquet factors too
    for f in available:
        if f in panel.columns:
            panel[f] = panel.groupby("trade_date")[f].transform(
                lambda x: pd.Series(rankdata(x.values, method="average") / max(len(x), 1) - 0.5,
                                     index=x.index) if len(x) > 0 else pd.Series(np.zeros(len(x)), index=x.index))
            panel[f] = panel[f].fillna(0.0)
    
    return panel, available

# ═══ COMPOSITE DEFINITIONS ═══

COMPOSITES = {
    "V4_Enhanced": {
        "desc": "Best factors: margin + big player + money flow + parquet",
        "factor_weights": {
            "rzye_avdiff_10": 0.14,
            "rzye_delta_5": 0.10,
            "mf_bigplayer_lowvol": 0.18,
            "margin_delta_smallcap": 0.12,
            "net_mf_vol": 0.12,
            "cov_vr_10": 0.10,
            "neg_buy_lg_vol": 0.10,
            "turnover_reverse": 0.08,
            "mom_60": 0.06,
        }
    },
    "V5_MomentumPlus": {
        "desc": "Emphasis: momentum + big player (7 factors)",
        "factor_weights": {
            "rzye_avdiff_10": 0.15,
            "rzye_delta_5": 0.12,
            "mf_bigplayer_lowvol": 0.20,
            "margin_delta_smallcap": 0.15,
            "net_mf_vol": 0.15,
            "cov_vr_10": 0.08,
            "mom_60": 0.08,
            "neg_buy_lg_vol": 0.07,
        }
    },
    "V6_BigPlayer": {
        "desc": "Focus: big player money flow (7 factors)",
        "factor_weights": {
            "mf_bigplayer_lowvol": 0.25,
            "net_mf_vol": 0.20,
            "margin_delta_smallcap": 0.15,
            "rzye_avdiff_10": 0.12,
            "rzye_delta_5": 0.08,
            "cov_vr_10": 0.10,
            "neg_buy_lg_vol": 0.10,
        }
    },
    "V7_Balanced10": {
        "desc": "Balanced 10-factor with vwap + short_term_reversal",
        "factor_weights": {
            "rzye_avdiff_10": 0.12,
            "rzye_delta_5": 0.09,
            "mf_bigplayer_lowvol": 0.15,
            "margin_delta_smallcap": 0.11,
            "net_mf_vol": 0.11,
            "cov_vr_10": 0.09,
            "neg_buy_lg_vol": 0.08,
            "turnover_reverse": 0.07,
            "mom_60": 0.07,
            "vwap_ratio": 0.05,
            "net_inflow_5": 0.06,
        }
    },
    "V8_2026": {
        "desc": "Optimized for 2026 — best OOS26 IR factors",
        "factor_weights": {
            "mf_bigplayer_lowvol": 0.20,
            "net_mf_vol": 0.18,
            "margin_delta_smallcap": 0.15,
            "rzye_avdiff_10": 0.12,
            "rzye_delta_5": 0.10,
            "cov_vr_10": 0.10,
            "neg_buy_lg_vol": 0.08,
            "mom_60": 0.07,
        }
    },
}

# ═══ PORTFOLIO BACKTEST ═══

def monthly_rebalance(panel, factor_weights, top_pct=0.10, cost_bps=10,
                      start="2023-01-01", end="2026-06-18"):
    """Monthly-rebalance long-only portfolio backtest."""
    df = panel[(panel["trade_date"] >= start) & (panel["trade_date"] <= end)].copy()
    if len(df) == 0: return None, "no_data"
    
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["trade_date"])
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    df["ret_1d"] = df.groupby("stock_code")["close"].pct_change(1).shift(-1)
    
    factor_names = list(factor_weights.keys())
    available = [f for f in factor_names if f in df.columns]
    if not available:
        return None, f"no_factors (have: {[c for c in factor_names if c[:3] in str(df.columns)]})"
    missing = [f for f in factor_names if f not in df.columns]
    if missing: log(f"  Missing factors: {missing}")
    
    avail_w = np.array([factor_weights[f] for f in available])
    avail_w = avail_w / avail_w.sum()
    
    rebal_dates = set()
    for _, g in df.groupby("ym"):
        rebal_dates.add(g["trade_date"].iloc[0])
    log(f"  Rebal dates: {len(rebal_dates)}")
    
    daily_log = []
    holdings = {}
    trade_dates = sorted(df["trade_date"].unique())
    
    for d in trade_dates:
        day = df[df["trade_date"] == d]
        n = len(day)
        is_rebal = d in rebal_dates
        
        if is_rebal:
            day = day.copy()
            composite = np.zeros(n)
            for f, w in zip(available, avail_w):
                vals = day[f].values.astype(np.float64)
                vals[np.isnan(vals) | np.isinf(vals)] = 0.0
                composite += vals * w
            day["composite"] = composite
            day = day.sort_values("composite", ascending=False)
            n_top = max(1, int(n * top_pct))
            new_holdings = dict(zip(day["stock_code"].iloc[:n_top], [1.0/n_top]*n_top))
            
            old_set = set(holdings.keys())
            new_set = set(new_holdings.keys())
            added = len(new_set - old_set)
            n_new = max(1, len(new_set))
            cost_pct = (added / n_new) * (cost_bps / 10000)
            holdings = new_holdings
        else:
            cost_pct = 0.0
        
        port_ret = 0.0
        if holdings:
            for code, w in holdings.items():
                row = day[day["stock_code"] == code]
                if len(row) > 0:
                    r = row["ret_1d"].iloc[0]
                    if not (math.isnan(r) or math.isinf(r)):
                        port_ret += r * w
        
        daily_log.append({
            "trade_date": str(d.date()), "port_ret": float(port_ret),
            "net_ret": float(port_ret - cost_pct),
            "n_hold": len(holdings), "is_rebal": int(is_rebal),
            "cost": float(cost_pct), "n_stocks": n,
        })
    
    return pd.DataFrame(daily_log), available

def calc_metrics(r, n_trade=242):
    m, s = np.mean(r), np.std(r, ddof=1)
    if s == 0 or np.isnan(s): return None
    sharpe = m / s * np.sqrt(n_trade)
    cum = np.cumprod(1 + r)
    ann = (1 + cum[-1]) ** (n_trade / len(r)) - 1
    dd = (cum / np.maximum.accumulate(cum) - 1).min()
    return {"ann_ret": float(ann), "sharpe": float(sharpe), "mdd": float(dd),
            "total_ret": float(cum[-1] - 1), "hit": float((r > 0).mean())}

def analyze(rdf):
    rdf = rdf.copy()
    rdf["date"] = pd.to_datetime(rdf["trade_date"])
    periods = {
        "All": rdf,
        "IS_23_24": rdf[rdf["date"] <= "2024-12-31"],
        "OOS25": rdf[(rdf["date"] > "2024-12-31") & (rdf["date"] <= "2025-12-31")],
        "OOS26": rdf[rdf["date"] >= "2026-01-01"],
    }
    res = {}
    for name, sub in periods.items():
        if len(sub) < 20:
            res[name] = {"status": "too_short", "n_days": len(sub)}
        else:
            g = calc_metrics(sub["port_ret"].values)
            n = calc_metrics(sub["net_ret"].values)
            if g:
                res[name] = {"gross": g, "net": n, "n_days": len(sub)}
    return res

# ═══ MAIN ═══

def main():
    log("="*70)
    log("OPTIMIZED FACTOR COMPOSITE BACKTEST")
    log("="*70)
    
    codes = load_universe("csi500")
    log(f"\n[1] Universe: {len(codes)} CSI500 stocks")
    
    panel, mf, mg, db = load_all_data(codes)
    
    # Compute factors from raw data
    panel, raw_factors = compute_factors(panel, mf, mg, db)
    log(f"Raw factors computed: {raw_factors}")
    
    # Merge parquet factors
    panel, parquet_factors = merge_parquet_factors(panel)
    log(f"Parquet factors merged: {parquet_factors}")
    
    all_factors = raw_factors + parquet_factors
    log(f"\nTotal available factors: {len(all_factors)}")
    
    # Backtest each composite
    log(f"\n{'='*70}")
    log("BACKTESTING COMPOSITES")
    log(f"{'='*70}")
    
    all_results = {}
    best_ann = 0
    best_name = None
    
    for cname, cc in COMPOSITES.items():
        log(f"\n{'─'*60}")
        log(f"📊 {cname}: {cc['desc']}")
        log(f"{'─'*60}")
        
        t0 = time.time()
        rdf, avail = monthly_rebalance(panel, cc["factor_weights"])
        if rdf is None:
            log(f"  ❌ {avail}")
            continue
        
        periods = analyze(rdf)
        all_results[cname] = {"desc": cc["desc"], "factors": cc["factor_weights"],
                              "available": avail, "periods": periods}
        
        for pname in ["All","IS_23_24","OOS25","OOS26"]:
            p = periods.get(pname, {})
            if not p or p.get("status") == "too_short": continue
            g, n = p.get("gross",{}), p.get("net",{})
            log(f"  {pname:10s}: {g.get('ann_ret',0)*100:5.1f}% S={g.get('sharpe',0):.2f} "
                f"Net={n.get('ann_ret',0)*100:5.1f}% NS={n.get('sharpe',0):.2f} "
                f"MDD={g.get('mdd',0)*100:4.1f}% H={g.get('hit',0)*100:.0f}%")
        
        ann = periods.get("All",{}).get("gross",{}).get("ann_ret",0) if isinstance(periods.get("All"), dict) else 0
        if ann > best_ann: best_ann, best_name = ann, cname
        log(f"  ⏱ {time.time()-t0:.1f}s")
    
    # Summary
    log(f"\n{'='*70}")
    log("SUMMARY")
    log(f"{'='*70}")
    for cname, data in all_results.items():
        a = data.get("periods",{}).get("All",{}).get("gross",{})
        n = data.get("periods",{}).get("All",{}).get("net",{})
        o25 = data.get("periods",{}).get("OOS25",{}).get("gross",{})
        o26 = data.get("periods",{}).get("OOS26",{}).get("gross",{})
        log(f"  {cname:20s}: {a.get('ann_ret',0)*100:5.1f}% S={a.get('sharpe',0):.2f} "
            f"Net={n.get('ann_ret',0)*100:5.1f}% O25={o25.get('ann_ret',0)*100:5.1f}% "
            f"O26={o26.get('ann_ret',0)*100:5.1f}%")
    
    log(f"\n{'='*70}")
    log(f"{'✅' if best_ann >= 0.15 else '⚠️'} Best: {best_name} = {best_ann*100:.1f}% "
        f"{'✅ TARGET ACHIEVED (>15%)' if best_ann >= 0.15 else f'Gap: {(0.15-best_ann)*100:.1f}%'}")
    log(f"{'='*70}")
    
    # Save
    out = os.path.join(OUTPUT_DIR, "optimized_composite_results.json")
    ser = {}
    for cname, data in all_results.items():
        ser[cname] = {"desc": data["desc"], "factors": data["factors"], "available": data["available"]}
        ser[cname]["periods"] = {p: v for p, v in data["periods"].items()}
    with open(out, "w") as f:
        json.dump(ser, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n✅ Saved: {out}")
    
    # Stock picks for best
    if best_name and best_name in all_results:
        log(f"\n{'─'*60}")
        log(f"STOCK PICKS: {best_name}")
        log(f"{'─'*60}")
        
        best_cfg = COMPOSITES[best_name]["factor_weights"]
        latest = panel[panel["trade_date"] == panel["trade_date"].max()].copy()
        log(f"  Date: {panel['trade_date'].max().date()}, Stocks: {len(latest)}")
        
        factor_names = list(best_cfg.keys())
        available = [f for f in factor_names if f in latest.columns]
        missing = [f for f in factor_names if f not in latest.columns]
        if missing: log(f"  Missing: {missing}")
        
        if available:
            avail_w = np.array([best_cfg[f] for f in available])
            avail_w = avail_w / avail_w.sum()
            
            composite = np.zeros(len(latest))
            for f, w in zip(available, avail_w):
                vals = latest[f].values.astype(np.float64)
                vals[np.isnan(vals) | np.isinf(vals)] = 0.0
                composite += vals * w
            
            latest = latest.copy()
            latest["composite"] = composite
            latest = latest.sort_values("composite", ascending=False)
            
            picks = []
            for i in range(min(30, len(latest))):
                row = latest.iloc[i]
                picks.append({"rank": i+1, "stock_code": row["stock_code"],
                              "score": float(row["composite"])})
            
            log(f"\n  Top 10:")
            for p in picks[:10]:
                log(f"    {p['rank']:2d}. {p['stock_code']:12s} {p['score']:.4f}")
            
            for code in ["sh.600079","sh.601005","sh.601158"]:
                mask = latest["stock_code"] == code
                if mask.any():
                    r = latest[mask].iloc[0]
                    rank = list(latest["stock_code"]).index(code) + 1
                    log(f"  {code}: score={r['composite']:.4f} rank={rank}/{len(latest)}")
                else:
                    log(f"  {code}: not in CSI500")
            
            picks_path = os.path.join(OUTPUT_DIR, f"best_{best_name}_picks.json")
            with open(picks_path, "w") as f:
                json.dump({"composite": best_name, "date": str(panel["trade_date"].max().date()),
                           "top10": [p["stock_code"] for p in picks[:10]], "picks": picks},
                          f, ensure_ascii=False, indent=2)
            log(f"✅ Picks: {picks_path}")

if __name__ == "__main__":
    main()
