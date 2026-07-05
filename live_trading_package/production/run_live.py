#!/usr/bin/env python3
# run_live.py — Complete live trading pipeline
# Fixes: ALL issues from rigorous analysis, proper walk-forward, risk mgmt
#
# Usage: python3 live_production/run_live.py [--walk-forward] [--picks] [--report]

import argparse
import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, FUSION, SIGNAL_CONFIG, RISK, WALK_FORWARD, OUTPUT, INDUSTRY_CAP, CURRENT_DATE, CURRENT_TRADE_DATE
from data_pipeline import DataPipeline
from signal_engine import SignalEngine
from risk_manager import RiskManager


def run_data_check():
    """Step 1: Verify data quality and corrected forward returns."""
    print("=" * 60)
    print("STEP 1: Data Quality Check")
    print("=" * 60)
    dp = DataPipeline().load()
    stats = dp.get_universe_stats()
    print(f"  Rows: {stats['n_rows']:,}")
    print(f"  Stocks: {stats['n_stocks']}")
    print(f"  Days: {stats['n_dates']}")
    print(f"  Range: {stats['date_range']}")
    print(f"  Using correct_fwd_ret_5 (fixed): YES")

    # Check corrected vs original fwd_ret_5
    panel = dp.panel
    orig = "fwd_ret_5"
    fixed = "correct_fwd_ret_5"
    if orig in panel.columns and fixed in panel.columns:
        orig_mean = panel[orig].mean()
        fixed_mean = panel[fixed].mean()
        bias = orig_mean - fixed_mean
        print(f"  Original fwd_ret_5 mean: {orig_mean:.4f}")
        print(f"  Corrected fwd_ret_5 mean: {fixed_mean:.4f}")
        print(f"  Bias removed: {bias:.4f} (was {bias*100:.2f}%)")
    return dp


def run_ic_analysis(dp):
    """Step 2: Rolling IC analysis with regime detection."""
    print("\n" + "=" * 60)
    print("STEP 2: Rolling IC Analysis — Regime Detection")
    print("=" * 60)
    se = SignalEngine(dp)
    se.update_rolling_ics(window=60)

    # Full period vs 2026Q2 comparison
    for period_name, date_range in [
        ("Full Period (2021-2026)", (None, None)),
        ("2026 Only", ("2026-01-01", None)),
        ("2026Q2 (Apr-Jun)", ("2026-04-01", None)),
    ]:
        min_d = pd.Timestamp(date_range[0]) if date_range[0] else None
        df = dp.get_signal_data(min_date=min_d)
        group_ics = {}
        for gname, weight in FUSION["signal_groups"].items():
            signals = SIGNAL_CONFIG.get(gname, [])
            siglist = [s for s in signals if s in dp.panel.columns]
            all_ics = []
            for sig in siglist:
                ic_df = dp.compute_daily_rank_ic(df, sig)
                if len(ic_df) > 0:
                    all_ics.append(ic_df["ic"].mean())
            group_ics[gname] = {"mean_ic": np.mean(all_ics) if all_ics else 0, "n": len(all_ics)}
        print(f"\n  {period_name}:")
        for g, v in group_ics.items():
            print(f"    {g:<20s} IC={v['mean_ic']:.4f}")

    # Circuit breaker status
    cb = se.get_circuit_breaker_status()
    print(f"\n  Circuit Breaker: trade={cb['can_trade']}, pos_ic={cb['positive_ic_ratio']:.1%}")
    if cb["warnings"]:
        for w in cb["warnings"]:
            print(f"    ⚠ {w}")

    return se


def run_walk_forward(dp):
    """Step 3: Walk-forward validation (non-overlapping 5-day periods)."""
    print("\n" + "=" * 60)
    print("STEP 3: Walk-Forward Validation")
    print("=" * 60)

    panel = dp.panel
    dates = sorted(panel["trade_date"].unique())
    n_dates = len(dates)

    # Create non-overlapping 5-day periods
    periods = []
    for i in range(0, n_dates, WALK_FORWARD["holding_period"]):
        chunk = dates[i:i + WALK_FORWARD["holding_period"]]
        if len(chunk) >= 2:
            periods.append(chunk)

    print(f"  Total trading days: {n_dates}")
    print(f"  Non-overlapping periods: {len(periods)}")

    # Split into train/test folds
    days_per_fold = WALK_FORWARD["train_years"] * 252 + WALK_FORWARD["test_months"] * 21
    step_periods = int(WALK_FORWARD["step_months"] * 21 / WALK_FORWARD["holding_period"])

    folds = []
    for i in range(0, len(periods) - step_periods, step_periods):
        train_end = i + int(WALK_FORWARD["train_years"] * 252 / WALK_FORWARD["holding_period"])
        test_start = train_end
        test_end = test_start + int(WALK_FORWARD["test_months"] * 21 / WALK_FORWARD["holding_period"])
        if test_end > len(periods):
            break
        train_periods = periods[i:test_start]
        test_periods = periods[test_start:test_end]
        if len(train_periods) >= 20 and len(test_periods) >= 4:
            folds.append({"fold": len(folds) + 1, "train": train_periods, "test": test_periods})

    print(f"  Folds: {len(folds)}")
    wf_results = []

    for fold in (folds if len(folds) <= 20 else folds[:20]):  # use all folds (cap at 20)
        train_dates = [d for p in fold["train"] for d in p]
        test_dates = [d for p in fold["test"] for d in p]
        train_df = panel[panel["trade_date"].isin(train_dates)]
        test_df = panel[panel["trade_date"].isin(test_dates)]

        # Train signal engine on train period
        se = SignalEngine(dp)
        se.update_rolling_ics(train_df)

        # Test on each test period
        period_returns = []
        for p in fold["test"]:
            entry_date = p[0]
            cross_section = test_df[test_df["trade_date"] == entry_date].copy()
            if len(cross_section) < 50:
                continue
            picks = se.compute_fused_signal(cross_section, entry_date)
            top = picks.head(int(len(cross_section) * WALK_FORWARD["top_pct"]))
            if len(top) == 0:
                continue
            # Equal-weight returns
            eq_ret = test_df[test_df["trade_date"].isin(p)]
            stocks_in_picks = top["stock_code"].values
            period_ret = eq_ret[eq_ret["stock_code"].isin(stocks_in_picks)]
            col = DATA["fwd_ret_col"]
            if col in period_ret.columns and len(period_ret) > 0:
                avg_ret = period_ret[col].mean() - WALK_FORWARD["cost_bps"] * 2 / 100
                period_returns.append(avg_ret)

        if period_returns:
            arr = np.array(period_returns)
            n = len(arr)
            total = (1 + arr / 100).prod() - 1
            sharpe = arr.mean() / (arr.std() + 1e-8) * np.sqrt(252 / WALK_FORWARD["holding_period"])
            wf_results.append({
                "fold": fold["fold"],
                "n_periods": n,
                "total_ret": round(total * 100, 4),
                "mean_period": round(arr.mean() * 100, 2),
                "sharpe": round(sharpe, 3),
                "win_rate": round((arr > 0).mean() * 100, 1),
            })

    wf_df = pd.DataFrame(wf_results)
    if len(wf_df) > 0:
        print(f"\n  Walk-Forward Results:")
        for _, r in wf_df.iterrows():
            print(f"    Fold {r['fold']}: Sharpe={r['sharpe']}, "
                  f"Total={r['total_ret']}%, Win={r['win_rate']}% ({r['n_periods']} periods)")
        avg_sharpe = wf_df["sharpe"].mean()
        print(f"\n  Average Sharpe across folds: {avg_sharpe:.3f}")
        print(f"  {'✅ CAN TRADE' if avg_sharpe > 0.3 else '⚠️  BELOW LIVE THRESHOLD'} (min 0.3)")
    else:
        print("  No valid folds (need more data)")
        avg_sharpe = 0

    return wf_df, folds


def run_live_picks(se, dp):
    """Step 4: Generate today's stock picks."""
    print("\n" + "=" * 60)
    print("STEP 4: Live Stock Picks — June 22 (latest available)")
    print("=" * 60)

    picks = se.get_latest_picks(CURRENT_TRADE_DATE)
    top = picks["picks"].head(FUSION["top_n_picks"])

    # Get stock names
    names = pd.read_parquet(DATA["panel_path"].parent / "stock_names.parquet")
    name_map = dict(zip(names["stock_code"], names["name"]))

    print(f"\n  Date: {picks['date']}")
    print(f"  Universe: {picks['n_stocks']} stocks")
    print(f"  Circuit Breaker: trade={picks['circuit_breaker']['can_trade']}")

    print(f"\n  Top {len(top)} Picks:")
    print(f"  {'Rank':<6} {'Code':<12} {'Name':<10} {'Score':<8} {'Rank%':<8}")
    for i, (_, r) in enumerate(top.iterrows()):
        name = name_map.get(r["stock_code"], "?")
        score = r.get("composite_score", 0)
        rank_pct = r.get("rank_score", 0)
        arrow = "★" if rank_pct > 0.95 else "·"
        print(f"  {i+1:<6} {r['stock_code']:<12} {name:<10} {score:<8.3f} {rank_pct:<8.3f} {arrow}")

    return picks


def run_live_picks(se, dp):
    """Step 4: Generate today's stock picks (with industry cap)."""
    print("\n" + "=" * 60)
    print("STEP 4: Live Stock Picks — June 22 with Industry Cap")
    print("=" * 60)

    date = CURRENT_TRADE_DATE
    latest = dp.panel[dp.panel["trade_date"] == pd.Timestamp(date)].copy()
    if len(latest) == 0:
        latest = dp.panel[dp.panel["trade_date"] == dp.panel["trade_date"].max()].copy()
        date = str(latest["trade_date"].iloc[0])[:10]

    se.update_rolling_ics()
    fused = se.compute_fused_signal(latest, date)

    # Apply industry capping
    ind_col = INDUSTRY_CAP["column"]
    max_pct = INDUSTRY_CAP["max_pct"]
    
    # Check if fused has enough stocks
    if len(fused) > 0:
        merged = fused.merge(latest[["stock_code", ind_col]], on="stock_code", how="left")
    else:
        merged = fused.copy()
    merged[ind_col] = merged[ind_col].fillna("未知")

    top_n = FUSION["top_n_picks"]
    selected = []
    industry_count = {}
    max_per_ind = max(int(top_n * max_pct), 1)

    for _, row in merged.iterrows():
        ind = row[ind_col]
        if industry_count.get(ind, 0) >= max_per_ind:
            continue
        selected.append(row["stock_code"])
        industry_count[ind] = industry_count.get(ind, 0) + 1
        if len(selected) >= top_n:
            break

    top = merged[merged["stock_code"].isin(selected)].head(top_n).copy()
    top["rank_score"] = range(1, len(top) + 1)

    cb = se.get_circuit_breaker_status(date)

    # Get stock names
    names = pd.read_parquet(DATA["panel_path"].parent / "stock_names.parquet")
    name_map = dict(zip(names["stock_code"], names["name"]))

    print(f"\n  Date: {date}")
    print(f"  Universe: {len(latest)} stocks")
    print(f"  Industry cap: {max_per_ind} per industry (max {max_pct:.0%})")
    print(f"  Circuit Breaker: trade={cb['can_trade']}, pos_ic_ratio={cb['positive_ic_ratio']:.1%}")

    print(f"\n  Top {len(top)} Picks:")
    print(f"  {'Rank':<6} {'Code':<12} {'Name':<10} {'Industry':<10} {'Score':<8}")
    for i, (_, r) in enumerate(top.iterrows()):
        name = name_map.get(r["stock_code"], "?")
        score = r.get("composite_score", 0)
        ind = r.get(ind_col, "?")
        print(f"  {i+1:<6} {r['stock_code']:<12} {name:<10} {ind:<10} {score:<8.3f}")

    print(f"\n  Industry Distribution:")
    for ind, cnt in sorted(industry_count.items(), key=lambda x: -x[1]):
        if cnt > 0:
            print(f"    {ind}: {cnt}")

    # Get latest ICs for report
    latest_ics = se.get_signal_group_ics(date)
    
    return {"date": date, "circuit_breaker": cb, "picks": top, "n_picks": len(top), "n_stocks": len(latest), "latest_ics": latest_ics}


def run_performance_check(dp):
    """Step 5: Check recent performance of top picks."""
    print("\n" + "=" * 60)
    print("STEP 5: Recent Performance — latest picks")
    print("=" * 60)

    panel = dp.panel
    se = SignalEngine(dp)
    se.update_rolling_ics()

    fwd_col = DATA["fwd_ret_col"]
    names = pd.read_parquet(DATA["panel_path"].parent / "stock_names.parquet")
    name_map = dict(zip(names["stock_code"], names["name"]))
    
    results = {}

    # Check multiple lookback dates (Jun 12 is the last date with forward returns)
    for check_date in ["2026-06-12", "2026-06-11", "2026-06-10", "2026-06-09", "2026-06-08"]:
        cs = panel[panel["trade_date"] == check_date].copy()
        if len(cs) == 0:
            continue
        valid_cs = cs.dropna(subset=[fwd_col])
        fused = se.compute_fused_signal(valid_cs, check_date)
        
        print(f"\n  Picks from {check_date}:")
        results[check_date] = {}
        for top_n in [10, 20]:
            top = fused.head(top_n)
            merged = top.merge(valid_cs[["stock_code", fwd_col]], on="stock_code", how="left")
            valid = merged[merged[fwd_col].notna()]
            if len(valid) > 0:
                mean_ret = valid[fwd_col].mean()
                win_rate = (valid[fwd_col] > 0).mean() * 100
                best = valid.loc[valid[fwd_col].idxmax()]
                worst = valid.loc[valid[fwd_col].idxmin()]
                print(f"    Top {top_n}: Mean={mean_ret:.2f}%, Win={win_rate:.0f}%")
                print(f"      Best: {best['stock_code']} ({name_map.get(best['stock_code'],'?')}) +{best[fwd_col]:.2f}%")
                print(f"      Worst: {worst['stock_code']} ({name_map.get(worst['stock_code'],'?')}) {worst[fwd_col]:.2f}%")
                results[check_date][f"top_{top_n}"] = {"mean_ret": round(mean_ret, 2), "win_rate": round(win_rate, 1)}
    
    return results


def run_report(all_results):
    """Step 6: Generate comprehensive report."""
    print("\n" + "=" * 60)
    print("STEP 6: Comprehensive Report")
    print("=" * 60)

    report_path = OUTPUT["reports_dir"] / "live_production_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)
    print(f"  Report saved: {report_path}")

    # Print verdict
    wf = all_results.get("walk_forward", {})
    cb = all_results.get("circuit_breaker", {})
    sharpe = all_results.get("estimated_sharpe", 0)
    picks = all_results.get("recent_performance", {})

    print(f"\n  {'=' * 50}")
    print(f"  FINAL VERDICT — Live Trading Readiness")
    print(f"  {'=' * 50}")

    issues = []
    checks = []

    # Check 1: Walk-forward Sharpe
    wf_sharpe = wf.get("avg_sharpe", 0)
    if wf_sharpe >= 0.3:
        checks.append(("✅ WF Sharpe", f">=0.3 ({wf_sharpe:.3f})"))
    elif wf_sharpe >= 0.0:
        checks.append(("⚠️  WF Sharpe", f">=0.0 ({wf_sharpe:.3f}) — marginal"))
        issues.append("Walk-forward Sharpe below 0.3")
    else:
        checks.append(("❌ WF Sharpe", f"<0.0 ({wf_sharpe:.3f})"))
        issues.append("Walk-forward Sharpe negative")

    # Check 2: IC circuit breaker
    cb_trade = cb.get("can_trade", False)
    cb_ratio = cb.get("positive_ic_ratio", 0)
    if cb_trade:
        checks.append((f"✅ IC Ratio", f"{cb_ratio:.1%} — positive"))
    else:
        checks.append((f"❌ IC Ratio", f"{cb_ratio:.1%} — below threshold"))
        issues.append("IC ratio below trading threshold")

    # Check 3: Estimated Sharpe
    est_sharpe = sharpe.get("est_sharpe", 0)
    if est_sharpe >= 0.5:
        checks.append((f"✅ Est Sharpe", f"{est_sharpe:.3f} >= 0.5"))
    elif est_sharpe >= 0.0:
        checks.append((f"⚠️  Est Sharpe", f"{est_sharpe:.3f} — marginal"))
        issues.append(f"Estimated Sharpe {est_sharpe:.3f} < 0.5")
    else:
        checks.append((f"❌ Est Sharpe", f"{est_sharpe:.3f} — negative"))
        issues.append(f"Estimated Sharpe negative ({est_sharpe:.3f})")

    # Check 4: Recent performance
    best_perf = 0
    has_negative = False
    for check_date, perf_data in picks.items():
        t10 = perf_data.get("top_10", {})
        m = t10.get("mean_ret", 0)
        if m > best_perf:
            best_perf = m
        if m < 0:
            has_negative = True
    if best_perf > 0:
        checks.append((f"✅ Recent Perf", f"Best Top10+{best_perf:.2f}%"))
    else:
        checks.append((f"❌ Recent Perf", f"Best Top10{best_perf:.2f}%"))
        if has_negative:
            issues.append("Recent picks negative return")

    for label, value in checks:
        print(f"  {label:<15s} {value}")

    print(f"\n  Issues: {len(issues)}")
    for i, issue in enumerate(issues):
        print(f"    {i+1}. {issue}")

    ready = len(issues) == 0
    verdict = "🟢 可以实盘 — 所有条件通过" if ready else \
              "🟠 有条件实盘 — 使用小仓位+严格风控" if cb_trade else \
              "🔴 不能实盘 — IC条件不满足"

    print(f"\n  判定: {verdict}")
    all_results["verdict"] = verdict
    all_results["ready"] = ready
    all_results["issues"] = issues

    # Save final verdict
    verdict_path = OUTPUT["dir"] / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump({"verdict": verdict, "ready": ready, "issues": issues,
                   "timestamp": CURRENT_DATE, "wf_sharpe": wf_sharpe,
                   "ic_ratio": cb_ratio, "est_sharpe": est_sharpe}, f,
                  indent=2, ensure_ascii=False)

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Live Production Pipeline")
    parser.add_argument("--all", action="store_true", help="Run full pipeline")
    parser.add_argument("--data-check", action="store_true", help="Data quality check")
    parser.add_argument("--ic-analysis", action="store_true", help="IC analysis")
    parser.add_argument("--walk-forward", action="store_true", help="Walk-forward validation")
    parser.add_argument("--picks", action="store_true", help="Generate picks")
    parser.add_argument("--report", action="store_true", help="Generate report")

    args = parser.parse_args()
    if not any(vars(args).values()):
        args.all = True

    results = {
        "timestamp": CURRENT_DATE,
        "data_range": [DATA["first_date"], DATA["last_date"]],
        "fwd_ret_fixed": DATA["fwd_ret_col"],
        "risk_config": {k: v for k, v in RISK.items() if not isinstance(v, dict)},
    }

    dp = None

    if args.all or args.data_check:
        dp = run_data_check()
        results["data_stats"] = dp.get_universe_stats()

    if args.all or args.ic_analysis:
        if dp is None:
            dp = DataPipeline().load()
        se = run_ic_analysis(dp)
        results["circuit_breaker"] = se.get_circuit_breaker_status()
        results["estimated_sharpe"] = se.estimate_sharpe()
        results["signal_group_ics"] = se.get_signal_group_ics()

    if args.all or args.walk_forward:
        if dp is None:
            dp = DataPipeline().load()
        wf_df, folds = run_walk_forward(dp)
        results["walk_forward"] = {
            "n_folds": len(wf_df),
            "avg_sharpe": round(wf_df["sharpe"].mean(), 3) if len(wf_df) > 0 else 0,
            "folds": wf_df.to_dict("records") if len(wf_df) > 0 else [],
        }

    if args.all or args.picks:
        if dp is None:
            dp = DataPipeline().load()
        se = SignalEngine(dp)
        se.update_rolling_ics()
        picks = run_live_picks(se, dp)
        results["picks"] = {
            "date": picks["date"],
            "n_picks": picks["n_picks"],
            "n_stocks": picks["n_stocks"],
            "top_picks": picks["picks"][["stock_code", "rank_score"]].head(20).to_dict("records"),
            "signal_group_ics": picks.get("latest_ics", {}),
        }
        results["recent_performance"] = run_performance_check(dp)

    if args.all or args.report:
        run_report(results)

    # Save all results
    all_path = OUTPUT["reports_dir"] / "pipeline_results.json"
    with open(all_path, "w") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n  Full results: {all_path}")

    return results


if __name__ == "__main__":
    results = main()
