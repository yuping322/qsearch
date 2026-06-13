#!/usr/bin/env python3
"""
QuantGPT ↔ qsearch 因子交叉验证脚本

目的:
  定期验证 QuantGPT 回测发现的因子在 qsearch 实时数据中是否仍然有效。
  
流程:
  1. 从 daily_ic_entries 加载目标因子的 IC 数据
  2. 按年份计算 IC/IR/WinRate
  3. 与 QuantGPT 的基准值比较，输出验证状态
  
输出:
  - stdout: 表格报告
  - 如果 IC 显著恶化，输出警告

使用方法:
  python scripts/quantgpt_cross_validate.py

qsearch 项目地址: /Users/fengzhi/Downloads/git2/qsearch
"""
from __future__ import annotations

import sys
import os
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qsearch.governor.governor_db import GovernorDB

# Factors to monitor — QuantGPT v108 discoveries
MONITORED_FACTORS = [
    ("AmountStd", "rank(-ts_std(rank(amount), 20))"),
    ("Mom10", "ts_mean(returns, 10)"),
    ("Mom20", "ts_mean(returns, 20)"),
    ("Mom40", "ts_mean(returns, 40)"),
    ("CorrCV10", "rank(negate(ts_corr(close, volume, 10)))"),
    ("VolCorr", "rank(ts_corr(returns, volume, 20))"),
    ("LowVol20", "rank(-atr(20))"),
    ("VolAmt", "rank(amount/ts_mean(amount, 20))"),
]

# QuantGPT benchmarks (CSI500, 2026)
BENCHMARKS = {
    "AmountStd":  {"ic": 0.0158, "ir": 2.02, "direction": "positive"},
    "Mom10":      {"ic": 0.2587, "ir": 24.65, "direction": "positive"},
    "Mom20":      {"ic": 0.1710, "ir": 15.19, "direction": "positive"},
    "Mom40":      {"ic": 0.1153, "ir": 9.92, "direction": "positive"},
    "CorrCV10":   {"ic": -0.0686, "ir": -7.34, "direction": "negative"},
    "VolCorr":    {"ic": 0.0846, "ir": 10.47, "direction": "positive"},
    "LowVol20":   {"ic": 0.0221, "ir": 1.22, "direction": "positive"},
    "VolAmt":     {"ic": 0.1978, "ir": 13.34, "direction": "positive"},
}

TOLERANCE = {
    "ic_degradation": 0.3,     # IC > 30% drop from benchmark → alert
    "ir_degradation": 0.4,     # IR > 40% drop → alert
    "direction_flip": True,    # IC sign change → immediate alert
}


def load_ic_data(db: GovernorDB, expr: str, pool: str = "csi500") -> dict:
    """Load IC data for a factor, returning stats by year."""
    with db._get_conn() as conn:
        rows = conn.execute(
            "SELECT trade_date, ic_value FROM daily_ic_entries "
            "WHERE factor_expression = ? AND pool = ? "
            "ORDER BY trade_date",
            (expr, pool),
        ).fetchall()
    
    if not rows:
        # Try normalized expression
        norm_expr = expr.replace(" ", "")
        with db._get_conn() as conn:
            rows = conn.execute(
                "SELECT trade_date, ic_value FROM daily_ic_entries "
                "WHERE REPLACE(factor_expression, ' ', '') = ? AND pool = ? "
                "ORDER BY trade_date",
                (norm_expr, pool),
            ).fetchall()
    
    if not rows:
        return {"error": f"No IC data for {expr[:60]}"}
    
    by_year: dict[str, list[float]] = {}
    trade_dates: list[str] = []
    for r in rows:
        year = r["trade_date"][:4]
        if year not in by_year:
            by_year[year] = []
        by_year[year].append(float(r["ic_value"]))
        trade_dates.append(r["trade_date"])
    
    result = {}
    for year, ics in by_year.items():
        mean_ic = float(np.mean(ics))
        std_ic = float(np.std(ics)) if len(ics) > 1 else 0.001
        ir = float(mean_ic / std_ic * np.sqrt(252)) if std_ic > 1e-10 else 0
        wr = float(sum(1 for v in ics if v > 0) / len(ics))
        result[year] = {"mean_ic": mean_ic, "ir": ir, "win_rate": wr, "n": len(ics)}
    
    result["all_years"] = sorted(by_year.keys())
    result["total_n"] = len(trade_dates)
    result["date_range"] = f"{trade_dates[0]} ~ {trade_dates[-1]}"
    return result


def check_status(
    name: str,
    data: dict,
    benchmark: dict | None,
    latest_90d: dict | None,
) -> str:
    """Determine validation status."""
    if "error" in data:
        return "⚠️ NO DATA"
    
    if benchmark is None:
        return "ℹ️ NO BENCHMARK"
    
    # Get most recent year's data
    years = [y for y in data["all_years"] if y.isdigit()]
    if not years:
        return "⚠️ NO YEAR DATA"
    
    latest_year = years[-1]
    latest = data.get(latest_year, {})
    
    if not latest:
        return "⚠️ NO RECENT DATA"
    
    mean_ic = latest.get("mean_ic", 0)
    ir = latest.get("ir", 0)
    
    # Check direction flip
    bench_dir = benchmark.get("direction", "positive")
    if (bench_dir == "positive" and mean_ic < 0) or (bench_dir == "negative" and mean_ic > 0):
        return "🔴 DIRECTION FLIP"
    
    # Check IC degradation
    bench_ic = abs(benchmark.get("ic", 0))
    bench_ir = abs(benchmark.get("ir", 0))
    
    ic_ratio = abs(mean_ic) / bench_ic if bench_ic > 1e-6 else 1.0
    ir_ratio = abs(ir) / bench_ir if bench_ir > 1e-6 else 1.0
    
    if ic_ratio < (1 - TOLERANCE["ic_degradation"]) and ir_ratio < (1 - TOLERANCE["ir_degradation"]):
        # Also check 90d trend
        if latest_90d:
            ic_90d = latest_90d.get("mean_ic", 0)
            ir_90d = latest_90d.get("ir", 0)
            if abs(ic_90d) < bench_ic * 0.3:
                return "🔴 SIGNIFICANT DECAY"
        return "⚠️ MODERATE DECAY"
    
    if abs(ir) < 1.0:
        return "⚠️ LOW IR (<1.0)"
    
    return "✅ GOOD"


def format_row(name: str, data: dict, benchmark: dict | None, status: str) -> str:
    """Format one row of the cross-validation report."""
    if "error" in data:
        return f"  {name:15s} {'—':>8s} {'—':>8s} {'—':>7s} {'—':>7s} {'—':>8s} {status}"
    
    years = [y for y in data["all_years"] if y.isdigit()]
    years.sort()
    
    parts = [f"  {name:15s}"]
    
    # Latest year stats
    if years:
        ly = years[-1]
        stats = data.get(ly, {})
        parts.append(f"{stats.get('mean_ic', 0):>+8.4f}")
        parts.append(f"{stats.get('ir', 0):>+8.2f}")
        parts.append(f"{stats.get('win_rate', 0):>7.1%}")
        parts.append(f"{stats.get('n', 0):>6d}")
        parts.append(f"{ly:>7s}")
    else:
        parts.extend(["      —"] * 5)
    
    # Benchmark comparison
    if benchmark:
        bench_ic = benchmark.get("ic", 0)
        delta_pct = (abs(data.get(years[-1], {}).get("mean_ic", 0) - bench_ic)) / abs(bench_ic) * 100 if abs(bench_ic) > 1e-6 else 0
        parts.append(f"{bench_ic:>+8.4f}")
        parts.append(f"{delta_pct:>7.1f}%")
    else:
        parts.extend(["      —", "     —"])
    
    parts.append(f"{status:>20s}")
    return " ".join(parts)


def main():
    db = GovernorDB("governor.db")
    
    print("═" * 100)
    print("  QuantGPT ↔ qsearch 因子交叉验证报告")
    print(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  项目: qsearch (governor.db)")
    print("═" * 100)
    
    # Header
    print(f"\n  {'因子':>15s} {'最新IC':>8s} {'最新IR':>8s} {'Win%':>7s} {'n':>6s} {'年份':>7s} {'基准IC':>8s} {'偏差%':>7s} {'状态':>20s}")
    print(f"  {'-'*98}")
    
    alerts = []
    cross_pool_stats = {}
    
    for name, expr in MONITORED_FACTORS:
        data = load_ic_data(db, expr, "csi500")
        benchmark = BENCHMARKS.get(name)
        
        # Get latest 90d data for trend check
        latest_90d = None
        if "error" not in data:
            with db._get_conn() as conn:
                rows = conn.execute(
                    "SELECT ic_value FROM daily_ic_entries "
                    "WHERE factor_expression = ? AND pool = 'csi500' "
                    "AND trade_date >= date('now', '-90 days') "
                    "ORDER BY trade_date",
                    (expr.replace(" ", ""),),
                ).fetchall()
            if rows:
                ics = [float(r["ic_value"]) for r in rows]
                if ics:
                    mean_ic = float(np.mean(ics))
                    std_ic = float(np.std(ics)) if len(ics) > 1 else 0.001
                    ir = float(mean_ic / std_ic * np.sqrt(252)) if std_ic > 1e-10 else 0
                    latest_90d = {"mean_ic": mean_ic, "ir": ir}
        
        status = check_status(name, data, benchmark, latest_90d)
        print(format_row(name, data, benchmark, status))
        
        if "🔴" in status:
            alerts.append(f"  🔴 {name}: {status}")
        
        # Cross-pool stats
        if "error" not in data:
            pool_ics = {}
            for pool in ["csi500", "hs300", "csi1000", "csi2000", "sz50"]:
                pool_data = load_ic_data(db, expr, pool)
                if "error" not in pool_data:
                    years = [y for y in pool_data["all_years"] if y.isdigit()]
                    if years:
                        ly = years[-1]
                        pool_ics[pool] = pool_data.get(ly, {}).get("mean_ic", 0)
            cross_pool_stats[name] = pool_ics
    
    if alerts:
        print(f"\n  {'⚠'*3} 警告 {'⚠'*3}")
        for a in alerts:
            print(a)
    
    # Cross-pool summary
    print(f"\n\n  {'因子':>15s} {'csi500':>8s} {'hs300':>8s} {'csi1000':>8s} {'csi2000':>8s} {'sz50':>8s}")
    print(f"  {'-'*60}")
    for name, pools in cross_pool_stats.items():
        row = f"  {name:>15s}"
        for p in ["csi500", "hs300", "csi1000", "csi2000", "sz50"]:
            ic = pools.get(p, "—")
            if isinstance(ic, float):
                row += f"{ic:>+8.4f}"
            else:
                row += f"{'—':>8s}"
        print(row)
    
    # Summary
    good = sum(1 for name, _ in MONITORED_FACTORS 
               if "✅" in format_row(name, load_ic_data(db, expr), BENCHMARKS.get(name), "✅"))
    
    print(f"\n\n  总结: {len(MONITORED_FACTORS)} 个因子已验证")
    print(f"  {good} 个因子状态良好")
    print(f"  {len(alerts)} 个因子需关注")
    print(f"  完整报告: FACTOR_INVENTORY.md → 交叉验证报告")
    
    db.close()


if __name__ == "__main__":
    main()
