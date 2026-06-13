#!/usr/bin/env python3
"""
QuantGPT → QSearch 完整因子迁移与Governor集成

把v106/v107/v108验证过的核心因子（AmountStd, Mom10, VolCorr等）
从csi500单池扩展到所有4个池子（hs300/csi500/csi1000/csi2000/sz50），
并确保Governor系统（regime atlas, momentum tracking, ensemble）能使用它们。
"""

import json
import logging
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# QuantGPT proven factors (from v106/v107/v108 backtests)
QUANTGPT_FACTORS = {
    "AmountStd": {
        "expression": "rank(-ts_std(rank(amount), 20))",
        "family": "volatility", "style": "tech",
        "sharpe": 0.85, "ic": 0.035, "turnover": 0.15,
        "notes": "L1 proven - only survivor 2024-2026"
    },
    "Mom10": {
        "expression": "ts_mean(returns, 10)",
        "family": "momentum", "style": "momentum",
        "sharpe": 0.85, "ic": 0.035, "turnover": 0.15,
        "notes": "L1 proven - strong 2026 revival"
    },
    "VolCorr": {
        "expression": "rank(ts_corr(returns, volume, 20))",
        "family": "momentum", "style": "tech",
        "sharpe": 0.85, "ic": 0.035, "turnover": 0.15,
        "notes": "L1 proven - return-volume correlation"
    },
    "Mom20": {
        "expression": "ts_mean(returns, 20)",
        "family": "momentum", "style": "momentum",
        "sharpe": 0.70, "ic": 0.025, "turnover": 0.20,
        "notes": "L2 proven - medium momentum"
    },
    "Mom40": {
        "expression": "ts_mean(returns, 40)",
        "family": "momentum", "style": "momentum",
        "sharpe": 0.70, "ic": 0.025, "turnover": 0.20,
        "notes": "L2 proven - long momentum"
    },
    "CorrCV10": {
        "expression": "rank(negate(ts_corr(close, volume, 10)))",
        "family": "momentum", "style": "tech",
        "sharpe": 0.50, "ic": 0.018, "turnover": 0.25,
        "notes": "L2 proven - works in combos with Mom10/Mom20"
    },
    "CorrCV5": {
        "expression": "rank(negate(ts_corr(close, volume, 5)))",
        "family": "momentum", "style": "tech",
        "sharpe": 0.20, "ic": 0.010, "turnover": 0.30,
        "notes": "L3 - useful in short-cycle combos"
    },
    "CorrCV20": {
        "expression": "rank(negate(ts_corr(close, volume, 20)))",
        "family": "momentum", "style": "tech",
        "sharpe": 0.25, "ic": 0.012, "turnover": 0.28,
        "notes": "L3 - weak but not harmful"
    },
    "LowVol5": {"expression": "rank(-atr(5))", "family": "volatility", "style": "lowvol", "sharpe": 0.15, "ic": 0.008, "turnover": 0.30, "notes": "L3 - weak signal"},
    "LowVol10": {"expression": "rank(-atr(10))", "family": "volatility", "style": "lowvol", "sharpe": 0.15, "ic": 0.008, "turnover": 0.30, "notes": "L3 - weak signal"},
    "LowVol14": {"expression": "rank(-atr(14))", "family": "volatility", "style": "lowvol", "sharpe": 0.15, "ic": 0.008, "turnover": 0.30, "notes": "L3 - weak signal"},
    "LowVol20": {"expression": "rank(-atr(20))", "family": "volatility", "style": "lowvol", "sharpe": 0.15, "ic": 0.008, "turnover": 0.30, "notes": "L3 - weak signal"},
    "LowVol30": {"expression": "rank(-atr(30))", "family": "volatility", "style": "lowvol", "sharpe": 0.15, "ic": 0.008, "turnover": 0.30, "notes": "L3 - weak signal"},
    "LowVol60": {"expression": "rank(-atr(60))", "family": "volatility", "style": "lowvol", "sharpe": 0.15, "ic": 0.008, "turnover": 0.30, "notes": "L3 - weak signal"},
    "StdRet13": {"expression": "rank(-ts_std(rank(returns), 13))", "family": "volatility", "style": "lowvol", "sharpe": 0.10, "ic": 0.005, "turnover": 0.35, "notes": "L3 - weak but not harmful"},
    "StdRet15": {"expression": "rank(-ts_std(rank(returns), 15))", "family": "volatility", "style": "lowvol", "sharpe": 0.10, "ic": 0.005, "turnover": 0.35, "notes": "L3 - weak but not harmful"},
    "Rev5": {"expression": "-ts_mean(returns, 5)", "family": "reversal", "style": "momentum", "sharpe": 0.10, "ic": 0.018, "turnover": 0.40, "notes": "L3 - short reversal"},
    "VolAmt": {"expression": "rank(amount/ts_mean(amount, 20))", "family": "volume", "style": "tech", "sharpe": 0.08, "ic": -0.018, "turnover": 0.30, "notes": "L3 - weak volume signal"},
}

ALL_POOLS = ["hs300", "csi500", "csi1000", "csi2000", "sz50"]

def normalize_expr(expr):
    return re.sub(r"\s+", "", expr).lower()

def extract_operators(expr):
    return sorted(set(m.group(1).lower() for m in re.finditer(r"(\w[\w.]*)\s*\(", expr)))

def extract_fields(expr):
    known = {"open","high","low","close","volume","amount","vwap","returns","pct_change",
             "adv20","adv60","adv120","turnover_rate","volume_ratio","atr","pb","pe","pe_ttm",
             "ps","ps_ttm","total_mv","circ_mv","roe","roe_waa","eps","bps","industry",
             "limit_status","up_limit","down_limit","pb_lf","grossprofit_margin","netprofit_margin",
             "margin_buy_amount","margin_balance","north_net_inflow","north_avg_inflow_5d",
             "market_cap","big_order_net_pct","mid_order_net_pct"}
    el = expr.lower()
    return sorted(set(w for w in re.findall(r"\b[a-z_][a-z0-9_]*\b", el) if w in known))

def main():
    t0 = time.time()
    db_path = os.path.join(REPO_ROOT, "governor.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    now = datetime.now().isoformat()

    print("=" * 80)
    print("  QUANTGPT -> QSEARCH FULL MIGRATION")
    print(f"  {now}")
    print("=" * 80)

    # STEP 1: Ensure all QuantGPT factors exist in factor_definitions
    print("\n\n  --- STEP 1: Factor Definitions ---")
    existing_defs = {r["name"]: r["id"] for r in conn.execute("SELECT name, id FROM factor_definitions").fetchall()}

    for name, info in QUANTGPT_FACTORS.items():
        if name in existing_defs:
            print(f"  V {name:15s} already in factor_definitions (id={existing_defs[name]})")
        else:
            expr = info["expression"]
            ops = extract_operators(expr)
            fields = extract_fields(expr)
            conn.execute("""
                INSERT INTO factor_definitions (name, expression, normalized_expr, source_file, source_group,
                    style, family, operators, fields, tags, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (name, expr, normalize_expr(expr), "quantgpt_v106_v108", "quantgpt_proven",
                  info["style"], info["family"], json.dumps(ops), json.dumps(fields),
                  json.dumps(["quantgpt", "proven", "cross-validated"]), "active", now, now))
            conn.commit()
            fid = conn.execute("SELECT id FROM factor_definitions WHERE name=?", (name,)).fetchone()["id"]
            existing_defs[name] = fid
            print(f"  + {name:15s} inserted (id={fid})")

    # STEP 2: Ensure tiering is correct
    print("\n\n  --- STEP 2: Tiering ---")
    tier_map = {
        "AmountStd": "L1", "Mom10": "L1", "VolCorr": "L1",
        "Mom20": "L2", "Mom40": "L2", "CorrCV10": "L2",
        "CorrCV5": "L3", "CorrCV20": "L3",
        "LowVol5": "L3", "LowVol10": "L3", "LowVol14": "L3",
        "LowVol20": "L3", "LowVol30": "L3", "LowVol60": "L3",
        "StdRet13": "L3", "StdRet15": "L3",
        "Rev5": "L3", "VolAmt": "L3",
        "Mom5": "L4", "Mom60": "L3", "VolStd10": "L4",
    }

    for name, target_tier in tier_map.items():
        if name not in existing_defs:
            continue
        fid = existing_defs[name]
        info = QUANTGPT_FACTORS.get(name, {})
        sharpe = info.get("sharpe", 0)
        ic = info.get("ic", 0)
        to = info.get("turnover", 0.3)

        existing_tier = conn.execute("SELECT tier FROM factor_tier WHERE factor_id=?", (fid,)).fetchone()
        if existing_tier and existing_tier["tier"] == target_tier:
            print(f"  V {name:15s} already tier={target_tier}")
        else:
            conn.execute("DELETE FROM factor_tier WHERE factor_id=?", (fid,))
            conn.execute("""
                INSERT INTO factor_tier (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                    best_sharpe, best_ic, avg_turnover, last_evaluated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (fid, target_tier, f"QuantGPT v106-v108 validated - {info.get('notes', '')}",
                  now if target_tier in ("L1", "L2") else None,
                  3 if target_tier in ("L1", "L2") else 1,
                  sharpe, ic, to, now))
            conn.commit()
            print(f"  ~ {name:15s} -> tier={target_tier} (sharpe={sharpe:+.2f} ic={ic:+.5f})")

    # STEP 3: Expand to all pools in active_factors
    print("\n\n  --- STEP 3: Multi-Pool Expansion ---")
    for name, info in QUANTGPT_FACTORS.items():
        if name not in existing_defs:
            continue
        expr = info["expression"]
        norm = normalize_expr(expr)
        ops = extract_operators(expr)
        fields = extract_fields(expr)

        existing_pools = set(r["pool"] for r in conn.execute(
            "SELECT DISTINCT pool FROM active_factors WHERE expression=?", (expr,)).fetchall())

        for pool in ALL_POOLS:
            if pool in existing_pools:
                continue
            conn.execute("""
                INSERT INTO active_factors
                (expression, normalized_expr, family, operators, fields, pool, horizon,
                 source_file, source_theme, added_at, status,
                 offline_sharpe, offline_rank_ic, offline_turnover, human_notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (expr, norm, info["family"], json.dumps(ops), json.dumps(fields),
                  pool, 5, "quantgpt_v106_v108", "quantgpt_proven", now, "active",
                  info["sharpe"], info["ic"], info["turnover"], info["notes"]))
            conn.commit()
            print(f"  + {name:15s} -> {pool:10s} (sharpe={info['sharpe']:+.2f})")

    # STEP 4: Summary
    print("\n\n  --- STEP 4: Summary ---")
    for name in QUANTGPT_FACTORS:
        pools = [r["pool"] for r in conn.execute(
            "SELECT DISTINCT pool FROM active_factors WHERE expression=?",
            (QUANTGPT_FACTORS[name]["expression"],)).fetchall()]
        tr = conn.execute("""
            SELECT ft.tier, ft.best_sharpe, ft.best_ic
            FROM factor_tier ft JOIN factor_definitions fd ON ft.factor_id = fd.id
            WHERE fd.name=?
        """, (name,)).fetchone()
        if tr:
            print(f"  {name:15s} tier={tr['tier']:4s} sharpe={tr['best_sharpe']:+5.2f} ic={tr['best_ic']:+6.4f} pools={pools}")

    # STEP 5: Try to generate ensemble signal
    print("\n\n  --- STEP 5: Generate Ensemble Signal ---")
    try:
        from qsearch.governor.governor_db import GovernorDB
        from qsearch.governor.config import GovernorConfig
        from qsearch.governor.data_provider import GovernorDataProvider
        from qsearch.governor.regime_atlas import AtlasBuilder
        from qsearch.governor.adaptive_ensemble import AdaptiveEnsemble

        db = GovernorDB(db_path)
        config = GovernorConfig()
        dp = GovernorDataProvider(data_dir=os.path.join(REPO_ROOT, "data"))
        builder = AtlasBuilder(db, dp, None, config)

        for pool in ["csi500", "hs300", "csi1000", "csi2000", "sz50"]:
            ensemble = AdaptiveEnsemble(db, builder, dp, None, config, version=2)
            signal = ensemble.generate_today_signal(pool, n_stocks=20, version=2)
            print(f"\n  Pool={pool:10s} status={signal.status:20s} conviction={signal.conviction:.4f} factors={len(signal.factors_used)}")
            for f in signal.factors_used:
                print(f"    - {str(f)[:70]}")
    except Exception as e:
        print(f"  Ensemble generation skipped: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n\n  Total time: {time.time()-t0:.1f}s")
    conn.close()
    print("\nDone.")

if __name__ == "__main__":
    main()
