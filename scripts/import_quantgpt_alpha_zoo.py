"""import_quantgpt_alpha_zoo.py — 将 QuantGPT 的 alpha_zoo 因子导入 qsearch 分层系统。

用法:
    python scripts/import_quantgpt_alpha_zoo.py [--dry-run] [--min-sharpe 0.0]

策略:
    - 只导入不在 qsearch factor_definitions 中的因子
    - 用 QuantGPT 的评估数据(sharpe/ic/half-life)做初始分层
    - 初始分层规则:
        sharpe >= 0.5 AND sharpe < 5.0 且 ic_half_life > 20 → L2 (候选)
        sharpe >= 0.5 AND sharpe < 5.0                  → L3 (观察)
        sharpe >= 0.3 AND sharpe < 0.5                   → L4 (库存)
        sharpe >= 5.0 (inflated)                         → L4 (库存, 存疑)
        sharpe < 0.3                                     → L4 (库存)
"""

import argparse
import json
import hashlib
import logging
import os
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def assign_tier(sharpe, ic_half_life):
    """基于 QuantGPT 的评估分数做初始分层。"""
    if sharpe is None:
        return "L4", "No evaluation data"
    if sharpe >= 5.0:
        return "L4", "Inflated sharpe (>=5.0), suspected overfit"
    if sharpe >= 0.5:
        if ic_half_life and ic_half_life > 20:
            return "L2", f"sharpe={sharpe:.3f}, half_life={ic_half_life:.0f}d"
        return "L3", f"sharpe={sharpe:.3f}, pending half-life verification"
    if sharpe >= 0.3:
        return "L4", f"sharpe={sharpe:.3f}, weak signal"
    return "L4", f"sharpe={sharpe:.3f}, below threshold"


def detect_style(name, expr):
    """Detect factor style category."""
    style_keywords = {
        "value": {"pe", "pb", "ps", "value", "book", "yield", "bps", "nav"},
        "momentum": {"momentum", "reversal", "trend", "ts_av_diff", "returns", "ts_sum"},
        "quality": {"roe", "roa", "profit", "margin", "ocf", "eps", "earnings"},
        "lowvol": {"ts_std", "atr", "low_vol", "beta", "vari"},
        "size": {"market_cap", "cap", "size", "total_mv"},
        "growth": {"growth", "yoy", "netprofit_yoy", "revenue_yoy"},
        "volume": {"volume", "turnover_rate", "amount", "adv", "vol_std"},
        "correlation": {"ts_corr", "corr"},
        "technical": {"macd", "rsi", "obv", "boll", "ema", "vpd", "money_flow"},
        "crossasset": {"north_flow", "margin_balance", "margin_buy", "lhb"},
    }
    tokens = set(re.findall(r'\b[a-z_][a-z0-9_]*\b', expr.lower()))
    tokens |= set(re.findall(r'\b[a-z_][a-z0-9_]*\b', name.lower()))
    scores = {}
    for style, keywords in style_keywords.items():
        score = sum(1 for kw in keywords if kw in tokens)
        scores[style] = score
    best = max(scores, key=scores.get) if scores else "tech"
    return best if scores.get(best, 0) > 0 else "tech"


def detect_family(operators):
    """Detect operator family."""
    op_set = set(o.lower() if isinstance(o, str) else str(o) for o in (operators or []))
    family_map = {
        "momentum": {"ts_delta", "ts_av_diff", "ts_sum"},
        "reversal": {"negate"},
        "value": {"indneutralize"},
        "volatility": {"ts_std", "ts_zscore", "vari", "autocorr"},
        "smoothing": {"ts_mean", "decay_linear", "ema", "sma", "wma"},
        "cross_sectional": {"rank", "zscore", "scale", "group_rank", "indneutralize"},
        "technical": {"vpd", "atr", "boll_lower", "boll_upper"},
        "window_agg": {"ts_shift", "ts_max", "ts_min", "ts_quantile", "ts_argmax"},
        "transform": {"abs", "log", "sqrt", "tanh", "sigmoid", "sign_power", "clip"},
        "arithmetic": {"add", "sub", "mul", "div", "product"},
        "correlation": {"ts_corr", "ts_cov", "ts_corr"},
    }
    for family, ops in family_map.items():
        if op_set & ops:
            return family
    return "unknown"


def extract_operators(expr):
    ops = set()
    for m in re.finditer(r'(\w+)\s*\(', expr):
        ops.add(m.group(1).lower())
    return sorted(ops)


def extract_fields(expr):
    known_fields = {
        "open", "high", "low", "close", "volume", "amount", "vwap", "returns",
        "roe", "roa", "net_mf_vol", "total_mv", "turnover_rate",
        "eps", "bps", "nav", "pe", "pb", "ps", "pe_ttm", "pb_lf",
        "market_cap", "industry", "margin_balance", "margin_buy_amount",
        "north_net_inflow", "north_avg_inflow_5d",
        "ocfps", "netprofit_yoy", "current_ratio", "debt_ratio",
        "assets_turn", "roe_waa", "dt_eps", "roic",
        "limit_up_flag", "limit_down_flag",
        "adv20", "adv5", "pct_change",
    }
    expr_lower = expr.lower()
    found = set()
    for word in re.findall(r'\b[a-z_][a-z0-9_]*\b', expr_lower):
        if word in known_fields:
            found.add(word)
    return sorted(found)


def import_from_quantgpt(quantgpt_db_path, qsearch_db_path, dry_run, min_sharpe=0.0):
    """从 QuantGPT alpha_zoo 导入因子到 qsearch。"""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.governor.governor_db import GovernorDB

    db = GovernorDB(qsearch_db_path)
    db.init_schema()
    now = datetime.now().isoformat()

    counts = {
        "total": 0, "existing": 0, "imported": 0,
        "by_tier": defaultdict(int),
        "by_pool": defaultdict(int),
    }

    # Connect to QuantGPT
    qconn = sqlite3.connect(quantgpt_db_path)
    qconn.row_factory = sqlite3.Row

    # Get all alpha_zoo entries
    cur = qconn.execute('''
        SELECT expression, normalized_expr, operators, fields, operator_family,
               ic_mean, rank_ic, sharpe, turnover, ic_half_life,
               ic_ir, max_drawdown, annual_return, ic_win_rate,
               oos_rank_ic, ic_stability, stock_pool, horizon, source
        FROM alpha_zoo
        ORDER BY sharpe DESC NULLS LAST
    ''')

    all_entries = cur.fetchall()
    counts["total_quantgpt"] = len(all_entries)

    # Get existing factor_definitions for dedup
    gconn = sqlite3.connect(qsearch_db_path)
    existing = gconn.execute('SELECT expression, normalized_expr FROM factor_definitions').fetchall()
    existing_exprs = set(r[0] for r in existing)
    existing_norms = set(r[1] for r in existing if r[1])

    imported = []
    skipped = 0
    filtered_low = 0

    with db._get_conn() as conn:
        for entry in all_entries:
            expr = entry['expression'].strip()
            norm_expr = (entry['normalized_expr'] or '').strip()
            sharpe = entry['sharpe'] or 0.0

            # Filter low-quality
            if min_sharpe > 0 and sharpe < min_sharpe:
                filtered_low += 1
                continue

            # Dedup
            if expr in existing_exprs:
                skipped += 1
                continue
            if norm_expr and norm_expr in existing_norms:
                skipped += 1
                continue

            # Generate name from expression
            ops = entry['operators']
            if isinstance(ops, str):
                ops_list = json.loads(ops) if ops.startswith('[') else []
            elif ops:
                ops_list = list(ops)
            else:
                ops_list = []

            fields = entry['fields']
            if isinstance(fields, str):
                fields_list = json.loads(fields) if fields.startswith('[') else []
            elif fields:
                fields_list = list(fields)
            else:
                fields_list = []

            # Metrics
            rank_ic = entry['rank_ic'] or 0.0
            ic_half_life = entry['ic_half_life'] or 0.0
            turnover = entry['turnover'] or 0.0

            # Name
            # Use operator + field pattern for name
            name_parts = []
            for op in ops_list[:2]:
                name_parts.append(str(op).replace(' ', '_'))
            name_parts.append(str(entry['stock_pool'] or 'unknown'))
            name_parts.append(f"h{entry['horizon'] or 5}")
            name = '_'.join(name_parts)
            # Ensure unique
            name_hash = hashlib.md5(expr.encode()).hexdigest()[:8]
            name = f"{name}_{name_hash}"
            name = re.sub(r"[^a-zA-Z0-9_]", "_", name)[:35]

            # Assign initial tier
            init_tier, reason = assign_tier(sharpe, ic_half_life)

            # Detect style if family not set
            family = entry['operator_family'] or detect_family(ops_list)
            style = detect_style(name, expr)
            if not ops_list:
                ops_list = extract_operators(expr)
            if not fields_list:
                fields_list = extract_fields(expr)

            # Insert
            if not dry_run:
                try:
                    conn.execute(
                        """INSERT INTO factor_definitions
                           (name, expression, normalized_expr, source_file, source_group,
                            style, family, operators, fields, tags, status, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (name, expr, norm_expr,
                         "quantgpt_alpha_zoo",
                         f"pool={entry['stock_pool'] or 'unknown'}_h={entry['horizon'] or 5}",
                         style, family,
                         json.dumps(ops_list), json.dumps(fields_list), "[]",
                         init_tier.lower() if init_tier in ("L2", "L3") else "pending",
                         now, now),
                    )
                    fid_row = conn.execute("SELECT id FROM factor_definitions WHERE name = ?", (name,)).fetchone()
                    if fid_row:
                        fid = fid_row[0]
                        conn.execute(
                            """INSERT INTO factor_tier
                               (factor_id, tier, reason, n_pools_evaluated,
                                best_sharpe, best_ic, avg_turnover, last_evaluated_at)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                            (fid, init_tier, reason,
                             1 if sharpe > 0 else 0,
                             sharpe, rank_ic, turnover, now),
                        )
                    counts["imported"] += 1
                    counts["by_tier"][init_tier] += 1
                    if entry['stock_pool']:
                        counts["by_pool"][entry['stock_pool']] += 1
                except Exception as e:
                    logger.warning(f"  Error importing {name}: {e}")
                    skipped += 1
            else:
                counts["imported"] += 1
                counts["by_tier"][init_tier] += 1

            imported.append({
                "name": name,
                "expression": expr[:60],
                "sharpe": sharpe,
                "ic": rank_ic,
                "half_life": ic_half_life,
                "tier": init_tier,
                "pool": entry['stock_pool'],
                "horizon": entry['horizon'],
            })

        if not dry_run:
            conn.commit()

    counts["skipped"] = skipped + filtered_low
    counts["filtered_low"] = filtered_low
    qconn.close()
    if not dry_run:
        db.close()

    return counts, imported


def print_report(counts, imported):
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  QuantGPT alpha_zoo 导入报告")
    print(f"{sep}")
    print(f"  QuantGPT 总因子: {counts['total_quantgpt']:>6}")
    print(f"  已存在(qsearch): {counts['filtered_low']+counts['skipped'] if 'filtered_low' in counts else counts['skipped']:>6}")
    print(f"  新导入:          {counts['imported']:>6}")
    print(f"\n  ▸ 初始分层:")
    for tier in ["L2", "L3", "L4"]:
        cnt = counts["by_tier"].get(tier, 0)
        if cnt:
            print(f"    {tier:<12s}: {cnt:>4}")
    print(f"\n  ▸ 按池子:")
    for pool, cnt in sorted(counts.get("by_pool", {}).items(), key=lambda x: -x[1]):
        print(f"    {pool:<15s}: {cnt:>4}")
    if imported:
        print(f"\n  ▸ 最佳新因子 (Top 20):")
        sorted_imp = sorted(imported, key=lambda x: x['sharpe'], reverse=True)[:20]
        for f in sorted_imp:
            print(f"    {f['name']:25s} tier={f['tier']:2s} shp={f['sharpe']:+.3f} "
                  f"ic={f['ic']:+.5f} hl={f['half_life']:.0f}d "
                  f"pool={f['pool'] or '?':12s} h={f['horizon']} | {f['expression'][:40]}")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="Import QuantGPT alpha_zoo factors")
    parser.add_argument("--quantgpt-db", default="/Users/fengzhi/Downloads/git2/QuantGPT/alpha_zoo.db")
    parser.add_argument("--qsearch-db", default="governor.db")
    parser.add_argument("--dry-run", action="store_true", help="Dry run (no DB writes)")
    parser.add_argument("--min-sharpe", type=float, default=0.0, help="Minimum sharpe to import")
    args = parser.parse_args()

    logger.info(f"Importing from {args.quantgpt_db} -> {args.qsearch_db}")
    counts, imported = import_from_quantgpt(
        args.quantgpt_db, args.qsearch_db,
        dry_run=args.dry_run, min_sharpe=args.min_sharpe,
    )
    print_report(counts, imported)


if __name__ == "__main__":
    main()
