"""migrate_factors_to_db.py — 将分散 YAML 因子统一导入 governor.db。

用法:
    python scripts/migrate_factors_to_db.py [--db-path governor.db] [--dry-run]

输出:
    - 写入 factor_definitions 表
    - 写入 factor_tier 表（初始分层）
    - 打印迁移报告
"""

import argparse
import json
import logging
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ── 分层映射：factors_master.yaml 的 _status → 目标 tier ──
STATUS_TO_TIER = {
    "active": "L1",
    "mock_active": "L3",
    "watch": "L3",
    "weak": "L3",
    "pending": "L4",
    "harmful": "DEPRECATED",
}

# ── 风格关键词（与 _master.py 保持一致）──
STYLE_KEYWORDS = {
    "value": {"pb", "pe", "ps", "value", "book_to", "yield"},
    "momentum": {"momentum", "reversal", "trend", "ts_delta", "gap", "long_reversal", "short_reversal", "mom_"},
    "quality": {"roe", "roa", "quality", "profit", "margin", "ocf", "eps", "earnings", "fscore"},
    "lowvol": {"vol", "volatility", "std", "low_vol", "beta", "risk", "atr", "dispersion"},
    "size": {"cap", "size", "market_cap", "small", "shares"},
    "growth": {"growth", "yoy", "increase", "delta_eps", "revenue"},
    "tech": {"volume", "turnover", "amount", "corr", "vwap", "close", "open", "high", "low",
             "limit", "money_flow", "north_flow", "margin_balance", "big_order",
             "macd", "rsi", "obv", "vpd", "boll", "ema"},
    "crossasset": {"cross", "macro", "synthetic", "lending_rate", "sentiment"},
}


def normalize_expr(expr: str) -> str:
    """表达式归一化：去空格、转小写。"""
    return re.sub(r"\s+", "", expr).lower()


def detect_style(name: str, expr: str, operators: list[str], fields: list[str]) -> str:
    """基于名称/表达式/算子/字段自动检测风格。"""
    expr_lower = expr.lower()
    name_lower = name.lower()
    tokens = set(f.lower() for f in fields) | set(o.lower() for o in operators)

    scores = {}
    for style, keywords in STYLE_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in expr_lower:
                score += 1
            if kw in name_lower:
                score += 2
            if kw in tokens:
                score += 1
        scores[style] = score

    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "tech"


def extract_operators(expr: str) -> list[str]:
    """简单算子提取（函数调用形式）。"""
    ops = set()
    for m in re.finditer(r"(\w[\w.]*)\s*\(", expr):
        ops.add(m.group(1).lower())
    return sorted(ops)


def extract_fields(expr: str) -> list[str]:
    """简单字段提取。"""
    known_fields = {
        "open", "high", "low", "close", "volume", "amount", "vwap", "returns", "cap",
        "roe", "roe_waa", "np_margin", "gp_margin", "net_profit", "eps_ttm",
        "dt_eps", "eps", "bps", "nav", "revenue", "pe", "pb", "ps", "pe_static",
        "ps_static", "pe_ttm", "pb_lf", "roic",
        "yoy_ni", "netprofit_yoy", "equity_yoy", "assets_yoy",
        "dt_netprofit_yoy", "yoy_equity", "yoy_asset", "yoy_pni",
        "current_ratio", "debt_ratio", "debt_to_assets",
        "equity_multiplier", "assets_to_eqt",
        "asset_turnover", "assets_turn", "inv_turnover", "inv_turn",
        "roa", "ocfps", "ocf_to_profit", "cfo_to_np",
        "netprofit_margin", "grossprofit_margin",
        "revenue_yoy", "pct_change",
    }
    expr_lower = expr.lower()
    fields = set()
    for word in re.findall(r"\b[a-z_][a-z0-9_]*\b", expr_lower):
        if word in known_fields:
            fields.add(word)
    return sorted(fields)


def detect_family(operators: list[str]) -> str:
    """基于算子检测家族。"""
    family_map = {
        "momentum": {"ts_delta", "diff", "ts_corr", "corr", "ts_cov", "cov"},
        "reversal": {"ts_delta", "negate"},
        "value": {"indneutralize"},
        "volatility": {"ts_std", "std", "ts_volatility", "vari", "skew", "kurt", "autocorr"},
        "smoothing": {"ts_mean", "ma", "decay_linear", "ts_decay_linear", "ema", "sma", "wma"},
        "cross_sectional": {"rank", "zscore", "scale", "ts_zscore", "indneutralize", "group_rank", "group_zscore"},
        "technical": {"rsi", "macd", "atr", "boll_upper", "boll_lower", "boll_mid", "obv", "vpd"},
        "window_agg": {"ts_shift", "delay", "ts_max", "ts_min", "ts_sum", "ts_rank", "ts_argmax", "ts_argmin", "product"},
        "transform": {"max", "min", "abs", "log", "sqrt", "tanh", "sigmoid", "exp", "sign", "sign_power", "clip"},
        "arithmetic": {"add", "sub", "mul", "div", "power"},
    }
    op_set = set(operators)
    for family, ops in family_map.items():
        if op_set & ops:
            return family
    return "unknown"


def _add_factor(all_factors, seen_exprs, seen_names, name, expr,
                source_file, source_group, status="pending"):
    """添加一个因子到 all_factors，带去重。"""
    normalized = normalize_expr(expr)
    dedup_key = normalized

    if dedup_key in seen_exprs:
        return False
    seen_exprs.add(dedup_key)

    if name in seen_names:
        name = f"{name}__{source_file.replace('.yaml','')}"
    seen_names.add(name)

    operators = extract_operators(expr)
    fields = extract_fields(expr)
    style = detect_style(name, expr, operators, fields)
    family = detect_family(operators)

    all_factors.append({
        "name": name,
        "expression": expr,
        "normalized_expr": normalized,
        "source_file": source_file,
        "source_group": source_group,
        "style": style,
        "family": family,
        "operators": json.dumps(operators),
        "fields": json.dumps(fields),
        "tags": "[]",
        "status": status,
    })
    return True


def scan_yaml_files(strategies_dir: str = "strategies") -> list[dict]:
    """扫描所有 YAML 文件，提取因子定义。
    
    支持三种 YAML 结构:
      1. groups -> factors -> [{name, expr}]  (传统格式)
      2. core_factors -> [{name, expression, family}] (research_core 格式)
      3. factor_expressions -> {name: expr} (表达式速查表)
    """
    yaml_paths = [
        "factors.yaml",
        "factors_master.yaml",
        "new_factors_comprehensive.yaml",
        "research_factors.yaml",
        "factor_templates_gap.yaml",
        "factors_harmful.yaml",
        # Research-backed core factors (QuantGPT v106->v108 研究结论)
        "research_core_factors.yaml",
    ]

    all_factors = []
    seen_exprs = set()
    seen_names = set()

    for fname in yaml_paths:
        fpath = os.path.join(strategies_dir, fname)
        if not os.path.exists(fpath):
            logger.warning(f"  [SKIP] {fpath} not found")
            continue

        with open(fpath) as f:
            data = yaml.safe_load(f)
        if data is None:
            continue

        source_file = fname
        n_factors = 0
        n_new = 0

        # Format 1: groups -> factors
        for g in data.get("groups", []):
            gname = g.get("name", "unknown")
            for factor in g.get("factors", []):
                name = factor.get("name", "")
                expr = factor.get("expr") or factor.get("expression", "")
                if not name or not expr:
                    continue
                status = factor.get("_status", "pending")
                if _add_factor(all_factors, seen_exprs, seen_names,
                               name, expr, source_file, gname, status):
                    n_factors += 1
                    n_new += 1

        # Format 2: core_factors -> [{name, expression, family}]
        for factor in data.get("core_factors") or []:
            name = factor.get("name", "")
            expr = factor.get("expr") or factor.get("expression", "")
            if not name or not expr:
                continue
            props = factor.get("properties") or {}
            status = "active" if props.get("survival_2024_2025") or props.get("full_period_robust") else "pending"
            if _add_factor(all_factors, seen_exprs, seen_names,
                           name, expr, source_file, "research_core", status):
                n_factors += 1
                n_new += 1

        # Format 3: factor_expressions -> {name: expr}
        for name, expr in (data.get("factor_expressions") or {}).items():
            if not name or not expr:
                continue
            if _add_factor(all_factors, seen_exprs, seen_names,
                           name, expr, source_file, "factor_expressions", "pending"):
                n_factors += 1
                n_new += 1

        logger.info(f"  [{source_file:35s}] {n_factors:>4} factors ({n_new:>4} new)")

    logger.info(f"\n  Total unique factors: {len(all_factors)}")
    return all_factors


def migrate(governor_db, factors: list[dict], dry_run: bool = False) -> dict:
    """将因子定义写入 factor_definitions 表，并初始化 factor_tier。"""
    now = datetime.now().isoformat()
    counts = {"total": len(factors), "inserted": 0, "skipped": 0,
              "by_source": defaultdict(int), "by_tier": defaultdict(int)}

    if dry_run:
        logger.info("\n  [DRY RUN] 以下因子将被写入:")
        for f in factors[:5]:
            logger.info(f"    {f['name']:<30s} style={f['style']:<12s} family={f['family']:<15s} status={f['status']}")
        if len(factors) > 5:
            logger.info(f"    ... and {len(factors) - 5} more")
        return counts

    with governor_db._get_conn() as conn:
        for f in factors:
            try:
                conn.execute(
                    """INSERT OR IGNORE INTO factor_definitions
                       (name, expression, normalized_expr, source_file, source_group,
                        style, family, operators, fields, tags, status, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (f["name"], f["expression"], f["normalized_expr"],
                     f["source_file"], f["source_group"],
                     f["style"], f["family"],
                     f["operators"], f["fields"], f["tags"],
                     f["status"], now, now),
                )
                if conn.total_changes > 0:
                    counts["inserted"] += 1
                    counts["by_source"][f["source_file"]] += 1
                else:
                    counts["skipped"] += 1
            except Exception as e:
                logger.warning(f"    Error inserting {f['name']}: {e}")
                counts["skipped"] += 1

        # 初始化 factor_tier：根据 status 映射到 tier
        tier_map = STATUS_TO_TIER
        rows = conn.execute(
            "SELECT id, name, status FROM factor_definitions"
        ).fetchall()

        tier_inserted = 0
        for row in rows:
            target_tier = tier_map.get(row["status"], "L4")
            reason = f"Initial migration from status={row['status']}"
            try:
                conn.execute(
                    """INSERT OR IGNORE INTO factor_tier
                       (factor_id, tier, reason, promoted_at)
                       VALUES (?, ?, ?, ?)""",
                    (row["id"], target_tier, reason, now),
                )
                if conn.total_changes > 0:
                    tier_inserted += 1
                    counts["by_tier"][target_tier] += 1
            except Exception:
                pass

        conn.commit()

    counts["tier_inserted"] = tier_inserted
    return counts


def print_report(counts: dict):
    """打印迁移报告。"""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  因子迁移报告")
    print(f"{sep}")
    print(f"  总发现:      {counts['total']:>6}")
    print(f"  写入 DB:     {counts['inserted']:>6}")
    print(f"  跳过(重复):  {counts['skipped']:>6}")
    print(f"\n  ▸ 按来源分布:")
    for src, cnt in sorted(counts.get("by_source", {}).items(), key=lambda x: -x[1]):
        print(f"    {src:<35s}: {cnt:>4}")
    print(f"\n  ▸ 初始分层:")
    for tier, cnt in sorted(counts.get("by_tier", {}).items(), key=lambda x: x[0]):
        print(f"    {tier:<12s}: {cnt:>4}")
    print(f"\n  分层记录:   {counts.get('tier_inserted', 0):>6}")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="Migrate YAML factors to governor.db")
    parser.add_argument("--db-path", default="governor.db", help="Governor database path")
    parser.add_argument("--strategies-dir", default="strategies", help="Strategies YAML directory")
    parser.add_argument("--dry-run", action="store_true", help="Dry run (no DB writes)")
    args = parser.parse_args()

    # 初始化 DB
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.governor.governor_db import GovernorDB

    db = GovernorDB(args.db_path)
    db.init_schema()

    # 扫描 YAML
    logger.info("Scanning YAML files...")
    factors = scan_yaml_files(args.strategies_dir)

    # 迁移
    logger.info(f"\nMigrating {len(factors)} factors to {args.db_path}...")
    counts = migrate(db, factors, dry_run=args.dry_run)

    # 报告
    print_report(counts)

    db.close()


if __name__ == "__main__":
    main()
