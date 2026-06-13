#!/usr/bin/env python3
"""Import theme_eval JSON results into factor_definitions + factor_tier."""
import argparse, json, logging, os, re, sys
from collections import defaultdict
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

STYLE_KEYWORDS = {
    "value": {"pb", "pe", "ps", "value", "book_to", "yield"},
    "momentum": {"momentum", "reversal", "trend", "ts_delta", "gap", "mom_"},
    "quality": {"roe", "roa", "quality", "profit", "margin", "ocf", "eps", "earnings", "fscore"},
    "lowvol": {"vol", "volatility", "std", "low_vol", "beta", "risk", "atr", "dispersion"},
    "size": {"cap", "size", "market_cap", "small", "shares"},
    "growth": {"growth", "yoy", "increase", "delta_eps", "revenue"},
    "tech": {"volume", "turnover", "amount", "corr", "vwap", "close", "open", "high", "low",
             "limit", "money_flow", "north_flow", "margin_balance", "big_order",
             "macd", "rsi", "obv", "vpd", "boll", "ema"},
    "crossasset": {"cross", "macro", "synthetic", "lending_rate", "sentiment"},
}

FAMILY_MAP = {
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

def normalize_expr(expr):
    return re.sub(r"\s+", "", expr).lower()

def extract_operators(expr):
    ops = set()
    for m in re.finditer(r"(\w[\w.]*)\s*\(", expr):
        ops.add(m.group(1).lower())
    return sorted(ops)

def extract_fields(expr):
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
        "gdhs_change_pct", "trade_count", "trade_cash", "net_mf_vol", "volume_ratio",
        "rzmre", "rzye", "rqye", "rqmre",
        "margin_balance", "margin_buy_amount", "margin_repay_amount",
        "short_sell_vol", "short_value", "margin_total_balance",
        "north_net_inflow", "north_avg_inflow_5d",
        "event_count", "event_restructuring", "event_pledge", "event_acquisition",
        "lhb_inst_buy", "lhb_inst_sell", "lhb_inst_net", "lhb_stat_inst_buy",
        "lhb_stat_appear_times", "lhb_amount", "lhb_deviation", "lhb_is_limit_up",
        "lhb_consecutive",
        "restricted_circ_pct", "restricted_value", "restricted_pre_20d_chg", "restricted_close_before",
        "repurchase_amount",
        "cxg_year_flag", "cxg_six_month_flag",
        "yjyg_change_pct", "yjbb_roe", "yjbb_cfps", "yjbb_bvps", "yjbb_eps",
        "yjyg_pred_value", "yjyg_type_code", "yjbb_profit_yoy",
        "zt_first_seal_time_num", "zt_sealing_funds", "zt_bombed_flag", "zt_previous_flag",
        "esg_hz_score", "esg_hz_environment", "esg_hz_social", "esg_hz_governance",
        "goodwill_asset_ratio", "goodwill_change_pct", "goodwill_net_profit_yoy",
        "keyword_total_heat", "keyword_max_heat", "keyword_count",
        "ths_cxfl_flag", "ths_cxsl_flag", "ths_ljqd_flag", "ths_ljqs_flag",
        "ths_lxsz_flag", "ths_lxxd_flag",
        "scrd_score", "scrd_desire", "scrd_focus", "scrd_inst_pct",
        "ipo_first_day_return", "ipo_opening_premium", "ipo_lottery_rate",
        "forecast_rating_buy", "forecast_eps_2025", "forecast_report_count", "forecast_positive_ratio",
        "kama_10d", "kama_20d", "macd_bar_10d_20d", "macd_dif_10d_20d",
        "rsi_14d", "rsi_20d", "wad", "beta_daily",
        "qfa_roe", "qfa_roe_yoy", "qfa_net_profit_yoy", "qfa_revenue_yoy",
        "roa_ttm", "net_profit_ttm", "oper_profit_ttm", "gross_margin_ttm",
        "pcf_ttm", "turnover_20d", "turnover_60d", "volume_20d", "volume_60d",
        "industry", "market_cap",
    }
    expr_lower = expr.lower()
    fields = set()
    for word in re.findall(r"\b[a-z_][a-z0-9_]*\b", expr_lower):
        if word in known_fields:
            fields.add(word)
    return sorted(fields)

def detect_style(name, expr, operators, fields):
    expr_lower = expr.lower()
    name_lower = name.lower()
    tokens = set(f.lower() for f in fields) | set(o.lower() for o in operators)
    scores = {}
    for style, keywords in STYLE_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in expr_lower: score += 1
            if kw in name_lower: score += 2
            if kw in tokens: score += 1
        scores[style] = score
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "tech"

def detect_family(operators):
    op_set = set(operators)
    for family, ops in FAMILY_MAP.items():
        if op_set & ops:
            return family
    return "unknown"

def classify_tier(name, best_sharpe, best_ic, n_pools, cross_pool_std, avg_turnover, has_full):
    abs_ic = abs(best_ic)
    if best_sharpe < -0.3:
        return "DEPRECATED", f"sharpe={best_sharpe:.3f} < -0.3"
    if has_full and best_sharpe >= 1.0 and abs_ic >= 0.04 and n_pools >= 3 and cross_pool_std < 0.3 and avg_turnover < 0.5:
        return "L1", f"sharpe={best_sharpe:.3f} ic={best_ic:.5f} pools={n_pools} std={cross_pool_std:.3f}"
    if has_full and best_sharpe >= 0.5 and abs_ic >= 0.03 and n_pools >= 2 and avg_turnover < 0.5:
        return "L2", f"sharpe={best_sharpe:.3f} ic={best_ic:.5f} pools={n_pools}"
    if best_sharpe >= 0.3 or abs_ic >= 0.02:
        return "L3", f"sharpe={best_sharpe:.3f} ic={best_ic:.5f}"
    return "L4", f"sharpe={best_sharpe:.3f} ic={best_ic:.5f} (below threshold)"

def main():
    parser = argparse.ArgumentParser(description="Import theme_eval results to factor_tier")
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--theme-dir", default="output/theme_eval")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.governor.governor_db import GovernorDB

    db = GovernorDB(args.db_path)
    db.init_schema()

    # Step 1: Load all theme_eval results
    theme_data = {}
    for f in sorted(os.listdir(args.theme_dir)):
        if not f.endswith('.json') or f.endswith('.log'):
            continue
        parts = f.replace('.json', '').split('_')
        pool = None
        horizon = None
        for p in parts:
            if p.startswith('csi') or p == 'hs300' or p == 'sz50':
                pool = p
            if p.startswith('h'):
                try:
                    horizon = int(p[1:])
                except ValueError:
                    pass
        path = os.path.join(args.theme_dir, f)
        with open(path) as fh:
            data = json.load(fh)
        for r in data.get('results', []):
            name = r.get('name', '')
            expr = r.get('expression', '')
            if not name or not expr:
                continue
            if name not in theme_data:
                theme_data[name] = {'expression': expr, 'results': []}
            theme_data[name]['results'].append({
                'pool': pool or 'unknown',
                'horizon': horizon or 0,
                'rank_ic': r.get('rank_ic', 0) or 0,
                'ic_ir': r.get('ic_ir', 0) or 0,
                'sharpe': r.get('sharpe', 0) or 0,
                'turnover': r.get('turnover', 1.0) or 1.0,
                'metric_path': r.get('metric_path', 'mock'),
            })

    logger.info(f"Loaded {len(theme_data)} unique factors from theme_eval")

    # Step 2: Get existing factor names from DB
    with db._get_conn() as conn:
        existing = set(r['name'] for r in conn.execute("SELECT name FROM factor_definitions").fetchall())
    logger.info(f"Existing factors in DB: {len(existing)}")

    # Step 3: Insert new factors
    now = datetime.now().isoformat()
    new_count = 0
    updated_count = 0

    for name, data in theme_data.items():
        expr = data['expression']
        normalized = normalize_expr(expr)
        operators = extract_operators(expr)
        fields = extract_fields(expr)
        style = detect_style(name, expr, operators, fields)
        family = detect_family(operators)

        if name in existing:
            with db._get_conn() as conn:
                conn.execute(
                    "UPDATE factor_definitions SET expression=?, normalized_expr=?, operators=?, fields=?, updated_at=? WHERE name=?",
                    (expr, normalized, json.dumps(operators), json.dumps(fields), now, name),
                )
                conn.commit()
            updated_count += 1
        else:
            with db._get_conn() as conn:
                try:
                    conn.execute(
                        """INSERT INTO factor_definitions
                           (name, expression, normalized_expr, source_file, source_group,
                            style, family, operators, fields, tags, status, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (name, expr, normalized, "theme_eval", "auto_import",
                         style, family, json.dumps(operators), json.dumps(fields), "[]",
                         "pending", now, now),
                    )
                    conn.commit()
                    new_count += 1
                except Exception as e:
                    logger.warning(f"  Error inserting {name}: {e}")

    logger.info(f"Inserted {new_count} new factors, updated {updated_count} existing")

    # Step 4: Compute best metrics per factor and classify
    tier_counts = defaultdict(int)
    l1_list, l2_list, l3_list, l4_list, dep_list = [], [], [], [], []

    for name, data in theme_data.items():
        results = data['results']
        full_results = [r for r in results if r['metric_path'] == 'full']
        all_results = [r for r in results if r['metric_path'] in ('full', 'ic_approx')]
        has_full = len(full_results) > 0
        eval_results = full_results if full_results else all_results
        if not eval_results:
            eval_results = results

        best_sharpe = max(r['sharpe'] for r in eval_results)
        best_ic = max((r['rank_ic'] for r in eval_results), key=abs)
        avg_to = sum(r['turnover'] for r in eval_results) / len(eval_results)
        pools = set(r['pool'] for r in eval_results if r['pool'] != 'unknown')
        n_pools = len(pools)

        # Cross-pool sharpe std
        pool_sharpes = defaultdict(list)
        for r in eval_results:
            pool_sharpes[r['pool']].append(r['sharpe'])
        pool_avg_sharpes = [sum(v)/len(v) for v in pool_sharpes.values()]
        cross_pool_std = 0.0
        if len(pool_avg_sharpes) >= 2:
            import statistics
            cross_pool_std = statistics.stdev(pool_avg_sharpes)

        tier, reason = classify_tier(name, best_sharpe, best_ic, n_pools, cross_pool_std, avg_to, has_full)
        tier_counts[tier] += 1
        if tier == 'L1': l1_list.append((name, best_sharpe, best_ic, n_pools, avg_to))
        elif tier == 'L2': l2_list.append((name, best_sharpe, best_ic, n_pools, avg_to))
        elif tier == 'L3': l3_list.append((name, best_sharpe, best_ic, n_pools, avg_to))
        elif tier == 'L4': l4_list.append((name, best_sharpe, best_ic, n_pools, avg_to))
        elif tier == 'DEPRECATED': dep_list.append((name, best_sharpe, best_ic))

        # Get factor_id
        with db._get_conn() as conn:
            row = conn.execute("SELECT id FROM factor_definitions WHERE name=?", (name,)).fetchone()
            if row:
                fid = row['id']
                conn.execute(
                    """INSERT OR REPLACE INTO factor_tier
                       (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                        best_sharpe, best_ic, cross_pool_sharpe_mean,
                        cross_pool_sharpe_std, avg_turnover, last_evaluated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (fid, tier, reason,
                     now if tier in ('L1', 'L2') else None,
                     n_pools, best_sharpe, best_ic,
                     sum(pool_avg_sharpes)/len(pool_avg_sharpes) if pool_avg_sharpes else 0,
                     cross_pool_std, avg_to, now),
                )
                conn.commit()

    # Print report
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Tier Classification Report")
    print(f"  {datetime.now().isoformat()}")
    print(f"{sep}")
    total = sum(tier_counts.values())
    for tier in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        cnt = tier_counts.get(tier, 0)
        pct = cnt / max(total, 1) * 100
        bar = "█" * max(1, cnt // 5) if cnt > 0 else "-"
        print(f"  {tier:<12s}: {cnt:>5} ({pct:5.1f}%) {bar}")

    if l1_list:
        print(f"\n  ▸ L1 Production ({len(l1_list)}):")
        l1_list.sort(key=lambda x: -x[1])
        for name, sharpe, ic, pools, to in l1_list[:15]:
            print(f"    {name:<35s} sharpe={sharpe:+.3f} ic={ic:+.5f} pools={pools} TO={to:.3f}")

    if l2_list:
        print(f"\n  ▸ L2 Candidate ({len(l2_list)}):")
        l2_list.sort(key=lambda x: -x[1])
        for name, sharpe, ic, pools, to in l2_list[:15]:
            print(f"    {name:<35s} sharpe={sharpe:+.3f} ic={ic:+.5f} pools={pools} TO={to:.3f}")

    if dep_list:
        print(f"\n  ▸ DEPRECATED ({len(dep_list)}):")
        for name, sharpe, ic in dep_list[:10]:
            print(f"    {name:<35s} sharpe={sharpe:+.3f} ic={ic:+.5f}")

    print(sep)

    # Update existing non-theme_eval factors
    with db._get_conn() as conn:
        existing_ids = set(r['id'] for r in conn.execute(
            "SELECT fd.id FROM factor_definitions fd WHERE fd.source_file != 'theme_eval'"
        ).fetchall())
    logger.info(f"Existing non-theme_eval factors: {len(existing_ids)} (unchanged)")

    db.close()

if __name__ == "__main__":
    main()
