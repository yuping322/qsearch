#!/usr/bin/env python3
"""Import active_factors (MCTS-discovered) into factor_definitions + factor_tier."""
import argparse, json, logging, os, re, sys
from collections import defaultdict
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

STYLE_KW = {
    "value": {"pb","pe","ps","value","book_to","yield"},
    "momentum": {"momentum","reversal","trend","ts_delta","gap","mom_"},
    "quality": {"roe","roa","quality","profit","margin","ocf","eps","earnings","fscore"},
    "lowvol": {"vol","volatility","std","low_vol","beta","risk","atr","dispersion"},
    "size": {"cap","size","market_cap","small","shares"},
    "growth": {"growth","yoy","increase","delta_eps","revenue"},
    "tech": {"volume","turnover","amount","corr","vwap","close","open","high","low",
             "limit","money_flow","north_flow","margin_balance","big_order",
             "macd","rsi","obv","vpd","boll","ema"},
    "crossasset": {"cross","macro","synthetic","lending_rate","sentiment"},
}

FAMILY_MAP = {
    "momentum": {"ts_delta","diff","ts_corr","corr","ts_cov","cov"},
    "reversal": {"ts_delta","negate"},
    "value": {"indneutralize"},
    "volatility": {"ts_std","std","ts_volatility","vari","skew","kurt","autocorr"},
    "smoothing": {"ts_mean","ma","decay_linear","ts_decay_linear","ema","sma","wma"},
    "cross_sectional": {"rank","zscore","scale","ts_zscore","indneutralize","group_rank","group_zscore"},
    "technical": {"rsi","macd","atr","boll_upper","boll_lower","boll_mid","obv","vpd"},
    "window_agg": {"ts_shift","delay","ts_max","ts_min","ts_sum","ts_rank","ts_argmax","ts_argmin","product"},
    "transform": {"max","min","abs","log","sqrt","tanh","sigmoid","exp","sign","sign_power","clip"},
    "arithmetic": {"add","sub","mul","div","power"},
}

def norm_expr(e):
    return re.sub(r"\s+", "", e).lower()

def extract_ops(e):
    return sorted(set(m.group(1).lower() for m in re.finditer(r"(\w[\w.]*)\s*\(", e)))

def extract_fields(e):
    known = {"open","high","low","close","volume","amount","vwap","returns","cap",
        "roe","roe_waa","np_margin","gp_margin","net_profit","eps_ttm",
        "dt_eps","eps","bps","nav","revenue","pe","pb","ps","pe_static",
        "ps_static","pe_ttm","pb_lf","roic",
        "yoy_ni","netprofit_yoy","equity_yoy","assets_yoy",
        "dt_netprofit_yoy","yoy_equity","yoy_asset","yoy_pni",
        "current_ratio","debt_ratio","debt_to_assets",
        "equity_multiplier","assets_to_eqt",
        "asset_turnover","assets_turn","inv_turnover","inv_turn",
        "roa","ocfps","ocf_to_profit","cfo_to_np",
        "netprofit_margin","grossprofit_margin",
        "revenue_yoy","pct_change",
        "gdhs_change_pct","trade_count","trade_cash","net_mf_vol","volume_ratio",
        "rzmre","rzye","rqye","rqmre",
        "margin_balance","margin_buy_amount","margin_repay_amount",
        "short_sell_vol","short_value","margin_total_balance",
        "north_net_inflow","north_avg_inflow_5d",
        "event_count","event_restructuring","event_pledge","event_acquisition",
        "lhb_inst_buy","lhb_inst_sell","lhb_inst_net","lhb_stat_inst_buy",
        "lhb_stat_appear_times","lhb_amount","lhb_deviation","lhb_is_limit_up",
        "lhb_consecutive",
        "restricted_circ_pct","restricted_value","restricted_pre_20d_chg","restricted_close_before",
        "repurchase_amount",
        "cxg_year_flag","cxg_six_month_flag",
        "yjyg_change_pct","yjbb_roe","yjbb_cfps","yjbb_bvps","yjbb_eps",
        "yjyg_pred_value","yjyg_type_code","yjbb_profit_yoy",
        "zt_first_seal_time_num","zt_sealing_funds","zt_bombed_flag","zt_previous_flag",
        "esg_hz_score","esg_hz_environment","esg_hz_social","esg_hz_governance",
        "goodwill_asset_ratio","goodwill_change_pct","goodwill_net_profit_yoy",
        "keyword_total_heat","keyword_max_heat","keyword_count",
        "ths_cxfl_flag","ths_cxsl_flag","ths_ljqd_flag","ths_ljqs_flag",
        "ths_lxsz_flag","ths_lxxd_flag",
        "scrd_score","scrd_desire","scrd_focus","scrd_inst_pct",
        "ipo_first_day_return","ipo_opening_premium","ipo_lottery_rate",
        "forecast_rating_buy","forecast_eps_2025","forecast_report_count","forecast_positive_ratio",
        "kama_10d","kama_20d","macd_bar_10d_20d","macd_dif_10d_20d",
        "rsi_14d","rsi_20d","wad","beta_daily",
        "qfa_roe","qfa_roe_yoy","qfa_net_profit_yoy","qfa_revenue_yoy",
        "roa_ttm","net_profit_ttm","oper_profit_ttm","gross_margin_ttm",
        "pcf_ttm","turnover_20d","turnover_60d","volume_20d","volume_60d",
        "industry","market_cap",
        "net_mf_vol","sell_lg_vol","buy_lg_vol","buy_elg_vol","sell_elg_vol",
        "buy_md_vol","sell_md_vol","adv20",
        "rzye","rzmre","rqye","rqmre",
        "netprofit_margin","margin_balance",
    }
    el = e.lower()
    return sorted(set(w for w in re.findall(r"\b[a-z_][a-z0-9_]*\b", el) if w in known))

def detect_style(name, expr, ops, fields):
    el = expr.lower()
    nl = name.lower()
    tokens = set(f.lower() for f in fields) | set(o.lower() for o in ops)
    scores = {}
    for s, kw in STYLE_KW.items():
        sc = 0
        for kwk in kw:
            if kwk in nl: sc += 2
            elif kwk in el: sc += 1
            if kwk in tokens: sc += 1
        scores[s] = sc
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "tech"

def detect_family(ops):
    opset = set(ops)
    for fam, fops in FAMILY_MAP.items():
        if opset & fops:
            return fam
    return "unknown"

def classify_tier(sharpe, ic, n_pools, to):
    aic = abs(ic)
    if sharpe < -0.3:
        return "DEPRECATED", f"sharpe={sharpe:.3f} < -0.3"
    if sharpe >= 1.0 and aic >= 0.04 and n_pools >= 2 and to < 0.3:
        return "L1", f"sharpe={sharpe:.3f} ic={ic:.5f} pools={n_pools} TO={to:.3f}"
    if sharpe >= 0.5 and aic >= 0.02 and n_pools >= 1 and to < 0.5:
        return "L2", f"sharpe={sharpe:.3f} ic={ic:.5f} pools={n_pools} TO={to:.3f}"
    if sharpe >= 0.3 or aic >= 0.02:
        return "L3", f"sharpe={sharpe:.3f} ic={ic:.5f}"
    return "L4", f"sharpe={sharpe:.3f} ic={ic:.5f} (below threshold)"

def main():
    parser = argparse.ArgumentParser(description="Import active_factors to factor_definitions + tier")
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.governor.governor_db import GovernorDB

    db = GovernorDB(args.db_path)
    db.init_schema()
    now = datetime.now().isoformat()

    # Load active_factors
    with db._get_conn() as conn:
        rows = conn.execute("SELECT * FROM active_factors ORDER BY offline_sharpe DESC").fetchall()
    active = [dict(r) for r in rows]
    logger.info(f"Loaded {len(active)} active_factors")

    # Existing expressions
    with db._get_conn() as conn:
        existing = set(r["expression"] for r in conn.execute("SELECT expression FROM factor_definitions").fetchall())
    logger.info(f"Existing factor_definitions: {len(existing)} expressions")

    # Insert new factors
    new_count = 0
    skip_count = 0
    fid_map = {}

    for af in active:
        expr = af["expression"]
        if expr in existing:
            skip_count += 1
            with db._get_conn() as conn:
                r = conn.execute("SELECT id FROM factor_definitions WHERE expression=?", (expr,)).fetchone()
                if r:
                    fid_map[expr] = r["id"]
            continue

        ops = extract_ops(expr)
        fields = extract_fields(expr)
        style = detect_style("", expr, ops, fields)
        family = detect_family(ops)
        op_part = "_".join(ops[:2]) if ops else "expr"
        field_part = fields[0] if fields else "alpha"
        name = f"mcts_{op_part}_{field_part}_{af['id']}"
        if len(name) > 60:
            name = name[:60]

        if args.dry_run:
            logger.info(f"  [DRY] Would insert: {name}")
            new_count += 1
            continue

        with db._get_conn() as conn:
            try:
                conn.execute(
                    "INSERT INTO factor_definitions (name,expression,normalized_expr,source_file,source_group,style,family,operators,fields,tags,status,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (name, expr, norm_expr(expr), "active_factors", "mcts_discovery",
                     style, family, json.dumps(ops), json.dumps(fields), "[]", "pending", now, now))
                conn.commit()
                r = conn.execute("SELECT id FROM factor_definitions WHERE expression=?", (expr,)).fetchone()
                if r:
                    fid_map[expr] = r["id"]
                new_count += 1
            except Exception as e:
                logger.warning(f"  Error inserting {name}: {e}")

    logger.info(f"Inserted {new_count} new, skipped {skip_count} existing")
    if args.dry_run:
        logger.info("Dry run. Remove --dry-run to write.")
        db.close()
        return

    # Classify and write tier
    tier_cnt = defaultdict(int)
    tier_detail = defaultdict(list)
    for af in active:
        expr = af["expression"]
        fid = fid_map.get(expr)
        if fid is None:
            with db._get_conn() as conn:
                r = conn.execute("SELECT id FROM factor_definitions WHERE expression=?", (expr,)).fetchone()
                if r:
                    fid = r["id"]
        if fid is None:
            logger.warning(f"No factor_id for {expr[:60]}")
            continue

        sharpe = af.get("offline_sharpe", 0) or 0
        ic = af.get("offline_rank_ic", 0) or 0
        to = af.get("offline_turnover", 1.0) or 1.0
        tier, reason = classify_tier(sharpe, ic, 1, to)
        tier_cnt[tier] += 1
        tier_detail[tier].append((expr[:60], sharpe, ic, to))

        with db._get_conn() as conn:
            conn.execute("DELETE FROM factor_tier WHERE factor_id=?", (fid,))
            conn.execute(
                "INSERT INTO factor_tier (factor_id,tier,reason,promoted_at,n_pools_evaluated,best_sharpe,best_ic,avg_turnover,last_evaluated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (fid, tier, reason, now if tier in ("L1","L2") else None, 1, sharpe, ic, to, now))
            conn.commit()

    # Report
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Active Factors -> Tier Classification")
    print(f"  {datetime.now().isoformat()}")
    print(f"{sep}")
    total = sum(tier_cnt.values())
    for t in ["L1","L2","L3","L4","DEPRECATED"]:
        c = tier_cnt.get(t, 0)
        pct = c / max(total, 1) * 100
        bar = "█" * max(1, c // 2) if c > 0 else "-"
        print(f"  {t:<12s}: {c:>4} ({pct:5.1f}%) {bar}")

    for t in ["L1","L2","L3"]:
        items = tier_detail.get(t, [])
        if items:
            items.sort(key=lambda x: -x[1])
            print(f"\n  > {t} ({len(items)}):")
            for expr_s, sh, ic, to in items[:10]:
                print(f"    sharpe={sh:+.3f} ic={ic:+.5f} TO={to:.3f} | {expr_s}")

    print(sep)
    db.close()

if __name__ == "__main__":
    main()
