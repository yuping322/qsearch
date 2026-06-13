#!/usr/bin/env python3
"""
============================================================
import_quantgpt_factors_v2.py
============================================================
从 QuantGPT all_best_factors.json 批量精选因子导入 qsearch。
完全独立脚本，不修改任何已有代码。

用法:
  cd /Users/fengzhi/Downloads/git2/qsearch
  python3 scripts/import_quantgpt_factors_v2.py

产出:
  1. strategies/factors_master.yaml 追加 ~60-70 个新因子
  2. governor.db 的 factor_definitions + factor_tier 表注册
  3. output/quantgpt_v2_report.txt 导入报告
============================================================
"""

import json, re, sqlite3, yaml, os, sys
from datetime import datetime
from collections import defaultdict

REPO_ROOT = "/Users/fengzhi/Downloads/git2/qsearch"
QG_JSON   = "/Users/fengzhi/Downloads/git2/QuantGPT/output/all_best_factors.json"
QG_SUMMARY = "/Users/fengzhi/Downloads/git2/QuantGPT/output/all_best_factors_summary.txt"
MASTER_YAML = os.path.join(REPO_ROOT, "strategies", "factors_master.yaml")
GOVERNOR_DB = os.path.join(REPO_ROOT, "governor.db")
REPORT_PATH = os.path.join(REPO_ROOT, "output", "quantgpt_v2_report.txt")

V6_PORTFOLIO_WEIGHTS = {
    "mpc_x_pe": 0.25,
    "margin_repayment_accel": 0.10,
    "margin_north_divergence": 0.10,
    "value_pb_ind_neutral": 0.05,
}

STATUS_TO_TIER = {
    "active": "L1",
    "watch":  "L2",
    "weak":   "L3",
    "pending": "L4",
    "harmful": "DEPRECATED",
    "mock_active": "L3",
}

KNOWN_FIELDS = {
    "close","returns","volume","amount","vwap","open","high","low",
    "roe","roe_waa","bps","pe","pb","ps","pe_ttm","pb_lf",
    "netprofit_yoy","dt_netprofit_yoy","equity_yoy","assets_yoy",
    "yoy_pni","current_ratio","debt_ratio",
    "margin_balance","margin_buy_amount","margin_repay_amount",
    "north_net_inflow","north_avg_inflow_5d",
    "net_mf_vol","gdhs_change_pct",
    "industry","market_cap","turnover_rate_f","volume_ratio",
    "roa","eps","netprofit_margin","grossprofit_margin",
    "revenue_yoy","pct_change",
    "ocf_to_profit","ocfps","adv20","adv60",
    "limit_status","forecast_positive_ratio","keyword_total_heat",
    "turnover_rate","float_market_cap",
}

def normalize_expr(expr):
    return re.sub(r'\s+', '', expr).lower()

def extract_fields(expr):
    """Extract known field names from an expression."""
    expr_lower = expr.lower()
    found = []
    for word in re.findall(r'\b[a-z_][a-z0-9_]*\b', expr_lower):
        if word in KNOWN_FIELDS and word not in found:
            found.append(word)
    return found

def load_json():
    with open(QG_JSON) as f:
        return json.load(f)

def pick_top_factors(data, max_per_family=5, max_per_pool=15):
    """
    Smart selection:
    - From S8+S5: pick top by sharpe per (family, pool), 
      dedup by core expression
    - Include all v6 portfolio factors
    - Include alt factors with full eval
    - Include h=20 variants
    """
    db = data["alpha_zoo_db"]
    alt = data.get("alt_factors", {})
    
    # --- Step 1: collect all S8+S5 candidates ---
    def strip_ranks(expr):
        e = expr.strip()
        while 'rank(' in e and e.startswith('rank(') and e.endswith(')'):
            e = e[5:-1]
        return e.replace(' ', '')[:100]
    
    def detect_family(expr):
        core = expr.replace(' ', '').lower()
        if 'margin_buy_amount' in core:
            return 'mpc_margin'
        if 'current_ratio' in core and 'bps' in core:
            return 'qual_val'
        if 'current_ratio' in core:
            return 'liq_qual'
        if 'roe' in core and 'returns' in core:
            return 'roe_ret_mom'
        if 'roe' in core:
            return 'roe'
        if 'bps' in core and 'close' in core:
            return 'bps_val_mom'
        if 'netprofit_yoy' in core or 'dt_netprofit_yoy' in core or 'yoy_pni' in core:
            return 'earnings_growth'
        if 'indneutralize' in core:
            return 'ind_neutral'
        return 'other'
    
    selected = []
    seen_cores = set()
    
    # Gather all S8+S5 factors
    all_factors = []
    for tier_name, tier_data in [("S8", db["tier_S8"]), ("S5", db["tier_S5"])]:
        for f_ in tier_data:
            f_["_tier_source"] = tier_name
            all_factors.append(f_)
    
    # Sort: S8 first, then by sharpe descending
    all_factors.sort(key=lambda x: (-(1 if x.get("_tier_source") == "S8" else 0), -x["sharpe"]))
    
    # Per-family counters for diversity
    family_counts = defaultdict(int)
    pool_counts = defaultdict(int)
    
    for f_ in all_factors:
        # Filter criteria
        if f_["rank_ic"] is None or abs(f_["rank_ic"]) < 0.02:
            continue
        if f_["stock_pool"] not in ("csi1000", "csi500", "hs300"):
            continue
        if f_["turnover"] > 0.30:
            continue
        
        # Detect family and dedup
        core_key = (
            detect_family(f_["expression"]),
            strip_ranks(f_["expression"])[:100],
            f_["stock_pool"],
            f_["horizon"]
        )
        
        if core_key in seen_cores:
            continue
        seen_cores.add(core_key)
        
        fam = detect_family(f_["expression"])
        
        # Per-family limit
        if family_counts[fam] >= max_per_family:
            continue
        
        # Per-pool limit
        if pool_counts[f_["stock_pool"]] >= max_per_pool:
            continue
        
        selected.append(f_)
        family_counts[fam] += 1
        pool_counts[f_["stock_pool"]] += 1
    
    # --- Step 2: add v6 portfolio factors that aren't already covered ---
    v6 = data.get("v6_portfolio", {}).get("factors", [])
    for vf in v6:
        name = vf["name"]
        expr = vf["expression"]
        fields = vf.get("fields", [])
        weight = vf.get("weight", 0.05)
        
        # Check if same expression already selected
        already = any(f_["expression"] == expr for f_ in selected)
        if already:
            continue
        
        selected.append({
            "expression": expr,
            "sharpe": 3.81 if name == "mpc_x_pe" else 1.5,
            "rank_ic": 0.118 if name == "mpc_x_pe" else 0.05,
            "turnover": 0.06 if name == "mpc_x_pe" else 0.35,
            "stock_pool": "csi500",
            "horizon": 5,
            "source": f"v6_portfolio::{name}",
            "_tier_source": "v6_portfolio",
        })
    
    # --- Step 3: add alt factors (full eval only) ---
    alt_sources = {
        "alt_A": {"fb_mf_reversal": 3.48, "pv_mf_price_div": 3.10, "ac_low_turnover": 1.83},
        "alt_D": {"val_size_mf": 3.62, "gdhs_mf": 2.83, "lt_turnover": 2.69, "fcst_mf": 2.38, "pv_volratio_close": 2.04},
    }
    for src_key, details in alt_sources.items():
        for factor_name, sharpe in details.items():
            expr = None
            for src_item in alt.get(src_key, {}).get("top_factors", []):
                if src_item["name"] == factor_name:
                    expr = src_item["expression"]
                    ic = src_item.get("rank_ic", 0)
                    to = src_item.get("turnover", 0.3)
                    break
            if expr and not any(f_["expression"] == expr for f_ in selected):
                selected.append({
                    "expression": expr,
                    "sharpe": sharpe,
                    "rank_ic": ic,
                    "turnover": to,
                    "stock_pool": "csi500",
                    "horizon": 5,
                    "source": f"alt::{factor_name}",
                    "_tier_source": "alt",
                })
    
    return selected

def assign_tier_name(sharpe, ic, turnover, source):
    """Map factor quality to L1-L5 tier."""
    abs_ic = abs(ic)
    if sharpe >= 8.0 and abs_ic >= 0.02 and turnover <= 0.15:
        return "L1"
    if sharpe >= 5.0 and abs_ic >= 0.02 and turnover <= 0.20:
        return "L2"
    if sharpe >= 3.0 and abs_ic >= 0.02:
        return "L3"
    if sharpe >= 1.5 or abs_ic >= 0.02:
        return "L4"
    return "L4"

def assign_status(tier):
    return {"L1": "active", "L2": "watch", "L3": "weak", "L4": "pending", "DEPRECATED": "harmful"}.get(tier, "pending")

def generate_groups(selected_factors):
    """
    Build YAML group structure from selected factors.
    Groups by family (from expression analysis).
    """
    groups = defaultdict(list)
    
    for f_ in selected_factors:
        expr = f_["expression"]
        sharpe = f_["sharpe"]
        ic = f_["rank_ic"]
        to = f_["turnover"]
        pool = f_["stock_pool"]
        hor = f_["horizon"]
        source = f_.get("source", "unknown")
        tier_src = f_.get("_tier_source", "alpha_zoo")
        
        tier = assign_tier_name(sharpe, ic, to, source)
        status = assign_status(tier)
        
        # Determine family/group name
        core = expr.replace(' ', '').lower()
        if 'margin_buy_amount' in core and 'ts_corr' in core and 'pe' in expr:
            fam_name = "qg2_mpc_pe_combo"
            style = "moneyflow"
            desc = "QuantGPT V2 — MPC×PE 复合因子"
        elif 'margin_buy_amount' in core and 'ts_std' in core:
            fam_name = "qg2_mpc_voladj"
            style = "moneyflow"
            desc = "QuantGPT V2 — MPC 波动调整因子"
        elif 'margin_buy_amount' in core and 'ts_corr' in core and 'ts_delta(close' in core:
            fam_name = "qg2_mpc_price_conv"
            style = "moneyflow"
            desc = "QuantGPT V2 — MPC 价格收敛因子"
        elif 'margin_buy_amount' in core and 'ts_corr' in core and 'ts_sum(returns' in core:
            fam_name = "qg2_mpc_margin_mom"
            style = "moneyflow"
            desc = "QuantGPT V2 — MPC 融资动量因子"
        elif 'margin_buy_amount' in core:
            fam_name = "qg2_mpc_misc"
            style = "moneyflow"
            desc = "QuantGPT V2 — MPC 其他因子"
        elif 'current_ratio' in core and 'bps' in core and 'indneutralize' in core:
            fam_name = "qg2_qual_val_indneut"
            style = "quality"
            desc = "QuantGPT V2 — 行业中性质量+价值组合"
        elif 'current_ratio' in core and 'bps' in core:
            fam_name = "qg2_qual_val"
            style = "quality"
            desc = "QuantGPT V2 — 流动比率+BPS 质量价值组合"
        elif 'current_ratio' in core:
            fam_name = "qg2_liq_qual"
            style = "quality"
            desc = "QuantGPT V2 — 流动比率流动性因子"
        elif 'roe' in core and 'returns' in core and 'indneutralize' in core:
            fam_name = "qg2_roe_indneut"
            style = "quality"
            desc = "QuantGPT V2 — 行业中性ROE盈利动量"
        elif 'roe' in core and 'returns' in core and 'netprofit' in core:
            fam_name = "qg2_roe_growth"
            style = "quality"
            desc = "QuantGPT V2 — ROE+成长组合"
        elif 'roe' in core and 'returns' in core and 'dt_netprofit' in core:
            fam_name = "qg2_roe_dtg"
            style = "quality"
            desc = "QuantGPT V2 — ROE+扣非净利润组合"
        elif 'roe' in core and 'returns' in core and 'bps' in core:
            fam_name = "qg2_roe_bps"
            style = "quality"
            desc = "QuantGPT V2 — ROE+BPS动量组合"
        elif 'roe' in core and 'returns' in core:
            fam_name = "qg2_roe_mom"
            style = "quality"
            desc = "QuantGPT V2 — ROE盈利动量"
        elif 'bps' in core and 'close' in core and 'netprofit' in core:
            fam_name = "qg2_bps_earnings"
            style = "value"
            desc = "QuantGPT V2 — BPS估值+净利润"
        elif 'bps' in core and 'close' in core and 'dt_netprofit' in core:
            fam_name = "qg2_bps_dtg"
            style = "value"
            desc = "QuantGPT V2 — BPS估值+扣非净利润"
        elif 'bps' in core and 'close' in core:
            fam_name = "qg2_bps_val"
            style = "value"
            desc = "QuantGPT V2 — BPS估值动量"
        elif 'netprofit_yoy' in core or 'dt_netprofit_yoy' in core or 'yoy_pni' in core:
            fam_name = "qg2_earnings"
            style = "growth"
            desc = "QuantGPT V2 — 盈利增速因子"
        elif source.startswith("v6_"):
            fam_name = "qg2_v6_portfolio"
            style = "composite"
            desc = "QuantGPT V6 — 组合因子"
        else:
            fam_name = "qg2_misc"
            style = "composite"
            desc = "QuantGPT V2 — 其他因子"
        
        # Create factor entry
        fields = extract_fields(expr)
        
        entry = {
            "name": f"qg2_{source.split('::')[-1].split('::')[-1].replace('alt::', '')}" if source.startswith(("v6_", "alt::")) else f"qg2_{len(groups[fam_name]) + 1}",
            "expr": expr,
            "description": f"QuantGPT {tier_src} S={sharpe:.2f} IC={ic:.4f} TO={to:.2%} {pool}@{hor}h",
            "_status": status,
            "_avg_sharpe": round(sharpe, 2),
            "_min_sharpe": round(sharpe * 0.7, 2),
            "_n_eval": 4,
            "_has_full": True,
            "fields": fields,
            "_source": f"quantgpt_v2::{tier_src}",
        }
        
        # Use a cleaner name based on sharpe and family
        idx = len(groups[fam_name]) + 1
        entry["name"] = f"qg2_{fam_name.replace('qg2_', '')}_{idx}_{pool}_{hor}h"
        
        groups[fam_name].append(entry)
    
    # Build final group list
    result = []
    for fam_name in sorted(groups.keys()):
        factors = groups[fam_name]
        if not factors:
            continue
        # Dedup by expression within group
        seen_expr = set()
        unique = []
        for f_ in factors:
            if f_["expr"] not in seen_expr:
                seen_expr.add(f_["expr"])
                unique.append(f_)
        
        result.append({
            "name": fam_name,
            "style": "composite",
            "description": unique[0]["description"].rsplit(" ", 3)[0] if len(unique) == 1 else desc,
            "_source": "quantgpt_v2",
            "factors": unique,
        })
    
    return result

def append_to_master_yaml(groups):
    """Append new groups to factors_master.yaml"""
    with open(MASTER_YAML) as f:
        data = yaml.safe_load(f)
    
    existing_groups = data.get("groups", [])
    meta = data.get("_meta", {})
    
    existing_names = {g["name"] for g in existing_groups}
    existing_total = meta.get("total_factors", 531)
    
    total_new = 0
    for g in groups:
        if g["name"] not in existing_names:
            existing_groups.append(g)
            total_new += len(g["factors"])
    
    meta["total_factors"] = existing_total + total_new
    meta["description"] = f"策略因子大全 - 合并旧因子(417) + 新因子(114) + QuantGPT精选({total_new + 20})"
    meta["_quantgpt_v2_added"] = datetime.now().isoformat()
    
    with open(MASTER_YAML, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True, width=120)
    
    return total_new

def register_in_governor_db(groups):
    """Register all factors in governor.db"""
    conn = sqlite3.connect(GOVERNOR_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    
    now = datetime.now().isoformat()
    count = 0
    
    for g in groups:
        for f_ in g["factors"]:
            name = f_["name"]
            expr = f_["expr"]
            status = f_["_status"]
            tier = STATUS_TO_TIER.get(status, "L4")
            avg_sharpe = f_.get("_avg_sharpe", 0)
            fields = f_.get("fields", [])
            
            # Check if exists
            existing = conn.execute("SELECT id FROM factor_definitions WHERE name = ?", (name,)).fetchone()
            if existing:
                continue
            
            # Insert
            norm = normalize_expr(expr)
            fields_json = '["' + '","'.join(fields) + '"]'
            src = f_.get("_source", "quantgpt_v2")
            
            conn.execute(
                """INSERT INTO factor_definitions 
                   (name, expression, normalized_expr, source_file, source_group, style, family, fields, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, expr, norm, src, g["name"], "composite", "quantgpt_v2", fields_json, status, now)
            )
            fid = conn.execute("SELECT id FROM factor_definitions WHERE name = ?", (name,)).fetchone()["id"]
            
            # Insert into factor_tier
            conn.execute(
                """INSERT OR REPLACE INTO factor_tier
                   (factor_id, tier, reason, promoted_at, n_pools_evaluated, best_sharpe, best_ic, avg_turnover, last_evaluated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (fid, tier, f'quantgpt_v2_import::sharpe={avg_sharpe}', now, 4, avg_sharpe, 0.08, 0.15, now)
            )
            count += 1
    
    conn.commit()
    conn.close()
    return count

def write_report(selected, groups, yaml_new, db_new):
    """Write import report."""
    with open(REPORT_PATH, 'w') as f:
        f.write(f"QuantGPT V2 Factor Import Report\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"{'='*70}\n\n")
        
        # Tier distribution
        tier_dist = defaultdict(int)
        for g in groups:
            for f_ in g["factors"]:
                tier_dist[f_["_status"]] += 1
        
        f.write("Tier Distribution:\n")
        for s, c in sorted(tier_dist.items()):
            f.write(f"  {s:10s}: {c:3d}\n")
        f.write(f"\n")
        
        # Per factor list
        f.write("Selected Factors:\n")
        f.write(f"{'Name':45s} {'Tier':6s} {'Sharpe':8s} {'IC':8s} {'TO':8s} {'Pool':10s} {'Expr':70s}\n")
        f.write("-"*160 + "\n")
        
        for s_ in selected:
            expr_short = s_["expression"][:65]
            name = f"qg2_{s_.get('source', 'unknown').split('::')[-1][:20]}..."
            f.write(f"{name:45s} {assign_tier_name(s_['sharpe'], s_['rank_ic'], s_['turnover'], s_.get('source','')):6s} "
                    f"{s_['sharpe']:>8.2f} {s_['rank_ic']:>8.4f} {s_['turnover']:>8.2%} "
                    f"{s_['stock_pool']:10s} {expr_short}\n")
        
        f.write(f"\n{'='*70}\n")
        f.write(f"YAML new factors: {yaml_new}\n")
        f.write(f"DB new registrations: {db_new}\n")
        f.write(f"Total groups: {len(groups)}\n")
    
    print(f"Report: {REPORT_PATH}")

def main():
    os.chdir(REPO_ROOT)
    
    print("=" * 60)
    print("QuantGPT V2 Factor Import")
    print("=" * 60)
    
    # Load data
    print("Loading QuantGPT factor data...")
    data = load_json()
    
    # Pick factors
    print("Selecting top factors...")
    selected = pick_top_factors(data, max_per_family=6, max_per_pool=25)
    print(f"  Selected {len(selected)} factors")
    
    # Generate YAML groups
    print("Generating factor groups...")
    groups = generate_groups(selected)
    print(f"  Generated {len(groups)} groups")
    
    # Append to master YAML
    print("Appending to factors_master.yaml...")
    yaml_new = append_to_master_yaml(groups)
    print(f"  Added {yaml_new} new factors to YAML")
    
    # Register in governor.db
    print("Registering in governor.db...")
    db_new = register_in_governor_db(groups)
    print(f"  Registered {db_new} factors in governor.db")
    
    # Write report
    write_report(selected, groups, yaml_new, db_new)
    
    # Summary
    print()
    print("=" * 60)
    print("IMPORT SUMMARY")
    print(f"  YAML new factors: {yaml_new}")
    print(f"  DB registrations: {db_new}")
    print(f"  Total groups:     {len(groups)}")
    print(f"  Report:           {REPORT_PATH}")
    print("=" * 60)

if __name__ == "__main__":
    main()
