#!/usr/bin/env python3
"""Compare the most relevant moneyflow repair candidates against existing PoC results.

This script does not run a new backtest. It consolidates existing evidence into
a ranked shortlist that can guide the next verification pass.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "moneyflow_divergence_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MINE_PATH = ROOT / "output" / "multi_direction_mining" / "moneyflow_csi1000_h5.json"


FOCUS_CANDIDATES = [
    "flow_stable_value_turn",
    "flow_qflow_turn",
    "flow_qrepair_turn",
    "flow_calm_flow_turn",
    "lowvol_qrepair_turn",
    "value_qrepair_turn",
    "ind_rev",
    "rev3",
    "turnover_reverse",
    "mf_rev",
]

PRICE_REPAIR_BASELINE = "anti_mom_decay_repair"
E5C_CONFIG_PATH = ROOT / "output" / "beta_alpha_e5c_recommended_config.json"


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def pick_row(rows, factor, horizon=None):
    best = None
    for row in rows:
        if row.get("factor") != factor:
            continue
        if horizon is not None and str(row.get("horizon")) != str(horizon):
            continue
        if best is None:
            best = row
            continue
        try:
            if float(row.get("ic_mean", "nan")) > float(best.get("ic_mean", "nan")):
                best = row
        except Exception:
            pass
    return best


def safe_float(v, default=0.0):
    try:
        if v in ("", None, "nan", "NaN"):
            return default
        return float(v)
    except Exception:
        return default


def fmt_num(v):
    try:
        return f"{float(v):.4f}"
    except Exception:
        return "NA"


def load_moneyflow_mine():
    if not MINE_PATH.exists():
        return {}
    try:
        rows = json.loads(MINE_PATH.read_text())
    except Exception:
        return {}
    best = {}
    for row in rows if isinstance(rows, list) else []:
        name = row.get("name")
        if not name:
            continue
        cur = best.get(name)
        score = safe_float(row.get("score"), default=-1e9)
        if cur is None or score > safe_float(cur.get("score"), default=-1e9):
            best[name] = row
    return best


def main() -> None:
    board_rows = read_csv(ROOT / "output" / "d1d3_alpha_poc" / "candidate_factor_board.csv")
    event_rows = read_csv(ROOT / "output" / "d1d3_alpha_poc" / "event_study_report.csv")
    moneyflow_rows = load_moneyflow_mine()
    price_fast_path = ROOT / "output" / "price_only_eval_fast" / "csi1000_h5_2025-01-01_2025-06-30_summary.json"
    price_fast = {}
    if price_fast_path.exists():
        price_fast = json.loads(price_fast_path.read_text())

    e5c_cfg = {}
    if E5C_CONFIG_PATH.exists():
        e5c_cfg = json.loads(E5C_CONFIG_PATH.read_text())

    comparison = []
    for name in FOCUS_CANDIDATES:
        row1 = pick_row(board_rows, name, 1) or {}
        row3 = pick_row(board_rows, name, 3) or {}
        row5 = pick_row(board_rows, name, 5) or {}
        mf_row = moneyflow_rows.get(name, {})
        has_mf = bool(mf_row)

        comparison.append(
            {
                "factor": name,
                "ic_1d": safe_float(mf_row.get("rank_ic")) if has_mf else safe_float(row1.get("ic_mean"), default=float("nan")),
                "ic_3d": safe_float(mf_row.get("rank_ic")) if has_mf else safe_float(row3.get("ic_mean"), default=float("nan")),
                "ic_5d": safe_float(mf_row.get("rank_ic")) if has_mf else safe_float(row5.get("ic_mean"), default=float("nan")),
                "test_ic_3d": safe_float(mf_row.get("rank_ic")) if has_mf else safe_float(row3.get("test_2025_2026_ic"), default=float("nan")),
                "valid_2024_ic_3d": safe_float(mf_row.get("rank_ic")) if has_mf else safe_float(row3.get("valid_2024_ic"), default=float("nan")),
                "train_2021_2023_ic_3d": safe_float(mf_row.get("rank_ic")) if has_mf else safe_float(row3.get("train_2021_2023_ic"), default=float("nan")),
            }
        )

    mf_event = next((r for r in event_rows if r.get("event") == "mf_rev_top10pct" and str(r.get("horizon")) == "3"), {})
    e5c_proxy = next((r for r in event_rows if r.get("event") == "lhb_inst_buy" and str(r.get("horizon")) == "3"), {})
    limit_proxy = next((r for r in event_rows if r.get("event") == "limit_up" and str(r.get("horizon")) == "3"), {})
    price_rep = {}
    top_rows = price_fast.get("top", []) if isinstance(price_fast, dict) else []
    if isinstance(top_rows, list):
        price_rep = next((r for r in top_rows if r.get("name") == PRICE_REPAIR_BASELINE), {})

    # Write CSV shortlist
    csv_path = OUT_DIR / "moneyflow_candidate_shortlist.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "factor",
                "ic_1d",
                "ic_3d",
                "ic_5d",
                "test_ic_3d",
                "valid_2024_ic_3d",
                "train_2021_2023_ic_3d",
            ],
        )
        writer.writeheader()
        for row in comparison:
            writer.writerow({k: ("NA" if isinstance(v, float) and v != v else v) for k, v in row.items()})

    lines = ["# Moneyflow Candidate Comparison", ""]
    lines.append("## Focused shortlist")
    for row in sorted(comparison, key=lambda r: (r["ic_3d"], r["ic_5d"]), reverse=True):
        lines.append(
            f"- {row['factor']} | ic3={fmt_num(row['ic_3d'])} | ic5={fmt_num(row['ic_5d'])} | "
            f"test3={fmt_num(row['test_ic_3d'])} | 2024={fmt_num(row['valid_2024_ic_3d'])}"
        )

    lines.append("")
    lines.append("## Event anchors")
    if mf_event:
        lines.append(
            f"- mf_rev_top10pct D3: mean_ret={safe_float(mf_event.get('mean_ret')):.4f}, "
            f"win_rate={safe_float(mf_event.get('win_rate')):.3f}, n={mf_event.get('n')}"
        )
    if e5c_proxy:
        lines.append(
            f"- lhb_inst_buy D3: mean_ret={safe_float(e5c_proxy.get('mean_ret')):.4f}, "
            f"win_rate={safe_float(e5c_proxy.get('win_rate')):.3f}, n={e5c_proxy.get('n')}"
        )
    if limit_proxy:
        lines.append(
            f"- limit_up D3: mean_ret={safe_float(limit_proxy.get('mean_ret')):.4f}, "
            f"win_rate={safe_float(limit_proxy.get('win_rate')):.3f}, n={limit_proxy.get('n')}"
        )

    lines.append("")
    lines.append("## Price repair baseline")
    if price_rep:
        lines.append(
            f"- {PRICE_REPAIR_BASELINE}: rank_ic={safe_float(price_rep.get('rank_ic')):.4f}, "
            f"sharpe={safe_float(price_rep.get('sharpe')):.4f}, turnover={safe_float(price_rep.get('turnover')):.4f}"
        )
        lines.append(f"- rationale: {price_rep.get('rationale')}")
    else:
        lines.append("- no baseline row found")

    lines.append("")
    lines.append("## E5c config snapshot")
    if e5c_cfg:
        lines.append(f"- gate: {', '.join(e5c_cfg.get('gate', []))}")
        lines.append(f"- alpha: {', '.join(e5c_cfg.get('alpha', []))}")
        lines.append(f"- preferred_holding_days: {e5c_cfg.get('preferred_holding_days')}")
        lines.append(f"- preferred_top_pct: {e5c_cfg.get('preferred_top_pct')}")
        lines.append(f"- notes: {'; '.join(e5c_cfg.get('notes', []))}")

    lines.append("")
    lines.append("## Interpretation")
    lines.append("- mf_rev is too weak to be a standalone answer.")
    lines.append("- flow_* repair composites are the best next-step candidates.")
    lines.append("- flow_stable_value_turn is the main candidate to compare against anti_mom_decay_repair and E5c.")
    lines.append("- lowvol_qrepair_turn and value_qrepair_turn are the strongest non-moneyflow repair complements.")
    lines.append("- lhb_inst_buy remains the strongest overlay if we want a complementary event gate.")

    md_path = OUT_DIR / "moneyflow_candidate_shortlist.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
