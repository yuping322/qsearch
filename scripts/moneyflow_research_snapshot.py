#!/usr/bin/env python3
"""Build a lightweight research snapshot for the moneyflow divergence repair line.

The script does not run a full backtest. It consolidates the existing PoC
outputs so we can track which moneyflow-related ideas are actually worth
deeper validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "moneyflow_divergence_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def main() -> None:
    gap = load_csv(ROOT / "output" / "d1d3_alpha_poc" / "data_gap_report.csv")
    board = load_csv(ROOT / "output" / "d1d3_alpha_poc" / "candidate_factor_board.csv")
    event = load_csv(ROOT / "output" / "d1d3_alpha_poc" / "event_study_report.csv")
    yearly = load_csv(ROOT / "output" / "d1d3_alpha_poc" / "event_study_yearly_report.csv")

    report = {
        "data_gap": {},
        "candidate_shortlist": [],
        "event_summary": [],
        "notes": [],
    }

    if not gap.empty and "source" in gap.columns:
        mf = gap[gap["source"].astype(str).str.contains("moneyflow", case=False, na=False)]
        if not mf.empty:
            row = mf.iloc[0].to_dict()
            report["data_gap"] = {
                "start": row.get("start"),
                "end": row.get("end"),
                "rows": int(row.get("rows", 0) or 0),
                "stocks": int(row.get("stocks", 0) or 0),
                "usable_for_d1d3": bool(row.get("usable_for_d1d3", True)),
                "missing_rate": float(row.get("missing_rate", 0.0) or 0.0),
            }

    if not board.empty and "factor" in board.columns:
        mf_rows = board[board["factor"].astype(str).str.contains("mf|flow|repair|rev|turnover|ind_rev", case=False, na=False)].copy()
        if not mf_rows.empty:
            mf_rows = mf_rows.sort_values(["horizon", "ic_mean"], ascending=[True, False])
            for _, row in mf_rows.head(15).iterrows():
                report["candidate_shortlist"].append(
                    {
                        "factor": row.get("factor"),
                        "horizon": int(row.get("horizon", 0) or 0),
                        "ic_mean": float(row.get("ic_mean", 0.0) or 0.0),
                        "test_2025_2026_ic": float(row.get("test_2025_2026_ic", 0.0) or 0.0),
                        "train_2021_2023_ic": float(row.get("train_2021_2023_ic", 0.0) or 0.0),
                        "valid_2024_ic": float(row.get("valid_2024_ic", 0.0) or 0.0),
                    }
                )

    if not event.empty and "event" in event.columns:
        for _, row in event[event["event"].astype(str).str.contains("mf_rev|lhb|limit", case=False, na=False)].iterrows():
            report["event_summary"].append(
                {
                    "event": row.get("event"),
                    "horizon": int(row.get("horizon", 0) or 0),
                    "n": int(row.get("n", 0) or 0),
                    "mean_ret": float(row.get("mean_ret", 0.0) or 0.0),
                    "win_rate": float(row.get("win_rate", 0.0) or 0.0),
                }
            )

    report["notes"] = [
        "mf_rev alone is weak in the current PoC.",
        "Repair-style combinations with low-vol / stability / industry filters deserve priority.",
        "LHB institutional buy and net buy positives are the strongest event overlays in the current snapshot.",
    ]

    (OUT_DIR / "moneyflow_research_snapshot.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = ["# Moneyflow Research Snapshot", ""]
    lines.append("## Data Gap")
    for k, v in report["data_gap"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Candidate Shortlist")
    for row in report["candidate_shortlist"][:10]:
        lines.append(
            f"- {row['factor']} | h={row['horizon']} | ic_mean={row['ic_mean']:.4f} | "
            f"test_ic={row['test_2025_2026_ic']:.4f}"
        )
    lines.append("")
    lines.append("## Event Summary")
    for row in report["event_summary"][:12]:
        lines.append(
            f"- {row['event']} | h={row['horizon']} | n={row['n']} | "
            f"mean_ret={row['mean_ret']:.4f} | win_rate={row['win_rate']:.3f}"
        )
    lines.append("")
    lines.append("## Notes")
    for n in report["notes"]:
        lines.append(f"- {n}")
    (OUT_DIR / "moneyflow_research_snapshot.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote {OUT_DIR / 'moneyflow_research_snapshot.md'}")


if __name__ == "__main__":
    main()
