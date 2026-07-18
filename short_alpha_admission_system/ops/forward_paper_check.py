#!/usr/bin/env python3
"""Read-only operational check for one frozen forward-paper session.

The first session normally has no fills because it only creates T+1 orders.
From the second session onward this report makes the required operational
checks explicit: fill rate, board-lot rejections, capital use and first PnL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def build_report(session: Path, capital_base_cny: float) -> dict[str, object]:
    fills = _frame(session / "fills.parquet")
    pnl = _frame(session / "portfolio_daily_pnl.parquet")
    status_path = session / "strategy_status.csv"
    status = pd.read_csv(status_path) if status_path.exists() else pd.DataFrame()

    report: dict[str, object] = {
        "session": str(session),
        "signal_status": status.to_dict(orient="records") if not status.empty else [],
        "fill_count": int(len(fills)),
        "execution_status": {},
        "lot_too_small_count": 0,
        "lot_too_small_ratio": 0.0,
        "portfolio_capital_usage": 0.0,
        "portfolio_net_return": None,
    }
    if fills.empty:
        return report

    execution_status = fills.get("execution_status", pd.Series(dtype="object"))
    reject_reason = fills.get("reject_reason", pd.Series(dtype="object"))
    active = fills.get("run_state", pd.Series("ACTIVE", index=fills.index)).eq("ACTIVE")
    filled_notional = pd.to_numeric(fills.get("filled_notional", 0.0), errors="coerce").fillna(0.0)
    report["execution_status"] = execution_status.value_counts(dropna=False).to_dict()
    report["lot_too_small_count"] = int(reject_reason.eq("LOT_TOO_SMALL").sum())
    report["lot_too_small_ratio"] = float(reject_reason.eq("LOT_TOO_SMALL").mean())
    report["portfolio_capital_usage"] = float(filled_notional[active].sum() / capital_base_cny)
    if not pnl.empty and "net_return" in pnl:
        report["portfolio_net_return"] = float(pd.to_numeric(pnl["net_return"], errors="coerce").fillna(0.0).sum())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", required=True, type=Path)
    parser.add_argument("--trade-date", required=True)
    parser.add_argument("--capital-base-cny", type=float, default=10_000_000.0)
    args = parser.parse_args()
    session = args.book / "sessions" / f"trade_date={args.trade_date}"
    if not session.exists():
        raise SystemExit(f"session not found: {session}")
    print(json.dumps(build_report(session, args.capital_base_cny), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
