from pathlib import Path

import pandas as pd

from ops.forward_paper_check import build_report


def test_forward_paper_check_reports_lot_rejections_and_active_usage(tmp_path: Path) -> None:
    session = tmp_path / "sessions" / "trade_date=2026-07-21"
    session.mkdir(parents=True)
    pd.DataFrame([
        {"execution_status": "REJECTED", "reject_reason": "LOT_TOO_SMALL", "run_state": "ACTIVE", "filled_notional": 0.0},
        {"execution_status": "FILLED", "reject_reason": "", "run_state": "ACTIVE", "filled_notional": 500_000.0},
        {"execution_status": "FILLED", "reject_reason": "", "run_state": "SHADOW", "filled_notional": 100_000.0},
    ]).to_parquet(session / "fills.parquet", index=False)
    pd.DataFrame([{"net_return": 0.01}]).to_parquet(session / "portfolio_daily_pnl.parquet", index=False)
    pd.DataFrame([{"strategy_id": "e5c", "status": "READY"}]).to_csv(session / "strategy_status.csv", index=False)

    report = build_report(session, 10_000_000.0)

    assert report["lot_too_small_count"] == 1
    assert report["lot_too_small_ratio"] == 1 / 3
    assert report["portfolio_capital_usage"] == 0.05
    assert report["portfolio_net_return"] == 0.01
