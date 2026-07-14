from __future__ import annotations

import pandas as pd


def decision_table(strategy_board: pd.DataFrame, period_board: pd.DataFrame,
                   engineering: pd.DataFrame, primary_scenario: str | None = None) -> pd.DataFrame:
    rows = []
    ids = set(strategy_board.get("strategy_id", pd.Series(dtype=object))) | set(engineering.get("strategy_id", pd.Series(dtype=object)))
    for sid in sorted(ids):
        board_rows = strategy_board[strategy_board["strategy_id"].eq(sid)] if not strategy_board.empty else pd.DataFrame()
        row = board_rows.iloc[0] if not board_rows.empty else pd.Series({"strategy_id": sid, "strategy_version": None})
        eng = engineering[engineering["strategy_id"].eq(sid)] if not engineering.empty else pd.DataFrame()
        eng_status = str(eng["engineering_status"].iloc[0]) if not eng.empty else "UNKNOWN"
        data_status = str(eng["data_status"].iloc[0]) if "data_status" in eng and not eng.empty else "PASS"
        data_issues = str(eng["data_issues"].iloc[0]) if "data_issues" in eng and not eng.empty else ""
        trial_status = str(eng["trial_census_status"].iloc[0]) if "trial_census_status" in eng and not eng.empty else "missing"
        periods = period_board[period_board["strategy_id"].eq(sid)] if not period_board.empty else pd.DataFrame()
        if primary_scenario and "scenario_id" in periods:
            periods = periods[periods["scenario_id"].eq(primary_scenario)]
        lockbox = periods[periods["period_label"].eq("lockbox")] if not periods.empty else pd.DataFrame()
        validation = periods[periods["period_label"].eq("validation")] if not periods.empty else pd.DataFrame()
        reasons: list[str] = []
        decision = "NotEvaluated"
        if eng_status in {"FAILED", "DATA_BLOCKED"} or data_status == "BLOCK":
            decision = "DataBlocked"
            reasons.append("engineering_failed" if eng_status in {"FAILED", "DATA_BLOCKED"} else "data_blocked")
            if data_issues:
                reasons.append(data_issues)
        elif validation.empty or lockbox.empty:
            decision = "Watch"
            reasons.append("validation_or_lockbox_missing")
        elif float(validation["mean"].iloc[0]) <= 0 or float(lockbox["mean"].iloc[0]) <= 0:
            decision = "Reject"
            reasons.append("validation_or_lockbox_mean_non_positive")
        elif float(lockbox["sharpe"].iloc[0]) <= 0.6 or float(lockbox["max_drawdown"].iloc[0]) <= -0.20:
            decision = "Watch"
            reasons.append("lockbox_risk_gate_failed")
        else:
            decision = "Promote"
            reasons.append("fixed_first_pass_direction_gate")
        if trial_status in {"missing", "partial"}:
            reasons.append("trial_census_incomplete")
            if decision == "Promote":
                decision = "Watch"
        rows.append({"strategy_id": sid, "strategy_version": row.get("strategy_version"),
                     "engineering_status": eng_status, "data_status": data_status,
                     "trial_census_status": trial_status, "admission_decision": decision,
                     "decision_reason": ";".join(reasons)})
    return pd.DataFrame(rows)
