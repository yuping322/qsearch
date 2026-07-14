import pandas as pd

from short_alpha_admission.regime import activation_plan, market_snapshot


def test_regime_snapshot_is_observable_and_not_fitted():
    prices = pd.DataFrame(
        {
            "stock_code": ["000001.SZ"] * 6,
            "trade_date": pd.date_range("2025-01-01", periods=6),
            "close": [100, 99, 98, 97, 96, 95],
            "is_limit_up": [False] * 6,
        }
    )
    snapshot = market_snapshot(prices)
    assert snapshot["status"] == "STRESS"
    assert snapshot["is_fitted"] is False


def test_activation_plan_never_enables_imported_candidate():
    decisions = pd.DataFrame(
        [{"strategy_id": "industry_heat", "strategy_version": "v1"}]
    )
    plan = activation_plan({"status": "RISK_ON_DIFFUSION"}, decisions)
    assert plan.loc[0, "recommended_action"] == "CANDIDATE"
    assert bool(plan.loc[0, "enabled"]) is False


def test_lhb_overlay_is_paused_in_stress():
    decisions = pd.DataFrame(
        [{"strategy_id": "lhb_overlay", "strategy_version": "vendor_event_v1"}]
    )
    plan = activation_plan({"status": "STRESS"}, decisions)
    assert plan.loc[0, "recommended_action"] == "PAUSE"
