# Production system configuration
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA = {
    "panel_path": BASE_DIR / "data" / "panel_with_correct_returns_extended.parquet",
    "fwd_ret_col": "correct_fwd_ret_5",
    "price_col": "fwd_ret_1",
    "first_date": "2021-01-04",
    "last_date": "2026-06-22",
}

SIGNAL_CONFIG = {
    "ensemble_signals": [
        "v9_strong_ensemble",
        "v9_ensemble_stock",
        "v9_ensemble_all",
        "v9_ensemble_ca",
    ],
    "mom20_signals": [
        "v9_pure_mom20", "v9_ca_if_basis_mom20", "v9_ca3_mom20",
        "v9_ca_qvix_300_mom20", "v9_ca_pcr_50etf_mom20",
    ],
    "amount_signals": [
        "v9_pure_amount", "v9_ca_if_basis_amount", "v9_ca3_amount",
        "v9_ca_qvix_300_amount", "v9_ca_pcr_50etf_amount",
    ],
    "lowvol_signals": [
        "v9_comp_lowvol20", "v9_pure_lowvol20", "v9_nl_lowvol20",
    ],
    "turnover_signals": [
        "v9_comp_turnover", "v9_nl_turnover", "v9_pure_turnover",
    ],
}

ALL_SIGNALS = [s for g in SIGNAL_CONFIG.values() for s in g]

FUSION = {
    "rolling_ic_window": 60,
    "min_periods_ic": 20,
    "top_n_picks": 20,
    "signal_groups": {
        "ensemble_signals": 0.40,
        "mom20_signals": 0.25,
        "amount_signals": 0.20,
        "lowvol_signals": 0.00,
        "turnover_signals": 0.00,
    },
    "min_positive_ic_ratio": 0.55,
}

RISK = {
    "max_position_pct": 0.02,
    "max_sector_pct": 0.20,
    "max_leverage": 1.0,
    "cash_reserve_pct": 0.10,
    "stock_stop_loss_pct": -0.07,
    "portfolio_stop_loss_pct": -0.15,
    "daily_stop_loss_pct": -0.04,
    "max_drawdown_pct": -0.15,
    "drawdown_recovery_pct": 0.05,
    "circuit_breaker": {
        "rolling_ic_threshold": 0.0,
        "rolling_ir_threshold": 0.1,
        "lookback_days": 20,
        "min_stocks_screened": 100,
    },
    "beta_hedge": False,
}

WALK_FORWARD = {
    "train_years": 2,
    "test_months": 6,
    "step_months": 3,
    "holding_period": 5,
    "cost_bps": 15,
    "top_pct": 0.10,
    "min_folds": 4,
}

OUTPUT = {
    "dir": BASE_DIR / "output" / "live_production",
    "reports_dir": BASE_DIR / "output" / "live_production" / "reports",
    "signals_dir": BASE_DIR / "output" / "live_production" / "signals",
    "paper_dir": BASE_DIR / "output" / "live_production" / "paper",
    "walk_forward_dir": BASE_DIR / "output" / "live_production" / "walk_forward",
}

for path in OUTPUT.values():
    path.mkdir(parents=True, exist_ok=True)

INDUSTRY_CAP = {
    "max_pct": 0.15,
    "column": "industry",
}

CURRENT_DATE = "2026-06-25"
CURRENT_TRADE_DATE = "2026-06-22"
