from __future__ import annotations

import json

import pandas as pd

from qsearch.beta_alpha_framework.beta import build_beta_features, select_betas
from qsearch.beta_alpha_framework.config import DEFAULT_BETAS, FrameworkConfig
from qsearch.beta_alpha_framework.pipeline import run_framework
from qsearch.beta_alpha_framework.regime import build_market_regime


def _sample_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=8)
    stocks = [
        ("000001.SZ", "半导体", 0.88, 0.86),
        ("000002.SZ", "通信设备", 0.82, 0.80),
        ("000003.SZ", "银行", 0.42, 0.62),
        ("000004.SZ", "煤炭开采", 0.46, 0.64),
        ("000005.SZ", "化学制药", 0.66, 0.70),
        ("000006.SZ", "生物制药", 0.63, 0.68),
        ("000007.SZ", "小金属", 0.58, 0.55),
        ("000008.SZ", "专用机械", 0.74, 0.76),
    ]
    rows = []
    for i, date in enumerate(dates):
        for j, (code, industry, mom_base, ma_base) in enumerate(stocks):
            drift = i * 0.01 - j * 0.002
            rows.append(
                {
                    "trade_date": date,
                    "stock_code": code,
                    "industry": industry,
                    "v9_pure_mom20": mom_base + drift,
                    "v9_pure_closema20": ma_base + drift,
                    "v9_pure_amount": 0.55 + (j % 3) * 0.08 + i * 0.005,
                    "v9_pure_lowvol20": 0.70 - (j % 4) * 0.05,
                    "v9_pure_turnover": 0.35 + (j % 5) * 0.07,
                    "v9_comp_mom20": mom_base + drift,
                    "v9_comp_lowvol20": 0.60,
                    "v9_comp_amount": 0.55,
                    "v9_ensemble_stock": 0.52 + (j % 4) * 0.06,
                    "v9_ensemble_ca": 0.50 + (j % 3) * 0.07,
                    "v9_ensemble_all": 0.56,
                    "v9_strong_ensemble": 0.48 + (j % 5) * 0.06,
                    "v9_mega_ensemble": 0.50,
                    "correct_fwd_ret_1": 0.15 + i * 0.03 - j * 0.01,
                    "correct_fwd_ret_5": 0.55 + i * 0.08 - j * 0.02,
                    "correct_fwd_ret_10": 0.80 + i * 0.10 - j * 0.02,
                    "correct_fwd_ret_20": 1.10 + i * 0.12 - j * 0.02,
                }
            )
    return pd.DataFrame(rows)


def test_regime_and_beta_selection_smoke() -> None:
    panel = _sample_panel()
    config = FrameworkConfig(min_beta_members=2, top_beta_n=2)

    regime = build_market_regime(panel, config)
    beta_features = build_beta_features(panel, DEFAULT_BETAS, config)
    selected = select_betas(beta_features, regime, config)

    assert not regime.empty
    assert {"regime_state", "risk_on_score", "max_attack_weight"}.issubset(regime.columns)
    assert not beta_features.empty
    assert {"beta_id", "beta_score", "beta_state"}.issubset(beta_features.columns)
    assert not selected.empty
    assert selected.groupby("trade_date")["target_beta_weight"].sum().le(0.75).all()


def test_run_framework_writes_artifacts(tmp_path) -> None:
    panel_path = tmp_path / "panel.parquet"
    output_dir = tmp_path / "out"
    _sample_panel().to_parquet(panel_path, index=False)

    config = FrameworkConfig(
        panel_path=panel_path,
        output_dir=output_dir,
        start_date="2024-01-02",
        forward_return_col="correct_fwd_ret_5",
        cost_bps=15.0,
        top_beta_n=2,
        top_stock_n=2,
        rebalance_every_n_days=2,
        min_beta_members=2,
    )
    summary = run_framework(config)

    assert summary["data"]["n_rebalance_dates"] == 4
    assert summary["data"]["concept_lifecycle_rows"] > 0
    assert summary["data"]["stock_concept_context_rows"] > 0
    assert summary["performance"]["beta_alpha_gate"]["n"] > 0
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "concept_lifecycle_board.csv").exists()
    assert (output_dir / "stock_concept_feature_board.csv").exists()
    assert (output_dir / "etf_carrier_board.csv").exists()
    assert (output_dir / "etf_lifecycle_board.csv").exists()
    assert (output_dir / "beta_etf_lifecycle_board.csv").exists()
    assert (output_dir / "data_gap_report.csv").exists()
    assert (output_dir / "portfolio_signal_daily.csv").exists()
    assert {"trade_date", "beta_id", "etf_code", "etf_phase_score"}.issubset(pd.read_csv(output_dir / "etf_lifecycle_board.csv").columns)
    assert {"source", "status", "next_action"}.issubset(pd.read_csv(output_dir / "data_gap_report.csv").columns)

    written = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert written["config"]["top_beta_n"] == 2
    assert written["performance"]["beta_only"]["n"] > 0


def test_run_framework_enables_etf_lifecycle_when_fund_daily_exists(tmp_path) -> None:
    panel_path = tmp_path / "panel.parquet"
    data_root = tmp_path / "data"
    output_dir = tmp_path / "out"
    _sample_panel().to_parquet(panel_path, index=False)

    etf_dir = data_root / "tushare" / "etf_basic"
    etf_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "ts_code": "512930.SH",
                "csname": "平安人工智能ETF",
                "extname": "人工智能ETF",
                "cname": "平安中证人工智能主题交易型开放式指数证券投资基金",
                "index_code": "930713.CSI",
                "index_name": "中证人工智能主题指数",
                "exchange": "SH",
                "list_date": "20190823",
                "mgr_name": "平安基金",
            },
            {
                "ts_code": "159995.SZ",
                "csname": "芯片ETF",
                "extname": "芯片ETF",
                "cname": "华夏国证半导体芯片交易型开放式指数证券投资基金",
                "index_code": "980017.CNI",
                "index_name": "国证半导体芯片指数",
                "exchange": "SZ",
                "list_date": "20200120",
                "mgr_name": "华夏基金",
            },
        ]
    ).to_parquet(etf_dir / "static.parquet", index=False)

    dates = pd.bdate_range("2024-01-02", periods=40)
    fund_rows = []
    for i, date in enumerate(dates):
        fund_rows.append(
            {
                "ts_code": "512930.SH",
                "trade_date": date.strftime("%Y%m%d"),
                "close": 1.00 + i * 0.012,
                "amount": 1000 + i * 20,
                "vol": 100 + i,
            }
        )
        fund_rows.append(
            {
                "ts_code": "159995.SZ",
                "trade_date": date.strftime("%Y%m%d"),
                "close": 1.20 + i * 0.004,
                "amount": 800 + i * 5,
                "vol": 80 + i,
            }
        )
    fund_dir = data_root / "tushare" / "fund_daily"
    fund_dir.mkdir(parents=True)
    pd.DataFrame(fund_rows).to_parquet(fund_dir / "all.parquet", index=False)

    config = FrameworkConfig(
        panel_path=panel_path,
        data_root=data_root,
        output_dir=output_dir,
        start_date="2024-01-02",
        forward_return_col="correct_fwd_ret_5",
        top_beta_n=2,
        top_stock_n=2,
        rebalance_every_n_days=2,
        min_beta_members=2,
    )
    summary = run_framework(config)

    assert summary["data"]["etf_carrier_rows"] > 0
    assert summary["data"]["etf_lifecycle_rows"] > 0
    assert summary["data"]["beta_etf_lifecycle_rows"] > 0

    etf_lifecycle = pd.read_csv(output_dir / "etf_lifecycle_board.csv")
    beta_lifecycle = pd.read_csv(output_dir / "beta_etf_lifecycle_board.csv")
    beta_score = pd.read_csv(output_dir / "beta_score_board.csv")
    assert {"etf_heat_score", "etf_phase", "etf_phase_score"}.issubset(etf_lifecycle.columns)
    assert etf_lifecycle["etf_phase_score"].notna().any()
    assert {"beta_etf_heat_score", "dominant_etf_phase"}.issubset(beta_lifecycle.columns)
    assert beta_lifecycle["beta_etf_heat_score"].notna().any()
    assert {"beta_score_raw_base", "etf_lifecycle_multiplier", "beta_etf_phase_score"}.issubset(beta_score.columns)
    assert (beta_score["etf_lifecycle_multiplier"].fillna(1.0) != 1.0).any()
