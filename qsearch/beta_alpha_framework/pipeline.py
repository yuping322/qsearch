"""End-to-end pipeline for the beta + alpha framework PoC."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from qsearch.beta_alpha_framework.alpha import select_alpha
from qsearch.beta_alpha_framework.backtest import (
    backtest_portfolio,
    build_alpha_only_portfolio,
    build_beta_only_portfolio,
)
from qsearch.beta_alpha_framework.beta import apply_etf_lifecycle_gate, build_beta_features, select_betas
from qsearch.beta_alpha_framework.concept import build_concept_lifecycle_features
from qsearch.beta_alpha_framework.config import DEFAULT_BETAS, FrameworkConfig
from qsearch.beta_alpha_framework.data import load_panel
from qsearch.beta_alpha_framework.data_gap import build_data_gap_report
from qsearch.beta_alpha_framework.etf import build_etf_carrier_board, build_etf_lifecycle_features
from qsearch.beta_alpha_framework.news import build_news_event_features
from qsearch.beta_alpha_framework.portfolio import build_portfolio
from qsearch.beta_alpha_framework.regime import build_market_regime


def _rebalance_mask(dates: list[pd.Timestamp], every: int) -> set[pd.Timestamp]:
    return set(dates[:: max(1, every)])


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run_framework(config: FrameworkConfig | None = None) -> dict:
    config = config or FrameworkConfig()
    output_dir = config.output_dir
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_panel(config)
    rebalance_dates = _rebalance_mask(data.trade_dates, config.rebalance_every_n_days)
    panel_reb = data.panel[data.panel["trade_date"].isin(rebalance_dates)].copy()

    regime = build_market_regime(data.panel, config)
    concept_lifecycle, stock_concept_context = build_concept_lifecycle_features(data.panel, config)
    news_event_context = build_news_event_features(data.panel, config)
    etf_carrier_board = build_etf_carrier_board(config)
    etf_lifecycle, beta_etf_lifecycle = build_etf_lifecycle_features(etf_carrier_board, config)
    data_gap_report = build_data_gap_report(
        config,
        concept_lifecycle=concept_lifecycle,
        news_event_context=news_event_context,
        etf_carrier_board=etf_carrier_board,
        etf_lifecycle=etf_lifecycle,
    )
    beta_features = build_beta_features(data.panel, DEFAULT_BETAS, config)
    beta_features = apply_etf_lifecycle_gate(beta_features, beta_etf_lifecycle, config)
    selected_betas = select_betas(beta_features, regime, config)
    selected_betas = selected_betas[selected_betas["trade_date"].isin(rebalance_dates)].copy()
    stock_concept_context_reb = stock_concept_context[stock_concept_context["trade_date"].isin(rebalance_dates)].copy()

    alpha_picks = select_alpha(
        panel_reb,
        selected_betas,
        DEFAULT_BETAS,
        config,
        stock_concept_context=stock_concept_context_reb,
        news_event_context=news_event_context,
    )
    beta_alpha_portfolio = build_portfolio(alpha_picks, config)
    beta_only_portfolio = build_beta_only_portfolio(panel_reb, selected_betas, DEFAULT_BETAS, config)
    alpha_only_portfolio = build_alpha_only_portfolio(panel_reb, config)

    beta_alpha_returns, beta_alpha_summary = backtest_portfolio(beta_alpha_portfolio, config, "beta_alpha_gate")
    beta_only_returns, beta_only_summary = backtest_portfolio(beta_only_portfolio, config, "beta_only")
    alpha_only_returns, alpha_only_summary = backtest_portfolio(alpha_only_portfolio, config, "alpha_only")

    summaries = {
        "config": {
            "start_date": config.start_date,
            "end_date": config.end_date,
            "forward_return_col": config.forward_return_col,
            "cost_bps": config.cost_bps,
            "top_beta_n": config.top_beta_n,
            "top_stock_n": config.top_stock_n,
            "rebalance_every_n_days": config.rebalance_every_n_days,
        },
        "data": {
            "panel_rows": int(len(data.panel)),
            "rebalance_rows": int(len(panel_reb)),
            "n_trade_dates": int(len(data.trade_dates)),
            "n_rebalance_dates": int(len(rebalance_dates)),
            "concept_lifecycle_rows": int(len(concept_lifecycle)),
            "stock_concept_context_rows": int(len(stock_concept_context_reb)),
            "news_event_rows": int(len(news_event_context)),
            "etf_carrier_rows": int(len(etf_carrier_board)),
            "etf_lifecycle_rows": int(len(etf_lifecycle)),
            "beta_etf_lifecycle_rows": int(len(beta_etf_lifecycle)),
        },
        "performance": {
            "beta_alpha_gate": beta_alpha_summary,
            "beta_only": beta_only_summary,
            "alpha_only": alpha_only_summary,
        },
        "artifacts": {
            "regime_board": str(output_dir / "regime_board.csv"),
            "concept_lifecycle_board": str(output_dir / "concept_lifecycle_board.csv"),
            "stock_concept_feature_board": str(output_dir / "stock_concept_feature_board.csv"),
            "news_event_board": str(output_dir / "news_event_board.csv"),
            "etf_carrier_board": str(output_dir / "etf_carrier_board.csv"),
            "etf_lifecycle_board": str(output_dir / "etf_lifecycle_board.csv"),
            "beta_etf_lifecycle_board": str(output_dir / "beta_etf_lifecycle_board.csv"),
            "data_gap_report": str(output_dir / "data_gap_report.csv"),
            "beta_score_board": str(output_dir / "beta_score_board.csv"),
            "selected_beta_board": str(output_dir / "selected_beta_board.csv"),
            "alpha_pick_board": str(output_dir / "alpha_pick_board.csv"),
            "portfolio_signal_daily": str(output_dir / "portfolio_signal_daily.csv"),
            "backtest_returns": str(output_dir / "backtest_returns.csv"),
            "summary": str(output_dir / "summary.json"),
        },
    }

    returns = pd.concat([beta_alpha_returns, beta_only_returns, alpha_only_returns], ignore_index=True)
    _write_csv(regime, output_dir / "regime_board.csv")
    _write_csv(concept_lifecycle, output_dir / "concept_lifecycle_board.csv")
    _write_csv(stock_concept_context_reb, output_dir / "stock_concept_feature_board.csv")
    _write_csv(news_event_context, output_dir / "news_event_board.csv")
    _write_csv(etf_carrier_board, output_dir / "etf_carrier_board.csv")
    _write_csv(etf_lifecycle, output_dir / "etf_lifecycle_board.csv")
    _write_csv(beta_etf_lifecycle, output_dir / "beta_etf_lifecycle_board.csv")
    _write_csv(data_gap_report, output_dir / "data_gap_report.csv")
    _write_csv(beta_features, output_dir / "beta_score_board.csv")
    _write_csv(selected_betas, output_dir / "selected_beta_board.csv")
    _write_csv(alpha_picks, output_dir / "alpha_pick_board.csv")
    _write_csv(beta_alpha_portfolio, output_dir / "portfolio_signal_daily.csv")
    _write_csv(returns, output_dir / "backtest_returns.csv")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    return summaries
