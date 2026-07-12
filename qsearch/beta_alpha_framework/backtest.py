"""Simple non-overlapping backtests for framework smoke validation."""

from __future__ import annotations

import math

import pandas as pd

from qsearch.beta_alpha_framework.alpha import add_alpha_scores
from qsearch.beta_alpha_framework.config import BetaDefinition, FrameworkConfig
from qsearch.beta_alpha_framework.data import filter_beta_panel
from qsearch.beta_alpha_framework.utils import pct_return


def _rebalance_dates(dates: list[pd.Timestamp], every: int) -> set[pd.Timestamp]:
    return set(dates[:: max(1, every)])


def summarize_returns(returns: pd.Series, periods_per_year: int = 252 // 5) -> dict:
    r = returns.dropna()
    if r.empty:
        return {"n": 0, "total_return": 0.0, "ann_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "win_rate": 0.0}
    equity = (1.0 + r).cumprod()
    total = float(equity.iloc[-1] - 1.0)
    ann = float((1.0 + total) ** (periods_per_year / max(len(r), 1)) - 1.0) if total > -0.999 else -0.999
    vol = float(r.std(ddof=0) * math.sqrt(periods_per_year))
    sharpe = float((r.mean() * periods_per_year) / vol) if vol > 0 else 0.0
    dd = float((equity / equity.cummax() - 1.0).min())
    return {"n": int(len(r)), "total_return": total, "ann_return": ann, "sharpe": sharpe, "max_drawdown": dd, "win_rate": float((r > 0).mean())}


def backtest_portfolio(portfolio: pd.DataFrame, config: FrameworkConfig, strategy_id: str) -> tuple[pd.DataFrame, dict]:
    if portfolio.empty:
        empty = pd.DataFrame(columns=["trade_date", "strategy_id", "ret", "gross_ret", "cost"])
        return empty, summarize_returns(pd.Series(dtype=float))
    df = portfolio.copy()
    df["gross_ret"] = pct_return(df["forward_return_pct"]) * df["target_weight"]
    daily = df.groupby("trade_date", as_index=False)["gross_ret"].sum()
    cost = config.cost_bps / 10000.0
    daily["cost"] = cost
    daily["ret"] = daily["gross_ret"] - daily["cost"]
    daily["strategy_id"] = strategy_id
    return daily[["trade_date", "strategy_id", "ret", "gross_ret", "cost"]], summarize_returns(daily["ret"])


def build_beta_only_portfolio(
    panel: pd.DataFrame,
    selected_betas: pd.DataFrame,
    beta_defs: tuple[BetaDefinition, ...],
    config: FrameworkConfig,
) -> pd.DataFrame:
    beta_map = {b.beta_id: b for b in beta_defs}
    rows = []
    for _, beta_row in selected_betas.iterrows():
        beta = beta_map[beta_row["beta_id"]]
        df = filter_beta_panel(panel[panel["trade_date"] == beta_row["trade_date"]], beta)
        if df.empty:
            continue
        ret = df[config.forward_return_col].dropna().mean()
        if pd.isna(ret):
            continue
        rows.append(
            {
                "trade_date": beta_row["trade_date"],
                "stock_code": f"BETA::{beta.beta_id}",
                "industry": beta.name,
                "beta_id": beta.beta_id,
                "beta_name": beta.name,
                "forward_return_pct": ret,
                "target_weight": beta_row["target_beta_weight"],
            }
        )
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["target_weight"] = out.groupby("trade_date")["target_weight"].transform(lambda s: s / s.sum() if s.sum() > 0 else 1 / len(s))
    return out


def build_alpha_only_portfolio(panel: pd.DataFrame, config: FrameworkConfig) -> pd.DataFrame:
    scored = add_alpha_scores(panel)
    rows = []
    for _date, df in scored.groupby("trade_date", sort=True):
        picks = df.dropna(subset=[config.forward_return_col]).sort_values("alpha_fallback", ascending=False).head(config.top_stock_n)
        if picks.empty:
            continue
        weight = 1.0 / len(picks)
        tmp = picks[["trade_date", "stock_code", "industry", config.forward_return_col]].copy()
        tmp = tmp.rename(columns={config.forward_return_col: "forward_return_pct"})
        tmp["beta_id"] = "alpha_only"
        tmp["beta_name"] = "全市场alpha"
        tmp["target_weight"] = weight
        rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)
