"""
Portfolio Construction — Position Sizing, Risk Controls, Rebalance Logic
"""
import pandas as pd
import numpy as np
from . import utils


class PortfolioConstruction:
    """Build and manage the weekly portfolio with risk controls."""

    def __init__(self, top_n: int = 15, max_position_pct: float = 10.0,
                 stop_loss_pct: float = -4.0, max_sector_pct: float = 30.0):
        self.top_n = top_n
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.max_sector_pct = max_sector_pct
        self.current_portfolio = pd.DataFrame()

    def equal_weight(self, selected_stocks: pd.DataFrame,
                     equity: float = 1_000_000) -> pd.DataFrame:
        """Equal-weight position sizing."""
        n = min(len(selected_stocks), self.top_n)
        if n == 0:
            return pd.DataFrame()
        weight = 1.0 / n
        position_value = equity * weight
        portfolio = selected_stocks.head(n).copy()
        portfolio["weight"] = weight
        portfolio["position_value"] = position_value
        return portfolio

    def risk_weighted(self, selected_stocks: pd.DataFrame,
                      factor_col: str = "v11_ens_all",
                      equity: float = 1_000_000) -> pd.DataFrame:
        """Weight by ensemble score strength (proportional allocation)."""
        n = min(len(selected_stocks), self.top_n)
        if n == 0:
            return pd.DataFrame()
        stocks = selected_stocks.head(n).copy()
        scores = stocks[factor_col].values
        # Normalize to positive weights
        scores = scores - scores.min() + 1e-6  # shift to positive
        weights = scores / scores.sum()
        stocks["weight"] = weights
        stocks["position_value"] = equity * weights
        return stocks

    def apply_stop_loss(self, portfolio: pd.DataFrame,
                        current_prices: dict) -> pd.DataFrame:
        """Apply stop-loss: flag stocks that have dropped below threshold."""
        if "entry_price" not in portfolio.columns:
            return portfolio
        portfolio["stop_loss_hit"] = False
        for idx, row in portfolio.iterrows():
            code = row["stock_code"]
            if code in current_prices:
                ret = (current_prices[code] / row["entry_price"] - 1) * 100
                if ret < self.stop_loss_pct:
                    portfolio.at[idx, "stop_loss_hit"] = True
        return portfolio

    def check_concentration(self, portfolio: pd.DataFrame,
                            sector_map: dict = None) -> dict:
        """Check sector and position concentration limits."""
        warnings = []
        # Position concentration
        for _, row in portfolio.iterrows():
            if row.get("weight", 0) * 100 > self.max_position_pct:
                warnings.append(f"  [WARN] {row['stock_code']} weight "
                                f"{row['weight']*100:.1f}% exceeds {self.max_position_pct}%")
        # Sector concentration (if sector_map provided)
        if sector_map is not None and "stock_code" in portfolio.columns:
            portfolio["sector"] = portfolio["stock_code"].map(sector_map)
            sector_exposure = portfolio.groupby("sector")["weight"].sum() * 100
            for sector, exp in sector_exposure.items():
                if exp > self.max_sector_pct:
                    warnings.append(f"  [WARN] {sector} exposure {exp:.1f}% "
                                    f"exceeds {self.max_sector_pct}%")
        return {"warnings": warnings, "pass": len(warnings) == 0}

    def generate_rebalance_signals(self, portfolio: pd.DataFrame,
                                    latest_prices: dict) -> list:
        """Generate rebalance signals (buy/sell/hold) for each position."""
        signals = []
        entry_col = "entry_price" if "entry_price" in portfolio.columns else None
        for _, row in portfolio.iterrows():
            code = row["stock_code"]
            name = row.get("name", code)
            if entry_col and code in latest_prices and not pd.isna(row[entry_col]):
                ret = (latest_prices[code] / row[entry_col] - 1) * 100
                if ret < self.stop_loss_pct:
                    signals.append({"stock_code": code, "name": name,
                                    "action": "SELL_STOP", "reason": f"stop-loss ({ret:.1f}%)"})
                    continue
            signals.append({"stock_code": code, "name": name,
                            "action": "HOLD", "reason": ""})
        return signals

    def diversify(self, selected_stocks: pd.DataFrame,
                  secondary_cols: list[str] = None) -> pd.DataFrame:
        """Diversify picks using multiple ensemble columns to avoid over-concentration."""
        if secondary_cols is None:
            return selected_stocks

        # Get ranks from each ensemble column
        ranks = pd.DataFrame({"stock_code": selected_stocks["stock_code"]})
        for col in secondary_cols:
            if col in selected_stocks.columns:
                col_ranks = selected_stocks.sort_values(col, ascending=False)
                col_ranks[f"rank_{col}"] = range(len(col_ranks))
                ranks = ranks.merge(col_ranks[["stock_code", f"rank_{col}"]],
                                    on="stock_code", how="left")

        rank_cols = [c for c in ranks.columns if c.startswith("rank_")]
        ranks["avg_rank"] = ranks[rank_cols].mean(axis=1)
        # Lower avg_rank is better (closer to top)
        diversified = selected_stocks.merge(ranks[["stock_code", "avg_rank"]],
                                            on="stock_code")
        diversified = diversified.sort_values("avg_rank")
        return diversified
