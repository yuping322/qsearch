"""
Factor Pipeline — v11 Ensemble Factors Loading & Ranking
"""
import pandas as pd
import numpy as np
import os, warnings
from . import utils

warnings.filterwarnings("ignore")

ENSEMBLE_COLS = [
    "v11_ens_all", "v11_ens_pure", "v11_ens_bc", "v11_ens_abc",
    "v11_ens_top10", "v11_ens_top20", "v11_ens_top50",
]

ALL_FACTOR_COLS = [
    "trade_date", "stock_code",
    # pure factors
    "v11_pure_strev1", "v11_pure_mom20", "v11_pure_lowvol20",
    "v11_pure_turnover", "v11_pure_amount", "v11_pure_closema20",
    # bc factors (beta + cross-asset)
    "v11_bc_beta_d_hv_iv_spread_60_lowvol20",
    "v11_bc_beta_d_hv_iv_spread_60_turnover",
    "v11_bc_beta_d_if_basis_60_lowvol20",
    "v11_bc_beta_d_if_basis_60_turnover",
    "v11_bc_beta_d_pcr_50etf_60_lowvol20",
    "v11_bc_beta_d_pcr_50etf_60_turnover",
    "v11_bc_beta_d_qvix_300_60_lowvol20",
    "v11_bc_beta_d_qvix_300_60_turnover",
    # trend factors
    "v11_trend_if_basis_lowvol20", "v11_trend_if_basis_amount",
    "v11_trend_qvix_300_lowvol20",
    # divergence factors
    "v11_div_if_basis_qvix_300", "v11_div_if_basis_qvix_300_lowvol20",
    # ensemble
] + ENSEMBLE_COLS


class FactorPipeline:
    """Load, validate, and rank v11 ensemble factors."""

    def __init__(self, factors_path: str = None):
        paths = utils.get_paths()
        self.factors_path = factors_path or os.path.join(paths["output"], "daily_factors_v11_csi500.csv")
        self.factors = None
        self.dates = None
        self.codes = None

    def load(self, dates: list = None, columns: list = None) -> pd.DataFrame:
        """Load factors, optionally filtering by date list and column subset."""
        cols = columns or ALL_FACTOR_COLS
        # Only load what exists
        sample = pd.read_csv(self.factors_path, nrows=1)
        available = [c for c in cols if c in sample.columns]
        print(f"  Loading {len(available)}/{len(cols)} columns from {self.factors_path}")

        if dates:
            # Filter by date — chunked read
            chunks = pd.read_csv(self.factors_path, usecols=available, chunksize=200000)
            self.factors = pd.concat([chunk[chunk["trade_date"].isin(dates)] for chunk in chunks])
        else:
            self.factors = pd.read_csv(self.factors_path, usecols=available)

        self.dates = sorted(self.factors["trade_date"].unique())
        if "stock_code" in self.factors.columns:
            self.codes = sorted(self.factors["stock_code"].unique())
        else:
            self.codes = []
        print(f"  Loaded {len(self.factors):,} rows, {len(self.dates)} dates, {len(self.codes)} stocks")
        return self.factors

    def get_weekly_dates(self, min_date: str = None, max_date: str = None) -> list:
        """Get weekly ending dates from loaded factors."""
        if self.dates is None:
            dates = pd.read_csv(self.factors_path, usecols=["trade_date"])
            all_dates = pd.to_datetime(dates["trade_date"].unique())
        else:
            all_dates = pd.to_datetime(self.dates)
        weekly = utils.get_weekly_dates(pd.Series(all_dates))

        if min_date:
            weekly = weekly[weekly >= min_date]
        if max_date:
            weekly = weekly[weekly <= max_date]
        return [d.strftime("%Y-%m-%d") for d in weekly]

    def rank_stocks(self, date_str: str, ranking_col: str = "v11_ens_all",
                    top_n: int = 15) -> pd.DataFrame:
        """Rank stocks for a given date by ensemble score, return top N."""
        if self.factors is None:
            self.load(dates=[date_str])
        day = self.factors[self.factors["trade_date"] == date_str].copy()
        if len(day) == 0:
            return pd.DataFrame()
        day = day.sort_values(ranking_col, ascending=False).head(top_n)
        return day.reset_index(drop=True)

    def get_ensemble_summary(self, date_str: str) -> pd.DataFrame:
        """DEPRECATED — see get_ensemble_summary_untested()."""
        return self.get_ensemble_summary_untested(date_str)

    def get_ensemble_summary_untested(self, date_str: str) -> pd.DataFrame:
        """WARNING — DEPRECATED. Never validated. Do not use.

        This method has NEVER been validated in any backtest or ablation.
        It averages 7 already-ensembled scores (double aggregation) into
        a composite that was never tested for predictive power.

        Use v11_ens_all (the tested primary ensemble) or v11_ens_pure
        (tested pure price-volume) instead of this composite.

        The critique in the v11 audit specifically flagged this as an
        unvalidated double-ensemble layer.  Do not use in production.
        """
        if self.factors is None:
            self.load(dates=[date_str])
        cols = ["trade_date", "stock_code"] + ENSEMBLE_COLS
        day = self.factors[self.factors["trade_date"] == date_str][cols].copy()
        if len(day) == 0:
            return pd.DataFrame()
        ens_scores = day[ENSEMBLE_COLS].mean(axis=1)
        day["composite_avg_untested"] = ens_scores  # ← unvalidated double-aggregation
        day = day.sort_values("composite_avg_untested", ascending=False).head(50)
        return day.reset_index(drop=True)

    def validate_data_quality(self) -> dict:
        """Run quality checks on loaded factor data."""
        if self.factors is None:
            return {"error": "No data loaded"}
        results = {}
        # Check for missing values
        for col in ENSEMBLE_COLS:
            if col in self.factors.columns:
                null_pct = self.factors[col].isna().mean() * 100
                results[f"{col}_null_pct"] = null_pct
        # Date coverage
        results["date_count"] = len(self.dates)
        results["stock_count"] = len(self.codes)
        # Recent data check
        if self.dates:
            last_date = max(self.dates)
            results["latest_date"] = last_date
        return results
