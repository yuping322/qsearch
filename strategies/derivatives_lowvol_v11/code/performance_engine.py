"""
Performance Engine — Backtest, Metrics Calculation, Report Generation
"""
import pandas as pd
import numpy as np
import os, json, warnings
from datetime import datetime
from . import utils

warnings.filterwarnings("ignore")

# Global sector map cache (lazy-loaded once)
_SECTOR_CACHE = None

def _load_sector_map(sector_map_path: str = None) -> dict:
    """Load sector map from industry data, returns {stock_code: sector} str."""
    global _SECTOR_CACHE
    if _SECTOR_CACHE is not None:
        return _SECTOR_CACHE
    try:
        paths = utils.get_paths()
        base = os.path.join(paths["data"], "industry")
        if sector_map_path and os.path.exists(sector_map_path):
            fpath = sector_map_path
        else:
            candidates = [f for f in os.listdir(base)
                          if f.startswith("industry_") and f.endswith(".parquet")]
            if candidates:
                fpath = os.path.join(base, sorted(candidates)[-1])
            else:
                fpath = os.path.join(paths["data"], "industry_map_v9.json")
                if os.path.exists(fpath):
                    import json as _json
                    with open(fpath) as jf:
                        raw = _json.load(jf)
                    if isinstance(raw, dict):
                        sm = {k: v.get("industry", "Unknown") for k, v in raw.items()
                              if isinstance(v, dict) and "industry" in v}
                        _SECTOR_CACHE = sm
                        print(f"  [SectorMap] Loaded {len(sm)} stocks from JSON fallback")
                        return sm
                print("  [WARN] No sector data — sector check disabled")
                _SECTOR_CACHE = {}
                return _SECTOR_CACHE

        ind_df = pd.read_parquet(fpath, columns=["stock_code", "industry"])
        _SECTOR_CACHE = dict(zip(ind_df["stock_code"], ind_df["industry"]))
        print(f"  [SectorMap] Loaded {len(_SECTOR_CACHE)} stocks from {os.path.basename(fpath)}")
        return _SECTOR_CACHE
    except Exception as e:
        print(f"  [WARN] Sector map load failed ({e}) — disabled")
        _SECTOR_CACHE = {}
        return _SECTOR_CACHE


def _apply_sector_constraint(day_df, ranking_col, top_n, sector_map, max_pct):
    """Select top_n stocks while enforcing max_sector_exposure_pct."""
    max_per_sector = max(1, int(round(top_n * max_pct / 100)))
    day = day_df.copy()
    day["_sector"] = day["stock_code"].map(sector_map).fillna("Unknown")
    day = day.sort_values(ranking_col, ascending=False)
    selected = []
    sector_counts = {}
    for _, stock in day.iterrows():
        sec = stock["_sector"]
        if sector_counts.get(sec, 0) < max_per_sector:
            selected.append(stock["stock_code"])
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
        if len(selected) >= top_n:
            break
    return day[day["stock_code"].isin(selected)].head(top_n), sector_counts


class PerformanceEngine:
    """Compute, store, and report strategy performance metrics."""

    def __init__(self, results_dir: str = None):
        paths = utils.get_paths()
        self.results_dir = results_dir or paths["results"]
        os.makedirs(self.results_dir, exist_ok=True)
        self._consecutive_losses = 0

    @staticmethod
    def load_returns(returns_path: str = None) -> pd.DataFrame:
        """Load stock returns with winsorized fwd_ret_5."""
        paths = utils.get_paths()
        rp = returns_path or os.path.join(paths["output"], "stock_returns_v9.parquet")
        ret = pd.read_parquet(rp, columns=["trade_date", "stock_code", "close", "fwd_ret_5"])
        ret["fwd_ret_5_w"] = utils.winsorize(ret["fwd_ret_5"], 0.01, 0.99)
        return ret

    @staticmethod
    def load_csi500(index_path: str = None) -> pd.DataFrame:
        """Load CSI500 index prices."""
        paths = utils.get_paths()
        ip = index_path or os.path.join(paths["data"], "cross_asset", "index_data.parquet")
        idx = pd.read_parquet(ip)
        return idx[idx["index_key"] == "csi500"][["trade_date", "close"]].copy().sort_values("trade_date")

    def compute_weekly_returns(self, factor_df: pd.DataFrame,
                                returns_df: pd.DataFrame,
                                csi500_df: pd.DataFrame,
                                top_n: int = 15,
                                ranking_col: str = "v11_ens_all",
                                cost_bps: float = 0.0,
                                stop_loss_pct: float = None,
                                csi500_ramp_threshold: float = None,
                                max_consecutive_losses: int = None,
                                portfolio_stop_pct: float = None,
                                max_sector_exposure_pct: float = None) -> pd.DataFrame:
        """Compute forward 5-day returns for top-N stocks per week.

        Parameters
        ----------
        cost_bps : float
            One-way transaction cost in bps (e.g., 15 = 0.15% per side).
        stop_loss_pct : float, optional
            Individual stock stop-loss (e.g., -4.0 = -4%). Clips fwd return.
        csi500_ramp_threshold : float, optional
            Skip entry when CSI500 weekly return exceeds this threshold.
        max_consecutive_losses : int, optional
            Pause for one week after N consecutive losing weeks.
        portfolio_stop_pct : float, optional
            Portfolio-level stop-loss (e.g., -5.0). Halts after cumulative
            portfolio return drops below this threshold.
        max_sector_exposure_pct : float, optional
            Max exposure to any single sector (e.g., 30.0). Enforced during
            ranking by replacing over-concentrated picks with next-best from
            underrepresented sectors.
        """
        results = []
        dates = sorted(factor_df["trade_date"].unique())
        round_trip_cost = 2 * cost_bps / 100  # Convert bps to %

        # Portfolio-level stop tracking
        _cum_ret_peak = 1.0
        _cum_ret_current = 1.0
        _portfolio_halted = False

        # Sector constraint setup
        _sector_map = None
        _sector_logged = False
        if max_sector_exposure_pct is not None and max_sector_exposure_pct < 100:
            _sector_map = _load_sector_map()
            if len(_sector_map) == 0:
                print("  [WARN] Sector map empty — constraint disabled")
                _sector_map = None

        for date_str in dates:
            # ---- Risk Control: Portfolio-level stop-loss ----
            if portfolio_stop_pct is not None and _portfolio_halted:
                row = self._empty_row(date_str, top_n)
                row["date"] = date_str
                row["skip_reason"] = "portfolio_stop_loss"
                results.append(row)
                continue

            week_date = pd.Timestamp(date_str)

            # ---- Rank stocks (with optional sector constraint) ----
            day_stocks = factor_df[factor_df["trade_date"] == date_str].copy()
            if len(day_stocks) == 0:
                continue

            if _sector_map is not None:
                top_stocks, sector_counts = _apply_sector_constraint(
                    day_stocks, ranking_col, top_n, _sector_map, max_sector_exposure_pct
                )
                if not _sector_logged:
                    sec_detail = ", ".join(
                        f"{k}:{v}" for k, v in sorted(sector_counts.items(),
                                                       key=lambda x: -x[1])[:5]
                    )
                    print(f"  [Sector] max={max_sector_exposure_pct}%, "
                          f"top sectors: {sec_detail}")
                    _sector_logged = True
            else:
                top_stocks = day_stocks.sort_values(ranking_col, ascending=False).head(top_n)

            # CSI500 benchmark
            csi500_ret = self._csi500_forward_ret(csi500_df, week_date)

            # ---- Risk Control: CSI500 ramp threshold ----
            if csi500_ramp_threshold is not None and not np.isnan(csi500_ret):
                if csi500_ret > csi500_ramp_threshold:
                    row = self._empty_row(date_str, top_n)
                    row["date"] = date_str
                    row["csi500_ret"] = csi500_ret
                    row["avg_ret"] = np.nan
                    row["excess"] = np.nan
                    row["n_valid"] = 0
                    row["skip_reason"] = "csi500_ramp"
                    results.append(row)
                    self._consecutive_losses = 0
                    continue

            # ---- Risk Control: Consecutive losses ----
            if max_consecutive_losses is not None:
                if self._consecutive_losses >= max_consecutive_losses:
                    row = self._empty_row(date_str, top_n)
                    row["date"] = date_str
                    row["csi500_ret"] = csi500_ret
                    row["avg_ret"] = np.nan
                    row["excess"] = np.nan
                    row["n_valid"] = 0
                    row["skip_reason"] = "max_consecutive_losses"
                    results.append(row)
                    self._consecutive_losses = 0
                    continue

            wr = returns_df[returns_df["trade_date"] == week_date]
            merged = top_stocks.merge(wr[["stock_code", "fwd_ret_5_w", "fwd_ret_5", "close"]],
                                      on="stock_code", how="left")

            # ---- Risk Control: Individual stock stop-loss ----
            if stop_loss_pct is not None:
                merged["fwd_ret_5_w"] = merged["fwd_ret_5_w"].clip(
                    lower=stop_loss_pct, upper=None
                )

            valid = merged["fwd_ret_5_w"].dropna()
            n_valid = len(valid)

            if n_valid < 3:
                row = self._empty_row(date_str, top_n)
                row["date"] = date_str
                row["csi500_ret"] = csi500_ret
                row["skip_reason"] = "insufficient_valid"
                results.append(row)
                continue

            avg_ret = valid.mean()
            med_ret = valid.median()
            avg_ret_post_cost = avg_ret - round_trip_cost

            excess = avg_ret - csi500_ret if not np.isnan(csi500_ret) else np.nan
            hit_rate = (valid > 0).mean() * 100
            beat_rate = (valid > csi500_ret).mean() * 100 if not np.isnan(csi500_ret) else np.nan

            # Consecutive loss tracker
            if avg_ret_post_cost < 0:
                self._consecutive_losses += 1
            else:
                self._consecutive_losses = 0

            results.append({
                "date": date_str,
                "cum_ret": _cum_ret_current,
                "avg_ret": avg_ret,
                "avg_ret_post_cost": avg_ret_post_cost,
                "cost_bps": cost_bps,
                "med_ret": med_ret,
                "csi500_ret": csi500_ret,
                "excess": excess,
                "excess_post_cost": avg_ret_post_cost - csi500_ret if not np.isnan(csi500_ret) else np.nan,
                "hit_rate": hit_rate,
                "beat_rate": beat_rate,
                "n_valid": n_valid,
                "n_max": top_n,
                "max_ret": merged["fwd_ret_5_w"].max(),
                "min_ret": merged["fwd_ret_5_w"].min(),
                "std_ret": merged["fwd_ret_5_w"].std(),
                "skip_reason": "",
            })

            # Update cumulative portfolio return for stop tracking
            if not np.isnan(avg_ret_post_cost):
                _cum_ret_current *= (1 + avg_ret_post_cost / 100)
                _cum_ret_peak = max(_cum_ret_peak, _cum_ret_current)
                dd_from_peak = (_cum_ret_current / _cum_ret_peak - 1) * 100
                if portfolio_stop_pct is not None and dd_from_peak < portfolio_stop_pct:
                    _portfolio_halted = True
                    print(f"  [PortfolioStop] Triggered at {date_str}: "
                          f"dd_from_peak={dd_from_peak:.2f}% < {portfolio_stop_pct}%")

        return pd.DataFrame(results)

    def _csi500_forward_ret(self, csi: pd.DataFrame, entry_date: pd.Timestamp) -> float:
        """Compute CSI500 return ~5 trading days forward."""
        try:
            entry = csi[csi["trade_date"] <= entry_date].iloc[-1]
            entry_px, entry_dt = entry["close"], entry["trade_date"]
            future = csi[csi["trade_date"] > entry_dt]
            if len(future) >= 5:
                exit_ = future.iloc[4]
            elif len(future) >= 1:
                exit_ = future.iloc[-1]
            else:
                return np.nan
            raw = (exit_["close"] / entry_px - 1) * 100
            if raw == 0:
                return np.nan
            return raw
        except Exception:
            return np.nan

    def _empty_row(self, date_str: str, top_n: int) -> dict:
        return {k: np.nan for k in ["date", "cum_ret", "avg_ret", "avg_ret_post_cost", "cost_bps",
                                     "med_ret", "csi500_ret",
                                     "excess", "excess_post_cost",
                                     "hit_rate", "beat_rate", "n_valid",
                                     "n_max", "max_ret", "min_ret", "std_ret",
                                     "skip_reason"]}

    @staticmethod
    def compute_summary_stats(results: pd.DataFrame, use_post_cost: bool = False) -> dict:
        """Compute all key performance summary statistics.
        
        Parameters
        ----------
        use_post_cost : bool
            If True, use avg_ret_post_cost instead of avg_ret.
        """
        valid = results[results["n_valid"] >= 5].dropna(subset=["avg_ret"]).copy()
        n = len(valid)
        if n == 0:
            return {"error": "No valid weeks"}

        ret_col = "avg_ret_post_cost" if use_post_cost else "avg_ret"
        returns = valid[ret_col].values
        excess = valid["excess"].values if not use_post_cost else valid["excess_post_cost"].values
        csi = valid["csi500_ret"].values

        mean_ret = returns.mean()
        mean_excess = np.nanmean(excess)
        std_ret = returns.std()
        std_excess = np.nanstd(excess)

        sharpe = (mean_ret / std_ret) * np.sqrt(52) if std_ret > 0 else 0
        sharpe_exc = (mean_excess / std_excess) * np.sqrt(52) if std_excess > 0 else 0

        cum_ret = float(np.cumprod(1 + returns / 100)[-1] - 1) * 100
        running_max = np.maximum.accumulate(np.cumprod(1 + returns / 100) - 1)
        max_dd = float(np.min(np.cumprod(1 + returns / 100) - 1 - running_max)) * 100

        from scipy import stats as ss
        _, t_p = ss.ttest_1samp(returns, 0)
        bp = ss.binomtest(int((returns > 0).sum()), n, 0.5, alternative="greater").pvalue

        win_weeks = int((returns > 0).sum())
        lose_weeks = n - win_weeks

        wins = returns[returns > 0]
        losses = returns[returns < 0]

        csi_valid = csi[~np.isnan(csi)]
        corr = float(np.corrcoef(returns[~np.isnan(csi)], csi_valid)[0, 1]) if len(csi_valid) > 2 else np.nan
        hit_rates = results["hit_rate"].dropna()
        avg_hit = float(hit_rates.mean()) if len(hit_rates) > 0 else np.nan

        return {
            "period_start": str(valid["date"].min()),
            "period_end": str(valid["date"].max()),
            "num_weeks": n,
            "return_col": ret_col,
            "mean_weekly_return_pct": round(mean_ret, 4),
            "std_weekly_return_pct": round(std_ret, 4),
            "cumulative_return_pct": round(cum_ret, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "sharpe_ratio_annual": round(sharpe, 2),
            "excess_sharpe_annual": round(sharpe_exc, 2),
            "correlation_with_csi500": round(corr, 2),
            "win_rate_weekly": round(win_weeks / n * 100, 1),
            "win_weeks": win_weeks,
            "lose_weeks": lose_weeks,
            "win_loss_ratio": round(abs(wins.mean() / losses.mean()), 2) if len(losses) > 0 else np.inf,
            "avg_win_return_pct": round(float(wins.mean()), 2) if len(wins) > 0 else 0,
            "avg_loss_return_pct": round(float(losses.mean()), 2) if len(losses) > 0 else 0,
            "best_week_return_pct": round(float(returns.max()), 2),
            "worst_week_return_pct": round(float(returns.min()), 2),
            "avg_hit_rate_pct": round(avg_hit, 1),
            "avg_beat_csi500_pct": round(float(valid["beat_rate"].mean()), 1),
            "t_test_pvalue": round(t_p, 4),
            "binomial_pvalue": round(bp, 4),
            "avg_csi500_return_pct": round(float(csi.mean()), 2),
            "avg_excess_return_pct": round(float(mean_excess), 2),
            "total_excess_return_pct": round(float(np.nansum(excess)), 2),
        }

    def export_results(self, results_df: pd.DataFrame, stats: dict,
                       prefix: str = "v11_strategy") -> dict:
        """Export results to parquet and JSON."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        files = {}

        pq_path = os.path.join(self.results_dir, f"{prefix}_weekly.parquet")
        results_df.to_parquet(pq_path)
        files["weekly_parquet"] = pq_path

        js_path = os.path.join(self.results_dir, f"{prefix}_stats.json")
        with open(js_path, "w") as f:
            json.dump(stats, f, indent=2, default=str)
        files["stats_json"] = js_path

        csv_path = os.path.join(self.results_dir, f"{prefix}_weekly.csv")
        results_df.to_csv(csv_path, index=False)
        files["weekly_csv"] = csv_path

        return files

    def format_report(self, stats: dict, label: str = "") -> str:
        """Generate a formatted text report from stats dict."""
        lines = []
        lines.append("=" * 66)
        title = "Derivatives Low-Vol v11 — Performance Report"
        if label:
            title += f" [{label}]"
        lines.append(f"  {title}")
        lines.append("=" * 66)
        lines.append(f"  Period: {stats.get('period_start','?')} to {stats.get('period_end','?')}")
        lines.append(f"  Weeks:  {stats.get('num_weeks','?')}")
        lines.append("")
        lines.append(f"  {'Metric':<35s} {'Value':>12s}")
        lines.append(f"  {'-'*35} {'-'*12}")
        lines.append(f"  {'Mean weekly return':<35s} {stats.get('mean_weekly_return_pct','?'):>+10.2f}%")
        lines.append(f"  {'Std weekly return':<35s} {stats.get('std_weekly_return_pct','?'):>10.2f}%")
        lines.append(f"  {'Cumulative return':<35s} {stats.get('cumulative_return_pct','?'):>+10.2f}%")
        lines.append(f"  {'Max drawdown':<35s} {stats.get('max_drawdown_pct','?'):>10.2f}%")
        lines.append(f"  {'Sharpe (annualized)':<35s} {stats.get('sharpe_ratio_annual','?'):>10.2f}")
        lines.append(f"  {'Excess Sharpe':<35s} {stats.get('excess_sharpe_annual','?'):>10.2f}")
        lines.append(f"  {'Correlation with CSI500':<35s} {stats.get('correlation_with_csi500','?'):>10.2f}")
        lines.append(f"  {'Weekly win rate':<35s} {stats.get('win_rate_weekly','?'):>10.1f}%")
        lines.append(f"  {'Win / Loss weeks':<35s} {stats.get('win_weeks','?')}/{stats.get('lose_weeks','?')}")
        lines.append(f"  {'Win/Loss ratio':<35s} {stats.get('win_loss_ratio','?'):>10.2f}")
        lines.append(f"  {'Avg hit rate (stock level)':<35s} {stats.get('avg_hit_rate_pct','?'):>10.1f}%")
        lines.append(f"  {'Avg beat CSI500 rate':<35s} {stats.get('avg_beat_csi500_pct','?'):>10.1f}%")
        lines.append(f"  {'Best week':<35s} {stats.get('best_week_return_pct','?'):>+10.2f}%")
        lines.append(f"  {'Worst week':<35s} {stats.get('worst_week_return_pct','?'):>10.2f}%")
        lines.append(f"  {'Avg excess return':<35s} {stats.get('avg_excess_return_pct','?'):>+10.2f}%")
        lines.append(f"  {'T-test p-value':<35s} {stats.get('t_test_pvalue','?'):>10.4f}")
        lines.append(f"  {'Binomial p-value':<35s} {stats.get('binomial_pvalue','?'):>10.4f}")
        lines.append("")
        return "\n".join(lines)
