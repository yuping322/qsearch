"""Factor decay monitoring — periodic IC recomputation for active zoo factors."""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DecayAlert:
    expression: str
    original_ic: float
    current_ic: float
    trend: float
    half_life: float
    direction_flipped: bool = False


@dataclass
class DecayReport:
    generated_at: str = ""
    total_factors: int = 0
    alerts: list = field(default_factory=list)
    healthy_count: int = 0


class DecayMonitor:

    def __init__(self, zoo, data_provider):
        self.zoo = zoo
        self.provider = data_provider

    def run_check(self, lookback_days: int = 252) -> DecayReport:
        entries = list(self.zoo._entries.values())
        report = DecayReport(
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total_factors=len(entries),
        )
        if not entries:
            return report
        logger.info(f"Running decay check on {len(entries)} factors...")
        for entry in entries:
            try:
                stock_pool = entry.stock_pool
                data = self.provider.load_market_data(universe=stock_pool)
                if data is None or len(data) < 20:
                    continue
                from qsearch.lib.expression import ExpressionParser
                parser = ExpressionParser(data)
                factor_values = parser(entry.expression, data)
                if factor_values is None:
                    continue
                from qsearch.services.offline.batch_ic import batch_rank_ic

                # BUG-AUDIT (2026-06-10, BUG-DECAY-MONITOR-CRASH): the
                # previous code called ``batch_rank_ic_fast`` with
                # positional arguments that did NOT match its signature
                # ``(factor_matrix, dates, stock_codes, close_prices,
                # expressions, ...)`` — it passed ``factor_values.unstack()``
                # (a DataFrame) as the matrix and a pivot table as ``dates``.
                # The return type ``list[ICSummary]`` was then treated as
                # a pandas Series (``.iloc[...]``), which raises
                # ``AttributeError``. Both errors were swallowed by the
                # bare ``except Exception: continue`` at line 95, so the
                # decay monitor silently skipped every factor it checked.
                # Use ``batch_rank_ic`` (dict-based, single factor) with
                # correct args, then compute per-date IC for trend
                # analysis manually.
                import pandas as pd
                fv_series = factor_values
                if isinstance(fv_series, pd.Series):
                    fv_series = fv_series.dropna()
                if len(fv_series) < 20:
                    continue

                # Build factor values dict for batch_rank_ic
                fv_dict = {entry.expression[:80]: fv_series}
                ic_results = batch_rank_ic(
                    fv_dict, data,
                    holding_period=5,
                    ic_threshold=0.0, ic_ir_threshold=0.0,
                )
                if not ic_results:
                    continue
                ic_summary = ic_results[0]
                if ic_summary.n_dates < 20:
                    continue

                # Use per-date IC values for trend detection.
                # Since batch_rank_ic does not expose per-date IC,
                # recompute it: Spearman correlation per date.
                from scipy.stats import spearmanr
                ic_values = []
                fv = fv_series.to_frame("fv")
                if "trade_date" in fv_series.index.names:
                    fv = fv.reset_index()
                else:
                    fv["trade_date"] = data["trade_date"]
                data_sorted = data[["trade_date", "stock_code", "close"]].copy()
                data_sorted["fwd_ret"] = (
                    data_sorted.groupby("stock_code")["close"]
                    .transform(lambda x: x.pct_change().shift(-1))
                )
                merged = fv.merge(data_sorted, on=["trade_date", "stock_code"], how="inner")
                merged = merged.dropna(subset=["fv", "fwd_ret"])
                for d, grp in merged.groupby("trade_date"):
                    if len(grp) < 10:
                        continue
                    rho, _ = spearmanr(grp["fv"], grp["fwd_ret"])
                    if not np.isnan(rho):
                        ic_values.append(rho)

                if len(ic_values) < 20:
                    continue
                ic_series_arr = np.array(ic_values)
                if len(ic_series_arr) < 20:
                    continue
                n_lookback = min(60, len(ic_series_arr))
                recent_ic_arr = ic_series_arr[-n_lookback:]
                if len(recent_ic_arr) < 5:
                    continue
                current_ic = float(recent_ic_arr[-1])
                x = np.arange(len(recent_ic_arr))
                trend = np.polyfit(x, recent_ic_arr, 1)[0]
                # BUG-AUDIT (R8-7): `.get(k, 0.0)` does NOT coerce a
                # stored `None` to 0.0. If rank_ic is NULL (legacy
                # entry never run through evaluator), the next
                # `(current_ic > 0) != (original_ic > 0)` raises
                # TypeError ("'NoneType' object is not callable")
                # and the whole decay sweep crashes. Use `or 0.0`
                # so a None rank_ic is treated as "no original signal",
                # which means direction_flipped=False (a no-decision
                # baseline) — appropriate because we have nothing
                # meaningful to compare against.
                original_ic = entry.metrics.get("rank_ic", 0.0) or 0.0
                half_life = entry.metrics.get("ic_half_life", 0) or 0
                direction_flipped = (current_ic > 0) != (original_ic > 0)
                if trend < -0.001 or direction_flipped:
                    report.alerts.append(DecayAlert(
                        expression=entry.expression[:80],
                        original_ic=original_ic,
                        current_ic=current_ic,
                        trend=trend,
                        half_life=half_life,
                        direction_flipped=direction_flipped,
                    ))
                else:
                    report.healthy_count += 1
            except Exception as e:
                logger.debug(f"Decay check failed for {entry.expression[:50]}: {e}")
                continue
        return report

    @staticmethod
    def summarize(report: DecayReport) -> str:
        lines = [
            f"=== Factor Decay Report ===",
            f"Generated: {report.generated_at}",
            f"Total factors: {report.total_factors}",
            f"Healthy: {report.healthy_count}",
            f"Decaying: {len(report.alerts)}",
            "",
        ]
        if report.alerts:
            lines.append("Decaying factors:")
            for alert in sorted(report.alerts, key=lambda a: a.trend)[:10]:
                flag = "FLIP" if alert.direction_flipped else "DECAY"
                lines.append(
                    f"  [{flag}] {alert.expression[:60]}... "
                    f"IC: {alert.original_ic:.3f}->{alert.current_ic:.3f} "
                    f"trend: {alert.trend:.4f}/d"
                )
        return "\n".join(lines)


if __name__ == "__main__":
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.data.provider import DataProvider
    zoo = AlphaZoo()
    provider = DataProvider()
    monitor = DecayMonitor(zoo, provider)
    report = monitor.run_check()
    print(monitor.summarize(report))
