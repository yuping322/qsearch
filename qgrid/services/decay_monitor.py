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
                from qgrid.services.expression import ExpressionParser
                parser = ExpressionParser(data)
                factor_values = parser(entry.expression, data)
                if factor_values is None:
                    continue
                from qgrid.services.batch_ic import batch_rank_ic_fast
                ic_series = batch_rank_ic_fast(
                    factor_values.unstack(),
                    data.pivot(index="trade_date", columns="stock_code",
                               values="close").pct_change().shift(-1),
                )
                if ic_series is None or len(ic_series) < 20:
                    continue
                recent_ic = ic_series.iloc[-min(60, len(ic_series)):]
                if len(recent_ic) < 5:
                    continue
                current_ic = recent_ic.iloc[-1]
                x = np.arange(len(recent_ic))
                trend = np.polyfit(x, recent_ic.values, 1)[0]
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
    from qgrid.engine.zoo import AlphaZoo
    from qgrid.data.provider import DataProvider
    zoo = AlphaZoo()
    provider = DataProvider()
    monitor = DecayMonitor(zoo, provider)
    report = monitor.run_check()
    print(monitor.summarize(report))
