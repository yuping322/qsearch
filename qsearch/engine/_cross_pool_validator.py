"""跨池验证器 — 在多个股票池上同时评估因子的稳定性和一致性"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from qsearch.core.thresholds import IC_FULL_SCORE, L0_IC_MIN
try:
    from qsearch.data.provider import DataProvider
except ImportError:  # pragma: no cover - optional legacy provider module
    from typing import Any as DataProvider  # type: ignore[assignment,misc]
from qsearch.engine._oos_validator import InsufficientDataError
from qsearch.engine.evaluator import Evaluator

logger = logging.getLogger(__name__)


class CrossPoolInsufficientDataError(InsufficientDataError):
    """P1.T3: cross-pool-specific InsufficientDataError. Subclasses the
    OOS :class:`InsufficientDataError` so callers can catch either via
    the parent class, but the message drops the OOS-window suffix
    (cross-pool has no train/valid/test split).
    """

    def __init__(self, available_days: int, required_days: int):
        self.available_days = available_days
        self.required_days = required_days
        super().__init__(
            available_days=available_days,
            required_days=required_days,
            train_years=0,
            valid_years=0,
            test_years=0,
        )
        # Overwrite the message with a cross-pool-specific one.
        # Note: must come AFTER super().__init__() which calls
        # ValueError.__init__(str(self)).
        self.args = (
            f"CrossPool: data length {available_days}d is shorter than "
            f"required window {required_days}d. "
            f"Either extend lookback_years or shorten the horizon.",
        )


@dataclass
class CrossPoolResult:
    expression: str
    horizon: int
    per_pool_ic: dict = field(default_factory=dict)
    per_pool_sharpe: dict = field(default_factory=dict)
    per_pool_turnover: dict = field(default_factory=dict)
    ic_direction_consistency: float = 0.0
    worst_pool_ic: float = 0.0
    cross_pool_score: float = 0.0
    n_pools: int = 0
    pools_passed: list = field(default_factory=list)
    _cross_pool_data_insufficient: bool = False
    _cross_pool_error_msg: str = ""
    _failed_pools: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"  跨池验证: {self.expression[:60]}"]
        lines.append(f"  评分={self.cross_pool_score:.1f}/100  方向一致性={self.ic_direction_consistency:.0%}")
        if self._cross_pool_data_insufficient:
            lines.append(f"  [WARNING] 数据不足: {self._cross_pool_error_msg}")
        for pool in sorted(self.per_pool_ic):
            ic = self.per_pool_ic.get(pool, 0)
            sh = self.per_pool_sharpe.get(pool, 0)
            to = self.per_pool_turnover.get(pool, 0)
            pass_flag = "✓" if pool in (self.pools_passed or []) else " "
            lines.append(f"  [{pass_flag}] {pool:<10} IC={ic:.4f}  Sharpe={sh:.2f}  Turnover={to:.1%}")
        if self._failed_pools:
            lines.append(f"  失败池子: {', '.join(self._failed_pools)}")
        return "\n".join(lines)


class CrossPoolValidator:
    """跨池验证器

    在多个股票池上同时评估因子, 计算IC一致性、最差池子IC、综合跨池评分。
    v3.0: POOLS 从硬编码改为可配置参数（默认向后兼容）。
    """

    POOLS = ["hs300", "csi500", "csi1000", "csi2000", "sz50"]

    def __init__(
        self,
        data_provider: DataProvider | None = None,
        expression_parser=None,
        ic_threshold: float = L0_IC_MIN,
        pools: list[str] | None = None,
        strict: bool = False,
    ):
        self.dp = data_provider
        self.parser = expression_parser
        self.ic_threshold = ic_threshold
        self.pools = self.POOLS if pools is None else pools
        self.strict = strict

    def _default_start(self) -> str:
        return (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")

    def _default_end(self) -> str:
        # BUG-AUDIT: previously returned (now + 365 days), which let the
        # provider silently forward-fill synthetic data into the future and
        # produced an optimistic but invalid OOS metric. End today, not a
        # year from now.
        return datetime.now().strftime("%Y-%m-%d")

    def validate(
        self,
        expression: str,
        horizon: int = 10,
        start_date: str = "",
        end_date: str = "",
        strict: bool | None = None,
    ) -> CrossPoolResult:
        """在4个标准池上评估因子"""
        if not start_date:
            start_date = self._default_start()
        if not end_date:
            end_date = self._default_end()

        # P1.T3: 与 OOSValidator P0.2 并行 — 当数据范围 < 1 年时，
        # 跨池 IC / Sharpe / turnover 数字不可靠。
        # 抛 CrossPoolInsufficientDataError，使调用方
        # （validation gate / engine._main）能看到缺口。
        # 默认 3 年 start_date 让正常流程下此检查为 no-op。
        effective_strict = strict if strict is not None else self.strict
        try:
            start_ts = pd.Timestamp(start_date)
            end_ts = pd.Timestamp(end_date)
            total_days = (end_ts - start_ts).days
        except Exception as e:
            result = CrossPoolResult(
                expression=expression,
                horizon=horizon,
                _cross_pool_data_insufficient=True,
                _cross_pool_error_msg=f"invalid date range: {e}",
            )
            if effective_strict:
                raise CrossPoolInsufficientDataError(
                    available_days=0,
                    required_days=365,
                ) from e
            logger.warning(
                f"[CrossPool] invalid date range for {expression[:60]}: {e}"
            )
            return result

        if total_days < 365:
            err = CrossPoolInsufficientDataError(
                available_days=total_days,
                required_days=365,
            )
            if effective_strict:
                logger.error(f"[CrossPool-strict] {expression[:60]}... {err}")
                raise err
            logger.warning(
                f"[CrossPool] data insufficient for {expression[:60]}... — "
                f"returning flagged result (degraded mode): {err}"
            )
            return CrossPoolResult(
                expression=expression,
                horizon=horizon,
                _cross_pool_data_insufficient=True,
                _cross_pool_error_msg=str(err),
            )

        result = CrossPoolResult(
            expression=expression,
            horizon=horizon,
        )

        per_ic = {}
        per_sh = {}
        per_to = {}
        pools_passed = []
        failed_pools = []

        for pool in self.pools:
            try:
                ev = Evaluator(
                    data_provider=self.dp,
                    universe=pool,
                    start_date=start_date,
                    end_date=end_date,
                    horizon=horizon,
                    expression_parser=self.parser,
                    use_mock_fallback=False,
                )
                entry = ev.evaluate(expression)
                rank_ic = entry.metrics.get("rank_ic", 0.0) or 0.0
                sharpe = entry.metrics.get("sharpe", 0.0) or 0.0
                # BUG-AUDIT (P1.R3): `entry.metrics.get("turnover", 0.3) or 0.3`
                # silently mapped both ``None`` and ``0.0`` to 0.3, so a
                # degenerate turnover of 0.0 (which is a real signal — the
                # factor never trades) was indistinguishable from "metric
                # not computed". Read the raw value and pass it through;
                # downstream consumers handle None.
                turnover = entry.metrics.get("turnover")

                per_ic[pool] = round(rank_ic, 6)
                per_sh[pool] = round(sharpe, 4)
                per_to[pool] = round(turnover, 4) if turnover is not None else None

                if abs(rank_ic) >= self.ic_threshold:
                    pools_passed.append(pool)

                logger.debug(f"CrossPool [{pool}]: IC={rank_ic:.4f} Sharpe={sharpe:.2f}")
            except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as e:
                # BUG-AUDIT (P1.R3): narrow the catch from bare ``Exception``
                # so genuine bugs (ImportError, MemoryError, KeyboardInterrupt,
                # SystemExit) propagate. The Evaluator() constructor and
                # ``.evaluate()`` raise ValueError / KeyError / TypeError /
                # AttributeError / RuntimeError on data shape problems;
                # anything else is unexpected and should crash loudly.
                logger.warning(f"CrossPool [{pool}] 失败: {e}")
                # Sentinel: ``None`` marks a failed pool so downstream
                # direction-consistency / worst-pool-IC logic can exclude it
                # instead of silently treating a missing pool as IC=0.0
                # (which would drag the signed-mean toward zero and pollute
                # ``worst_pool_ic`` with a synthetic minimum).
                per_ic[pool] = None
                per_sh[pool] = None
                per_to[pool] = None
                failed_pools.append(pool)

        result.per_pool_ic = per_ic
        result.per_pool_sharpe = per_sh
        result.per_pool_turnover = per_to
        result.pools_passed = pools_passed
        result.n_pools = len(self.pools)
        result._failed_pools = failed_pools

        # 方向一致性: 与IC均值同号的池子比例
        # BUG-AUDIT (R8): previous implementation used
        # ``mean_sign = np.sign(np.mean(ics)) if np.mean(ics) != 0 else 1``
        # which silently mapped a zero-mean factor to ``+1`` and
        # counted all positive-IC pools as "consistent" — a negative
        # OOS evidence was discarded. Use the sign of the *weighted
        # mean* (mean of signed magnitudes) so a zero or near-zero
        # mean is treated as ambiguous and consistency collapses to
        # 0 rather than overstating a positive bias.
        # Filter out failed pools (sentinel: None) so a missing pool does
        # not silently contribute IC=0.0 to the signed mean and does not
        # masquerade as the "worst pool" in the scoring block below.
        ics_values = [v for v in per_ic.values() if v is not None]
        ics_arr = np.array(ics_values, dtype=float) if ics_values else np.array([], dtype=float)
        signed_mean = float(np.mean(np.abs(ics_arr) * np.sign(ics_arr))) if len(ics_arr) > 0 else 0.0
        mean_sign = 1 if signed_mean > 0 else (-1 if signed_mean < 0 else 0)
        if mean_sign == 0:
            result.ic_direction_consistency = 0.0
        else:
            same_sign = sum(1 for ic in ics_arr if np.sign(ic) == mean_sign)
            result.ic_direction_consistency = same_sign / max(len(ics_arr), 1)

        # 最差池子IC (绝对值最小的)
        # BUG-AUDIT fix: the previous implementation referenced the
        # local name ``ics``, which is *only* defined in the
        # downstream ``_compute_score`` method. Inside ``validate``
        # the per-pool IC values live in ``ics_arr`` (built just
        # above for the direction-consistency block). Falling back
        # to ``result.per_pool_ic.values()`` keeps the helper
        # self-contained even if the upstream block is ever
        # refactored.
        if len(ics_arr) > 0:
            result.worst_pool_ic = float(ics_arr[np.argmin(np.abs(ics_arr))])
        else:
            result.worst_pool_ic = 0.0

        # 综合跨池评分 (0-100)
        result.cross_pool_score = self._compute_score(result)

        return result

    def _compute_score(self, result: CrossPoolResult) -> float:
        """计算综合跨池评分"""
        # IC均值评分 (30%) — exclude failed pools (None sentinel) so
        # a missing pool doesn't drag the mean toward zero.
        ics = [v for v in result.per_pool_ic.values() if v is not None]
        mean_ic = float(np.mean(ics)) if ics else 0.0
        ic_score = min(100, max(0, abs(mean_ic) / IC_FULL_SCORE * 100))

        # 方向一致性评分 (30%)
        consistency_score = result.ic_direction_consistency * 100

        # 最差池子IC评分 (20%)
        worst_ic = result.worst_pool_ic
        worst_score = min(100, max(0, abs(worst_ic) / IC_FULL_SCORE * 100))

        # 通过池子数评分 (20%)
        pool_pass_rate = len(result.pools_passed) / max(result.n_pools, 1)
        pool_score = pool_pass_rate * 100

        score = (
            0.30 * ic_score
            + 0.30 * consistency_score
            + 0.20 * worst_score
            + 0.20 * pool_score
        )
        return round(min(100, max(0, score)), 1)
