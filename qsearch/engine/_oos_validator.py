"""OOS Walk-Forward 验证器 — 对因子做严格的样本外测试"""

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from qsearch.engine.evaluator import Evaluator
try:
    from qsearch.data.provider import DataProvider
except ImportError:  # pragma: no cover - optional legacy provider module
    from typing import Any as DataProvider  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


class InsufficientDataError(ValueError):
    """OOS validation cannot run: data is shorter than the required window.

    P0.2: previously the validator silently returned 0 windows when data
    was shorter than (train + valid + test) years, masking the fact that
    the validator never ran. Now the validator raises this exception so
    callers can either:
      (a) catch it and degrade gracefully (set ``_oos_data_insufficient``
          on the result, log a loud warning), or
      (b) re-raise when ``strict=True`` is requested.

    The most common cause is ``DataConfig.lookback_years < train + valid +
    test`` (defaults: 3y < 5y). The fix is either to extend lookback or
    shorten train/valid/test years. The error message includes both
    numbers so the operator can see the gap at a glance.
    """

    def __init__(
        self,
        available_days: int,
        required_days: int,
        train_years: int,
        valid_years: int,
        test_years: int,
    ):
        self.available_days = available_days
        self.required_days = required_days
        self.train_years = train_years
        self.valid_years = valid_years
        self.test_years = test_years
        super().__init__(
            f"OOS: data length {available_days}d is shorter than required "
            f"window {required_days}d "
            f"(train={train_years}y + valid={valid_years}y + test={test_years}y = "
            f"{train_years + valid_years + test_years}y). "
            f"Either extend lookback_years or shorten train/valid/test_years."
        )


@dataclass
class OOSWindow:
    window_index: int
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str
    train_rank_ic: float = 0.0
    train_sharpe: float = 0.0
    valid_rank_ic: float = 0.0
    valid_sharpe: float = 0.0
    test_rank_ic: float = 0.0
    test_sharpe: float = 0.0


@dataclass
class OOSResult:
    expression: str
    stock_pool: str
    horizon: int
    windows: list = field(default_factory=list)
    ic_decay_rate: float = 0.0
    direction_consistency: float = 0.0
    oos_rank_ic: float = 0.0
    oos_sharpe: float = 0.0
    composite_score: float = 0.0
    train_rank_ic: float = 0.0
    n_windows: int = 0
    _oos_data_insufficient: bool = False

    def summary(self) -> str:
        lines = [
            f"  OOS Score: {self.composite_score:.1f}/100",
            f"  Train RankIC={self.train_rank_ic:.4f}  OOS RankIC={self.oos_rank_ic:.4f}  Decay={self.ic_decay_rate:.1%}",
            f"  OOS Sharpe={self.oos_sharpe:.2f}  Direction={self.direction_consistency:.0%}",
            f"  Windows={self.n_windows}  Pool={self.stock_pool}  H={self.horizon}d",
        ]
        if self._oos_data_insufficient:
            lines.append("  (数据不足, 未执行 OOS 评估)")
        if self.windows:
            lines.append("  Windows:")
            for w in self.windows[:8]:
                lines.append(
                    f"    [{w.window_index}] train={w.train_rank_ic:.4f} "
                    f"valid={w.valid_rank_ic:.4f} test={w.test_rank_ic:.4f} "
                    f"test_SR={w.test_sharpe:.2f}"
                )
        return "\n".join(lines)


class OOSValidator:
    """Walk-forward 样本外验证器

    将时间序列划分为多个滚动窗口, 每个窗口包含:
      - train: N年训练期
      - valid: M年验证期 (用于约束选择/方向确认)
      - test:  K年测试期 (真正的样本外资管期)

    步长 step_months, 产生多个重叠窗口。
    最终输出: OOS IC, IC衰减率, 方向一致性, 综合评分。
    """

    def __init__(
        self,
        data_provider: Optional[DataProvider] = None,
        expression_parser=None,
        train_years: int = 3,
        valid_years: int = 1,
        test_years: int = 1,
        step_months: int = 3,
        strict: bool = False,
        delay: int = 0,
    ):
        self.dp = data_provider
        self.parser = expression_parser
        self.train_years = train_years
        self.valid_years = valid_years
        self.test_years = test_years
        self.step_months = step_months
        self.strict = strict
        self.delay = delay
        self._n_failed = 0
        self._data_insufficient = False

    def _generate_windows(
        self, start_date: str, end_date: str
    ) -> list[OOSWindow]:
        """生成滚动窗口日期序列

        P0.2: when the data range is shorter than the required window
        (train + valid + test) years, raise :class:`InsufficientDataError`
        instead of silently returning an empty list. Callers that want
        the legacy "skip silently and flag the result" behavior should
        catch the exception in :meth:`validate`.
        """
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        total_days = (end - start).days
        window_years = self.train_years + self.valid_years + self.test_years
        window_days = window_years * 365
        if total_days < window_days:
            self._data_insufficient = True
            raise InsufficientDataError(
                available_days=total_days,
                required_days=window_days,
                train_years=self.train_years,
                valid_years=self.valid_years,
                test_years=self.test_years,
            )

        step_days = int(self.step_months * 30.44)
        windows = []
        idx = 0
        while True:
            train_end = start + pd.Timedelta(days=self.train_years * 365)
            if train_end > end:
                break

            train_start_str = start.strftime("%Y-%m-%d")
            train_end_str = train_end.strftime("%Y-%m-%d")

            valid_start = train_end
            valid_end = valid_start + pd.Timedelta(days=self.valid_years * 365)
            if valid_end > end:
                break
            valid_start_str = valid_start.strftime("%Y-%m-%d")
            valid_end_str = valid_end.strftime("%Y-%m-%d")

            test_start = valid_end
            test_end = test_start + pd.Timedelta(days=self.test_years * 365)
            if test_end > end:
                break
            test_start_str = test_start.strftime("%Y-%m-%d")
            test_end_str = test_end.strftime("%Y-%m-%d")

            windows.append(
                OOSWindow(
                    window_index=idx,
                    train_start=train_start_str,
                    train_end=train_end_str,
                    valid_start=valid_start_str,
                    valid_end=valid_end_str,
                    test_start=test_start_str,
                    test_end=test_end_str,
                )
            )
            idx += 1
            start += pd.Timedelta(days=step_days)

        logger.info(f"OOS: 生成了 {len(windows)} 个滚动窗口")
        return windows

    def _evaluate_on_period(
        self,
        expression: str,
        pool: str,
        start: str,
        end: str,
        horizon: int,
    ) -> tuple[float, float]:
        """在指定时间区间+股票池上评估因子, 返回 (rank_ic, sharpe)"""
        try:
            ev = Evaluator(
                data_provider=self.dp,
                universe=pool,
                start_date=start,
                end_date=end,
                horizon=horizon,
                delay=self.delay,
                expression_parser=self.parser,
                use_mock_fallback=False,
            )
            entry = ev.evaluate(expression)
            return (
                entry.metrics.get("rank_ic", 0.0) or 0.0,
                entry.metrics.get("sharpe", 0.0) or 0.0,
            )
        except Exception as e:
            logger.debug(f"OOS评估失败: {expression[:40]}... [{start}-{end}]: {e}")
            self._n_failed += 1
            return 0.0, 0.0

    def validate(
        self,
        expression: str,
        stock_pool: str = "csi1000",
        horizon: int = 10,
        start_date: str = "2021-01-01",
        end_date: str = "2026-05-01",
    ) -> OOSResult:
        """主入口: 对单个因子做完整walk-forward验证

        P0.2: when ``strict=True`` was passed to the constructor, an
        :class:`InsufficientDataError` from ``_generate_windows`` will
        propagate. Otherwise the error is caught, logged at WARNING
        level, and the result is returned with
        ``_oos_data_insufficient=True`` so downstream callers (e.g.
        :class:`ValidationGate`) can detect the skip and decide whether
        to allow-pass or reject.
        """
        result = OOSResult(
            expression=expression,
            stock_pool=stock_pool,
            horizon=horizon,
        )

        try:
            windows = self._generate_windows(start_date, end_date)
        except InsufficientDataError as e:
            result._oos_data_insufficient = True
            result._oos_error_msg = str(e)
            if self.strict:
                logger.error(f"[OOS-strict] {expression[:60]}... {e}")
                raise
            logger.warning(
                f"[OOS] data insufficient for {expression[:60]}... — "
                f"returning flagged result (degraded mode): {e}"
            )
            return result

        if not windows:
            logger.warning(f"无法生成窗口: {expression[:40]}...")
            return result

        train_ics = []
        test_ics = []
        valid_ics = []
        test_sharpes = []

        for w in windows:
            tr_ic, tr_sh = self._evaluate_on_period(
                expression, stock_pool, w.train_start, w.train_end, horizon
            )
            va_ic, va_sh = self._evaluate_on_period(
                expression, stock_pool, w.valid_start, w.valid_end, horizon
            )
            te_ic, te_sh = self._evaluate_on_period(
                expression, stock_pool, w.test_start, w.test_end, horizon
            )
            w.train_rank_ic = tr_ic
            w.train_sharpe = tr_sh
            w.valid_rank_ic = va_ic
            w.valid_sharpe = va_sh
            w.test_rank_ic = te_ic
            w.test_sharpe = te_sh

            train_ics.append(tr_ic)
            valid_ics.append(va_ic)
            test_ics.append(te_ic)
            test_sharpes.append(te_sh)
            result.windows.append(w)

        # 汇总统计
        train_ics = np.array(train_ics)
        test_ics = np.array(test_ics)
        test_sharpes = np.array(test_sharpes)

        # OOS IC均值
        oos_ic = float(np.mean(test_ics))
        train_ic = float(np.mean(train_ics))

        # IC衰减率: 1 - |OOS_IC| / |train_IC|, clamped to [0, 1].
        # Uses abs(train_ic) so the formula works for both positive and
        # negative train IC (direction consistency is handled by _compute_composite).
        #
        # BUG-AUDIT (2026-06-10, BUG-OOS-DECAY-NOISY-TRAIN): when
        # ``train_ic`` is zero (or effectively zero, abs < 1e-9) the
        # previous code used ``max(train_ic_abs, 0.001)`` to avoid
        # division-by-zero. The side-effect is that ``decay`` evaluates
        # to ``0`` for any non-zero ``oos_ic`` (because
        # ``abs(oos_ic) / 0.001`` is large, capped at 1.0, then
        # ``1 - 1.0 = 0``). A factor with NO in-sample signal but
        # some OOS signal therefore gets a "no decay" reward — the
        # opposite of what the gate should report (no in-sample
        # signal + non-zero OOS signal is highly suspicious, treat
        # as 100% decay so it cannot pass the validation gate on
        # decay alone).
        train_ic_abs = abs(train_ic)
        if train_ic_abs < 1e-9:
            # No in-sample signal → OOS signal is noise by definition.
            # Force decay to 1.0 so this factor cannot pass on decay.
            decay = 1.0
        else:
            decay = 1.0 - min(1.0, abs(oos_ic) / train_ic_abs)

        # 方向一致性: 与训练期IC同号的test窗口比例
        # BUG-AUDIT (2026-06-08, BUG-DIR-CONS-ZERO): if ``train_ic``
        # is exactly 0 the previous code set ``train_sign = 0`` and
        # then ``np.sign(ic) == 0`` is False for any non-zero test
        # IC, so direction_consistency = 0 for an ambiguous
        # (zero-signal) factor. The fair behaviour is to treat the
        # factor as direction-agnostic: a zero train IC means the
        # signal never really existed, and penalising it on
        # direction-consistency is unfair. Treat ``train_ic == 0``
        # as "no direction" — same_sign counts windows whose test
        # IC has the same sign as the previous windows, which
        # degenerates to a benign majority rule. Concretely: use
        # ``np.sign(train_ic) or 1`` so a zero train IC is treated
        # as +1 (the most common direction in equity data) and
        # the consistency check still produces a meaningful number.
        # BUG-AUDIT (2026-06-10): ``np.sign(np.nan)`` returns ``nan``,
        # and ``nan or 1`` evaluates to ``nan`` (``bool(nan)`` is True),
        # so ``train_sign`` silently becomes NaN and the consistency
        # check degenerates to 0.0. Add explicit NaN guard.
        if np.isnan(train_ic):
            train_sign = 1  # treat as +1 for consistency scoring
        else:
            train_sign = np.sign(train_ic) or 1
        same_sign = sum(1 for ic in test_ics if np.sign(ic) == train_sign)
        direction_consistency = same_sign / max(len(test_ics), 1)

        # 综合评分 (0-100)
        oos_sharpe = float(np.mean(test_sharpes))
        composite = self._compute_composite(
            oos_ic, oos_sharpe, decay, direction_consistency,
            len(test_ics), train_ic,
        )

        result.train_rank_ic = train_ic
        result.oos_rank_ic = oos_ic
        result.oos_sharpe = oos_sharpe
        result.ic_decay_rate = decay
        result.direction_consistency = direction_consistency
        result.composite_score = composite
        result.n_windows = len(windows)

        logger.info(
            f"OOS: {expression[:40]}... train_IC={train_ic:.4f} "
            f"test_IC={oos_ic:.4f} decay={decay:.1%} score={composite:.1f}"
        )
        return result

    def _compute_composite(
        self,
        oos_ic: float,
        oos_sharpe: float,
        decay: float,
        consistency: float,
        n_windows: int,
        train_ic: float,
    ) -> float:
        """计算综合评分 (0-100)"""
        # BUG-AUDIT (2026-06-08, BUG-OOS-SSOT): the previous
        # implementation hardcoded ``abs(oos_ic) / 0.05 * 100`` and
        # ``oos_sharpe / 2.0 * 100`` as the full-score normalizers.
        # The IC constant contradicted the SSOT in
        # ``qsearch.core.thresholds.IC_FULL_SCORE = 0.03`` and there
        # was no SSOT constant for the Sharpe ceiling at all. Use the
        # SSOT so the OOS composite scoring stays in sync with the L0
        # scoring on the same evaluator (which already imports
        # ``IC_FULL_SCORE``); add ``OOS_SHARPE_FULL_SCORE`` as a
        # new SSOT for the Sharpe ceiling.
        # OOS IC评分 (40%)
        from qsearch.core.thresholds import IC_FULL_SCORE, OOS_SHARPE_FULL_SCORE
        ic_score = min(100, abs(oos_ic) / IC_FULL_SCORE * 100)

        # IC衰减评分 (30%)
        decay_score = max(0, (1 - decay) * 100)

        # 方向一致性评分 (15%)
        consistency_score = consistency * 100

        # OOS Sharpe评分 (15%)
        sharpe_score = min(100, max(0, oos_sharpe / OOS_SHARPE_FULL_SCORE * 100))

        composite = (
            0.40 * ic_score
            + 0.30 * decay_score
            + 0.15 * consistency_score
            + 0.15 * sharpe_score
        )

        # 惩罚: OOS IC方向与训练不同
        # BUG-AUDIT (2026-06-08, BUG-OOS-ZERO-TRAIN-IC): the
        # previous form ``if train_ic * oos_ic < 0`` evaluated
        # to ``0`` (not negative) when ``train_ic == 0``,
        # skipping the 0.5× penalty. A factor with
        # ``train_ic == 0`` (no in-sample signal at all) and
        # a non-zero OOS IC (which is just noise fitted to the
        # OOS window) would therefore receive a perfect 100
        # composite score, defeating the validation gate. Treat
        # ``abs(train_ic) < 1e-9`` as "no in-sample direction"
        # and apply the same 0.5× penalty so the gate cannot be
        # gamed by a factor that was neutral on the train
        # window and happens to look lucky on the test window.
        if abs(train_ic) < 1e-9 or np.isnan(train_ic) or np.isnan(oos_ic) or train_ic * oos_ic < 0:
            composite *= 0.5

        return round(min(100, max(0, composite)), 1)
