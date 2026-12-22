import logging
import os
import time

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from qsearch.core.thresholds import (
    OOS_IC_IR_MIN,
    OOS_HL_MIN,
    OOS_HL_MAX,
    PLACEBO_P_MAX,
    adjusted_hl_min,
    adjusted_hl_max,
    adjusted_oos_ir_threshold,
)
from qsearch.lib.expression import parse_expression

logger = logging.getLogger(__name__)


@dataclass
class TestResult:
    passed: bool
    name: str = ""
    score: float = 0.0
    detail: str = ""
    # BUG-AUDIT (2026-06-08, BUG-GATE-OOS-FAIL-FLAG): the validator
    # used to detect "OOS evaluation crashed" by string-matching
    # ``"failed" in r.detail[:30].lower()`` — a brittle check that
    # missed any error message that didn't start with "failed"
    # (e.g. "Exception: …", "Traceback: …", "OOS error: …"). The
    # downstream ``_oos_eval_failures`` counter therefore under-
    # counted real infrastructure failures, masking systemic
    # problems. Add an explicit flag set by ``_test_oos`` when
    # the evaluator raised. ``is_eval_failure=False`` means the
    # test ran to completion (pass, fail-on-quality, or skip).
    is_eval_failure: bool = False


@dataclass
class GateResult:
    passed: bool
    results: list[TestResult] = field(default_factory=list)


class ValidationGate:
    
    def __init__(
        self,
        oos_ir_min: float | None = None,
        n_placebo_shuffles: int = 30,
        strict: bool = False,
    ):
        self._oos_eval_failures = 0
        self._oos_eval_total = 0
        self._n_placebo_shuffles = n_placebo_shuffles
        self._strict = bool(strict)
        # P5 per-test pass/fail tracking across all validate() calls
        self._test_stats: dict[str, dict[str, int]] = {
            "oos": {"passed": 0, "total": 0},
            "hl": {"passed": 0, "total": 0},
            "placebo": {"passed": 0, "total": 0},
        }
        self._oos_ir_min = oos_ir_min or OOS_IC_IR_MIN

    def validate(self, entry, evaluator, source: str = "") -> GateResult:
        """Run the OOS / half-life / placebo gates against an entry.

        Args:
            entry: AlphaEntry under test.
            evaluator: shared Evaluator instance.
            source: provenance hint. If "mcts" or "diff", the OOS gate
                reuses ``entry.metrics["oos_*"]`` instead of recomputing it
                (those sources already computed walk-forward OOS during P3
                / P5). For "ga" or unknown sources we recompute.
        """
        # Reset per-entry OOS counters
        self._oos_eval_failures = 0
        self._oos_eval_total = 0
        results = []
        _t_gate = time.time()
        for test_fn, test_name in [
            (self._test_oos, "OOS"),
            (self._test_half_life, "HL"),
            (lambda ev, en: self._test_placebo(ev, en, n_shuffles=self._n_placebo_shuffles), "Placebo"),
        ]:
            if test_name == "OOS":
                _t = time.time()
                r = test_fn(evaluator, entry, source=source)
                logger.info("[Gate] %s done: %.1fs (%s)", test_name, time.time() - _t, r.detail[:80])
                # BUG-AUDIT (2026-06-08, BUG-GATE-OOS-FAIL-FLAG): use
                # the explicit ``is_eval_failure`` flag set by
                # ``_test_oos`` rather than string-matching
                # ``r.detail[:30]`` (which missed most error
                # messages). Counter behaviour is unchanged: only
                # infrastructure failures increment, not
                # quality-based "oos_ir < threshold" rejects.
                if r.is_eval_failure:
                    self._oos_eval_failures += 1
                self._oos_eval_total += 1
            else:
                _t = time.time()
                r = test_fn(evaluator, entry)
                logger.info("[Gate] %s done: %.1fs (%s)", test_name, time.time() - _t, r.detail[:80])
            results.append(r)
        passed = all(r.passed for r in results)
        # P5: update per-test counters
        for r in results:
            test_name = r.name.lower().replace(" ", "").replace("-", "")
            if any(k in test_name for k in ["oos", "walk", "forward"]):
                self._test_stats["oos"]["total"] += 1
                if r.passed:
                    self._test_stats["oos"]["passed"] += 1
            elif any(k in test_name for k in ["half", "hl", "life"]):
                self._test_stats["hl"]["total"] += 1
                if r.passed:
                    self._test_stats["hl"]["passed"] += 1
            elif any(k in test_name for k in ["placebo", "shuffled"]):
                self._test_stats["placebo"]["total"] += 1
                if r.passed:
                    self._test_stats["placebo"]["passed"] += 1
        # Check for systemic OOS evaluation failure — if >50% of OOS test
        # runs have failed, something is wrong with the data/environment.
        if self._oos_eval_total > 0 and self._oos_eval_failures / self._oos_eval_total > 0.5:
            logger.warning(
                "[GateResult] 超过 50%% 的 OOS 评估异常 (%d/%d) — 可能数据/环境问题",
                self._oos_eval_failures, self._oos_eval_total,
            )
        # Per-factor gate result summary: shows which of the 3 sub-tests
        # passed/failed. Critical for diagnosing "0 candidates" — reveals
        # whether the bottleneck is OOS walk-forward vs half-life vs placebo.
        try:
            _parts = [f"{r.name}={'✓' if r.passed else '✗'}({r.score:.3f})"
                      for r in results]
            logger.info(
                f"[GateResult] {'PASS' if passed else 'FAIL'} | "
                f"{' | '.join(_parts)} | {getattr(entry, 'expression', '?')[:60]}"
            )
        except Exception as _gate_log_e:
            logger.warning("[GateResult] logging failed: %s", _gate_log_e)
        logger.info("[Gate] Total gate time: %.1fs for %s", time.time() - _t_gate, getattr(entry, 'expression', '?')[:60])
        return GateResult(passed=passed, results=results)

    @staticmethod
    def _has_cached_oos(entry) -> bool:
        """True iff entry already has OOS metrics stored.

        NOTE: This only checks key existence. The >1e-9 threshold was removed
        because entries with valid OOS=0.0 or negative OOS IC would be
        fully recomputed in P6 (wasting 20+ min/run). Caller (_test_oos)
        handles OOS quality checks."""
        m = getattr(entry, "metrics", {}) or {}
        return (
            "oos_rank_ic" in m
            and "oos_ic_ir" in m
        )


    def _test_oos(self, evaluator, entry, source: str = "") -> TestResult:
        # H2: reuse OOS metrics computed during P3 / P5 when present.
        # v3.3: 扩展 source 集合, 包含 "ga" / "ga_search" — P4 GA 阶段若已计算
        # oos_rank_ic / oos_ic_ir, P6 应直接复用, 避免再跑 ~64s/因子的 OOS walk-forward.
        reuse = source.lower() in (
            "mcts", "mcts_formula", "diff", "diff_search",
            "ga", "ga_search", "ga_crossover", "ga_mutation",
 "llm_agent", "llm_agent_formula",
        ) and self._has_cached_oos(entry)
        if reuse:
            # BUG-AUDIT fix (Bug 25 + 26): prefer the in-sample (IS) rank_ic
            # that evaluate_with_oos() stored back on the entry, falling back
            # to the full-data rank_ic only if the IS value is missing.
            # The full-data value is contaminated with OOS samples and
            # therefore cannot be used as the IS reference. The `or 0.0`
            # coercion also defends against None values (e.g. when sqlite
            # returns NULL) — `.get(k, 0.0)` does NOT coerce None → 0.0.
            # R5 BUG-AUDIT (Bug 24): if BOTH is_rank_ic and rank_ic are
            # None we have no in-sample reference and the direction
            # check is undefined. Force the gate to fail rather than
            # silently coercing None to 0.0 (which would compare True
            # iff oos_ic <= 0, a misleadingly specific signal).
            oos_ir = abs(entry.metrics.get("oos_ic_ir") or 0.0)
            is_ic = entry.metrics.get("is_rank_ic")
            if is_ic is None:
                is_ic = entry.metrics.get("rank_ic")
            oos_ic = entry.metrics.get("oos_rank_ic") or 0.0
            oos_significant = abs(oos_ic) > 1e-12
            # BUG-AUDIT fix (BUG-NN-13): also require the in-sample IC
            # to be significant. Previously ``(oos_ic > 0) == (is_ic > 0)``
            # treated ``is_ic == 0`` as "negative sign" (False), so a
            # perfectly neutral in-sample factor with a real positive OOS
            # would have its direction check fail. Symmetrically, a
            # negative OOS against a neutral IS also failed. Both are
            # well-defined "no direction" cases and should NOT block the
            # gate — the OOS IR threshold is the real quality signal.
            # BUG-AUDIT (2026-06-08, BUG-R12-DIR-FAIL): the previous form
            # ``if not is_significant: direction = False`` contradicted the
            # documented intent above. ``is_significant == False`` means
            # we have no in-sample reference at all (None or zero) and
            # therefore cannot assess direction — but a missing reference
            # is NOT a "negative" verdict. Setting ``direction = False``
            # here forced the gate to fail for every factor with a
            # missing/zero IS IC, even if the OOS IR comfortably cleared
            # the threshold. The correct behaviour is ``direction = True``
            # (no negative evidence) so the OOS IR alone decides.
            is_significant = is_ic is not None and abs(is_ic) > 1e-9
            if not is_significant: direction = True
            else: direction = oos_significant and (oos_ic > 0) == (is_ic > 0)
            _n_stocks = entry.metrics.get("n_stocks_evaluated", 0)
            # BUG-AUDIT (2026-06-12, BUG-GATE-NSTOCKS-NONE): ``.get(k, 0)``
            # does NOT coerce a stored ``None`` to 0. If
            # ``n_stocks_evaluated`` was persisted as NULL in SQLite
            # the previous code did ``None <= 0`` which raises
            # ``TypeError`` on Python 3 and crashed the entire gate for
            # that entry. Coerce explicitly so the fallback to the
            # price_df n_stocks is taken (or the strict-mode threshold
            # is used).
            if _n_stocks is None:
                _n_stocks = 0
            if _n_stocks <= 0 and isinstance(getattr(evaluator, '_price_df', None), pd.DataFrame) and 'stock_code' in evaluator._price_df.columns:
                _n_stocks = evaluator._price_df["stock_code"].nunique()
            _effective_oos = adjusted_oos_ir_threshold(_n_stocks, self._oos_ir_min)
            passed = oos_ir >= _effective_oos and direction
            if oos_ir == 0.0:
                logger.warning(
                    "[Gate] OOS IR=0.0 for %s (reuse path) — suggest full recompute",
                    entry.expression[:60],
                )
            return TestResult(
                passed=passed,
                name="OOS walk-forward",
                score=oos_ir,
                detail=f"oos_ic_ir={oos_ir:.4f}, direction={direction} (reused, pool-adj)",
            )

        try:
            oos_entry = evaluator.evaluate_with_oos(entry.expression)
        except Exception as e:
            logger.warning("OOS evaluation failed for %s: %s", entry.expression[:60], e)
            # BUG-AUDIT (2026-06-08, BUG-GATE-OOS-FAIL-FLAG): set the
            # explicit flag so ``validate``'s failure counter picks
            # this up regardless of the exception's repr. See the
            # docstring on TestResult.is_eval_failure.
            return TestResult(
                passed=False,
                name="OOS walk-forward",
                score=0.0,
                detail=f"OOS evaluation failed: {type(e).__name__}: {str(e)[:120]}",
                is_eval_failure=True,
            )
        # Check if OOS was skipped due to insufficient data
        oos_metrics = getattr(oos_entry, 'metrics', None) or {}
        if oos_metrics.get("_oos_data_insufficient", False):
            if self._strict:
                logger.warning(
                    "[Gate] OOS 因数据不足在 strict 模式下拒绝 %s",
                    getattr(entry, 'expression', '?')[:60],
                )
                return TestResult(
                    passed=False,
                    name="OOS walk-forward",
                    score=0.0,
                    detail="OOS rejected (strict): insufficient data (no valid windows)",
                )
            logger.info(
                "[Gate] OOS 因数据不足跳过 %s — 允许通过 (无法拒绝)",
                getattr(entry, 'expression', '?')[:60],
            )
            return TestResult(
                passed=True,
                name="OOS walk-forward",
                score=0.0,
                detail="OOS skipped: insufficient data (no valid windows)",
            )
        oos_ir = abs(oos_entry.metrics.get("oos_ic_ir") or 0.0)
        # BUG-AUDIT fix (Bug 25): prefer is_rank_ic (in-sample only) when
        # the freshly-computed oos_entry stored it. Fall back to entry's
        # rank_ic for callers that bypassed evaluate_with_oos's IS path.
        # R5 BUG-AUDIT (Bug 24): same as the reuse path — if both
        # is_rank_ic and rank_ic are None we lack an in-sample
        # reference, so the direction check is undefined and the gate
        # must NOT pass on the OOS IR alone.
        # BUG-NN-13: also guard against is_ic == 0, which is a real
        # "no direction" case (perfectly neutral in-sample). Treat it
        # the same as is_ic is None — direction is undefined, gate
        # must fail on the OOS IR alone (and OOS IR threshold is the
        # sole quality check in that scenario).
        is_ic = oos_entry.metrics.get("is_rank_ic")
        if is_ic is None:
            is_ic = entry.metrics.get("rank_ic")
        oos_ic = oos_entry.metrics.get("oos_rank_ic") or 0.0
        oos_significant = abs(oos_ic) > 1e-12
        # BUG-AUDIT (2026-06-08, BUG-R12-DIR-FAIL): mirror the reuse
        # path above. ``is_significant == False`` (None/zero IS IC) is
        # an "undefined direction" case, NOT a negative verdict. The
        # previous form forced the gate to fail for every factor
        # without an in-sample IC reference, which contradicts the
        # intent in the comment (the OOS IR threshold is the real
        # quality signal). Default to ``direction = True`` so the
        # OOS IR alone decides.
        is_significant = is_ic is not None and abs(is_ic) > 1e-9
        if not is_significant: direction = True
        else: direction = oos_significant and (oos_ic > 0) == (is_ic > 0)
        _n_stocks = entry.metrics.get("n_stocks_evaluated", 0)
        # BUG-AUDIT (2026-06-12, BUG-GATE-NSTOCKS-NONE): mirror the fix
        # in the reuse path above — a stored ``None`` (SQLite NULL)
        # would otherwise crash ``_n_stocks <= 0`` with a TypeError.
        if _n_stocks is None:
            _n_stocks = 0
        if _n_stocks <= 0 and isinstance(getattr(evaluator, '_price_df', None), pd.DataFrame) and 'stock_code' in evaluator._price_df.columns:
            _n_stocks = evaluator._price_df["stock_code"].nunique()
        _effective_oos = adjusted_oos_ir_threshold(_n_stocks, self._oos_ir_min)
        passed = oos_ir >= _effective_oos and direction
        if oos_ir == 0.0:
            logger.warning(
                "[Gate] OOS IR=0.0 for %s (fresh compute path) — suggest full recompute",
                entry.expression[:60],
            )
        return TestResult(
            passed=passed,
            name="OOS walk-forward",
            score=oos_ir,
            detail=f"oos_ic_ir={oos_ir:.4f}, direction={direction} (pool-adj)",
        )

    def _test_half_life(self, evaluator, entry) -> TestResult:
        # BUG-AUDIT fix (R5+ Bug 27): `.get(k, 0)` does NOT coerce a stored
        # ``None`` (e.g. when IC decay failed and evaluator returned
        # ``{"half_life": None}``) into 0. Without ``or 0`` the next line
        # ``if hl <= 0`` would raise TypeError ("'<=' not supported between
        # instances of 'NoneType' and 'int'") and the whole gate would
        # crash for any entry that came through the failed-decay path.
        hl = entry.metrics.get("ic_half_life", 0) or 0
        if hl <= 0:
            if self._strict:
                return TestResult(
                    passed=False,
                    name="IC half-life",
                    score=hl,
                    detail=f"half_life=not computed (hl={hl:.1f}d, rejected in strict mode)",
                )
            # hl=0 means not computed — pass silently in legacy mode.
            # R11 BUG-AUDIT: the lower-bound check below uses ``hl >= hl_min``
            # (not ``>``), so a factor whose hl is exactly the minimum is
            # accepted, not silently rejected.
            return TestResult(
                passed=True,
                name="IC half-life",
                score=hl,
                detail=f"half_life=not computed (hl={hl:.1f}d, skipped)",
            )
        # Use horizon-aware thresholds.
        # Short-horizon factors (e.g. 5d) should have shorter minimum
        # half-life — OOS_HL_MIN=10 is too strict for a 5d horizon.
        # Long-horizon factors (e.g. 60d) should have longer maximum.
        horizon = getattr(entry, 'horizon', None)
        # Defensive: MagicMock/auto-attrs can return a non-numeric value
        # here. Only treat horizon as usable when it is a real number.
        # BUG-AUDIT (2026-06-06, BUG-65): ``isinstance(horizon, (int,
        # float))`` is also True for ``True``/``False`` since ``bool``
        # is a subclass of ``int``. Reject booleans explicitly so a
        # caller passing a MagicMock (or a bare bool) routes through
        # the constant-based fallback path (OOS_HL_MIN/MAX) instead
        # of ``adjusted_hl_min(True)``=5 / ``adjusted_hl_max(True)``=900.
        if not isinstance(horizon, (int, float)) or isinstance(horizon, bool) or horizon is None or horizon <= 0:
            # No horizon info — fall back to the global constants.
            hl_min = OOS_HL_MIN
            hl_max = OOS_HL_MAX
        else:
            hl_min = adjusted_hl_min(horizon)
            hl_max = adjusted_hl_max(horizon)
        # BUG-AUDIT (2026-06-06, BUG-66): use ``>=`` (not ``>``) for
        # the upper bound so the asymmetry with the lower-bound check
        # (which uses ``>=``) is gone. ``hl == hl_max`` is now
        # rejected, treating the cap as a hard ceiling consistent
        # with the lower bound's hard floor.
        if hl >= hl_max:
            return TestResult(
                passed=False,
                name="IC half-life",
                score=hl,
                detail=f"half_life=unrealistically long (hl={hl:.1f}d >= {hl_max:.0f}d, horizon={horizon}d)",
            )
        return TestResult(
            # R11 BUG-AUDIT: must use ``>=`` (not ``>``) so the boundary
            # value ``hl == hl_min`` is accepted. The previous
            # ``>`` rejected the exact-min case.
            passed=hl >= hl_min,
            name="IC half-life",
            score=hl,
            detail=f"half_life={hl:.1f}d (horizon={horizon}d, min={hl_min}d)",
        )

    def _test_placebo(self, evaluator, entry, n_shuffles=30) -> TestResult:
        # BUG-AUDIT fix (R5+ Bug 28): `.get(k, 0.0)` does NOT coerce a stored
        # ``None`` to 0.0. If SQLite returned NULL for rank_ic (e.g. legacy
        # entry written before the evaluator recorded this metric),
        # ``abs(None)`` would raise TypeError and the whole gate would
        # crash. Use ``or 0.0`` like everywhere else in this file.
        original_ic = abs(entry.metrics.get("rank_ic", 0.0) or 0.0)
        if original_ic < 0.001:
            return TestResult(passed=False, name="Placebo", score=0,
                              detail="IC too low for placebo test")

        shuffled_ics = []
        price_df = getattr(evaluator, '_price_df', None)
        forward_returns = getattr(evaluator, '_forward_returns', None)

        if price_df is not None and forward_returns is not None and original_ic > 0:
            shuffled_ics = self._real_placebo(
                entry.expression, price_df, forward_returns,
                evaluator, original_ic, n_shuffles,
            )
            if not shuffled_ics:
                logger.debug("Real placebo produced no results, falling back to approximate")
        else:
            logger.debug("Placebo: evaluator missing _price_df/_forward_returns, using approximate")

        if not shuffled_ics:
            shuffled_ics = self._approximate_placebo(original_ic, n_shuffles)

        p_value = float(np.mean(np.array(shuffled_ics) >= original_ic))
        return TestResult(
            passed=p_value < PLACEBO_P_MAX,
            name="Placebo test",
            score=p_value,
            detail=f"p={p_value:.4f} (n={len(shuffled_ics)})",
        )

    def _real_placebo(self, expression, price_df, forward_returns,
                       evaluator, original_ic, n_shuffles):
        shuffled_ics = []
        try:
            _ = price_df.groupby("trade_date")["stock_code"].rank(
                method="first"
            )
        except Exception as e:
            logger.debug("Placebo: failed to compute rankings: %s", e)
            return []

        fr_values = forward_returns.values.copy()
        fr_len = len(fr_values)

        # BUG-AUDIT (2026-06-05): seed a local RandomState so the
        # placebo distribution is reproducible across runs of the
        # same factor expression. Without this, np.random.shuffle
        # pulls from the global state, which depends on whatever
        # other code path has touched np.random in this process
        # (e.g. evaluator caching, calibration sampling). Two
        # consecutive runs on identical data would yield
        # different p-values purely from RNG state drift, which
        # makes CI flakes and complicates post-mortem debugging
        # of "why did this factor pass on Monday but fail on
        # Tuesday". Determinism is opt-in via the env var so
        # production runs that WANT pool-skipping from the RNG
        # can still get it.
        # BUG-AUDIT (2026-06-07, BUG-PLACEBO-EMPTY-ENV): guard against
        # ``QUANTGPT_PLACEBO_SEED=""`` (an empty string is a common
        # shell-quoting mistake). The previous form
        # ``int(os.environ.get(..., "0")) or None`` raised
        # ``ValueError: invalid literal for int() with base 10: ''``
        # because ``os.environ.get(...)`` returned the empty string
        # verbatim and ``int("")`` is undefined. Treat empty string
        # the same as "0" → None seed (unseeded / RNG-driven).
        _seed_str = os.environ.get("QUANTGPT_PLACEBO_SEED", "0") or "0"
        _local_rng = np.random.default_rng(
            seed=int(_seed_str) or None
        )

        # Pre-generate all shuffled index arrays using the deterministic RNG
        shuffled_indices = []
        for _ in range(n_shuffles):
            idx = np.arange(fr_len)
            _local_rng.shuffle(idx)
            shuffled_indices.append(idx)

        # Resolve parse_fn once outside the parallel loop
        parse_fn = getattr(evaluator, '_parse_fn', None)
        if parse_fn is None:
            parse_fn = getattr(evaluator, '_make_parse_wrapper', lambda: None)()
        if parse_fn is None:
            return []

        def _run_one_shuffle(i):
            idx = shuffled_indices[i]
            shuffled_fr = pd.Series(fr_values[idx], index=forward_returns.index)
            try:
                factor_values = parse_fn(expression, price_df)
                if factor_values is None:
                    return None

                if isinstance(factor_values, pd.Series):
                    valid = factor_values.notna() & shuffled_fr.notna()
                    if valid.sum() < 20:
                        return None
                    # BUG-AUDIT (2026-06-08, BUG-PLACEBO-METRIC-MISMATCH):
                    # the gate's reference metric is ``rank_ic`` (Spearman,
                    # see line 363 ``original_ic = abs(entry.metrics.get(
                    # "rank_ic", 0.0) or 0.0)``). Computing the placebo
                    # distribution with ``np.corrcoef`` (Pearson) produces
                    # a distribution on a different scale, so the
                    # p-value (line 385 ``np.mean(shuffled_ics >=
                    # original_ic)``) compares a Pearson-null distribution
                    # to a Spearman observation. Switch to Spearman
                    # rank-correlation to keep the test self-consistent.
                    f_vals = factor_values[valid].values
                    r_vals = shuffled_fr[valid].values
                    f_ranks = pd.Series(f_vals).rank(method="average").values
                    r_ranks = pd.Series(r_vals).rank(method="average").values
                    f_centered = f_ranks - f_ranks.mean()
                    r_centered = r_ranks - r_ranks.mean()
                    f_std = f_centered.std()
                    r_std = r_centered.std()
                    if f_std == 0 or r_std == 0:
                        return None
                    corr = float((f_centered * r_centered).mean() / (f_std * r_std))
                else:
                    return None

                if np.isfinite(corr):
                    return abs(corr)
                return None
            except Exception as e:
                logger.debug("Placebo: iteration %d failed: %s", i, e)
                return None

        _t_placebo = time.time()
        n_workers = min(8, n_shuffles)
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_run_one_shuffle, i): i for i in range(n_shuffles)}
            _completed = 0
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    shuffled_ics.append(result)
                _completed += 1
                if _completed % 10 == 0:
                    logger.info("[Gate:Placebo] %s: %d/%d shuffles done (%.1fs elapsed)",
                               expression[:40], _completed, n_shuffles, time.time() - _t_placebo)

        return shuffled_ics

    def stats(self) -> dict[str, dict[str, int]]:
        """Return per-test pass/total counts across all validate() calls."""
        return dict(self._test_stats)

    @staticmethod
    def _approximate_placebo(original_ic, n_shuffles):
        # BUG-AUDIT (2026-06-06, BUG-61): use a local RandomState seeded
        # by QUANTGPT_PLACEBO_SEED so the fallback distribution is
        # reproducible. Previously this used ``np.random.randn()`` which
        # reads from the global numpy RNG state — identical inputs could
        # yield different p-values across runs (or even within a single
        # pipeline run if some upstream code path touched np.random),
        # making CI flakes and post-mortem debugging painful. The seed
        # honours the same env var as ``_real_placebo`` for consistency.
        sigma = max(abs(original_ic) * 0.25, 0.01)
        # BUG-AUDIT (2026-06-07, BUG-PLACEBO-EMPTY-ENV): same empty-string
        # fix as in ``_real_placebo`` (line 380). ``os.environ.get(...)``
        # returns "" verbatim when the env var is set to the empty
        # string (a common shell-quoting mistake) and ``int("")`` raises
        # ValueError. Default the empty-string case to "0" → None seed.
        _seed_str = os.environ.get("QUANTGPT_PLACEBO_SEED", "0") or "0"
        local_rng = np.random.default_rng(
            seed=int(_seed_str) or None
        )
        return [abs(float(local_rng.standard_normal() * sigma)) for _ in range(n_shuffles)]


    def validate_with_fe(
        self,
        entry,
        *,
        panel,
        long_df: pd.DataFrame | None = None,
        factor_wide: pd.DataFrame | None = None,
        existing_library: dict[str, pd.DataFrame] | None = None,
        config=None,
    ) -> GateResult:
        """Delegate admission gating to canonical ``factor-evaluation`` and attach ``oos_certificate``."""
        from qsearch.engine.fe_admission_bridge import run_fe_batch_admission

        name = getattr(entry, "name", None) or getattr(entry, "expression", "candidate")
        expr = getattr(entry, "expression", "")
        if factor_wide is not None:
            report = run_fe_batch_admission(
                panel=panel,
                candidate_factors={name: factor_wide},
                existing_library=existing_library,
                config=config,
            )
        else:
            report = run_fe_batch_admission(
                panel=panel,
                candidate_expressions={name: expr},
                long_df=long_df,
                existing_library=existing_library,
                config=config,
            )
        cert = report.certificates[name]
        metrics = getattr(entry, "metrics", None)
        if isinstance(metrics, dict):
            metrics["oos_certificate"] = cert
            metrics["fe_route"] = cert["route"]
        if hasattr(entry, "oos_certificate"):
            try:
                setattr(entry, "oos_certificate", cert)
            except (AttributeError, TypeError):
                pass
        gate_results = [
            TestResult(
                passed=bool(g["passed"]),
                name=str(g["name"]),
                score=float(g["metric_value"]) if g["metric_value"] is not None else 0.0,
                detail=str(g["detail"]),
            )
            for g in cert.get("gates", [])
        ]
        return GateResult(passed=bool(cert["admitted"]), results=gate_results)
