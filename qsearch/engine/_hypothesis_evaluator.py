"""Hypothesis evaluation — type-dispatched evaluators.

Each hypothesis type is handled by a dedicated evaluator class registered
in :data:`EVALUATOR_REGISTRY`.  The original single-type evaluator was renamed
to :class:`FactorHypothesisEvaluator`; a backward-compatible alias
``HypothesisEvaluator`` is kept for existing code.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import pandas as pd

from qsearch.core.hypothesis import Hypothesis
from qsearch.engine._evaluator_registry import EVALUATOR_REGISTRY

logger = logging.getLogger(__name__)


_AUTO_METRIC_KEYS: dict[str, float] = {
    "rank_ic": 0.02,
    "ic_ir": 0.30,
    "sharpe": 0.50,
}

_METRIC_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    # expected key   -> candidate keys in results dict
    "rank_ic_min": ("rank_ic", "rank_ic_mean", "ic"),
    "rank_ic_max": ("rank_ic", "rank_ic_mean", "ic"),
    "ic_ir_min": ("ic_ir", "ic_ir_mean", "ic_ir"),
    "sharpe_min": ("sharpe",),
    "turnover_max": ("turnover",),
    "fitness_min": ("fitness",),
}


def _logistic(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _log_odds_update(prior: float, likelihood: float) -> float:
    """Bayesian update of belief in [0, 1] given a likelihood ratio.

    Models the prior as a Beta-ish belief; converts to log-odds, adds
    ``log(likelihood)`` (positive → confirm, negative → refute), maps back
    to probability and clamps to [0, 1].

    :param prior: current belief in [0, 1] (e.g. 0.5 = neutral).
    :param likelihood: ratio in (0, ∞). >1 confirms, <1 refutes. Typical
        values: 2.0 (mild confirm), 4.0 (strong confirm), 0.5 (mild refute).
    """
    p = min(max(prior, 1e-3), 1.0 - 1e-3)
    log_odds = math.log(p / (1.0 - p)) + math.log(max(likelihood, 1e-3))
    return min(max(_logistic(log_odds), 0.0), 1.0)


def _expression_uses_fields(expression: str, required: list[str]) -> dict:
    """Check whether the expression string references all required field names.

    Returns ``{"ok": bool, "missing": [...], "uses": [...]}``.
    """
    if not expression or not required:
        return {"ok": True, "missing": [], "uses": []}
    expr_l = expression.lower()
    uses: list[str] = []
    missing: list[str] = []
    for f in required:
        if f.lower() in expr_l:
            uses.append(f)
        else:
            missing.append(f)
    return {"ok": not missing, "missing": missing, "uses": uses}


class FactorHypothesisEvaluator:
    """Combine hard metric comparison with an (optional) LLM judgment call.

    The LLM client is duck-typed: it must expose
    ``call_evaluate_hypothesis(hypothesis_text, prediction, results, market_context) -> dict``.
    If unavailable, only the rule-based branch runs.
    """

    def __init__(self, llm_client: Any = None, data_provider: Any = None) -> None:
        self.llm_client = llm_client
        self.data_provider = data_provider

    # ── Public entry point ────────────────────────────────────

    def evaluate(
        self,
        hypothesis: Hypothesis,
        results: list[dict],
        config: dict | None = None,
    ) -> dict:
        """Run rule + LLM evaluation; return the full evaluation envelope.

        Returns dict with keys:
            verdict, verdict_reasoning, metric_comparison, insights,
            next_hypotheses, confidence_update, consistency_check,
            confidence_likelihood
        """
        config = config or {}
        metric_comparison, best_factor = _extract_metric_comparison(
            hypothesis, results, config
        )

        # ── Consistency check: does the best_factor's expression touch the
        #     required fields (from hypothesis spec)? If not, the experiment
        #     did not actually test the claim — force inconclusive.
        required = config.get("required_fields") or []
        best_expr = best_factor.get("expression", "") if best_factor else ""
        consistency = _expression_uses_fields(best_expr, required)

        rule_verdict = _verdict_from_comparison(metric_comparison)
        if required and not consistency["ok"]:
            rule_verdict = "inconclusive"
            consistency_note = (
                f"Best factor expression {best_expr!r} does not reference required "
                f"fields {consistency['missing']} from the hypothesis. Experiment "
                f"did not test the claim; verdict forced to inconclusive."
            )
        else:
            consistency_note = ""

        envelope: dict[str, Any] = {
            "verdict": rule_verdict,
            "verdict_reasoning": consistency_note,
            "metric_comparison": metric_comparison,
            "consistency_check": consistency,
            "insights": [],
            "next_hypotheses": [],
            "confidence_update": _default_confidence_delta(rule_verdict),
            # M6/L6: placeholder; reconciled with the final verdict below
            # (after the LLM override) unless the LLM explicitly sets it.
            "confidence_likelihood": _default_likelihood(rule_verdict),
        }
        _llm_set_likelihood = False

        if self.llm_client is not None:
            # L7: validate the LLM client exposes the expected method. The
            # current convention is to pass a module (whose top-level
            # functions become attributes); check at runtime so a refactor
            # surfaces immediately rather than crashing deep inside the call.
            call_fn = getattr(self.llm_client, "call_evaluate_hypothesis", None)
            if call_fn is None:
                logger.warning(
                    "LLM client %r has no call_evaluate_hypothesis method; "
                    "falling back to rule-based verdict only.",
                    self.llm_client,
                )
                llm_out = {}
            else:
                try:
                    llm_out = call_fn(
                        hypothesis_text=hypothesis.statement,
                        prediction=hypothesis.prediction,
                        results=results,
                        market_context="",
                    ) or {}
                except Exception as e:  # pragma: no cover - LLM is optional
                    logger.warning("LLM evaluation failed, falling back to rules: %s", e)
                    llm_out = {}

            # LLM may overrule the rule-based verdict
            llm_verdict = (llm_out.get("verdict") or "").strip().lower()
            if llm_verdict in ("confirmed", "refuted", "inconclusive"):
                envelope["verdict"] = llm_verdict
            if llm_out.get("verdict_reasoning"):
                envelope["verdict_reasoning"] = llm_out["verdict_reasoning"]
            if isinstance(llm_out.get("insights"), list):
                envelope["insights"] = list(llm_out["insights"])
            if isinstance(llm_out.get("next_hypotheses"), list):
                envelope["next_hypotheses"] = list(llm_out["next_hypotheses"])
            if "confidence_update" in llm_out:
                try:
                    envelope["confidence_update"] = float(llm_out["confidence_update"])
                except (TypeError, ValueError):
                    pass
            if "confidence_likelihood" in llm_out:
                try:
                    envelope["confidence_likelihood"] = float(llm_out["confidence_likelihood"])
                    _llm_set_likelihood = True
                except (TypeError, ValueError):
                    pass

        # M6/L6 fix: re-derive ``confidence_likelihood`` from the FINAL
        # verdict (post-LLM-override). The earlier default at line 133 was
        # based on the pre-override rule verdict, so when the LLM flipped a
        # ``refuted`` rule to ``inconclusive`` the downstream Bayesian
        # update was using a refute likelihood (0.25) on a
        # no-confidence-change verdict. We track whether the LLM
        # explicitly set the field with ``_llm_set_likelihood`` so we
        # only override when the LLM did NOT.
        if not _llm_set_likelihood:
            envelope["confidence_likelihood"] = _default_likelihood(envelope["verdict"])

        # Cap confidence delta to a sane range
        try:
            envelope["confidence_update"] = float(envelope["confidence_update"])
        except (TypeError, ValueError):
            envelope["confidence_update"] = _default_confidence_delta(envelope["verdict"])
        envelope["confidence_update"] = max(-0.5, min(0.5, envelope["confidence_update"]))

        return envelope


# ── Helpers ────────────────────────────────────────────────────


def _extract_metric_comparison(
    hyp: Hypothesis,
    results: list[dict],
    config: dict | None = None,
) -> tuple[dict, dict | None]:
    """Compare each expected metric to the **best** candidate factor (highest
    ``|rank_ic|``), not the mean across all candidates.

    Mean-of-results is misleading: a great factor and a junk factor average
    to mediocre. The best factor represents what the search found.

    Returns ``(comparison_dict, best_factor_dict)``.
    """
    config = config or {}
    if not results:
        return (
            {"_error": "no results to compare", "_expected": hyp.expected_metrics},
            None,
        )

    # ── Select best factor (highest |rank_ic|) ──
    best_factor: dict | None = None
    best_abs = -1.0
    for r in results:
        ric = r.get("rank_ic")
        if ric is None:
            continue
        try:
            ric_f = float(ric)
        except (TypeError, ValueError):
            continue
        if math.isnan(ric_f) or math.isinf(ric_f):
            continue
        if abs(ric_f) > best_abs:
            best_abs = abs(ric_f)
            best_factor = r
    if best_factor is None:
        # Fallback to first result so we still produce a verdict
        best_factor = results[0]

    expected = hyp.expected_metrics or {}

    # ── Auto-fallback: when hypothesis has no explicit thresholds but
    #    the search produced a real factor with metrics, use sensible
    #    defaults so the verdict is meaningful (instead of always inconclusive).
    if not expected and best_factor is not None:
        _has_metrics = any(
            best_factor.get(k) is not None for k in _AUTO_METRIC_KEYS
        )
        if _has_metrics:
            expected = dict(_AUTO_METRIC_KEYS)
            logger.info("[AutoMetric] expected_metrics empty; using defaults %s", expected)


    comparison: dict[str, dict[str, Any]] = {}

    for exp_key, threshold in expected.items():
        aliases = _METRIC_KEY_ALIASES.get(exp_key, (exp_key,))
        actual_val: float | None = None
        n_samples = 0
        for alias in aliases:
            v = best_factor.get(alias)
            if v is not None:
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isnan(f) or math.isinf(f):
                    continue
                actual_val = f
                n_samples = 1
                break
        met = _check_threshold(exp_key, actual_val, threshold)
        comparison[exp_key] = {
            "expected": threshold,
            "actual": actual_val,
            "met": met,
            "n_samples": n_samples,
            "best_factor_id": best_factor.get("factor_id"),
        }
    return comparison, best_factor


def _check_threshold(metric_key: str, actual: float | None, threshold: Any) -> bool:
    """Apply "<= max" or ">= min" semantics from the key suffix."""
    if actual is None:
        return False
    try:
        threshold_val = float(threshold)
    except (TypeError, ValueError):
        return False
    if metric_key.endswith("_min"):
        return actual >= threshold_val
    if metric_key.endswith("_max"):
        return actual <= threshold_val
    return actual >= threshold_val  # default: "at least"


def _verdict_from_comparison(comparison: dict) -> str:
    """Map per-metric booleans to a single verdict string."""
    metric_keys = [k for k in comparison if not k.startswith("_")]
    if not metric_keys:
        return "inconclusive"
    met = [comparison[k]["met"] for k in metric_keys]
    if all(met):
        return "confirmed"
    if not any(met):
        return "refuted"
    return "inconclusive"


def _default_confidence_delta(verdict: str) -> float:
    """Default additive confidence shifts per verdict.

    Used as a fallback when LLM doesn't supply one. The new Bayesian
    machinery (see :func:`_log_odds_update`) uses likelihoods, not deltas;
    see :func:`_default_likelihood`.
    """
    return {
        "confirmed": 0.1,
        "refuted": -0.2,
        "inconclusive": 0.0,
    }.get(verdict, 0.0)


def _default_likelihood(verdict: str) -> float:
    """Default Bayesian likelihood ratio per verdict (per docs §2.4).

    Applied multiplicatively on the prior in log-odds space. Asymmetric on
    purpose: refuting is stronger evidence (because confirming a hypothesis
    is easier than ruling it out).
    """
    return {
        "confirmed": 3.0,
        "refuted": 0.25,
        "inconclusive": 1.0,
    }.get(verdict, 1.0)


# ── Register factor type ────────────────────────────────────────

EVALUATOR_REGISTRY["factor"] = FactorHypothesisEvaluator

# Backward-compatible alias — existing code imports HypothesisEvaluator
HypothesisEvaluator = FactorHypothesisEvaluator


# ── Selection / Meta helpers ─────────────────────────────────────


def _compute_selection_ic(
    expr: str,
    filter_field: str,
    filter_quantile: float,
    data_provider: Any = None,
    tc: dict | None = None,
) -> tuple[float, float, dict]:
    """Compute rank IC of *expr* in full vs. filtered universe.

    Returns ``(full_ic, filtered_ic, details)`` where *filtered* means only
    stocks whose *filter_field* value is >= the *filter_quantile* quantile
    each day.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    if data_provider is None:
        from qsearch.data.provider import DataProvider
        data_provider = DataProvider()

    tc = tc or {}
    universe = tc.get("universe", "hs300")
    start = tc.get("start_date", "2024-01-01")
    end = tc.get("end_date", "2026-05-30")
    horizon = int(tc.get("horizon", 10))

    # Use Evaluator to compute factor values properly
    from qsearch.engine.evaluator import Evaluator
    evaluator = Evaluator(use_mock_fallback=False)

    # Force data load with correct universe & date range
    df = data_provider.load_price_data(universe=universe, start_date=start, end_date=end)
    df = data_provider.load_fundamental_data(df, fields=[filter_field])

    if filter_field not in df.columns or df[filter_field].notna().sum() == 0:
        raise ValueError(f"Filter field '{filter_field}' not available in data")

    # Compute factor via Evaluator (handles per-stock ops correctly)
    entry = evaluator.evaluate(expr, None, None)
    # The evaluator stores factor values internally; re-run to get daily ICs
    # We compute manually since we need per-day filtered vs full IC

    from qsearch.lib.expression import ExpressionParser
    parser = ExpressionParser()
    factor_fn = parser.parse(expr)

    # Compute factor values over the full DataFrame
    fv = factor_fn(df)
    if isinstance(fv, pd.Series):
        df["_factor"] = fv.values
    else:
        df["_factor"] = fv

    # Forward returns
    df["_fwd_ret"] = df.groupby("stock_code")["close"].transform(
        lambda s: s.shift(-horizon) / s.replace(0, np.nan) - 1
    )

    # Daily IC computation
    full_ics = []
    filtered_ics = []
    dates = sorted(df["trade_date"].dropna().unique())

    for dt in dates:
        day = df[df["trade_date"] == dt].dropna(subset=["_factor", "_fwd_ret"])
        if len(day) < 20:
            continue
        # Full universe IC
        if day["_factor"].std() > 0 and day["_fwd_ret"].std() > 0:
            ic_full = spearmanr(day["_factor"], day["_fwd_ret"]).statistic
            if not np.isnan(ic_full):
                full_ics.append(ic_full)
        # Filtered universe IC
        if filter_field in day.columns:
            threshold = day[filter_field].quantile(filter_quantile)
            filtered_day = day[day[filter_field] >= threshold]
            if len(filtered_day) >= 10 and filtered_day["_factor"].std() > 0 and filtered_day["_fwd_ret"].std() > 0:
                ic_filtered = spearmanr(filtered_day["_factor"], filtered_day["_fwd_ret"]).statistic
                if not np.isnan(ic_filtered):
                    filtered_ics.append(ic_filtered)

    full_ic = float(np.mean(full_ics)) if full_ics else 0.0
    filtered_ic = float(np.mean(filtered_ics)) if filtered_ics else 0.0

    details = {
        "full_n_days": len(full_ics),
        "filtered_n_days": len(filtered_ics),
        "filter_field": filter_field,
        "filter_quantile": filter_quantile,
    }
    return full_ic, filtered_ic, details


def _compute_regime_split_ic(
    expr: str,
    target_regime_label: str,
    data_provider: Any = None,
    tc: dict | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """Compute rank IC of *expr* split by market regime.

    Returns ``(regime_ic, regime_days)`` where *regime_ic* maps regime labels
    to mean IC, and *regime_days* maps regime labels to day counts.
    """
    import numpy as np
    from scipy.stats import spearmanr

    if data_provider is None:
        from qsearch.data.provider import DataProvider
        data_provider = DataProvider()

    tc = tc or {}
    universe = tc.get("universe", "hs300")
    start = tc.get("start_date", "2024-01-01")
    end = tc.get("end_date", "2026-05-30")
    horizon = int(tc.get("horizon", 10))

    df = data_provider.load_price_data(universe=universe, start_date=start, end_date=end)

    from qsearch.lib.expression import ExpressionParser
    parser = ExpressionParser()
    factor_fn = parser.parse(expr)
    fv = factor_fn(df)
    df["_factor"] = fv.values if hasattr(fv, "values") else fv
    df["_fwd_ret"] = df.groupby("stock_code")["close"].transform(
        lambda s: s.shift(-horizon) / s.replace(0, np.nan) - 1
    )

    # Get regime labels per date (substring match against target)
    try:
        from qsearch.core.regime import detect_regime_historical
        regime_df = detect_regime_historical(pool=universe, start=start, end=end)
        if regime_df is None or len(regime_df) == 0:
            raise ValueError("No regime data")
        date_to_regime: dict = {}
        target_dates: set = set()
        for _, row in regime_df.iterrows():
            label = str(row.get("label", "未知"))
            dt = pd.Timestamp(row["trade_date"])
            date_to_regime[dt] = label
            # Check if this regime matches the target (substring match)
            if target_regime_label in label:
                target_dates.add(dt)
    except Exception:
        date_to_regime = _simple_vol_regime_split(df)
        target_dates = {dt for dt, r in date_to_regime.items() if target_regime_label in r}

    ics_target: list[float] = []
    ics_other: list[float] = []
    ics_by_regime: dict[str, list[float]] = {}
    dates = sorted(df["trade_date"].dropna().unique())

    for dt in dates:
        regime = date_to_regime.get(dt, "未知")
        is_target = dt in target_dates
        day = df[df["trade_date"] == dt].dropna(subset=["_factor", "_fwd_ret"])
        if len(day) < 20:
            continue
        if day["_factor"].std() > 0 and day["_fwd_ret"].std() > 0:
            ic = spearmanr(day["_factor"], day["_fwd_ret"]).statistic
            if not np.isnan(ic):
                ics_by_regime.setdefault(regime, []).append(ic)
                if is_target:
                    ics_target.append(ic)
                else:
                    ics_other.append(ic)

    # Collapse to target vs other
    import numpy as np
    target_ic = float(np.mean(ics_target)) if ics_target else 0.0
    other_ic = float(np.mean(ics_other)) if ics_other else 0.0
    regime_ic = {
        target_regime_label: target_ic,
        "(other)": other_ic,
    }
    regime_days = {
        target_regime_label: len(ics_target),
        "(other)": len(ics_other),
    }
    return regime_ic, regime_days


def _simple_vol_regime_split(df: Any) -> dict:
    """Fallback regime split: high vs low volatility based on 20d market std."""
    import pandas as pd

    dates = sorted(df["trade_date"].dropna().unique())
    vol_series = {}
    for dt in dates:
        day = df[df["trade_date"] == dt]
        if len(day) > 0 and "returns" in day.columns:
            vol_series[dt] = day["returns"].std()
    if not vol_series:
        return {}
    vols = pd.Series(vol_series)
    median_vol = vols.median()
    return {
        dt: ("高波" if v > median_vol else "低波")
        for dt, v in vol_series.items()
    }


# ── RegimeRuleEvaluator ─────────────────────────────────────────


class RegimeRuleEvaluator:
    """Evaluator for ``regime_rule`` hypotheses.

    Compares factor IC across two market regimes (e.g. high- vs. low-vol).
    Expects results to optionally contain ``regime_metrics``:
    ``{"high_vol": {"rank_ic": 0.04, "count": 15}, "low_vol": {"rank_ic": 0.01, "count": 15}}``
    """

    def __init__(self, llm_client: Any = None, data_provider: Any = None) -> None:
        self.llm_client = llm_client
        self.data_provider = data_provider

    def evaluate(self, hypothesis: Hypothesis, results: list[dict], config: dict | None = None) -> dict:
        tc = hypothesis.type_config or {}
        regime_field = tc.get("regime_field", "volatility_ma20")
        split_value = tc.get("regime_split_value", "median")

        regime_ics = self._extract_regime_metrics(results)
        comparison: dict[str, Any] = {}

        if regime_ics:
            high_ic = regime_ics.get("high", 0.0)
            low_ic = regime_ics.get("low", 0.0)
            ic_diff = high_ic - low_ic

            expected = hypothesis.expected_metrics or {}
            diff_min = float(expected.get("ic_diff_min", 0.005))
            high_min = float(expected.get("high_regime_ic_min", -1.0))
            low_max = float(expected.get("low_regime_ic_max", 1.0))

            verdict_met = ic_diff >= diff_min and high_ic >= high_min and low_ic <= low_max
            verdict = "confirmed" if verdict_met else "refuted"

            comparison = {
                "high_regime_ic": {"actual": round(high_ic, 4), "expected": high_min, "expected_min": high_min, "met": high_ic >= high_min},
                "low_regime_ic": {"actual": round(low_ic, 4), "expected": low_max, "expected_max": low_max, "met": low_ic <= low_max},
                "ic_diff": {"actual": round(ic_diff, 4), "expected": diff_min, "expected_min": diff_min, "met": ic_diff >= diff_min},
                "regime_field": regime_field,
                "split_value": str(split_value),
            }
        else:
            verdict = "inconclusive"
            comparison = {"_note": "No regime-conditioned metrics in results; cannot evaluate"}

        envelope: dict[str, Any] = {
            "verdict": verdict,
            "verdict_reasoning": f"RegimeRule: high_IC={regime_ics.get('high', 'N/A') if regime_ics else 'N/A'}, "
                                 f"low_IC={regime_ics.get('low', 'N/A') if regime_ics else 'N/A'} → {verdict}",
            "metric_comparison": comparison,
            "insights": [],
            "next_hypotheses": [],
            "confidence_update": _default_confidence_delta(verdict),
            "confidence_likelihood": _default_likelihood(verdict),
        }

        if self.llm_client is not None:
            call_fn = getattr(self.llm_client, "call_evaluate_hypothesis", None)
            if call_fn is None:
                logger.warning(
                    "RegimeRule LLM client %r has no call_evaluate_hypothesis; "
                    "rule-based verdict only.", self.llm_client
                )
                llm_out = {}
            else:
                try:
                    llm_out = call_fn(
                        hypothesis_text=hypothesis.statement,
                        prediction=hypothesis.prediction,
                        results=results,
                        market_context="",
                    ) or {}
                except Exception as e:
                    logger.warning("LLM regime evaluation failed, falling back to rules: %s", e)
                    llm_out = {}
                llm_verdict = (llm_out.get("verdict") or "").strip().lower()
                if llm_verdict in ("confirmed", "refuted", "inconclusive"):
                    envelope["verdict"] = llm_verdict
                if llm_out.get("verdict_reasoning"):
                    envelope["verdict_reasoning"] = llm_out["verdict_reasoning"]
                if isinstance(llm_out.get("insights"), list):
                    envelope["insights"] = list(llm_out["insights"])
                if isinstance(llm_out.get("next_hypotheses"), list):
                    envelope["next_hypotheses"] = list(llm_out["next_hypotheses"])
                if "confidence_update" in llm_out:
                    try:
                        envelope["confidence_update"] = float(llm_out["confidence_update"])
                    except (TypeError, ValueError):
                        pass

        envelope["confidence_update"] = max(-0.5, min(0.5, envelope["confidence_update"]))
        return envelope

    def _extract_regime_metrics(self, results: list[dict]) -> dict | None:
        """Aggregate regime-conditioned IC from result dicts.

        Each result may contain ``regime_metrics``:
        ``{"high_vol": {"rank_ic": 0.04}, "low_vol": {"rank_ic": 0.01}}``
        """
        ics: dict[str, list[float]] = {"high": [], "low": []}
        for r in results:
            rm = r.get("regime_metrics", {})
            if not rm:
                continue
            for regime_key, metrics in rm.items():
                ic = metrics.get("rank_ic")
                if ic is not None:
                    label = "high" if any(
                        kw in regime_key.lower()
                        for kw in ("high", "up", "bull", "rise")
                    ) else "low"
                    ics[label].append(float(ic))
        if ics["high"] and ics["low"]:
            return {
                "high": sum(ics["high"]) / len(ics["high"]),
                "low": sum(ics["low"]) / len(ics["low"]),
                "n_high": len(ics["high"]),
                "n_low": len(ics["low"]),
            }
        return None


EVALUATOR_REGISTRY["regime_rule"] = RegimeRuleEvaluator


# ── SelectionRuleEvaluator (stub) ───────────────────────────────


class SelectionRuleEvaluator:
    """Evaluator for ``selection_rule`` hypotheses.

    A selection rule says "first filter universe by field X (e.g. ROE top 30%),
    then rank by factor Y (e.g. momentum)". This evaluator computes IC in both
    filtered and full universes and checks whether the filter improves IC.

    ``type_config`` protocol::

        {
            "filter_field": "roe",       # fundamental column
            "filter_quantile": 0.7,      # keep stocks >= this quantile (0.7 = top 30%)
            "ranking_expression": "",     # factor to rank by; empty → use best from results
        }
    """

    def __init__(self, llm_client: Any = None, data_provider: Any = None) -> None:
        self.llm_client = llm_client
        self.data_provider = data_provider

    def evaluate(
        self, hypothesis: Hypothesis, results: list[dict], config: dict | None = None
    ) -> dict:
        config = config or {}
        tc = hypothesis.type_config or {}

        filter_field = tc.get("filter_field", "roe")
        filter_quantile = float(tc.get("filter_quantile", 0.7))
        ranking_expr = tc.get("ranking_expression", "")

        # Get best factor expression from results if not specified
        if not ranking_expr and results:
            best = max(results, key=lambda r: abs(r.get("rank_ic", 0)))
            ranking_expr = best.get("expression", "")
        if not ranking_expr:
            return {
                "verdict": "inconclusive",
                "verdict_reasoning": "No ranking expression available",
                "metric_comparison": {},
                "insights": [],
                "next_hypotheses": [],
                "confidence_update": 0.0,
            }

        try:
            full_ic, filtered_ic, details = _compute_selection_ic(
                ranking_expr, filter_field, filter_quantile, self.data_provider, tc
            )
        except Exception as e:
            logger.warning("SelectionRuleEvaluator computation failed: %s", e)
            return {
                "verdict": "inconclusive",
                "verdict_reasoning": f"Selection computation failed: {e}",
                "metric_comparison": {"_error": str(e)[:200]},
                "insights": [],
                "next_hypotheses": [],
                "confidence_update": 0.0,
            }

        ic_improvement = filtered_ic - full_ic
        ic_improvement_min = float(
            hypothesis.expected_metrics.get("ic_improvement_min", 0.01)
        )

        metric_comparison = {
            "ic_improvement": {
                "expected": ic_improvement_min,
                "actual": round(ic_improvement, 5),
                "met": ic_improvement >= ic_improvement_min,
            },
            "full_ic": round(full_ic, 5),
            "filtered_ic": round(filtered_ic, 5),
        }
        for k, v in (details or {}).items():
            metric_comparison[k] = v

        if ic_improvement >= ic_improvement_min:
            verdict = "confirmed"
            reasoning = (
                f"Filtering by {filter_field} >= {filter_quantile:.0%} quantile "
                f"improves IC from {full_ic:.4f} to {filtered_ic:.4f} "
                f"(+{ic_improvement:.4f} >= {ic_improvement_min:.4f})"
            )
        elif ic_improvement <= 0:
            verdict = "refuted"
            reasoning = (
                f"Filtering by {filter_field} >= {filter_quantile:.0%} quantile "
                f"reduces IC from {full_ic:.4f} to {filtered_ic:.4f} "
                f"({ic_improvement:.4f} <= 0)"
            )
        else:
            verdict = "inconclusive"
            reasoning = (
                f"Filtering by {filter_field} >= {filter_quantile:.0%} quantile "
                f"improves IC from {full_ic:.4f} to {filtered_ic:.4f} "
                f"(+{ic_improvement:.4f} < {ic_improvement_min:.4f} threshold)"
            )

        return {
            "verdict": verdict,
            "verdict_reasoning": reasoning,
            "metric_comparison": metric_comparison,
            "insights": [reasoning],
            "next_hypotheses": [],
            "confidence_update": _default_confidence_delta(verdict),
            "confidence_likelihood": _default_likelihood(verdict),
        }


EVALUATOR_REGISTRY["selection_rule"] = SelectionRuleEvaluator


# ── MetaRuleEvaluator ────────────────────────────────────────────


class MetaRuleEvaluator:
    """Evaluator for ``meta_rule`` hypotheses.

    A meta rule expresses a statement about when a factor should be *disabled*,
    e.g. "mean-reversion factors have negative IC in low-vol uptrend regime".
    This evaluator computes IC split by regime and checks direction.

    ``type_config`` protocol::

        {
            "target_regime_label": "弱牛+低波",  # partial match against RegimeCondition.label()
            "target_ic_direction": "negative",  # "positive" or "negative"
            "expression": "",                    # factor expression; empty → use best from results
        }
    """

    def __init__(self, llm_client: Any = None, data_provider: Any = None) -> None:
        self.llm_client = llm_client
        self.data_provider = data_provider
    def evaluate(
        self, hypothesis: Hypothesis, results: list[dict], config: dict | None = None
    ) -> dict:
        config = config or {}
        tc = hypothesis.type_config or {}

        target_regime = tc.get("target_regime_label", "低波")
        target_direction = tc.get("target_ic_direction", "negative")
        expr = tc.get("expression", "")

        if not expr and results:
            best = max(results, key=lambda r: abs(r.get("rank_ic", 0)))
            expr = best.get("expression", "")
        if not expr:
            return {
                "verdict": "inconclusive",
                "verdict_reasoning": "No factor expression available",
                "metric_comparison": {},
                "insights": [],
                "next_hypotheses": [],
                "confidence_update": 0.0,
            }

        try:
            regime_ic, all_regimes = _compute_regime_split_ic(
                expr, target_regime, self.data_provider, tc
            )
        except Exception as e:
            logger.warning("MetaRuleEvaluator computation failed: %s", e)
            return {
                "verdict": "inconclusive",
                "verdict_reasoning": f"Regime-split computation failed: {e}",
                "metric_comparison": {"_error": str(e)[:200]},
                "insights": [],
                "next_hypotheses": [],
                "confidence_update": 0.0,
            }

        if regime_ic is None:
            return {
                "verdict": "inconclusive",
                "verdict_reasoning": f"No trading days matched target regime '{target_regime}'",
                "metric_comparison": {"matched_days": 0},
                "insights": [],
                "next_hypotheses": [],
                "confidence_update": 0.0,
            }

        ic_in_target = regime_ic.get(target_regime, 0)
        other_ics = {k: v for k, v in regime_ic.items() if k != target_regime}
        avg_other_ic = sum(other_ics.values()) / len(other_ics) if other_ics else 0

        direction_ok = (target_direction == "negative" and ic_in_target < 0) or (
            target_direction == "positive" and ic_in_target > 0
        )

        metric_comparison = {
            "target_regime_ic": round(ic_in_target, 5),
            "avg_other_ic": round(avg_other_ic, 5),
            "ic_contrast": round(abs(ic_in_target - avg_other_ic), 5),
            "direction_match": direction_ok,
            "matched_days": all_regimes.get(target_regime, 0),
            "all_regimes": {k: round(v, 4) for k, v in sorted(regime_ic.items(), key=lambda x: -x[1])},
        }

        if direction_ok:
            verdict = "confirmed"
            reasoning = (
                f"IC in '{target_regime}' regime is {ic_in_target:.4f} ({target_direction}), "
                f"confirming the anti-pattern. Contrast vs other regimes: "
                f"{abs(ic_in_target - avg_other_ic):.4f}."
            )
        elif abs(ic_in_target) < 0.005:
            verdict = "refuted"
            reasoning = (
                f"IC in '{target_regime}' regime is near zero ({ic_in_target:.4f}), "
                f"no evidence of the claimed anti-pattern."
            )
        else:
            verdict = "refuted"
            reasoning = (
                f"IC in '{target_regime}' regime is {ic_in_target:.4f}, "
                f"which is NOT {target_direction} as claimed."
            )

        return {
            "verdict": verdict,
            "verdict_reasoning": reasoning,
            "metric_comparison": metric_comparison,
            "insights": [reasoning],
            "next_hypotheses": [],
            "confidence_update": _default_confidence_delta(verdict),
            "confidence_likelihood": _default_likelihood(verdict),
        }


EVALUATOR_REGISTRY["meta_rule"] = MetaRuleEvaluator
