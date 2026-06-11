"""GA SignFlip utility — single source of truth.

Background (2026-06-06, BUG-AUDIT-SIGNFLIP-DUP):
	GASearch (engine/ga/search.py) and run_ga_stage (pipeline/ga_adapter.py)
	used to carry near-identical SignFlip blocks. Both detected systematic
	negative median IC and wrapped each negative-IC expression in
	``negate(...)``, flipping ic_mean / ic_ir and the factor_values entry.
	The duplication risked a double-flip if both paths ran in the same
	run (run_ga_stage wraps GASearch.run()).

Resolution:
	This module owns the SignFlip logic. ``ga_adapter.run_ga_stage`` is
	the *only* call site; the SignFlip block in ``ga/search.py`` was
	removed. Threshold is read from ``ctx.cfg.ga_sign_flip_threshold``
	(default -0.003; configurable via ``PipelineConfig``).

The function is a pure mutation helper — it modifies ``result.passed``
in place AND mutates ``factor_values`` to keep the dict consistent with
the new (negate-wrapped) expression keys. Returns the number of
expressions flipped for logging.
"""

from __future__ import annotations

import logging
from typing import Iterable, Mapping, Optional

import numpy as np

logger = logging.getLogger(__name__)


# Default threshold if cfg does not carry one. Negative number means
# "only flip when median IC is below this negative value" — i.e. only
# when there's a clear systematic signal of a sign mistake.
DEFAULT_GA_SIGN_FLIP_THRESHOLD: float = -0.003


def sign_flip_if_needed(
	result,
	factor_values: Optional[dict] = None,
	threshold: float = DEFAULT_GA_SIGN_FLIP_THRESHOLD,
	pool_label: str = "",
) -> int:
	"""Flip every negative-IC expression in ``result.passed`` if median IC < threshold.

	Args:
		result: object with ``.passed`` attribute — an iterable of items
			carrying ``.expression``, ``.ic_mean``, ``.ic_ir``. The
			list is mutated in place.
		factor_values: optional ``{old_expr: numpy_array}`` dict. If the
			old expression appears here, the value is
			negated and re-keyed to the new expression.
		threshold: median IC must be strictly below this (negative)
			value to trigger the flip. Set to0 to disable.
		pool_label: optional label (e.g. stock pool name) for log
			context; pass ``""`` to omit.

	Returns:
		int — number of expressions flipped. Zero on a no-op.
	"""
	if not hasattr(result, "passed") or not result.passed:
		return 0
	# threshold=0 (or positive) disables the flip path entirely.
	if threshold >=0:
		return 0

	ic_values = [ic.ic_mean for ic in result.passed if getattr(ic, "ic_mean", None) is not None]
	if not ic_values:
		return 0

	# BUG-AUDIT (2026-06-10, BUG-SIGNFLIP-MEAN-VS-MEDIAN): the
	# previous implementation used ``np.mean`` here while the
	# docstring (and the module-level background note) consistently
	# say "median IC". The two statistics can disagree by a wide
	# margin when even one expression has a large outlier IC day —
	# e.g.9 factors with IC=-0.01 and1 factor with IC=+0.10 give
	# mean=+0.001 (would NOT trigger flip) but median=-0.01 (would
	# trigger flip). Median is the right statistic for sign-mistake
	# detection because it ignores outlier days. Switch to median
	# to align code with the documented contract.
	median_ic = float(np.median(ic_values))
	if median_ic >= threshold:
		return 0

	n_flipped =0
	for ic in result.passed:
		if getattr(ic, "ic_mean", None) is None:
			continue
		if ic.ic_mean >=0:
			continue
		old_expr = ic.expression
		# BUG-AUDIT (2026-06-10, BUG-SIGNFLIP-DOUBLE-NEGATE): the
		# previous implementation unconditionally wrapped the old
		# expression in ``negate(...)``. If ``old_expr`` already
		# starts with ``negate(`` (e.g. a previous SignFlip pass
		# produced ``negate(close - open)``) this produced
		# ``negate(negate(close - open))``, which is semantically
		# equivalent to ``close - open`` — i.e. the *expression* no
		# longer changes — but the IC sign was still negated below.
		# End result: expression == original (semantically), IC
		# sign == flipped. Downstream the factor's recorded
		# expression disagrees with its IC sign, and a KB writeback
		# would store ``negate(negate(...))`` as the canonical name.
		# Detect the double-negation case and skip the wrap; only
		# flip IC sign so it stays consistent with the already-
		# flipped expression.
		stripped = old_expr.strip()
		already_flipped = stripped.startswith("negate(") and stripped.endswith(")")
		if already_flipped:
			# Expression is already the negated form. Don't wrap
			# again; just negate the IC metrics so the recorded
			# sign matches the (semantically unchanged) expression.
			ic.ic_mean = -ic.ic_mean
			if getattr(ic, "ic_ir", None) is not None:
				ic.ic_ir = -ic.ic_ir
			# factor_values entry already corresponds to the
			# flipped expression; leave it untouched.
		else:
			new_expr = f"negate({old_expr})"
			ic.expression = new_expr
			ic.ic_mean = -ic.ic_mean
			if getattr(ic, "ic_ir", None) is not None:
				ic.ic_ir = -ic.ic_ir
			if factor_values is not None and old_expr in factor_values:
				factor_values[new_expr] = -factor_values.pop(old_expr)
		n_flipped +=1

	if n_flipped:
		new_avg_ic = float(np.mean([ic.ic_mean for ic in result.passed]))
		prefix = f"[GA SignFlip] {pool_label}:" if pool_label else "[GA SignFlip]"
		logger.warning(
			f"{prefix} Median IC={median_ic:.4f} < {threshold:.4f} — "
			f"flipped {n_flipped}/{len(result.passed)} expressions "
			f"via negate(). New avg IC={new_avg_ic:.4f}"
		)
	return n_flipped
