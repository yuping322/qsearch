"""DiffAlphaSearcher — unified interface for differentiable alpha factor search.

Can be used standalone or embedded into MCTS's _parameter_sweep.
Provides:
  - search_from_scratch(): random initialization, full search
  - search_from_seed(): initialize from seed formula, refine via gradients
  - multi_seed_search(): try multiple seeds, return best results
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

# BUG-AUDIT: defer DEVICE/DTYPE access (which triggers torch import via the
# lazy __getattr__ in qsearch.engine.diff.config) so the lazy __getattr__
# loader in qsearch.engine.diff.__init__ can reference this module on a
# torch-free host. The DEVICE/DTYPE are looked up on first use, lazily.

from qsearch.engine.diff.config import (
    DiffSearchConfig, VAR_NAMES, N_VARS, TREE_DEPTH,
    SEARCH_ITERS, HARDENING_ITERS, LR,
)
from qsearch.engine.diff.data import load_diffsearch_data
from qsearch.engine.diff.trainer import DiffAlphaTrainer
from qsearch.engine.diff.snap import snap_formula
from qsearch.engine.diff.init_from_formula import init_tree_from_formula, compute_initial_tree_depth
from qsearch.engine.diff.seeding import seed_pytorch_weights
from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX


def _device():
    from qsearch.engine.diff.config import DEVICE
    return DEVICE


logger = logging.getLogger(__name__)


@dataclass
class DiffSearchResult:
    expression: str
    ic: float
    snapped: bool
    verified: bool
    valid: bool = False
    history: dict = field(default_factory=dict)
    # P2.0 (2026-06-06): distinguish why a search produced valid=False so
    # the P5 caller can surface it. Values:
    #   "ok"               : snapped formula passed production parser
    #   "empty_snap"       : tree collapsed to no-ops (low IC, all gates off)
    #   "parser_rejected"  : snapped formula failed production ExpressionParser
    #   "parser_repaired"  : snapped formula failed parser but a repair rule
    #                        rewrote it into a parseable form (R15)
    # (no "expression_fallback" — the BUG-FIX guard at L196 always turns an
    # empty `formula` into `expression = "identity(close)"`, so the two
    # are mutually exclusive: either formula is empty (→ empty_snap) or
    # expression == formula (→ parser_rejected/parser_repaired/ok).)
    reason: str = ""


class DiffAlphaSearcher:
    """Differentiable alpha factor search engine.

    Usage:
        searcher = DiffAlphaSearcher(config=DiffSearchConfig())
        result = searcher.search_from_scratch(universe="hs300")
        result = searcher.search_from_seed("rank(close / vwap)")

    Or embedded in MCTS:
        mcts._diff_optimize = lambda formula: searcher.search_from_seed(formula)
    """

    def __init__(
        self,
        config: Optional[DiffSearchConfig] = None,
    ):
        self.cfg = config or DiffSearchConfig()
        self._data_cache = {}

    def _ensure_data(self, universe="hs300", start_date="2024-01-01",
                     end_date="2025-01-01", horizon=5, existing_df=None):
        key = f"{universe}_{start_date}_{end_date}_{horizon}"
        if key not in self._data_cache:
            logger.info(f"[DiffSearch] Loading data: {universe} {start_date}~{end_date}")
            data = load_diffsearch_data(universe, start_date, end_date, horizon, price_df=existing_df)
            self._data_cache[key] = data
        return self._data_cache[key]

    def search_from_scratch(
        self,
        universe="hs300",
        start_date="2024-01-01",
        end_date="2025-01-01",
        horizon=5,
        search_iters=None,
        hardening_iters=None,
        verbose=False,
        existing_df=None,
    ) -> DiffSearchResult:
        """Search from random initialization — no seed formula needed."""
        data = self._ensure_data(universe, start_date, end_date, horizon, existing_df=existing_df)

        trainer = DiffAlphaTrainer(
            depth=self.cfg.tree_depth,
            n_vars=len(self.cfg.var_names),
            device=self.cfg.device if self.cfg.device != "auto" else _device(),
        )
        # R15 (2026-06-08): pipe the L1 IC floor settings from
        # ``DiffSearchConfig`` onto the trainer so ``compute_loss`` can
        # read them via ``self._ic_floor`` / ``self._lam_ic_floor``.
        # ``getattr`` defaults preserve the legacy behaviour when the
        # config does not declare these fields (e.g. older audit
        # tests that construct ``DiffSearchConfig(search_iters=...)``
        # positionally).
        trainer._ic_floor = getattr(self.cfg, "ic_floor", 0.01)
        trainer._lam_ic_floor = getattr(self.cfg, "lam_ic_floor", 0.1)

        history = trainer.train(
            data,
            search_iters=search_iters or self.cfg.search_iters or SEARCH_ITERS,
            hardening_iters=hardening_iters or self.cfg.hardening_iters or HARDENING_ITERS,
            lr=self.cfg.lr or LR,
            verbose=self.cfg.verbose and verbose,
        )

        formula, valid, reason_hint = snap_formula(trainer.tree, verbose=self.cfg.verbose and verbose)
        expression = formula if formula and formula.strip() else "identity(close)"

        # P2.0 (2026-06-06): record why the search produced valid=False
        # so the P5 caller can surface it. See DiffSearchResult.reason.
        # Only 4 values are reachable — `expression_fallback` is impossible
        # because the BUG-FIX guard above forces `expression = formula`
        # whenever `formula` is non-empty (the empty case is caught first).
        # R15 (2026-06-08): ``snap_formula`` now returns a ``reason_hint``
        # that overrides the default "ok" when the repair chain rewrote
        # the formula (e.g. ``atr`` arity-2 → arity-1).
        if not formula or not formula.strip():
            reason = "empty_snap"
        elif not valid:
            reason = "parser_rejected"
        elif reason_hint == "parser_repaired":
            reason = "parser_repaired"
        else:
            reason = "ok"

        return DiffSearchResult(
            expression=expression,
            ic=history.get("best_ic", 0.0),
            snapped=bool(formula and formula.strip()),
            verified=valid if expression == formula else False,
            valid=valid if expression == formula else False,
            history=history,
            reason=reason,
        )

    def search_from_seed(
        self,
        seed_formula: str,
        universe="hs300",
        start_date="2024-01-01",
        end_date="2025-01-01",
        horizon=5,
        search_iters=None,
        hardening_iters=None,
        verbose=False,
        existing_df=None,
    ) -> DiffSearchResult:
        """Search from a seed formula — refines existing formula via gradients.

        Initialization strategy (in priority order):
          1. init_from_formula regex match (12 patterns, hits ~70% of GA outputs)
          2. seeding.seed_pytorch_weights softmax bias (covers complex/deep nests)
          3. random init (last resort)
        """
        data = self._ensure_data(universe, start_date, end_date, horizon, existing_df=existing_df)

        depth = compute_initial_tree_depth(seed_formula)
        trainer = DiffAlphaTrainer(
            depth=depth,
            n_vars=len(self.cfg.var_names),
            device=self.cfg.device if self.cfg.device != "auto" else _device(),
        )
        # R15 (2026-06-08): pipe the L1 IC floor settings through
        # to the trainer (see search_from_scratch for the same pattern).
        trainer._ic_floor = getattr(self.cfg, "ic_floor", 0.01)
        trainer._lam_ic_floor = getattr(self.cfg, "lam_ic_floor", 0.1)

        init_ok = init_tree_from_formula(trainer.tree, seed_formula)
        if not init_ok:
            # Fallback: bias op_logits at every internal node by +5.0 toward
            # ops present in the seed formula. Covers regex-unmatched complex
            # or deeply nested expressions that init_from_formula's 12
            # patterns can't parse.
            init_ok = seed_pytorch_weights(
                trainer.tree, seed_formula, OP_NAME_TO_IDX, self.cfg.var_names,
            )
            if not init_ok:
                # P2.0 (2026-06-06): always log at INFO when both regex and
                # seeding fallbacks fail. Previously gated on `verbose` which
                # defaults to False in _run_single_diff, so production runs
                # silently lost the seed signal. This is the diagnostic that
                # the P5 audit asked for.
                logger.info(
                    f"[DiffSearch] init fallback to random: regex + seeding "
                    f"both failed for {seed_formula[:60]!r}"
                )

        history = trainer.train(
            data,
            search_iters=search_iters or self.cfg.search_iters or SEARCH_ITERS,
            hardening_iters=hardening_iters or self.cfg.hardening_iters or HARDENING_ITERS,
            lr=self.cfg.lr or LR,
            verbose=self.cfg.verbose and verbose,
        )

        formula, valid, reason_hint = snap_formula(trainer.tree, verbose=self.cfg.verbose and verbose)

        # BUG-FIX (2026-06-06): guard against empty formula from snap failure.
        # Mirrors the pattern in search_from_scratch (L103-104) and prevents
        # an empty expression from being written to the zoo.
        expression = formula if formula and formula.strip() else "identity(close)"

        # P2.0 (2026-06-06): record why the search produced valid=False.
        # See DiffSearchResult.reason docstring for the value mapping.
        # Only 4 values are reachable — `expression_fallback` is impossible
        # because the BUG-FIX guard above forces `expression = formula`
        # whenever `formula` is non-empty (the empty case is caught first).
        # R15 (2026-06-08): honour the ``reason_hint`` returned by
        # ``snap_formula`` when the repair chain rewrote the formula.
        if not formula or not formula.strip():
            reason = "empty_snap"
        elif not valid:
            reason = "parser_rejected"
        elif reason_hint == "parser_repaired":
            reason = "parser_repaired"
        else:
            reason = "ok"

        return DiffSearchResult(
            expression=expression,
            ic=history.get("best_ic", 0.0),
            snapped=bool(formula and formula.strip()),
            verified=valid if expression == formula else False,
            valid=valid if expression == formula else False,
            history=history,
            reason=reason,
        )

    def multi_seed_search(
        self,
        seed_formulas: list[str],
        n_results: int = 3,
        universe="hs300",
        start_date="2024-01-01",
        end_date="2025-01-01",
        horizon=5,
    ) -> list[DiffSearchResult]:
        """Run search_from_seed for each seed, return top-k by IC."""
        results = []
        for formula in seed_formulas:
            try:
                result = self.search_from_seed(
                    formula, universe, start_date, end_date, horizon
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"[DiffSearch] Seed search failed for {formula}: {e}")

        results.sort(key=lambda r: r.ic, reverse=True)
        return results[:n_results]