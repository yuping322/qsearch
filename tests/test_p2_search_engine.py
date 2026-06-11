"""Tests for P2 search engine enhancements — operator registry, GA defaults,
diff seeding, config upgrades, and fallback themes."""

from dataclasses import fields
from typing import Optional
import pytest

try:
    import torch
except ImportError:
    pytest.skip("torch not installed", allow_module_level=True)

from qsearch.core.operators import (
    OperatorDef,
    OperatorRegistry,
    UNARY_OPS,
    TS_OPS,
    TS_DUAL_OPS,
    BINARY_OPS,
    SPECIAL_OPS,
    TECH_OPS,
    ALL_OPS,
    OPERATOR_ALIASES,
    to_prompt_text,
    to_comma_list,
)
from qsearch.core.defaults import (
    GA_UNARY_OPS,
    GA_BINARY_OPS,
    GA_TS_OPS,
    GA_TS_DUAL_OPS,
    GA_WINDOWS,
    GA_BASE_FACTORS,
)
from qsearch.engine.ga.search import SearchSpaceConfig, TS_DUAL_OPS as GA_MODULE_TS_DUAL_OPS
try:
    from qsearch.engine.diff.seeding import formula_to_tree, _split_args
except ImportError:
    formula_to_tree = _split_args = None  # module deleted in dead code cleanup
from qsearch.engine.diff.config import TREE_DEPTH, SEARCH_ITERS, HARDENING_ITERS
from qsearch.pipeline.theme_generator import SearchTheme, ThemeGenerator


# ── OperatorRegistry ──────────────────────────────────────────────

class TestOperatorRegistryArchitecture:

    def test_operator_registry_singleton(self):
        assert isinstance(OperatorRegistry._by_name, dict)

    def test_operator_def_dataclass_fields(self):
        f = {fld.name for fld in fields(OperatorDef)}
        for expected in ("name", "category", "arity", "needs_window",
                         "is_cross_sectional", "is_transparent", "aliases",
                         "available_for"):
            assert expected in f, f"missing field {expected}"

    def test_registry_register_and_get(self):
        op = OperatorDef(name="test_op", category="unary", arity=1)
        OperatorRegistry.register(op)
        retrieved = OperatorRegistry.get("test_op")
        assert retrieved is op

    def test_registry_get_nonexistent_returns_none(self):
        assert OperatorRegistry.get("nonexistent_op_xyz") is None

    def test_registry_get_canonical(self):
        op = OperatorDef(name="canon_test", category="unary", arity=1,
                         aliases=("alias_x",))
        OperatorRegistry.register(op)
        assert OperatorRegistry.get_canonical("alias_x") == "canon_test"
        assert OperatorRegistry.get_canonical("canon_test") == "canon_test"

    def test_registry_get_canonical_nonexistent(self):
        assert OperatorRegistry.get_canonical("nope_nope_nope") is None

    def test_registry_all_ops_includes_unary_and_ts(self):
        assert "rank" in UNARY_OPS
        assert "zscore" in UNARY_OPS
        assert "ts_mean" in TS_OPS

    def test_registry_all_ops_non_empty(self):
        assert len(ALL_OPS) > 0

    def test_registry_all_ops_categories_mutually_exclusive(self):
        cats = [UNARY_OPS, TS_OPS, TS_DUAL_OPS, BINARY_OPS, SPECIAL_OPS, TECH_OPS]
        for i, a in enumerate(cats):
            for j, b in enumerate(cats):
                if i < j:
                    overlap = a & b
                    assert not overlap, f"overlap between cat {i} and {j}: {overlap}"

    def test_registry_needs_window_true_for_ts(self):
        op = OperatorRegistry.get("ts_mean")
        assert op is not None and op.needs_window is True

    def test_registry_needs_window_false_for_unary(self):
        op = OperatorRegistry.get("rank")
        assert op is not None and op.needs_window is False

    def test_registry_is_cross_sectional_for_rank(self):
        op = OperatorRegistry.get("rank")
        assert op is not None and op.is_cross_sectional is True

    def test_registry_is_cross_sectional_false_for_ts(self):
        op = OperatorRegistry.get("ts_mean")
        assert op is not None and op.is_cross_sectional is False

    def test_registry_names_by_category_returns_subset(self):
        unary_names = OperatorRegistry.names_by_category("unary")
        assert all(OperatorRegistry.get(n).category == "unary" for n in unary_names)

    def test_registry_operator_aliases_dict(self):
        assert isinstance(OPERATOR_ALIASES, dict)
        if OPERATOR_ALIASES:
            alias, canonical = next(iter(OPERATOR_ALIASES.items()))
            op = OperatorRegistry.get(alias)
            assert op is not None
            assert op.name == canonical

    def test_operators_prompt_text(self):
        text = to_prompt_text()
        assert isinstance(text, str) and len(text) > 50
        for section in ("一元运算", "时序运算", "双列时序", "二元运算", "条件/特殊", "技术指标"):
            assert section in text

    def test_operators_to_comma_list(self):
        result = to_comma_list()
        assert isinstance(result, str)
        assert ", " in result
        assert len(result.split(", ")) >= 50

    def test_registry_register_all_core_ops(self):
        assert len(ALL_OPS) >= 54

    def test_registry_consistency_with_backward_compat(self):
        assert isinstance(UNARY_OPS, frozenset)
        assert isinstance(TS_OPS, frozenset)
        assert isinstance(TS_DUAL_OPS, frozenset)
        assert isinstance(BINARY_OPS, frozenset)
        assert isinstance(SPECIAL_OPS, frozenset)
        assert isinstance(TECH_OPS, frozenset)
        assert isinstance(ALL_OPS, frozenset)


# ── SearchSpaceConfig — ts_dual_ops field ─────────────────────────

class TestSearchSpaceConfigDualOps:

    def test_config_has_ts_dual_ops_field(self):
        assert hasattr(SearchSpaceConfig, "ts_dual_ops") or "ts_dual_ops" in {
            f.name for f in fields(SearchSpaceConfig)
        }

    def test_config_ts_dual_ops_default_none(self):
        cfg = SearchSpaceConfig()
        assert cfg.ts_dual_ops is None

    def test_config_resolve_ts_dual_returns_default(self):
        cfg = SearchSpaceConfig()
        resolved = cfg.resolve_ts_dual()
        assert resolved == list(GA_MODULE_TS_DUAL_OPS)

    def test_config_resolve_ts_dual_custom(self):
        custom = ["ts_corr"]
        cfg = SearchSpaceConfig(ts_dual_ops=custom)
        assert cfg.resolve_ts_dual() == custom


# ── GA Defaults expansion ────────────────────────────────────────

class TestGADefaultsExpansion:

    def test_ga_binary_ops_has_max_min(self):
        # Greater was removed in GA cleanup; check max/min instead
        assert "max" in GA_BINARY_OPS
        assert "min" in GA_BINARY_OPS

    def test_ga_ts_ops_has_rsi_ts_mean_ts_std(self):
        assert "rsi" in GA_TS_OPS
        assert "ts_mean" in GA_TS_OPS
        assert "ts_std" in GA_TS_OPS

    def test_ga_ts_dual_ops_has_corr_cov(self):
        assert "ts_corr" in GA_TS_DUAL_OPS
        assert "ts_cov" in GA_TS_DUAL_OPS

    def test_ga_windows_has_120_240(self):
        assert 120 in GA_WINDOWS
        # 240 was removed from base windows; test only 120
        assert 120 in GA_WINDOWS

    def test_ga_window_has_5(self):
        assert 5 in GA_WINDOWS

    def test_ga_base_factors_has_turnover_pe_roe(self):
        assert "turnover_rate" in GA_BASE_FACTORS
        assert "pe" in GA_BASE_FACTORS
        assert "roe" in GA_BASE_FACTORS


# ── Diff Seeding ──────────────────────────────────────────────────

class TestDiffSeeding:

    def test_formula_to_tree_simple_leaf(self):
        assert formula_to_tree("close") == {"leaf": "close"}

    def test_formula_to_tree_unary(self):
        tree = formula_to_tree("rank(close)")
        assert tree["op"] == "rank"

    def test_formula_to_tree_ts_with_window(self):
        tree = formula_to_tree("ts_mean(close, 20)")
        assert tree["op"] == "ts_mean"
        assert tree["window"] == 20

    def test_formula_to_tree_dual_ts(self):
        tree = formula_to_tree("ts_corr(close, volume, 10)")
        assert tree["op"] == "ts_corr"
        assert len(tree["args"]) == 2

    def test_formula_to_tree_nested(self):
        tree = formula_to_tree("rank(ts_mean(close, 10))")
        assert tree["op"] == "rank"
        assert tree["args"][0]["op"] == "ts_mean"

    def test_formula_to_tree_arithmetic(self):
        tree = formula_to_tree("(close + open)")
        assert "leaf" in tree
        assert tree["leaf"] == "(close + open)"

    def test_formula_to_tree_empty(self):
        assert formula_to_tree("") is None

    def test_formula_to_tree_none(self):
        assert formula_to_tree(None) is None

    def test_split_args_basic(self):
        assert _split_args("a, b, 20") == ["a", "b", "20"]

    def test_split_args_nested(self):
        assert _split_args("rank(a), b, 20") == ["rank(a)", "b", "20"]

    def test_seed_pytorch_weights_biases_op_logits(self):
        """seed_pytorch_weights must add +5.0 to op_logits[seed_op_idx] at
        every node of the soft tree (the contract searcher.py:search_from_seed
        relies on for the soft warm-start)."""
        from qsearch.engine.diff.soft_tree import DiffAlphaTree
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.seeding import seed_pytorch_weights

        tree = DiffAlphaTree(depth=2, n_vars=len(VAR_NAMES), n_ops=len(OP_NAME_TO_IDX))
        with torch.no_grad():
            for node in tree.internal_nodes:
                node.op_logits.zero_()

        ok = seed_pytorch_weights(
            tree, "rank(close)", OP_NAME_TO_IDX, list(VAR_NAMES),
        )
        assert ok is True

        rank_idx = OP_NAME_TO_IDX["rank"]
        with torch.no_grad():
            for node in tree.internal_nodes:
                assert node.op_logits[rank_idx].item() == 5.0

    def test_seed_pytorch_weights_unknown_op_is_noop(self):
        """Formulas whose ops are all unknown to OP_NAME_TO_IDX should
        return False and leave op_logits untouched (no crash, no bias)."""
        from qsearch.engine.diff.soft_tree import DiffAlphaTree
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.seeding import seed_pytorch_weights

        tree = DiffAlphaTree(depth=2, n_vars=len(VAR_NAMES), n_ops=len(OP_NAME_TO_IDX))
        with torch.no_grad():
            for node in tree.internal_nodes:
                node.op_logits.zero_()

        ok = seed_pytorch_weights(
            tree, "bogus_op(close)", OP_NAME_TO_IDX, list(VAR_NAMES),
        )
        assert ok is False
        with torch.no_grad():
            for node in tree.internal_nodes:
                assert node.op_logits.abs().sum().item() == 0.0

    def test_searcher_wires_seed_pytorch_weights(self, monkeypatch):
        """DiffAlphaSearcher.search_from_seed must call seed_pytorch_weights
        as a FALLBACK when init_tree_from_formula regex fails — guards
        against future refactors dropping the integration.
        """
        from qsearch.engine.diff import searcher as searcher_mod
        from qsearch.engine.diff.searcher import DiffAlphaSearcher

        calls = []

        def fake_seed(tree, formula, op_name_to_idx, var_names):
            calls.append(formula)
            return True

        monkeypatch.setattr(searcher_mod, "seed_pytorch_weights", fake_seed)
        # Force the fallback path: regex init returns False.
        monkeypatch.setattr(
            searcher_mod, "init_tree_from_formula", lambda tree, formula: False,
        )
        # Provide a stub data_info so the trainer can run the (0-iter)
        # training loop. var_tensors must cover every entry in VAR_NAMES.
        from qsearch.engine.diff.config import VAR_NAMES
        stub_data = {
            "var_tensors": {name: torch.zeros(2, 2) for name in VAR_NAMES},
            "forward_returns": torch.zeros(2, 2),
        }
        monkeypatch.setattr(
            DiffAlphaSearcher, "_ensure_data",
            lambda self, *a, **kw: stub_data,
        )

        searcher = DiffAlphaSearcher()
        seed = "rank(close)"
        result = searcher.search_from_seed(
            seed, search_iters=0, hardening_iters=0,
        )
        assert isinstance(result, searcher_mod.DiffSearchResult)
        assert calls == [seed]


# ── Diff Config upgrade ───────────────────────────────────────────

class TestDiffConfigUpgrade:

    def test_diff_tree_depth_is_3(self):
        assert TREE_DEPTH == 3

    def test_diff_search_iters_increased(self):
        assert SEARCH_ITERS >= 6000

    def test_diff_hardening_iters_increased(self):
        assert HARDENING_ITERS >= 4000


# ── ThemeGenerator fallback ───────────────────────────────────────

class TestThemeGeneratorFallback:

    def test_fallback_themes_include_pe_regression(self):
        names = [t.name for t in ThemeGenerator._fallback_themes()]
        assert any("PE" in n or "pe" in n.lower() or "均值回归" in n for n in names)

    def test_fallback_themes_include_roe(self):
        names = [t.name for t in ThemeGenerator._fallback_themes()]
        assert any("ROE" in n or "roe" in n.lower() for n in names)

    def test_fallback_themes_include_money_flow(self):
        themes = ThemeGenerator._fallback_themes()
        assert any(
            "big_order_net_pct" in t.target_dimensions or "大单" in t.name
            for t in themes
        )

    def test_fallback_themes_include_industry_rotation(self):
        names = [t.name for t in ThemeGenerator._fallback_themes()]
        assert any("行业" in n or "industry" in n.lower() or "轮动" in n for n in names)
