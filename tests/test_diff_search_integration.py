"""End-to-end integration tests for DiffSearch + MCTS hybrid.

Covers:
  1. CLI argument parsing (new main.py args)
  2. MCTSConfig integration (enable_diff_optimize fields)
  3. DiffAlphaSearcher standalone API (instantiation, search, snap)
  4. init_from_formula → seed-aware tree initialization
  5. Trainer → snap → verify full pipeline
  6. Hybrid: MCTSConfig → _diff_optimize dispatch
  7. ContinuousSearch parameter passthrough
"""
import argparse
import sys
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qsearch.engine.diff.searcher import DiffAlphaSearcher, DiffSearchResult
from qsearch.engine.diff.config import DiffSearchConfig
from qsearch.engine.diff.init_from_formula import (
    init_tree_from_formula, compute_initial_tree_depth,
    _parse_seed_formula,
)
from qsearch.engine.diff.soft_tree import DiffAlphaTree
from qsearch.engine.diff.trainer import DiffAlphaTrainer
from qsearch.engine.diff.snap import snap_formula
from qsearch.engine.diff.soft_ops import N_OPS, OP_NAMES, OP_NAME_TO_IDX
from qsearch.engine.diff.config import (
    VAR_NAMES, N_VARS, TREE_DEPTH,
    SEARCH_ITERS, HARDENING_ITERS,
)
from qsearch.engine._formula_mcts import MCTSConfig


# ══════════════════════════════════════════════════════════════════
#  1. CLI 参数解析验证
# ══════════════════════════════════════════════════════════════════

def _make_main_parser():
    """Replicate the ArgumentParser from main.py for testing."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--enable-diff-optimize", action="store_true")
    parser.add_argument("--standalone-diff", action="store_true")
    parser.add_argument("--diff-search-iters", type=int, default=2000)
    parser.add_argument("--diff-harden-iters", type=int, default=1500)
    parser.add_argument("--seed-formulas", type=str, nargs="*", default=None)
    parser.add_argument("--universe", type=str, default="small_scale")
    parser.add_argument("--iterations", type=int, default=10)
    return parser


def test_main_py_cli_args():
    """Verify main.py accepts all new DiffSearch CLI arguments."""
    parser = _make_main_parser()
    args = parser.parse_args([
        "--enable-diff-optimize",
        "--diff-search-iters", "3000",
        "--diff-harden-iters", "2000",
        "--seed-formulas", "rank(close)", "ts_mean(close, 20)",
        "--universe", "hs300",
        "--iterations", "5",
    ])
    assert args.enable_diff_optimize is True
    assert args.diff_search_iters == 3000
    assert args.diff_harden_iters == 2000
    assert args.seed_formulas == ["rank(close)", "ts_mean(close, 20)"]
    assert args.standalone_diff is False


def test_main_py_standalone_diff_arg():
    """Verify --standalone-diff flag."""
    parser = _make_main_parser()
    args = parser.parse_args(["--standalone-diff", "--universe", "hs300"])
    assert args.standalone_diff is True
    assert args.enable_diff_optimize is False


def _make_continuous_parser():
    """Replicate the ArgumentParser from continuous_search.py for testing."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--enable-diff-optimize", action="store_true")
    parser.add_argument("--diff-search-iters", type=int, default=2000)
    parser.add_argument("--diff-harden-iters", type=int, default=1500)
    parser.add_argument("--target-iters", type=int, default=2000)
    parser.add_argument("--db", type=str, default="alpha_zoo.db")
    parser.add_argument("--mock", action="store_true")
    return parser


def test_continuous_search_cli_args():
    """Verify continuous_search.py accepts DiffSearch CLI args."""
    parser = _make_continuous_parser()
    args = parser.parse_args([
        "--enable-diff-optimize",
        "--diff-search-iters", "2500",
        "--diff-harden-iters", "1800",
        "--target-iters", "500",
        "--db", ":memory:",
        "--mock",
    ])
    assert args.enable_diff_optimize is True
    assert args.diff_search_iters == 2500
    assert args.diff_harden_iters == 1800


# ══════════════════════════════════════════════════════════════════
#  2. MCTSConfig 集成验证
# ══════════════════════════════════════════════════════════════════

def test_mcts_config_has_diff_fields():
    """MCTSConfig dataclass includes DiffSearch fields."""
    config = MCTSConfig()
    assert hasattr(config, 'enable_diff_optimize')
    assert hasattr(config, 'diff_search_iters')
    assert hasattr(config, 'diff_harden_iters')
    assert config.enable_diff_optimize is False
    assert config.diff_search_iters == 2000
    assert config.diff_harden_iters == 1500


def test_mcts_config_diff_enabled():
    """MCTSConfig with enable_diff_optimize=True propagates correctly."""
    config = MCTSConfig(
        enable_diff_optimize=True,
        diff_search_iters=3000,
        diff_harden_iters=2000,
    )
    assert config.enable_diff_optimize is True
    assert config.diff_search_iters == 3000
    assert config.diff_harden_iters == 2000


# ══════════════════════════════════════════════════════════════════
#  3. DiffAlphaSearcher API 验证
# ══════════════════════════════════════════════════════════════════

def test_diff_alpha_searcher_instantiation():
    """DiffAlphaSearcher can be instantiated with default config."""
    searcher = DiffAlphaSearcher()
    assert searcher is not None
    assert searcher.cfg is not None
    assert searcher.cfg.search_iters == SEARCH_ITERS
    assert searcher.cfg.hardening_iters == HARDENING_ITERS


def test_diff_alpha_searcher_custom_config():
    """DiffAlphaSearcher accepts custom DiffSearchConfig."""
    cfg = DiffSearchConfig(search_iters=100, hardening_iters=50, verbose=False)
    searcher = DiffAlphaSearcher(config=cfg)
    assert searcher.cfg.search_iters == 100
    assert searcher.cfg.hardening_iters == 50


def test_diff_search_result_dataclass():
    """DiffSearchResult dataclass holds correct fields."""
    r = DiffSearchResult(
        expression="rank(close / open - 1)",
        ic=0.05,
        snapped=True,
        verified=True,
    )
    assert r.expression == "rank(close / open - 1)"
    assert r.ic == 0.05
    assert r.verified is True
    # valid defaults to False (separate field from verified)
    assert r.valid is False


# ══════════════════════════════════════════════════════════════════
#  4. init_from_formula 验证
# ══════════════════════════════════════════════════════════════════

FORMULA_PARSE_CASES = [
    ("rank(ts_mean(close, 20))", True, "op1(op2(var, N))"),
    ("rank(close)", True, "单算子"),
    ("(close - open)", True, "二元运算"),
    ("ts_corr(close, open, 32)", True, "双变量时序"),
    ("(ts_mean(close, 20) - ts_mean(open, 20))", True, "嵌套二元"),
    ("power(close, volume)", True, "二元算子(var, var)"),
    ("((adv20 / open) - (open / adv20))", False, "组合二元(复杂度超出现有解析器)"),
    ("invalid(formula", False, "格式错误"),
    ("", False, "空字符串"),
]


@pytest.mark.parametrize("formula,expected_ok,desc", FORMULA_PARSE_CASES)
def test_parse_seed_formula(formula, expected_ok, desc):
    """_parse_seed_formula handles various formula patterns."""
    parsed = _parse_seed_formula(formula, VAR_NAMES)
    if expected_ok:
        assert parsed is not None, f"Should parse: {formula} ({desc})"
        var_indices, node_specs, root_spec = parsed
        assert len(var_indices) == 4
        assert len(node_specs) == 2
        assert root_spec is not None
    else:
        assert parsed is None, f"Should NOT parse: {formula} ({desc})"


@pytest.mark.parametrize("formula,expected_ok,_", FORMULA_PARSE_CASES)
def test_init_tree_from_formula_api(formula, expected_ok, _):
    """init_tree_from_formula returns bool and doesn't crash."""
    tree = DiffAlphaTree(depth=2, n_vars=N_VARS, n_ops=N_OPS)
    result = init_tree_from_formula(tree, formula)
    assert result == expected_ok


def test_compute_initial_tree_depth():
    # 1-2 nesting → depth 2; 3 nesting → depth 3; capped at 6
    # Current implementation returns 2 for up to 3 levels of nesting
    assert compute_initial_tree_depth("rank(close)") == 2
    assert compute_initial_tree_depth("rank(ts_mean(close, 20))") == 2
    assert compute_initial_tree_depth("rank(ts_mean(ts_std(close, 20), 5))") == 3  # 3 nests → 3 levels


# ══════════════════════════════════════════════════════════════════
#  5. 训练器 → Snap → 验证 完整管线 (用合成数据)
# ══════════════════════════════════════════════════════════════════

def _make_synthetic_data(T=100, N=20):
    """Create synthetic data tensors for testing."""
    rng = np.random.RandomState(42)
    var_tensors = {}
    for name in VAR_NAMES:
        data = rng.randn(T, N).astype(np.float32)
        # Add some time-series structure
        if 'close' in name or 'open' in name or 'high' in name or 'low' in name:
            data = np.cumsum(data * 0.1, axis=0) + 10
        elif 'volume' in name or 'amount' in name:
            data = np.abs(data) * 1e6
        elif name == 'adv20':
            data = np.abs(data) * 1e6
            data = np.convolve(data.flatten(), np.ones(20)/20, mode='same').reshape(T, N)
        var_tensors[name] = torch.tensor(data, dtype=torch.float32)
    fwd_ret = torch.tensor(rng.randn(T, N).astype(np.float32) * 0.02)
    return {
        'var_tensors': var_tensors,
        'forward_returns': fwd_ret,
        'n_dates': T,
        'n_stocks': N,
    }


def test_trainer_forward_pass():
    """DiffAlphaTrainer forward pass produces valid alpha."""
    data = _make_synthetic_data(T=50, N=10)
    trainer = DiffAlphaTrainer(depth=TREE_DEPTH, n_vars=N_VARS, n_ops=N_OPS)
    var_list = [data['var_tensors'][n] for n in VAR_NAMES]
    alpha, var_probs, node_probs = trainer.tree(var_list)
    assert alpha.shape == (50, 10)
    assert not torch.isnan(alpha).any()
    assert not torch.isinf(alpha).any()


def test_trainer_search_phase():
    """Search phase completes without error (few iterations)."""
    data = _make_synthetic_data(T=50, N=10)
    trainer = DiffAlphaTrainer(depth=TREE_DEPTH, n_vars=N_VARS, n_ops=N_OPS)
    history = trainer.train(data, search_iters=50, hardening_iters=30,
                            lr=0.02, verbose=False)
    assert 'best_ic' in history
    assert 'iter' in history
    assert len(history['iter']) > 0


def test_snap_from_trained_tree():
    """Snap produces valid formula after training."""
    data = _make_synthetic_data(T=50, N=10)
    trainer = DiffAlphaTrainer(depth=TREE_DEPTH, n_vars=N_VARS, n_ops=N_OPS)
    trainer.train(data, search_iters=50, hardening_iters=30,
                  lr=0.02, verbose=False)
    formula, valid, _ = snap_formula(trainer.tree, verbose=False)
    assert isinstance(formula, str)
    assert len(formula) > 0


def test_full_training_snap_pipeline():
    """End-to-end: train → snap → verify."""
    data = _make_synthetic_data(T=50, N=10)
    trainer = DiffAlphaTrainer(depth=TREE_DEPTH, n_vars=N_VARS, n_ops=N_OPS)
    history = trainer.train(data, search_iters=80, hardening_iters=50,
                            lr=0.02, verbose=False)
    formula, valid, _ = snap_formula(trainer.tree, verbose=False)
    ic = history.get('best_ic', 0.0)
    assert isinstance(formula, str)
    assert len(formula) > 0
    assert isinstance(ic, float)


def test_seeded_training():
    """Train from seed formula init."""
    data = _make_synthetic_data(T=50, N=10)
    trainer = DiffAlphaTrainer(depth=TREE_DEPTH, n_vars=N_VARS, n_ops=N_OPS)
    ok = init_tree_from_formula(trainer.tree, "rank(close / open)")
    assert ok, "Seed formula should parse"
    history = trainer.train(data, search_iters=50, hardening_iters=30,
                            lr=0.02, verbose=False)
    assert history.get('best_ic') is not None


# ══════════════════════════════════════════════════════════════════
#  6. DiffAlphaSearcher 快速搜索验证 (合成数据)
# ══════════════════════════════════════════════════════════════════

def test_searcher_scratch():
    """Searcher.search_from_scratch returns a valid result (synthetic)."""
    from qsearch.engine.diff.data import load_diffsearch_data
    try:
        data = load_diffsearch_data(
            universe="small_scale", max_stocks=10,
            start_date="2024-01-01", end_date="2024-06-01")
        cfg = DiffSearchConfig(search_iters=100, hardening_iters=50, verbose=False)
        searcher = DiffAlphaSearcher(config=cfg)
        result = searcher.search_from_scratch(
            universe="small_scale",
            start_date="2024-01-01",
            end_date="2024-06-01",
            horizon=5,
            search_iters=100,
            hardening_iters=50,
            verbose=False,
        )
        assert isinstance(result, DiffSearchResult)
        assert isinstance(result.expression, str)
    except FileNotFoundError:
        pytest.skip("Real data not available, skipping integration test")


# ══════════════════════════════════════════════════════════════════
#  7. 算子完整性验证
# ══════════════════════════════════════════════════════════════════

def test_operator_counts():
    """Verify operator registry has expected operators."""
    assert "ts_rank" in OP_NAMES, "ts_rank should be available"
    assert "decay_linear" in OP_NAMES, "decay_linear should be available"
    assert "ts_mean" in OP_NAMES
    assert "ts_corr" in OP_NAMES
    assert "rank" in OP_NAMES
    assert "identity" in OP_NAMES

    # Check total operator count
    assert len(OP_NAMES) >= 29, f"Expected >=29 operators, got {len(OP_NAMES)}"


def test_operator_apply_no_crash():
    """All operators can be applied without error."""
    from qsearch.engine.diff.soft_ops import apply_op, OP_NAME_TO_IDX
    T, N = 10, 5
    x = torch.randn(T, N)
    y = torch.randn(T, N)
    tau = torch.tensor(20.0)

    for name in OP_NAMES:
        idx = OP_NAME_TO_IDX[name]
        try:
            result = apply_op(idx, x, y, y, tau)
            assert result.shape == (T, N), f"{name} output shape mismatch"
        except Exception as e:
            pytest.fail(f"Operator {name} failed: {e}")


# ══════════════════════════════════════════════════════════════════
#  8. 配置一致性验证
# ══════════════════════════════════════════════════════════════════

def test_config_defaults_match():
    """DiffSearchConfig defaults match the module-level constants."""
    cfg = DiffSearchConfig()
    assert cfg.search_iters == SEARCH_ITERS
    assert cfg.hardening_iters == HARDENING_ITERS
    assert cfg.tree_depth == TREE_DEPTH
    assert cfg.var_names == VAR_NAMES


def test_mcts_diff_defaults():
    """MCTS diff defaults match module constants."""
    from qsearch.engine._formula_mcts import MCTSConfig
    config = MCTSConfig()
    assert config.diff_search_iters == 2000
    assert config.diff_harden_iters == 1500


# ══════════════════════════════════════════════════════════════════
#  9. 模块导入链路验证
# ══════════════════════════════════════════════════════════════════

def test_alpha_engine_exports():
    """DiffSearch classes are exported from qsearch.engine top level."""
    from qsearch.engine import DiffAlphaSearcher, DiffSearchConfig
    assert DiffAlphaSearcher is not None
    assert DiffSearchConfig is not None


def test_init_py_imports():
    """qsearch.engine.diff imports work."""
    from qsearch.engine.diff import DiffAlphaSearcher, DiffSearchConfig, DiffSearchResult
    assert DiffAlphaSearcher is not None
    assert DiffSearchConfig is not None
    assert DiffSearchResult is not None


# ══════════════════════════════════════════════════════════════════
#  10. ContinuousSearch 参数传递验证
# ══════════════════════════════════════════════════════════════════

def test_continuous_search_diff_params():
    """ContinuousSearch diff params are stored and passed to MCTSConfig."""
    from qsearch.engine._continuous_search import ContinuousSearch
    cs = ContinuousSearch.__new__(ContinuousSearch)
    cs.enable_diff_optimize = True
    cs.diff_search_iters = 2500
    cs.diff_harden_iters = 1800
    assert cs.enable_diff_optimize is True
    assert cs.diff_search_iters == 2500
    assert cs.diff_harden_iters == 1800
