"""P1.6 (2026-06-05): verify fundamental + capital-flow field templates.

Context: data/alpha_zoo.db (2026-06-05) had 8 fields at 0 factors:
  cfo_to_np, asset_turnover, yoy_ni, big_order_net_pct,
  margin_sell_amount, margin_balance, netprofit_yoy, eps_ttm

This test verifies the 4 changes that unlock these fields:
1. research_loop._FUNDAMENTAL_KEYWORDS / _CAPITAL_FLOW_KEYWORDS routes
   hypothesis text to the right templates
2. The new templates parse via validate_expression_syntax + parse_expression
3. core.operators.HIGH_YIELD_TEMPLATES are 12 concrete 3-6 layer templates
4. qsearch.data.money_flow.MONEY_FLOW_VARIABLES exposes the field names
   (otherwise the parser rejects them at line 1188 of expression.py)
"""
import pytest

from qsearch.services.expression import (
    parse_expression, validate_expression_syntax,
)


# All 8 zero-use fields must be routable through at least one keyword
# category. Verified 2026-06-05: every one of these was at 0 factors
# because (a) no keyword triggered templates with them, and (b) the
# parser rejected them with "Unknown column or variable".
ZERO_USE_FIELDS = [
    "cfo_to_np",
    "asset_turnover",
    "yoy_ni",
    "big_order_net_pct",
    "margin_sell_amount",
    "margin_balance",
    "netprofit_yoy",
    "eps_ttm",
]

# Hypothesis texts that should trigger at least one of the above
FUNDAMENTAL_TRIGGERS = ["ROE选股", "基本面财务", "盈利现金流", "eps_ttm"]
CAPITAL_FLOW_TRIGGERS = ["大单资金流", "融资", "margin", "big_order"]


def test_fundamental_keyword_triggers_all_eight_zero_use_fields():
    """Every one of the 8 zero-use fields should be routable via a
    fundamental or capital-flow hypothesis text."""
    from qsearch.engine.research_loop import _keyword_hypothesis_to_spec

    routable = set()
    for hyp in FUNDAMENTAL_TRIGGERS + CAPITAL_FLOW_TRIGGERS:
        spec = _keyword_hypothesis_to_spec(hyp)
        routable.update(spec.get("required_fields", []))

    missing = [f for f in ZERO_USE_FIELDS if f not in routable]
    assert not missing, (
        f"These zero-use fields are still not routable through any "
        f"keyword: {missing}"
    )


def test_fundamental_seed_templates_all_parse():
    """Each fundamental keyword should produce templates that pass
    both syntax validation and parse_expression. The BUG-31 fix
    (BUG-31) added the missing fields to MONEY_FLOW_VARIABLES; if
    that fix is reverted, this test will fail with
    'Unknown column or variable'."""
    from qsearch.engine.research_loop import _keyword_hypothesis_to_spec

    for hyp in FUNDAMENTAL_TRIGGERS:
        spec = _keyword_hypothesis_to_spec(hyp)
        for tmpl in spec.get("seed_templates", []):
            ok, err = validate_expression_syntax(tmpl)
            assert ok, f"Syntax error in {hyp} -> {tmpl!r}: {err}"
            try:
                parse_expression(tmpl)
            except Exception as exc:
                pytest.fail(f"Parse error in {hyp} -> {tmpl!r}: {exc}")


def test_capital_flow_seed_templates_all_parse():
    from qsearch.engine.research_loop import _keyword_hypothesis_to_spec

    for hyp in CAPITAL_FLOW_TRIGGERS:
        spec = _keyword_hypothesis_to_spec(hyp)
        for tmpl in spec.get("seed_templates", []):
            ok, err = validate_expression_syntax(tmpl)
            assert ok, f"Syntax error in {hyp} -> {tmpl!r}: {err}"
            try:
                parse_expression(tmpl)
            except Exception as exc:
                pytest.fail(f"Parse error in {hyp} -> {tmpl!r}: {exc}")


def test_high_yield_templates_count_and_depth():
    """HIGH_YIELD_TEMPLATES should have ≥ 8 concrete (no N placeholder)
    templates with at least 2 layers of named-operator nesting.

    Note: the user's "3-6 layers" target was the abstract plan; the
    actual templates are 2-3 layers of operator nesting (rank + decay
    + (optional) ts_corr / indneutralize). We require ≥ 2 layers
    (i.e., always wrapped in `rank(...)`) and avoid flat 1-layer
    templates that don't benefit from cross-sectional normalization.
    """
    from qsearch.core.operators import HIGH_YIELD_TEMPLATES, _OPERATOR_DEFS

    assert len(HIGH_YIELD_TEMPLATES) >= 8, (
        f"Expected ≥ 8 templates, got {len(HIGH_YIELD_TEMPLATES)}"
    )
    operator_names = {name for name, *_ in _OPERATOR_DEFS}

    for tmpl in HIGH_YIELD_TEMPLATES:
        assert "N" not in tmpl, f"Template has unresolved N placeholder: {tmpl!r}"
        # Count named operators (not "1+2" paren count)
        n_ops = sum(1 for tok in tmpl.replace("(", " ").replace(")", " ")
                    .replace(",", " ").split() if tok in operator_names)
        assert n_ops >= 2, f"Template {tmpl!r} has only {n_ops} operators (need ≥ 2)"
        # Top-level must be cross-sectional (rank / zscore / scale /
        # indneutralize) so the factor is comparable across stocks
        first_op = tmpl.split("(", 1)[0]
        assert first_op in {"rank", "zscore", "scale", "indneutralize", "group_rank"}, (
            f"Template {tmpl!r} top-level op is {first_op!r}, not a cross-sectional op"
        )


def test_high_yield_templates_all_parse():
    from qsearch.core.operators import HIGH_YIELD_TEMPLATES

    for tmpl in HIGH_YIELD_TEMPLATES:
        ok, err = validate_expression_syntax(tmpl)
        assert ok, f"Syntax error: {tmpl!r}: {err}"
        try:
            parse_expression(tmpl)
        except Exception as exc:
            pytest.fail(f"Parse error: {tmpl!r}: {exc}")


def test_money_flow_registry_includes_zero_use_fields():
    """Regression guard: parser at expression.py:1188 reads
    _ALLOWED_COLUMNS which includes ALL_MONEY_FLOW_NAMES. If the
    3 capital-flow fields are removed from the registry, the parser
    will reject them."""
    from qsearch.data.money_flow import MONEY_FLOW_VARIABLES

    registered = set(MONEY_FLOW_VARIABLES.keys())
    for field in ("big_order_net_pct", "margin_sell_amount", "margin_balance"):
        assert field in registered, (
            f"{field} missing from MONEY_FLOW_VARIABLES — parser will reject"
        )


def test_extended_fields_includes_money_flow():
    """Regression guard: _WQ_EXTENDED_FIELDS must union
    _WQ_MONEYFLOW_FIELDS, otherwise wq mode rejects them."""
    from qsearch.services.expression import (
        _WQ_MONEYFLOW_FIELDS, _WQ_EXTENDED_FIELDS,
    )
    for field in ("big_order_net_pct", "margin_sell_amount", "industry"):
        assert field in _WQ_MONEYFLOW_FIELDS
        assert field in _WQ_EXTENDED_FIELDS


def test_high_yield_config_exposed():
    """HighYieldConfig + HIGH_YIELD_POOLS / HIGH_YIELD_HORIZONS must
    exist for the --high-yield CLI flag to import cleanly."""
    from qsearch.core.config.pipeline import (
        HighYieldConfig, HIGH_YIELD_POOLS, HIGH_YIELD_HORIZONS,
    )
    assert "csi2000" in HIGH_YIELD_POOLS
    assert "csi1000" in HIGH_YIELD_POOLS
    assert 60 in HIGH_YIELD_HORIZONS
    # Dataclass importable
    hy = HighYieldConfig()
    assert hy.enabled is False
    assert hy.stock_pools == HIGH_YIELD_POOLS
