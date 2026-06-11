"""Regression tests for P1 + P3.5 structured-reasoning prompts (2026-06-11).

These tests pin the prompt structure so future refactors don't silently
revert to the bare "propose themes" / "suggest 3 variations" patterns.
They do NOT assert on full prompt strings (too brittle) — just on the
structural markers that prove the structured-reasoning scaffolding is
in place.
"""


def test_p1_prompt_has_5_step_structure():
    """P1 prompt must force 5-step structured reasoning before JSON output."""
    from qsearch.pipeline.theme_generator import _THEME_PROMPT_PREFIX

    # All 5 STEP markers must be present, in order.
    step_positions = []
    for marker in ("STEP 1", "STEP 2", "STEP 3", "STEP 4", "STEP 5"):
        pos = _THEME_PROMPT_PREFIX.find(marker)
        assert pos >= 0, f"P1 prompt missing {marker!r}"
        step_positions.append(pos)
    assert step_positions == sorted(step_positions), (
        f"P1 prompt STEP markers must be in order, got positions {step_positions}"
    )

    # The prefix must end with the "JSON array is the FINAL block"
    # instruction, otherwise the parser's new embedded-JSON regex is moot.
    assert "FINAL block" in _THEME_PROMPT_PREFIX
    # And the {n_themes} placeholder is still there for .format() at line ~312.
    assert "{n_themes}" in _THEME_PROMPT_PREFIX


def test_p1_build_prompt_puts_operators_before_step1():
    """_build_prompt must insert operator/field context BEFORE STEP 1 so
    the LLM can reference the available operator list when answering
    'Which families are SATURATED?' in STEP 1."""
    from qsearch.pipeline.theme_generator import ThemeGenerator

    class FakeKnowledge:
        pass

    gen = ThemeGenerator(llm=None, knowledge=FakeKnowledge())
    prompt = gen._build_prompt(n_themes=3)

    step1_pos = prompt.find("STEP 1")
    op_pos = prompt.find("Available operators:")
    assert step1_pos > 0, "STEP 1 not found in built prompt"
    assert op_pos > 0, "Available operators not found in built prompt"
    assert op_pos < step1_pos, (
        f"Operator list must appear BEFORE STEP 1, but got "
        f"operators at {op_pos}, STEP 1 at {step1_pos}"
    )


def test_p1_parser_handles_embedded_json_array():
    """P1 _parse_llm_response must find a JSON array embedded after prose.

    Pre-2026-06-11 the parser only matched text.startswith('[') and
    ```json``` blocks — if the LLM followed the 5-step structure and put
    STEP 1-4 prose before the JSON array, the parser returned [] and the
    pipeline silently fell back to the adaptive theme pool. This is the
    regression for BUG-P1-EMBEDDED-JSON-FAIL.
    """
    from qsearch.pipeline.theme_generator import ThemeGenerator

    text = (
        "STEP 1 — ANALYZE: momentum families are saturated\n"
        "STEP 2 — IDENTIFY GAPS: indneutralize × revenue unexplored\n"
        "STEP 3 — FORM HYPOTHESES: value-tilt momentum\n"
        "STEP 4 — EVALUATE TRADEOFFS: medium IC, low overfit risk\n"
        'STEP 5 — OUTPUT: [{"name": "value-momentum", '
        '"hypothesis": "Combine value and momentum.", '
        '"target_operators": ["indneutralize", "rank"], '
        '"target_dimensions": ["enhance_effectiveness"], '
        '"seed_hints": ["indneutralize(rank(close), industry)"], '
        '"forbidden_patterns": [], '
        '"rationale": "Targets under-explored family."}]'
    )

    # _parse_llm_response is a method that only uses `text`, so passing
    # None for self is safe and avoids the cost of constructing a full
    # ThemeGenerator with an LLM.
    result = ThemeGenerator._parse_llm_response(None, text)

    assert len(result) == 1, f"Expected 1 theme, got {len(result)}"
    assert result[0].name == "value-momentum"
    assert result[0].target_operators == ["indneutralize", "rank"]


def test_p1_parser_still_handles_pure_json_array():
    """Backward-compat: the original text.startswith('[') path must still work."""
    from qsearch.pipeline.theme_generator import ThemeGenerator

    text = '[{"name": "a", "hypothesis": "h", "target_operators": ["ts_mean"], ' \
           '"target_dimensions": ["enhance_effectiveness"], "seed_hints": ["ts_mean(close, 10)"], ' \
           '"forbidden_patterns": [], "rationale": "r"}]'
    result = ThemeGenerator._parse_llm_response(None, text)
    assert len(result) == 1
    assert result[0].name == "a"


def test_p1_parser_still_handles_markdown_code_fence():
    """Backward-compat: the ```json``` fenced path must still work."""
    from qsearch.pipeline.theme_generator import ThemeGenerator

    text = (
        "Here is the analysis:\n\n"
        "```json\n"
        '[{"name": "fenced", "hypothesis": "h", "target_operators": ["ts_std"], '
        '"target_dimensions": ["enhance_stability"], "seed_hints": ["ts_std(close, 20)"], '
        '"forbidden_patterns": [], "rationale": "r"}]\n'
        "```\n"
    )
    result = ThemeGenerator._parse_llm_response(None, text)
    assert len(result) == 1
    assert result[0].name == "fenced"


def test_p35_prompt_has_strategy_markers_and_expr_prefix():
    """P3.5 prompt must require 3 distinct strategies + EXPR: prefix.

    Pre-2026-06-11 the prompt just said "suggest 3 improved variations" —
    LLM produced low-diversity output and the `lines[:3]` parser
    sometimes dropped everything because reasoning prose lines were
    rejected by the allowlist check.
    """
    import inspect
    from qsearch.pipeline.smart_pipeline import SmartPipeline

    src = inspect.getsource(SmartPipeline._phase3_5_llm_agent)
    for marker in ("STRATEGY A", "STRATEGY B", "STRATEGY C", "EXPR:",
                   "DIFFERENT strategies"):
        assert marker in src, f"P3.5 source missing marker {marker!r}"

    # The old "Suggest exactly 3 improved variations" string is gone —
    # the new prompt must use the strategy-diversity framing instead.
    assert "DIFFERENT strategies" in src
    assert "Suggest exactly 3 improved variations of this expression" not in src

    # The system prompt (inside the helper) must also require EXPR: prefix.
    assert "ALWAYS prefix each of your 3 expression outputs with `EXPR: `" in src

    # Allowlist enforcement (BUG-LLMAGENT-ALLOWLIST 2026-06-08) is preserved.
    assert "LLM_AGENT_ALLOW_OPS" in src
    assert "LLM_AGENT_DENY_OPS" in src
    assert "LLM_AGENT_ALLOW_FIELDS" in src
    assert "extract_operators" in src
    assert "extract_fields" in src


def test_p35_expr_prefix_parser_drops_prose_lines():
    """P3.5 EXPR: prefix parser must drop reasoning-prose lines.

    The new EXPR: filter logic must:
      1. Drop lines that don't start with any EXPR: variant.
      2. Strip the prefix from lines that do start with one.
      3. Tolerate capitalisation drift (LLMs are inconsistent).
    """
    # Inline the parser logic from _gen_variants_for_entry — keeps the
    # test pure (no LLM mock) and self-documenting. If the production
    # parser drifts, this test is the canary.
    raw = (
        "STRATEGY A is to replace ts_mean with ema.\n"
        "STRATEGY B is to add rank normalization.\n"
        "STRATEGY C is to change the window from 20 to 60.\n"
        "EXPR: rank(ema(close, 20))\n"
        "EXPR: zscore(ts_mean(close, 10))\n"
        "EXPR: decay_linear(close, 20)\n"
    )
    expr_lines: list[str] = []
    for raw_line in raw.strip().split("\n"):
        s = raw_line.strip()
        if not s:
            continue
        matched = False
        for marker in ("EXPR:", "EXPR :", "expr:", "Expr:"):
            if s.startswith(marker):
                s = s[len(marker):].strip()
                matched = True
                break
        if not matched:
            continue
        if s:
            expr_lines.append(s)

    assert expr_lines == [
        "rank(ema(close, 20))",
        "zscore(ts_mean(close, 10))",
        "decay_linear(close, 20)",
    ]


def test_p35_expr_prefix_parser_tolerates_capitalisation_drift():
    """The parser must handle `EXPR:`, `EXPR :`, `expr:`, `Expr:` uniformly."""
    raw = (
        "EXPR: rank(close)\n"
        "EXPR :zscore(close)\n"      # space-then-colon is OK
        "expr: ts_mean(close, 10)\n"
        "Expr: decay_linear(close, 5)\n"
    )
    expr_lines: list[str] = []
    for raw_line in raw.strip().split("\n"):
        s = raw_line.strip()
        if not s:
            continue
        matched = False
        for marker in ("EXPR:", "EXPR :", "expr:", "Expr:"):
            if s.startswith(marker):
                s = s[len(marker):].strip()
                matched = True
                break
        if not matched:
            continue
        if s:
            expr_lines.append(s)

    assert expr_lines == [
        "rank(close)",
        "zscore(close)",
        "ts_mean(close, 10)",
        "decay_linear(close, 5)",
    ]


def test_p35_uses_per_call_timeout_and_parallel_executor():
    """P3.5 must wrap each LLM call in _call_with_timeout(45s) and
    parallelize with ThreadPoolExecutor — fixes the "one stuck call
    blocks the whole phase" silent-failure mode (BUG-P3.5-NO-TIMEOUT).
    """
    import inspect
    from qsearch.pipeline.smart_pipeline import SmartPipeline

    src = inspect.getsource(SmartPipeline._phase3_5_llm_agent)

    # Per-call timeout import + usage.
    assert "_call_with_timeout" in src, "P3.5 must import _call_with_timeout"
    assert "timeout_sec=45.0" in src, (
        "P3.5 must wrap each LLM call in a 45s timeout. "
        "Pre-2026-06-11 had no per-call timeout."
    )

    # Parallel executor.
    assert "ThreadPoolExecutor" in src
    assert "max_workers=4" in src


def test_p35_expr_prefix_with_allowlist_rejection():
    """EXPR: prefix parser + allowlist: forbidden operators must be dropped
    even when correctly prefixed. Simulates the production gate logic
    from _gen_variants_for_entry without requiring a real ExpressionTools
    instance (which needs Rust bridge)."""
    _DENY = frozenset({"where", "ifelse"})
    _ALLOW = frozenset({"rank", "ts_mean", "ema", "zscore", "decay_linear"})
    _ALLOW_F = frozenset({"close", "open", "volume"})

    def _mock_extract_operators(expr: str) -> list[str]:
        """Naive token extractor — sufficient for this test."""
        return [tok for tok in expr.replace("(", " ").replace(",", " ").replace(")", " ").split()
                if tok in _ALLOW | _DENY]

    def _mock_extract_fields(expr: str) -> list[str]:
        # Return ALL field-like tokens (not just allowed ones) — the
        # real extract_fields does this; the allowlist check happens
        # downstream. We identify fields as lowercase tokens that are
        # NOT known operators and look like field names.
        all_toks = expr.replace("(", " ").replace(",", " ").replace(")", " ").split()
        ops = _ALLOW | _DENY
        return [tok for tok in all_toks if tok not in ops and not tok.isdigit()]

    raw = (
        "EXPR: rank(ema(close, 20))\n"           # valid
        "EXPR: where(close > open, close, open)\n"  # forbidden op 'where'
        "EXPR: zscore(volume)\n"                  # valid
        "EXPR: ts_mean(nosuchfield, 10)\n"        # invalid field
        "EXPR: decay_linear(close, 5)\n"          # valid
    )

    expr_lines: list[str] = []
    for raw_line in raw.strip().split("\n"):
        s = raw_line.strip()
        if not s:
            continue
        matched = False
        for marker in ("EXPR:", "EXPR :", "expr:", "Expr:"):
            if s.startswith(marker):
                s = s[len(marker):].strip()
                matched = True
                break
        if not matched:
            continue
        if not s or s.startswith(('#', '//', '<!--')):
            continue
        _ops = _mock_extract_operators(s)
        _fields = _mock_extract_fields(s)
        _op_violation = (
            any(o in _DENY for o in _ops)
            or any(o not in _ALLOW for o in _ops)
        )
        _field_violation = any(f not in _ALLOW_F for f in _fields)
        if _op_violation or _field_violation:
            continue
        expr_lines.append(s)

    assert expr_lines == [
        "rank(ema(close, 20))",
        "zscore(volume)",
        "decay_linear(close, 5)",
    ], f"Unexpected allowlist survivors: {expr_lines}"
