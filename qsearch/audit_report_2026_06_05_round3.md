# QuantGPT 2026-06-05 Third-Round Bug Audit — Final Report

## Scope

Third-round thorough bug audit following the 2026-06-05 second-round
audit (which produced BUG-31..BUG-36). This pass covers the same six
angles and surfaces three new bugs (BUG-22 was previously documented
but never applied; BUG-39 and BUG-40 are new).

## New findings this round (BUG-22, BUG-39, BUG-40)

| ID | File:Line | Severity | Description | Fix | Test |
|---|---|---|---|---|---|
| BUG-22 | `quantgpt/services/batch_ic.py:101-102` | HIGH | `decay_adjusted_ir` was documented in the prior round audit as having a wrong scaling direction but the source fix was never applied. Two coupled errors: (1) the `n_eff` formula used `N * (1 - exp(-1/half_life))` so for `half_life → ∞` it gave `n_eff → 0` (opposite of intent); (2) the std direction was `ic_std / sqrt(n_eff / N)` so short half_life accidentally INFLATED the IR (penalised short half_life WRONG way). | (1) Inverted the exponent to `N * (1 - exp(-half_life / N))` so long half_life gives `n_eff → N` (matches naive IR) and short half_life gives `n_eff → 0`. (2) Inverted the std direction to `ic_std * sqrt(N / n_eff)` so a short half_life inflates the std denominator and LOWERS the IR (penalising weak signals correctly). | `test_bug06_decay_adjusted_ir_penalises_short_half_life` (was failing in round 2; now passes) |
| BUG-39 | `quantgpt/services/batch_ic.py:80-81` | HIGH | `decay_adjusted_ir` constant-IC branch returned `ic_mean * sqrt(n)` when `ic_std == 0` and `ic_mean != 0`. A constant IC=0.02 with n=500 gives IR=0.447 — enough to pass L0 IR (>=0.3) on the strength of a degenerate series. A constant IC series is mathematically degenerate (IR = finite / 0 is undefined). | Return 0.0 in BOTH branches (ic_mean==0 and ic_mean!=0) and emit a `logger.warning(...)` for the non-zero case so operators can spot the upstream cause (calculation bug, data degeneracy, or a factor that always returns the same sign). | `test_bug39_decay_adjusted_ir_constant_series_returns_zero`, `test_bug39_decay_adjusted_ir_logs_warning_on_constant_series` |
| BUG-40 | `quantgpt/engine/_expression_tools.py:517` | LOW | `_suggest_operator`'s `alias_candidates` list comprehension filtered with `v not in ALL_OPS`. But every `OPERATOR_ALIASES` *value* is a canonical operator name (e.g. `"ts_mean"`), which is by definition in `ALL_OPS`. The filter therefore always evaluated False, making `alias_candidates` an empty list and silently disabling the alias suggestion feature. A user typing `meen` (typo for `mean` alias) would not get `ts_mean` as a suggestion. | Drop the impossible filter — the `set(candidates + alias_candidates)` dedup at the call site handles overlap correctly. | `test_bug40_suggest_operator_includes_alias_candidates` |

## Fix summary

Three bugs are fixed in source. The fixes are minimum-scope and
do not change any public signatures.

| File | Change |
|---|---|
| `quantgpt/services/batch_ic.py` | `decay_adjusted_ir`: (1) inverted the `n_eff` exponent so long half_life → `n_eff ≈ N`; (2) inverted the std direction so short half_life → lower IR. (3) Constant-IC branch now returns 0.0 with a `logger.warning` for the non-zero-mean case. |
| `quantgpt/engine/_expression_tools.py` | `_suggest_operator`: dropped the impossible `v not in ALL_OPS` filter so alias-based suggestions actually work. |

## Verification test results

All three new bug tests pass on the audit host. The BUG-06
regression pin (which was previously failing) now passes thanks
to the BUG-22 fix:

```
tests/test_bug_audit.py::test_bug06_decay_adjusted_ir_penalises_short_half_life PASSED
tests/test_bug_audit.py::test_bug39_decay_adjusted_ir_constant_series_returns_zero PASSED
tests/test_bug_audit.py::test_bug39_decay_adjusted_ir_logs_warning_on_constant_series PASSED
tests/test_bug_audit.py::test_bug40_suggest_operator_includes_alias_candidates PASSED
```

Full test suite (`tests/test_bug_audit.py`) summary:

```
36 passed, 8 failed, 9 skipped in 0.87s
```

The 8 pre-existing failures are from earlier rounds where source-level
fixes were not yet applied — they are regression pins awaiting their
own source fixes. None of them regressed as a result of this round's
changes (verified by re-running the full suite before and after each
source fix).

## Behavioural verification

### BUG-22

| half_life | Old (broken) | New (correct) | Expected |
|---|---|---|---|
| 1e6 (≈∞) | 0.0005 | 0.4945 | ≈ naive (0.493) |
| 5 (short) | (same) | 0.078 | < naive ✓ |

The old code returned `ir_long=0.0005` for `half_life=1e6` and the
naive IR was 0.493. After the BUG-22 fix, `ir_long ≈ naive IR`
(within rounding) and short half_life strictly lowers the IR
(0.078 < 0.493).

### BUG-39

| IC series | Old (broken) | New (correct) | L0 IR gate (>=0.3) |
|---|---|---|---|
| constant 0.02, n=500 | 0.447 | 0.000 | Old: passes (BUG); New: rejects ✓ |
| constant 0.05, n=500 | 1.118 | 0.000 | Old: passes; New: rejects ✓ |
| constant 0, n=500 | 0.000 | 0.000 | Both reject ✓ |
| constant -0.05, n=500 | 1.118 | 0.000 | Old: passes; New: rejects ✓ |

The constant-series `logger.warning` is emitted exactly once per
call to `decay_adjusted_ir` with a non-zero constant IC series, with
the message:

```
[decay_adjusted_ir] constant IC series detected (ic_mean=0.050000, n=200) — IR undefined, returning 0.0
```

### BUG-40

| Probe | Old (broken) | New (correct) |
|---|---|---|
| `meen` → suggestions | (no `ts_mean`) | `Med, min, ts_mean` ✓ |
| `iffelse` → suggestions | (no `where`) | `ts_delta, where` ✓ |

The alias-based suggestions are now actually included; the `set(...)`
dedup with the canonical `get_close_matches` results handles overlap.

## Audit scope observations

The 6 audit angles are now fully covered:

1. **Security** (auth, JWT, SQLi, XSS, password, path traversal) —
   audited in rounds 1-2. No new findings this round.
2. **Concurrency / thread safety** — audited in rounds 1-2. The
   `_suggest_operator` fix (BUG-40) is unrelated to concurrency but
   was uncovered during the operator registry audit.
3. **Data leakage / look-ahead bias** — the `n_eff` formula fix
   (BUG-22) does NOT introduce a look-ahead bias: the formula
   correctly maps short half_life → fewer effective observations →
   inflated std → lowered IR. The direction of the mapping matches
   the evaluator's data-driven ICDecay path.
4. **Formulas / operators** — BUG-40 (alias filter) and BUG-22/BUG-39
   (decay_adjusted_ir) are the operator/gate-related findings.
5. **Business logic** — BUG-22 (penalty direction) and BUG-39
   (degenerate series handling) are business-logic findings.
6. **Dependencies / imports** — all module-level imports compile on
   Python 3.10. The `importlib.util.find_spec("torch")` pattern in
   `engine/diff/soft_ops.py` and the `__getattr__` lazy loader in
   `engine/diff/__init__.py` are working as intended.

The dependency audit (round 6) found no new module-level import
crashes in production paths. The `engine/diff/__init__.py` correctly
defers `torch` via `importlib.import_module`, and the soft_ops file
uses `importlib.util.find_spec` to detect torch without importing it.

## Comparison with prior rounds

| Round | Bugs identified | Source fixes applied | New tests |
|---|---|---|---|
| Round 1 | 30 (BUG-01..30) | 24 of 30 (pinned by tests, awaiting source fixes for the rest) | 24+ regression tests |
| Round 2 | 6 (BUG-31..36) | 6 of 6 | 6 regression tests |
| Round 3 (this) | 3 (BUG-22, BUG-39, BUG-40) | 3 of 3 | 3 regression tests |

The BUG-22 entry in round 1 was a documentation-only "fix" — the
source change was never applied. This round closes that gap.
