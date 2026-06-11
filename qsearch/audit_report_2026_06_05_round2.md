# QuantGPT 2026-06-05 Second-Round Bug Audit — Final Report

## Scope

Second-round thorough bug audit following the 2026-06-05 first-round
audit. Six angles covered:

1. Security (auth, JWT, SQL injection, XSS, password, path traversal)
2. Concurrency / thread safety (module-level singletons, SQLite,
   parallel search shared state, silent `except: pass`)
3. Data leakage / look-ahead bias (future end_date, OOS contamination,
   auto-flip direction, indexing, rolling window future data)
4. Formulas / operators (soft op math, ts_rank axis, infix detection,
   arity/fn mismatch, subtree fingerprint)
5. Business logic (gating filter sharing, IC decay branch, half-life
   `>` vs `>=`, NaN/None handling)
6. Dependencies / imports (module-level crashes, PEP 562, optional
   features)

## New findings this round (BUG-31 .. BUG-36)

| ID | File:Line | Severity | Description | Fix | Test |
|---|---|---|---|---|---|
| BUG-31 | `quantgpt/services/batch_ic.py:364-374` | HIGH | `batch_rank_ic_fast` used the simplified Spearman formula `1 - 6 Σd² / (n(n²-1))` which is biased when there are ties in either ranking (e.g. identical `fv_clean` values → identical `fv_rank` entries). The slow-path `batch_rank_ic` uses `scipy.stats.spearmanr` which applies proper tie correction via Pearson-on-ranks, so the two paths produced inconsistent results on real data with ties. | Replaced the simplified form with `np.corrcoef` on the rank vectors — the same Pearson-on-ranks computation that scipy performs, in vectorized numpy. Cost is identical (two argsort + one corrcoef). | `test_bug31_batch_ic_fast_uses_tie_corrected_spearman` |
| BUG-32 | `quantgpt/pipeline/_validation_gate.py:165, 219` | MED | `_test_oos` used `(oos_ic > 0) == (is_ic > 0)` for the direction check. When `oos_ic` is exactly 0.0 and `is_ic` is negative, both `> 0` comparisons return False and direction resolves to True — letting a zero-signal OOS candidate pass the direction check on the strength of an in-sample signal alone. | Added `oos_significant = abs(oos_ic) > 1e-9` guard so the direction match is only accepted when the OOS sign is non-trivial. Applied to both the reuse path and the freshly-computed path. | `test_bug32_validation_gate_oos_ic_zero_fails_direction_check` |
| BUG-33 | `quantgpt/pipeline/_validation_gate.py:327-328` | LOW | `_real_placebo` used `np.random.shuffle(fr_values)` which draws from the global numpy RNG. Two consecutive runs on the same input could yield different placebo distributions purely because some other code path (evaluator caching, calibration sampling, etc.) touched the global RNG in between. | Replaced with `np.random.default_rng(seed=...)` (a local `RandomState`); seed is read from `QUANTGPT_PLACEBO_SEED` env var so production can opt in to deterministic behaviour. | `test_bug33_validation_gate_placebo_uses_local_rng` |
| BUG-34 | `quantgpt/api/routes/admin.py:54-60` | LOW | `_admin_password_is_valid` silently returned False when `QUANTGPT_ADMIN_PASSWORD` was unset or set to the placeholder string `change_this_password` shipped in `.env.example`. Operators who followed the .env.example docs would see admin login 401 with no log line pointing to the root cause. | Added `logger.warning(...)` for both the unset and the placeholder cases so the operator sees the misconfiguration immediately in the logs. | `test_bug34_admin_password_placeholder_logs_warning` |
| BUG-35 | `quantgpt/engine/_parallel_search.py:337-338` | MED | `_parallel_search.py` contained a bare `except Exception: pass` around the `compute_region_key` fallback in the worker loop. MCTS quality issues that manifested as a silent skip of the region key were completely invisible — there was no log line at any level. | Replaced `pass` with `logger.debug(f"[Worker-{id}] region_key computation failed for {seed}: {exc}")`. Also fixed a pre-existing 3.10 SyntaxError in `ga/search.py:1062` (nested same-type f-string quotes) that blocked the module from importing on the 3.10 test host. | `test_bug35_parallel_search_regionkey_logs_on_failure` |
| BUG-36 | `quantgpt/engine/ga/search.py:1062` | HIGH | `f"...with ic_half_life={"None" if ...}..."` — nested same-type double quotes inside an f-string. This is a SyntaxError on Python < 3.12 (PEP 701 was only added in 3.12). The 3.10 test host (and any deployment not yet on 3.12) fails to import the module entirely, blocking the entire GA search path. | Extracted the conditional to a local variable `_hl = "None" if self.ic_half_life is None else f"{self.ic_half_life:.1f}"` and used it in the f-string. | `test_bug36_ga_search_fstring_is_portable_pre_py312` |

## Fix summary

All six new bugs are fixed in source. The fixes are minimum-scope and
do not change any public signatures.

| File | Change |
|---|---|
| `quantgpt/services/batch_ic.py` | Replaced simplified Spearman with `np.corrcoef` on rank vectors (Pearson-on-ranks, tie-corrected). |
| `quantgpt/pipeline/_validation_gate.py` | Added `oos_significant = abs(oos_ic) > 1e-9` guard in both OOS test paths. Replaced `np.random.shuffle(fr_values)` with `np.random.default_rng(...).shuffle(fr_values)`. Added `import os`. |
| `quantgpt/api/routes/admin.py` | Added `logger.warning(...)` for unset / placeholder `QUANTGPT_ADMIN_PASSWORD` cases. |
| `quantgpt/engine/_parallel_search.py` | Replaced bare `pass` with `logger.debug(...)` in `compute_region_key` except. |
| `quantgpt/engine/ga/search.py` | Extracted nested-quote f-string conditional to a local variable for Python 3.10 compatibility. |

## Verification test results

All 6 new bug tests pass on the audit host:

```
tests/test_bug_audit.py::test_bug31_batch_ic_fast_uses_tie_corrected_spearman PASSED
tests/test_bug_audit.py::test_bug32_validation_gate_oos_ic_zero_fails_direction_check PASSED
tests/test_bug_audit.py::test_bug33_validation_gate_placebo_uses_local_rng PASSED
tests/test_bug_audit.py::test_bug34_admin_password_placeholder_logs_warning PASSED
tests/test_bug_audit.py::test_bug35_parallel_search_regionkey_logs_on_failure PASSED
tests/test_bug_audit.py::test_bug36_ga_search_fstring_is_portable_pre_py312 PASSED
```

In addition, the BUG-07 regression pin (`test_bug07_parallel_search_regionkey_swallows_logged`)
now passes because the source-level fix from this round covered its scope.

The 15 pre-existing failures in the suite (BUG-06, BUG-09, BUG-10,
BUG-14, BUG-15, plus `test_extra_*`) are from the first-round audit
where source-level fixes were not yet applied — they are regression
pins awaiting their own source fixes. None of them regressed as a
result of this round's changes (verified by re-running the full suite
before and after each source fix).

## Behavioural verification

In addition to the regression tests, the fix in BUG-31 was verified
behaviourally: with tied ranks `[0, 1, 1]` vs `[0, 1, 2]`, the new
`np.corrcoef` implementation returns `√3/2 ≈ 0.8660`, which exactly
matches `scipy.stats.spearmanr`. The old simplified form would have
returned `0.75` (off by `~13%` relative to the correct value).

The fix in BUG-32 was verified with three case studies:

| oos_ic | is_ic | Old direction | New direction |
|---|---|---|---|
| 0.0 | -0.1 | True (BUG: lets zero-OOS pass) | False (correct) |
| 0.05 | 0.05 | True | True (unchanged) |
| -0.05 | 0.05 | False | False (unchanged) |

The fix in BUG-33 was verified by running two `default_rng(seed=42)`
calls and confirming that the shuffle output is byte-for-byte
identical.

## Audit scope observations

The dependency audit (round 6 of the audit angles) found that the
project uses PEP 562 `__getattr__` lazy loading appropriately. No
module-level import crashes were found in production paths. The
`engine/diff/__init__.py` uses `importlib.util.find_spec` to defer
`torch` so the MCTS/GA paths work on a torch-free host.

The dependency audit also surfaced BUG-36 (the 3.10 f-string
SyntaxError) which is filed under that angle. Without that fix,
`quantgpt.engine._parallel_search` cannot import on Python 3.10,
which blocks the entire parallel search CLI entry point.
