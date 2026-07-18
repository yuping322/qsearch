# Baseline and Health Checks

## Fixed baseline

`output/short_alpha_review/baseline_registry.json` records the immutable identity of a run without copying or modifying the run itself. The identity includes:

- run and manifest hash;
- git commit and dirty-state marker;
- source-tree hash;
- resolved configuration hash;
- market-data snapshot hash;
- primary execution scenario and research/validation/lockbox periods;
- strategy version and card hashes.

Register and compare with:

```bash
PYTHONPATH=short_alpha_admission_system/src python3 short_alpha_admission_system/run_review.py baseline register \
  --run-dir short_alpha_admission_system/output/short_alpha_review/runs/<run_id> \
  --registry short_alpha_admission_system/output/short_alpha_review/baseline_registry.json \
  --name <baseline_name>

PYTHONPATH=short_alpha_admission_system/src python3 short_alpha_admission_system/run_review.py baseline compare \
  --run-dir short_alpha_admission_system/output/short_alpha_review/runs/<run_id> \
  --registry short_alpha_admission_system/output/short_alpha_review/baseline_registry.json \
  --name <baseline_name>
```

`UNCHANGED` means the recorded identity is unchanged. `CHANGED` means the run may be a strategy improvement, but it must first be classified as a code, config, data, or strategy-card change.

## Health check board

Every new admission run writes `review_health_check_board.csv`. The HTML renderer can also derive the board from existing run artifacts, so older runs can be reviewed without recomputing signals.

Each strategy is split into:

- calendar year;
- configured `research`, `validation`, and `lockbox` period;
- market regime from `regime_history.parquet`.

Each slice reports return, Sharpe, drawdown, win rate, active-day rate, capital usage, active positions, signal count, tradable rate, fill ratio, and opening gap. This is a diagnostic board, not an automatic admission score: small regime samples must remain visibly small.

Execution fields are assigned to the order entry date, not copied from the
whole run. A 2025 row and a 2026 row can therefore have different signal
counts, fill ratios, or opening gaps. A missing value means that the source run
did not contain an execution artifact for that slice; it must not be read as
zero signals.

## Current evidence boundary

The registered `all_access_final_smoke` baseline is an engineering smoke
baseline. The current long-history baseline is
`unified_four_core_long_current_20260718`; it has a fixed manifest and local
data snapshot and covers 2021-2026 for the strategies that passed the data and
runtime gates. In that run, E5c was blocked by the then-unfixed
`industry_pit` catalog alias and LHB remained shadow, so the report is not a
four-strategy promotion result. The corrected alias and a separate LHB
shadow run must be regenerated before claiming current-version four-line
comparability.

Legacy 2021-2026 artifacts are retained as `legacy_reference`; they are useful
for locating regime and execution issues but are not interchangeable with the
current runner's OOS evidence. Long-history recomputation is still too costly
for routine daily use until E5c factor/price-limit inputs are cached.

## LHB diagnosis

New runs also write `review_lhb_diagnosis.csv`. It is a contextual diagnosis, not false per-order attribution: overlapping three-day positions share daily PnL. The board is intended to answer whether the loss is concentrated in a particular grade, institutional hint, limit-up signal, gap-risk bucket, rejection reason, holding period, or LHB reason text.

## Gate evidence boundary

`review_activation_gate_board.csv` has two evidence modes:

- `same_days_neutral_vs_policy`: the standalone strategy return is compared
  with the same-day return multiplied by the recorded activation weight. This
  is the required counterfactual for an activation policy.
- `observational_on_off`: only actual enabled and disabled days are compared.
  This is descriptive and is not sufficient to approve a gate.

For a legacy run with no activation plan, the report writes explicit
`not_applicable` rows. It does not infer that the gate was effective.

## Longitudinal aggregation

When a completed run already exists, extend the evidence without regenerating signals:

```bash
PYTHONPATH=short_alpha_admission_system/src python3 short_alpha_admission_system/run_review.py longitudinal \
  --run-dir short_alpha_admission_system/output/short_alpha_review/runs/<run_id> \
  --output-dir short_alpha_admission_system/output/short_alpha_review/longitudinal/<name> \
  --paper-dir output/short_alpha_review/paper/<paper_book>
```

The command checks overlapping daily and execution keys, writes a conflict board, produces health/OOS/regime/gate/LHB tables, and emits a read-only `longitudinal_report.html`. It never changes the source run.
