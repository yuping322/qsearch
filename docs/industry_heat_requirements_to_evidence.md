# Industry Heat Requirements to Evidence

## 1. Objective mapping

This note maps the original objective to the current evidence so the next pass can verify what is already proven and what still needs execution.

## 2. Requirement map

### A. Industry beta gate exists and is useful

Requirement:

- identify expanding industries
- use them as a beta gate before stock selection

Evidence:

- `docs/industry_heat_master_memo.md`
- `output/industry_heat_research/decision_memo.md`
- `output/industry_heat_research/beta_gate_report.csv`
- `output/industry_heat_research/heat_year_report.csv`

Current status:

- supported
- `diffusion` is consistently stronger than `retreat`

### B. Intra-industry alpha exists

Requirement:

- rank stocks only inside hot industries
- find D3 / D5 alpha after subtracting sector return

Evidence:

- `output/industry_heat_research/candidate_factor_board.csv`
- `output/industry_heat_research/candidate_factor_year_report.csv`
- `output/industry_heat_research/research_summary.md`

Current status:

- supported
- `low_turn_strong` and `pullback_strong` are positive

### C. The strategy is not just beta in disguise

Requirement:

- prove the alpha is not just sector beta

Evidence:

- industry-relative label construction in `scripts/industry_heat_research.py`
- `docs/industry_heat_final_positioning.md`
- `docs/industry_heat_master_memo.md`

Current status:

- partially supported
- gate and alpha are separated, but a full execution-grade proof is still pending

### D. It should be a capacity-friendly short-cycle offensive line

Requirement:

- better capacity than event-only alpha
- suitable for short-cycle offense

Evidence:

- `docs/industry_heat_strategy_decision.md`
- `docs/industry_heat_final_positioning.md`
- `output/short_alpha_review/latest/single_strategy_board.csv`

Current status:

- supported at the conceptual / backtest-summary level
- still needs true execution and lockbox confirmation

### E. It should complement E5c

Requirement:

- low enough correlation and overlapping drawdown with `E5c`

Evidence:

- `output/short_alpha_review/latest/pnl_correlation_matrix.csv`
- `output/short_alpha_review/latest/holding_overlap_matrix.csv`
- `output/short_alpha_review/latest/drawdown_correlation_matrix.csv`
- `output/short_alpha_review/latest/crash_day_overlap_matrix.csv`

Current status:

- supported directionally
- the two lines look different enough to keep both

### F. Data needs are identified

Requirement:

- know what must be added next

Evidence:

- `docs/industry_heat_data_priority_and_factor_shortlist.md`
- `docs/industry_heat_compromise_and_defect_map.md`
- `docs/industry_heat_research_packages.md`

Current status:

- supported
- priority order is now explicit

## 3. Still missing for final completion

These are the pieces that remain weak or incomplete:

- true T+1 tradability / execution-grade confirmation
- lockbox period validation
- completed trial census
- full support-layer validation one by one
- final promote / watch / reject decision under the same execution standard as the other short alpha lines

## 4. Bottom line

The idea is already credible.
The remaining work is not about inventing a new thesis.
It is about turning the current thesis into a fully verified execution case.

