# Forward Shadow Paper Trading

## Purpose

This book records forward observations for the frozen four-strategy baseline.
It is not broker routing, not a live account, and not a place to optimize a
strategy after each bad day.  A session is created only after T-day data has
arrived; the resulting signal is a T+1 planned order.

The fixed baseline is defined by `config/admission.yaml`:

| Strategy | Allocation | Entry | Holding period |
|---|---:|---|---:|
| E5c | 35% | T+1 open | D10 |
| Industry Heat | 25% | T+1 VWAP | D3 |
| LHB overlay | 5% | T+1 VWAP | D3 |
| Moneyflow repair | 20% | T+1 VWAP | D5 |
| Cash | 15% | - | - |

No regime rule changes these weights in the first forward book.  Regime and
activation remain observational outputs so their value can be judged without
rewriting history.

## Start Conditions

Create a new book only after all of the following are true:

1. The Local Tushare cache and E5c factor cache have been updated through the
   actual trade date.
2. The preflight command returns no `BLOCK` rows.
3. The command is run after data is genuinely available, not after a later
   backfill has revealed the day.

Historical catch-up sessions are useful rehearsals but must be labelled
`BACKFILL`; they are not forward-paper observations.

## Daily Operation

After the market closes and data updates complete, run the freshness gate:

```bash
PYTHONPATH=short_alpha_admission_system/src \
  .venv/bin/python short_alpha_admission_system/run_paper.py \
  --trade-date YYYY-MM-DD \
  --run-id forward_paper_v1 \
  --check-only
```

`BLOCK` means a strategy is not allowed to form a new T-day signal.  `WARN`
is retained in the immutable audit.  In particular, LHB is event driven, so a
day with no LHB row is a warning rather than evidence that the source failed.

When the preflight passes, create the session:

```bash
PYTHONPATH=short_alpha_admission_system/src \
  .venv/bin/python short_alpha_admission_system/run_paper.py \
  --trade-date YYYY-MM-DD \
  --history-start 2021-01-01 \
  --run-id forward_paper_v1
```

The command is idempotent for the same date and frozen configuration.  It
rejects date reversal and rejects overwriting a session made with another
configuration.

## Book Layout

```text
output/short_alpha_review/paper/forward_paper_v1/
  state.json
  manifest.json
  sessions/trade_date=YYYY-MM-DD/
    data_health.parquet
    strategy_status.csv
    signals.parquet
    planned_orders.parquet
    fills.parquet
    holdings.parquet
    daily_pnl.parquet
    manifest.json
  paper_signal_log.parquet
  paper_order_log.parquet
  paper_fill_log.parquet
  paper_holdings.parquet
  paper_daily_pnl.parquet
  paper_data_health.parquet
  paper_rollup_summary.csv
```

Files below `sessions/` are immutable daily evidence.  The root-level parquet
files are rebuilt only by concatenating those sessions.  `manifest.json`
contains hashes so the book can be used as the paper input to `run_review.py`.

## What To Review

Daily: source blocks, generated signals, planned T+1 entries, fills/rejections,
current holdings, capital usage, and whether a session completed.

Weekly: per-strategy returns, drawdown, turnover, signal count, empty-signal
days, fill ratio, capacity rejects, and overlap across the four sleeves.

Monthly: compare forward results with the frozen review expectation.  Do not
change parameters from a short run of losses.  Record a hypothesis first, test
it outside this project, then import an approved new strategy version.

## Boundaries

- `paper_fill_price` is a simulated T+1 execution price with configured
  slippage; no broker order is sent.
- Current LHB and PCR timestamps still carry the strategy-card PIT warnings.
- A missing/stale source blocks the affected strategy rather than silently
  reusing old data.
- The first reliable evaluation window begins only after continuous forward
  sessions.  Treat the first 20 trading days as operational validation; use at
  least 60 trading days, and enough sparse LHB events, before discussing a
  strategy conclusion.
