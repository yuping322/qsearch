# Research branch triage

The branch reviewed for the July 2026 cleanup is a research workspace, not a
release branch. It is behind `main` and contains thousands of files including
backtest outputs, daily picks, generated factor data, duplicate strategy
packages, and one-off evaluation scripts.

## Keep out of `main`

- `strategies/eval_*`, `strategies/bt_*`, `strategies/explore_*`, and versioned
  experiment scripts;
- `output/`, `factor/**/daily_data/`, generated JSON/CSV/PNG/HTML reports, and
  dated picks;
- `QSEARCH_FULL_PACKAGE/`, `best_for_live_trading/`, `live_trading_package/`,
  `_archive/`, and duplicated delivery packages;
- `tmp_*`, `*.pybak`, theme snapshots, and local environment artifacts;
- the short-alpha review script, which intentionally uses local proxy inputs
  and writes local review outputs.

These files remain available on the research branch for reproducibility. A
candidate strategy should enter `main` only through a new, focused change with
an explicit data contract, production entry point, dependency declaration, and
tests that run without research-only caches.

## Follow-up work

Core changes under `qsearch/data/`, `qsearch/routine/`, `qsearch/governor/`,
and `qsearch/strategy/` need to be split into separate feature changes and
rebased onto current `main`. Do not cherry-pick the research branch wholesale.
