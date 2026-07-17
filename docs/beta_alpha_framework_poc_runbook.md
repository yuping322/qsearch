# Beta + Alpha Framework PoC Runbook

## Goal

This PoC validates a stable outer framework for beta selection plus beta-aware alpha selection. The framework is intentionally simple:

- first decide market regime;
- then select useful beta buckets;
- then choose stocks inside each selected beta with the current alpha plugin;
- if a beta has no mature alpha, fall back to a simple beta basket;
- compare beta+alpha against beta-only and alpha-only baselines.

It is a framework smoke run, not a final trading conclusion.

## Run

From the repository root:

```bash
python3 scripts/run_beta_alpha_framework.py \
  --start-date 2024-01-01 \
  --output-dir output/beta_alpha_framework_smoke
```

Equivalent module entry:

```bash
python3 -m qsearch.beta_alpha_framework \
  --start-date 2024-01-01 \
  --output-dir output/beta_alpha_framework_smoke
```

Installed console entry:

```bash
qsearch-beta-alpha \
  --start-date 2024-01-01 \
  --output-dir output/beta_alpha_framework_smoke
```

## Outputs

- `summary.json`: config, data size, performance summary, artifact paths.
- `regime_board.csv`: market state, risk-on score, breadth, crowding, attack/cash limits.
- `beta_score_board.csv`: daily beta scores and beta states.
- `selected_beta_board.csv`: selected betas and target beta weights.
- `alpha_pick_board.csv`: per-beta stock picks, alpha recipe, and reason codes.
- `portfolio_signal_daily.csv`: normalized portfolio signal.
- `backtest_returns.csv`: beta+alpha, beta-only, and alpha-only return series.

## Current Framework Logic

Beta buckets include technology hard manufacturing, AI compute/communication, semiconductor, electronics proxy, robotics/equipment, innovation pharma, dividend defense, cyclical resources, and smallcap expansion.

Regime state is built from existing panel proxies: momentum, MA breadth, amount expansion, low volatility, and crowding.

Alpha selection currently uses simple recipe plugins:

- tech: momentum + amount + flow proxy + growth proxy + quality proxy + low volatility;
- pharma: growth proxy + flow + momentum + quality + low volatility;
- dividend defense: low volatility + quality + low turnover + momentum + flow;
- cyclical: momentum + growth proxy + amount + flow + quality;
- smallcap: lower amount crowding + quality + low turnover + momentum + low volatility;
- fallback basket: momentum + quality + low volatility + amount.

## Validate

Fast unit smoke:

```bash
uv run --extra dev python -m pytest tests/test_beta_alpha_framework.py -q
```

Compile check:

```bash
python3 -m compileall -q qsearch/beta_alpha_framework scripts/run_beta_alpha_framework.py tests/test_beta_alpha_framework.py
```

## Interpretation

The first useful question is not whether every alpha plugin is already strong. It is whether the outer frame can survive changing inner logic:

- beta timing can be compared with beta-only;
- stock selection can be compared with alpha-only;
- weak internal alpha can be downgraded to fallback basket without breaking the framework;
- later sector-specific data can replace a recipe plugin while preserving the same output contract.

Next research should replace the weakest recipe plugins with richer beta-specific data, especially for innovation pharma, AI compute supply chain, semiconductor cycle, robotics orders, and dividend quality.
