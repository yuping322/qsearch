# Industry Heat Execution Order

## 1. Fixed skeleton

- beta gate: `diffusion`
- alpha: `low_turn_strong`
- backup alpha: `pullback_strong`
- hold: `D3` first, `D5` as secondary check

## 2. Run order

### Step 1: prove the gate

Check whether `diffusion` keeps beating `climax` and `retreat` by year.

Output:

- year-split sector excess return
- breadth
- dispersion
- limit-up breadth

Pass if:

- `diffusion` stays best across years

### Step 2: prove the stock rank

Only inside `diffusion`, test `low_turn_strong` and `pullback_strong`.

Output:

- industry-relative `D3` / `D5` rank IC
- top-group excess over industry mean
- cost sensitivity

Pass if:

- both stay positive after cost
- `low_turn_strong` remains the main alpha

### Step 3: test support layers one by one

Add these in order:

1. `HSGT`
2. `moneyflow`
3. `margin_detail`
4. `THS`

Each one must answer a single question:

- does it improve gate precision?
- does it reduce weak-year loss?
- does it lower tail drawdown?
- does it improve complementarity to `E5c`?

### Step 4: compare with E5c

Check:

- PnL correlation
- drawdown overlap
- holding overlap
- crash-day overlap

Pass if:

- correlation is low enough to matter
- drawdown overlap does not dominate

## 3. Decision thresholds

Promote if:

- gate is stable
- alpha is positive after cost
- support layers improve risk or precision
- overlap with `E5c` is low enough

Watch if:

- the line works but only in a few windows
- support layers help a little but not enough

Reject if:

- `diffusion` is unstable
- alpha disappears after cost
- overlap is too high
- retreat periods dominate losses

## 4. What not to do

- do not expand the factor pool first
- do not promote `moneyflow_hold` to core
- do not make `THS` the first gate
- do not turn this into an all-weather main portfolio

## 5. What good looks like

The line is good if it stays narrow and honest:

- sector window is real
- stock rank is real
- support layers tighten the window
- the whole thing behaves differently from `E5c`

