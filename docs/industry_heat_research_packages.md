# Industry Heat Research Packages

## 1. Purpose

This note breaks the current short-cycle thesis into a few concrete research packages.  
Each package has one question, one success condition, and one failure condition.

The goal is to stop treating the line as a vague idea and make it executable.

## 2. Package A: Sector gate validity

### Question

Can `diffusion` reliably identify the sectors that will outperform in the next `D3` / `D5` window?

### What to test

- sector excess return
- breadth ratio
- limit-up breadth
- dispersion
- year-by-year stability

### Success

- `diffusion` stays better than `climax` and `retreat`
- the effect survives across years, not just one hot year

### Failure

- the gate is only a one-year artifact
- `diffusion` does not beat a simple momentum or breadth proxy

## 3. Package B: Intra-sector alpha validity

### Question

Once the sector gate is open, do `low_turn_strong` and `pullback_strong` add stock-level alpha beyond the sector leg?

### What to test

- industry-relative `D3` / `D5` rank IC
- top-group excess over sector mean
- cost sensitivity
- year split

### Success

- `low_turn_strong` remains the main alpha
- `pullback_strong` remains positive as backup
- the alpha survives after subtracting sector return

### Failure

- the signal is just beta in disguise
- both factors collapse after cost

## 4. Package C: Regime confirmation

### Question

Can market regime data reduce weak-year entry and tail loss?

### Candidate data

- `HSGT north/south`
- `margin_detail`
- `moneyflow`

### Success

- weak-year losses shrink
- drawdown clustering improves
- gate precision improves

### Failure

- confirmation layers add complexity but no edge

## 5. Package D: Theme refinement

### Question

Can `THS theme/member` reveal diffusion that the industry map misses?

### Success

- theme breadth catches a few hot windows earlier or more precisely
- the theme layer improves gate quality without becoming the main gate

### Failure

- it is too coarse, too sparse, or too noisy to matter

## 6. Package E: Complementarity to E5c

### Question

Does this line truly diversify `E5c`, or is it just another version of the same thing?

### What to test

- PnL correlation
- drawdown overlap
- holding overlap
- crash-day overlap

### Success

- correlation stays comfortably low
- drawdowns do not hit at the same time

### Failure

- it duplicates `E5c`

## 7. The working shortlist

Core:

- `diffusion`
- `low_turn_strong`
- `pullback_strong`

Support:

- `HSGT`
- `moneyflow`
- `margin_detail`
- `THS`

Not core yet:

- `moneyflow_hold`
- `beta_mom5_gate`
- `LHB` as first gate

## 8. What to do next

1. lock the sector gate and year splits
2. run the intra-sector alpha tests with cost
3. evaluate regime overlays one by one
4. compare with `E5c`
5. only then decide whether to promote new data sources

## 9. Final view

This is not a single-factor search anymore.

It is a **window strategy research program**:

- find the sector window
- rank inside the window
- use regime / flow / crowding to keep the bad windows out

That is the right shape for a short-cycle offensive line.

