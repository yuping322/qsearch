# Industry Heat Master Memo

Main entry: [industry_heat_canonical_execution_order.md](/Users/yuping/Downloads/git/qsearch/docs/industry_heat_canonical_execution_order.md)

## 1. Current answer

Yes, this line is worth doing.

The best current version is:

- beta gate: `diffusion`
- alpha: `low_turn_strong`
- backup alpha: `pullback_strong`
- main holding: `D3`

This is not a full-market stock picker.  
It is a **hot-sector beta gate + intra-sector alpha rank** framework.

## 2. What the research has already shown

### Sector gate

`diffusion` is the best sector state.

It is consistently better than `retreat`, and better than `climax` for the usable short-window cases.  
That means the idea of “first find expanding sectors, then pick stocks inside them” is not empty.

### Stock alpha

Inside the hot sectors:

- `low_turn_strong` is the cleanest alpha
- `pullback_strong` is the backup continuation alpha

They are both positive on industry-relative `D3` / `D5` labels.

### What did not work as a main line

- `moneyflow_hold` is not a primary alpha
- `beta_mom5_gate` is not a good primary stock signal

So the winning structure is small, not sprawling.

## 3. Best strategy shape

The most honest way to describe the current strategy is:

**first gate sectors by diffusion, then rank stocks by low turnover strength and strong pullback behavior.**

In practice:

1. compute industry heat
2. keep only `diffusion`
3. rank within hot industries
4. prefer low-turnover strength first
5. use strong pullback as the second entry style

## 4. Why it matters

This line has a different return source than event-only strategies like涨停/LHB.

That gives it three advantages:

- more capacity
- more names
- better complement potential with `E5c`

It still has real defects, but the defects are manageable.

## 5. Main defects

The strategy is good in windows and messy in the wrong places.

Main defects:

- retreat periods can hurt hard
- capacity is not infinite
- the industry map can be too coarse
- beta can be mistaken for alpha
- some years can dominate the result

That is why this should remain a window strategy, not a main all-weather book.

## 6. Data to add next

Highest priority:

- PIT industry mapping
- THS theme/member history
- HSGT north/south
- stock moneyflow

Second priority:

- margin detail
- earnings forecast / express
- financial indicators

Lower priority for now:

- LHB detail as a first gate
- keyword/news feed as a first gate
- block trade as a first gate

## 7. Support layers and their job

- `THS`: refine theme diffusion, not the main gate
- `HSGT`: market regime confirmation
- `moneyflow`: sector-level accumulation / absorption confirmation
- `margin_detail`: crowdedness and retreat filter

## 8. Next validation order

1. lock the gate and split by year
2. test `low_turn_strong` and `pullback_strong` only inside `diffusion`
3. test `HSGT`, `moneyflow`, `margin_detail` one by one
4. compare the resulting line with `E5c`

## 9. How to decide

Promote if:

- `diffusion` stays stable
- the alpha stays positive after cost
- support layers improve risk or precision
- overlap with `E5c` is low enough to matter

Watch if:

- the line works but only in a few windows

Reject if:

- the gate is unstable
- the alpha disappears after cost
- retreat periods dominate the losses

## 10. Final view

This is a credible short-cycle offensive strategy.

It is not a perfect strategy.
It does not need to be.
What it needs to be is:

- window-aware
- capacity better than event-only alpha
- different enough from `E5c`

That is where the line is now.
