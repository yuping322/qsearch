# Industry Heat Compromise and Defect Map

## 1. Why this map exists

This strategy is not supposed to be perfect.

The useful version is the one that wins the right window and accepts the right defects.  
So instead of asking whether it is clean, we should ask:

- what kind of imperfection it has,
- whether that imperfection is acceptable,
- and what extra data can reduce the worst part of it.

## 2. Core compromise types

### A. Capacity compromise

What it means:

- the signal may be good, but the marketable pool can still be small in any single hot sector

How it shows up:

- too few names pass the gate
- the top names cluster too much
- allocations saturate quickly

Acceptable because:

- this is still much better than event-only capacity
- the line is meant to be an offensive window, not an all-assets allocator

What helps:

- better PIT industry mapping
- THS theme expansion
- ETF carrier confirmation

### B. Retreat sensitivity

What it means:

- the strategy works in diffusion, but the same structure can turn against us when the sector starts decaying

How it shows up:

- drawdown clusters after the peak
- strong names revert together
- the gate lags the regime flip

Acceptable because:

- the whole thesis is window-based
- we do not need it to work in retreat

What helps:

- HSGT market gate
- margin detail crowdedness filter
- faster decay markers from moneyflow

### C. Beta confusion

What it means:

- sector beta can be mistaken for stock alpha

How it shows up:

- rank IC looks good but actual incremental alpha is weak
- top names only ride the same sector leg

Acceptable only if:

- industry gate is clearly validated first
- intra-industry alpha remains positive after subtracting sector return

What helps:

- industry-relative labels
- residual IC
- cleaner PIT sector mapping

### D. Cost sensitivity

What it means:

- the strategy can look good before costs and far worse after costs

How it shows up:

- D3 looks attractive on paper but weak at `0.15%` to `0.30%`
- signal quality drops when the universe gets crowded

Acceptable because:

- this is a short-cycle offensive strategy
- we can choose to use it only in stronger windows

What helps:

- low_turn_strong
- better tradability filters
- next open / next VWAP execution checks

### E. Weak-year distortion

What it means:

- a single year can dominate the perceived edge

How it shows up:

- 2024 or 2025 looks excellent, but 2026 weakens
- regime mix differs sharply by year

Acceptable only if:

- the edge survives across multiple years
- weak-year degradation is understood, not hidden

What helps:

- HSGT
- moneyflow confirmation
- year-by-year split tables

### F. Data asymmetry

What it means:

- some sources are much cleaner than others

How it shows up:

- limit / LHB / concept coverage is uneven
- some signals only exist in recent history

Acceptable because:

- first pass should rely on the cleanest sources

What helps:

- keep lower-quality sources as overlays only
- do not promote sparse sources too early

## 3. Defects by strategy layer

### Beta gate defects

- too coarse if the sector map is stale
- too late if the diffusion state flips quickly
- too broad if `THS` is not available

### Alpha defects

- `low_turn_strong`
  - can buy trend tails
  - can be too dependent on hot-sector continuation
- `pullback_strong`
  - can catch falling knives
  - can fail badly in retreat

### Confirmation layer defects

- `HSGT`
  - short sample
  - more useful as a gate than as stock picker
- `moneyflow`
  - data quality and interpretation risk
  - easy to overstate as primary alpha
- `margin_detail`
  - useful, but more like a brake than an engine
- `THS`
  - better for theme refinement than for first-pass core gating

## 4. More data, but only the useful kind

The following additions should be prioritized because they directly reduce one of the defects above:

1. PIT industry mapping
2. THS theme/member history
3. HSGT north/south
4. stock moneyflow
5. margin detail
6. earnings forecast / express
7. financial indicators

## 5. What would make this line stronger

This line gets stronger if we can prove all three:

- diffusion really separates good windows from bad ones
- `low_turn_strong` / `pullback_strong` really add stock-level alpha inside the window
- the combined strategy keeps low overlap with `E5c`

If we can prove that, then the defects above become acceptable tradeoffs rather than fatal flaws.

## 6. Practical verdict

The right mental model is:

**a good short-cycle offensive strategy is allowed to be messy, but it must be messy in predictable ways.**

That is exactly the position of the current industry-heat line.

