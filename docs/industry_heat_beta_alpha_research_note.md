# Industry Heat + Intra-Industry Alpha Research Note

## 1. Current read

This line is credible.

It is not a full-market naked alpha, and it should not be treated as one.  
What it looks like instead is a **window strategy**:

- first identify sectors where breadth is expanding,
- then rank stocks only inside those hot sectors,
- then hold short-cycle `D3` / `D5` windows,
- and let `E5c` remain a separate leg rather than trying to force one universal model.

That structure matters because the evidence so far says the edge is not from “always being right.”  
The edge is from **being right when the window opens**.

## 2. What is already supported by evidence

### Beta gate

The strongest gate is still `diffusion`.

That is the right kind of beta filter for this problem because it is not just “sector up.”  
It is “sector up with participation,” which is what you need if you want capacity and not just a few event names.

### Alpha inside the gate

The two best surviving intra-industry alphas are:

- `low_turn_strong`
- `pullback_strong`

Both are positive on the hot-sector `D3` / `D5` excess label.

Roughly:

- `low_turn_strong` has the cleaner lead signal
- `pullback_strong` is the backup and works better as a later-stage continuation play

### What did not survive

- `moneyflow_hold` is not good enough as a primary alpha
- `beta_mom5_gate` is too weak / noisy to be the main entry signal

So the current best structure is not a many-factor soup.  
It is a small stack:

**`diffusion` gate + `low_turn_strong` alpha + `pullback_strong` backup**

## 3. Strategy shape

The best current shape is:

1. score industries by breadth-expansion heat
2. keep only `diffusion` sectors
3. rank names inside those sectors
4. prefer low-turnover strength first
5. use strong pullbacks as the second entry style
6. hold short, around `D3` / `D5`

This is meaningfully different from an event-only strategy like LHB or pure涨停追击.

## 4. Why this is still worth doing

The important thing is not whether every period has alpha.  
The important thing is whether the periods with alpha are identifiable and big enough.

This line has three useful properties:

- it can hold more names than event-only alpha
- it should overlap less with `E5c`
- it has a plausible market mechanism: sector diffusion first, stock selection second

That makes it a legitimate complement candidate.

## 5. Main defects

This strategy is not clean in the fantasy sense. It has real defects:

- capacity is still finite because hot sectors can only absorb so many good names
- it is sensitive to retreat / climax transitions
- it can accidentally become beta-heavy if the gate is too loose
- it may overfit to years like 2024 / 2025 if not checked by year
- it depends on the quality of sector mapping, which is still not fully PIT

So the right expectation is not “stable everywhere.”  
The right expectation is “strong when the sector window is open.”

## 6. Cost and quality read

The current review artifacts suggest:

- `industry_heat` is strong at zero-cost and still workable after cost
- `E5c` is much more cost-sensitive
- the industry-heat line and `E5c` have low PnL correlation
- drawdown overlap is not zero, but it is not the same animal either

That is exactly what we want from a companion strategy.

## 7. Best data to add next

### Highest priority

- PIT industry mapping
- fuller THS concept / member history
- northbound flow confirmation
- stable moneyflow panel

### Good next additions

- margin detail for crowdedness / leverage participation
- ETF carrier layer for concept/sector confirmation
- earnings forecast / express for medium-speed validation
- financial indicators as quality filters inside hot sectors

### Lower priority for first pass

- LHB detail
- keyword/news feed
- block trades

Those are useful, but they should not become the first gate.

## 8. Research conclusion

The research is credible.

The most honest description is:

**an industry diffusion gate plus intra-industry short-cycle alpha is a real and testable short-term offensive framework.**

The best current candidate is:

**`diffusion + low_turn_strong + pullback_strong`**

What it is good at:

- catching hot windows
- building a more scalable short-cycle leg
- complementing `E5c`

What it is not:

- a stable all-weather alpha
- a no-drawdown strategy
- a pure standalone replacement for everything else

## 9. Next validation order

1. re-run the gate by year, especially `2024`, `2025`, `2026`
2. test `low_turn_strong` and `pullback_strong` only inside `diffusion`
3. confirm cost sensitivity at `0.10% / 0.15% / 0.30%`
4. check overlap against `E5c`
5. add PIT industry mapping and northbound flow only after the core line survives

