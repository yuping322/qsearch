# Industry Heat Data Priority and Factor Shortlist

## 1. What we already have

Current evidence says the core line is already real:

- beta gate: `diffusion`
- main alpha: `low_turn_strong`
- backup alpha: `pullback_strong`

That is enough to keep researching.  
The next question is not “can we invent more factors?”  
The next question is “which additional data sources make this line cleaner, more selective, and less fragile?”

## 2. Data sources worth adding, in order

### P0: first add these

#### 1) PIT industry mapping

Why it matters:

- this is the base layer for sector heat
- without PIT mapping, sector heat can be contaminated by future classification changes

What it unlocks:

- cleaner `diffusion` gate
- cleaner industry-relative alpha
- less false sector attribution

What it helps most:

- `industry_heat` beta gate
- `low_turn_strong`
- `pullback_strong`

#### 2) THS theme / member history

Why it matters:

- the current concept layer is too wide / too coarse
- THS can capture theme diffusion that misses the industry map

What it unlocks:

- theme-level breadth expansion
- theme-to-industry cross check
- sector heat confirmation when the industry map is too blunt

Best use:

- not as the first gate
- as a **contrast / refinement layer**

#### 3) HSGT north/south flow

Why it matters:

- useful as a market regime gate
- it can help avoid weak-year entry and market-wide false starts

What it unlocks:

- a market overlay for the sector gate
- regime confirmation for attack windows

Best use:

- `market gate`, not stock alpha

#### 4) Stock moneyflow panel

Why it matters:

- helps distinguish sector diffusion from pure price chasing
- can tell us whether the breakout has actual absorption

What it unlocks:

- flow confirmation
- weak repair behavior
- accumulation vs. crowding split

Best use:

- confirmation layer
- not primary alpha by itself

### P1: add after P0 survives

#### 5) Margin detail

Why it matters:

- captures leverage participation and crowdedness
- useful for avoiding the top of the move

What it unlocks:

- a crowding filter
- a retreat warning layer

Best use:

- defense filter for the offensive window strategy

#### 6) Earnings forecast / express

Why it matters:

- adds medium-speed fundamental confirmation
- helps tell us whether sector heat has earnings support or just sentiment support

What it unlocks:

- quality confirmation inside hot sectors
- fewer pure theme traps

Best use:

- secondary filter, not first gate

#### 7) Financial indicators

Why it matters:

- gives a quality screen inside the hot sector
- especially useful if we want the strategy to avoid the weakest names

What it unlocks:

- quality overlay for candidate stock rank

Best use:

- use only after the sector gate is working

### P2: add only if needed later

#### 8) LHB detail

Why it matters:

- good as event overlay
- but too sparse for the first architecture pass

#### 9) Keyword/news feed

Why it matters:

- useful for event timing
- but current coverage is too recent / sparse to be the backbone

#### 10) Block trade

Why it matters:

- can help confirm institutional exchange
- low frequency, so it is a supplement only

## 3. Factor shortlist

### Keep as core

- `diffusion`
- `low_turn_strong`
- `pullback_strong`

### Keep as support

- `HSGT` regime gate
- `moneyflow` confirmation
- `margin_detail` crowdedness filter
- `THS` theme contrast layer

### Do not promote yet

- `moneyflow_hold` as a standalone alpha
- `beta_mom5_gate` as the primary entry
- `LHB` as the first-layer gate

## 4. What the new data should be tested against

Each new source should answer one narrow question:

- does it improve sector gate precision?
- does it reduce weak-year false entries?
- does it improve holding quality after the gate is open?
- does it lower drawdown overlap with `E5c`?

If a data source cannot improve one of those four things, it should stay out of the first build.

## 5. Next experiment order

1. rebuild the sector gate with PIT mapping
2. add THS theme confirmation
3. test HSGT as a market regime gate
4. test moneyflow as absorption confirmation
5. test margin detail as crowdedness filter
6. only then consider adding earnings / quality overlays

## 6. Bottom line

More data is useful here, but only when it makes the window cleaner.

The direction is still:

**industry diffusion gate + intra-industry alpha ranking + regime / flow / crowding confirmation**

That is the research track most likely to produce a short-cycle offensive strategy that can live beside `E5c`.

