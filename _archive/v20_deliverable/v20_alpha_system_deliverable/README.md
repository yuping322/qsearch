# V20+ Alpha Factor System — 多方向因子挖掘系统

A quantitative alpha research system for CSI500 universe, automatically computing 54 factors
across 6 independent research directions with weekly backtesting and stock selection.

一个面向中证500成分股的多方向因子挖掘系统，自动计算54个因子（覆盖6个独立研究方向），
支持周度回测和选股。

---

## Project Overview 项目概述

This system implements a complete alpha factor research pipeline:

- **Factor Mining**: 54 factors across 6 academic-motivated directions
- **Weekly Backtesting**: 13-week out-of-sample test on CSI500 (Mar-Jun 2026)
- **Stock Selection**: Multi-direction z-score composite for top-N stock picks
- **IC Analysis**: Per-factor and per-direction Information Coefficient tracking

**Key Results (2026-03-20 → 2026-06-12, 13 weeks):**

| Metric | V20+ System | CSI500 Benchmark |
|--------|-------------|------------------|
| Avg Weekly Return | **+1.08%** | +0.30% |
| Cumulative Return | **+13.00%** | +3.62% |
| Excess Return | **+9.38%** | — |
| Sharpe (Annualized) | **1.466** | — |
| Info Ratio | **1.338** | — |
| Win Rate | 46.2% (8/13) | — |

**Strongest Direction**: D6 (时序动量截面化 / 52-week high/low) — IC=+0.0095, 76.9% win rate
**Weakest Direction**: D2 (尾部风险 / skew-kurt) — IC=-0.0160, 30.8% win rate (needs sign correction)

---

## System Architecture 系统架构

```
v20_alpha_system_deliverable/
├── README.md                          # This file
├── code/
│   ├── config.py                      # System configuration
│   ├── factor_definitions.py          # 54 factor definitions
│   ├── data_loader.py                 # CSI500 + tushare data loading
│   ├── backtest_engine.py             # Weekly backtest + IC computation
│   ├── stock_picker.py                # Multi-direction z-score stock selection
│   ├── run.py                         # Main pipeline entry point
│   └── requirements.txt               # Python dependencies
├── docs/
│   ├── research_summary.md            # Research documentation (Chinese)
│   └── strategy_guide.md              # Strategy usage guide (Chinese)
└── results/
    └── v20_full_results.json          # Complete backtest results
```

### Data Flow

```
DataProvider (CSI500 prices)
    ↓
load_price_data() → daily OHLCV + returns
    ↓
load_tushare_data() → PE / PB / turnover_rate  
    ↓
merge industry mapping → industry labels
    ↓
compute_factors() → 54 factor values (MultiIndex DataFrame)
    ↓
run_weekly_backtest() → weekly IC + portfolio simulation
    ↓
pick_stocks() → top-N stock picks for target date
```

---

## Six Research Directions 六大研究方向

### D1 — 跨算子组合 (Decay Linear + Ts Corr)

**核心思路**: 使用 `decay_linear` 给近期数据更高权重，结合 `ts_corr` 捕捉不同维度间的动态相关性。
相比传统 `ts_corr`，decay_linear 赋予了近期信号更多权重，更适合捕捉趋势衰减。

**10 factors**: decay_linear(ts_corr(close, volume)), decay_linear(ts_corr(returns, amount)),
decay_linear(ts_corr(ts_std(returns), amount)), etc.

| Performance | IC | Win Rate |
|------------|-----|----------|
| Direction Avg | -0.0048 | 53.8% |
| Best sub-factor (d1_decay_corr_ca_20_5) | +0.0519 | 76.9% |

### D2 — 尾部风险 (Skew / Kurt)

**核心思路**: 负偏度股票有风险溢价（Harvey & Siddique 2000），高峰度代表极端风险。
`negate(ts_skew(returns))` 选左尾风险小的股票。

**8 factors**: ts_skew(returns), ts_kurt(returns), ts_skew(volume), ts_skew(turnover_rate_f), etc.

| Performance | IC | Win Rate |
|------------|-----|----------|
| Direction Avg | -0.0160 | 30.8% |
| Best sub-factor (d2_neg_skew_tr_20) | +0.0729 | 84.6% |

**Note**: D2 as a whole shows negative IC in this period, suggesting the skew premium
is currently inverted. Individual sub-factors (d2_neg_skew_tr_20, d2_neg_kurt_ret_60)
have strong positive IC and should be retained.

### D3 — 换手率结构 (Turnover Rate)

**核心思路**: `turnover_rate` 比 `amount` 更"干净"（去掉了股本变化影响）。
用多周期差分和相关性捕捉换手率的结构性变化。

**11 factors**: ts_delta(turnover_rate), ts_corr(returns, ts_delta(turnover_rate)),
ts_std(turnover_rate), negate(ts_decay_linear(turnover_rate)), ts_zscore(turnover_rate)

| Performance | IC | Win Rate |
|------------|-----|----------|
| Direction Avg | -0.0073 | 38.5% |
| Best sub-factor (d3_std_amt_10) | +0.0932 | 69.2% |

### D4 — 估值动量 (PE / PB 变化率)

**核心思路**: 估值变化率比截面静态值更具预测性。PE下降代表盈利改善，PE变化与EPS变化的
背离信号是最强的alpha来源。

**9 factors**: ts_delta(close), ts_delta(pe_ttm), ts_delta(pb), ts_mean(close),
ts_corr(close, amount), ts_corr(ts_delta(pe_ttm), returns)

| Performance | IC | Win Rate |
|------------|-----|----------|
| Direction Avg | -0.0027 | 46.2% |
| Best sub-factor (d4_corr_close_amt_20) | +0.0478 | 76.9% |

### D5 — 截面时序交叉 (Group Rank / Group Zscore)

**核心思路**: `group_rank(..., industry)` 天然做了半行业中性化，比 `indneutralize`
计算成本低得多。行业内排名消除了行业间差异，聚焦行业内选股。

**5 factors**: group_rank(ts_std(returns), industry), zscore(ts_delta(amount)),
group_rank(ts_corr(close, amount), industry), etc.

| Performance | IC | Win Rate |
|------------|-----|----------|
| Direction Avg | -0.0036 | 53.8% |
| Best sub-factor (d5_zscore_d_amt_10) | +0.0134 | 46.2% |

### D6 — 时序动量截面化 (Ts Argmax / Ts Argmin)

**核心思路**: 新高/新低有持续的截面预测能力（George & Hwang 2004 — 52-week high effect）。
`ts_argmax(close, 60)` 衡量最近创新高的程度，是最强的时序信号。

**12 factors**: ts_argmax(close), ts_argmin(close), ts_argmax(ts_delta(close)),
ts_argmax(volume) - ts_argmin(volume), ts_argmax(returns), ts_argmin(returns), etc.

| Performance | IC | Win Rate |
|------------|-----|----------|
| Direction Avg | +0.0095 | 76.9% |
| Best sub-factor (d6_argmax_close_60) | +0.0770 | 76.9% |

**Most reliable direction** in the system.

---

## Results 结果

### Weekly History

| Week | Portfolio | Benchmark | Excess | IC |
|------|-----------|-----------|--------|----|
| 2026-03-20 | +3.49% | +0.06% | +3.43% | +0.005 |
| 2026-03-27 | **-10.60%** | -2.52% | -8.09% | -0.011 |
| 2026-04-03 | +0.26% | +4.35% | -4.09% | -0.061 |
| 2026-04-10 | +5.73% | +2.02% | +3.71% | +0.015 |
| 2026-04-17 | -0.44% | +0.00% | -0.44% | +0.011 |
| 2026-04-24 | +4.15% | +2.56% | +1.59% | -0.005 |
| 2026-04-30 | +6.57% | +2.84% | +3.73% | -0.007 |
| 2026-05-08 | +1.73% | -2.50% | +4.23% | +0.012 |
| 2026-05-15 | -2.29% | -0.70% | -1.59% | +0.016 |
| 2026-05-22 | +1.45% | -2.24% | +3.70% | +0.013 |
| 2026-05-29 | **-5.10%** | -1.58% | -3.52% | -0.005 |
| 2026-06-05 | -0.77% | -1.39% | +0.62% | -0.015 |
| 2026-06-12 | **+9.80%** | +3.00% | +6.80% | -0.013 |

### Top 10 Sub-Factors by IC

| Rank | Factor Name | Mean IC | Win Rate |
|------|-------------|---------|----------|
| 1 | d3_std_amt_10 (成交额波动低波) | +0.0932 | 69.2% |
| 2 | d6_argmax_close_60 (60日新高) | +0.0770 | 76.9% |
| 3 | d2_neg_skew_tr_20 (换手率负偏度) | +0.0729 | 84.6% |
| 4 | d6_argmax_close_120 (120日新高) | +0.0710 | 76.9% |
| 5 | d2_neg_kurt_ret_60 (收益率负峰度) | +0.0688 | 76.9% |
| 6 | d1_decay_corr_ca_20_5 (价额相关性衰减) | +0.0519 | 76.9% |
| 7 | d4_corr_close_amt_20 (价量相关性) | +0.0478 | 76.9% |
| 8 | d4_mean_ret_20 (20日均收益) | +0.0434 | 69.2% |
| 9 | d4_delta_close_20_r_mean_60 (价格标准化变化率) | +0.0394 | 69.2% |
| 10 | d3_delta_amt_20 (成交额变化) | +0.0377 | 84.6% |

### Stock Picks for 2026-06-22

Top 5 of 20 selected stocks (full list in `results/v20_full_results.json`):

| Rank | Code | Name | Price | Composite |
|------|------|------|-------|-----------|
| 1 | sz.002185 | 天华新能 | ¥20.44 | +0.80 |
| 2 | sh.600392 | 盛和资源 | ¥34.48 | +0.70 |
| 3 | sz.300861 | 美畅股份 | ¥25.40 | +0.69 |
| 4 | sh.600906 | 财达证券 | ¥7.86 | +0.64 |
| 5 | sz.000519 | 中兵红箭 | ¥22.37 | +0.62 |

---

## How to Use 使用方法

### Prerequisites

- Python 3.9+
- Access to the qsearch data environment (for DataProvider)
- CSI500 price data + tushare daily_basic
- Forward returns data (`fwd_ret_5d.parquet`)
- Industry classification map (`industry_map_v9.json`)

### Running

```bash
# From the qsearch project directory
cd qsearch/
.venv/bin/python v20_alpha_system_deliverable/code/run.py
```

The system will:
1. Load CSI500 price data + fundamental data
2. Compute all 54 factors (cached after first run)
3. Run weekly backtest (13 weeks)
4. Generate stock picks for the target date
5. Save results to `results/v20_full_results.json`

### Configuration

Edit `code/config.py` to change:
- `TEST_START` — backtest start date
- `N_PICKS` — number of stocks to select (default: 10)
- `PRICE_END` — data end date
- `FWD_RET_CLIP_PCT` — winsorization threshold
- `USE_CACHE` — toggle factor value caching

---

## Applicable Scenarios & Risk Warnings 适用场景与风险提示

### Suitable Market Conditions

- **Trend-following markets**: D6 (新高/新低) performs best in trending markets
- **Low-correlation environments**: Multi-direction composite benefits from orthogonal signals
- **CSI500 universe**: System designed for mid-cap Chinese stocks

### Risk Warnings

1. **Drawdown risk**: The system experienced a -10.6% single-week drawdown (Mar 27 2026)
2. **IC decay**: Average factor IC is near zero (-0.0034) — individual factors have weak
   predictive power; alpha comes from multi-direction diversification
3. **Direction D2 needs sign correction**: Skew/kurt factors show negative IC as a group —
   individual strong sub-factors should be used instead
4. **Period dependency**: Results are from a 13-week out-of-sample test; performance in
   different market regimes may vary significantly
5. **Transaction costs not included**: Weekly rebalancing with top-10 selection implies
   moderate turnover; real trading costs will reduce net returns

### Known Issues

- D2方向整体IC为负，需要筛选子因子使用
- D3的neg_decay类因子全部大幅负IC（-0.07到-0.11），表明当前市场衰减信号失效
- 平均因子IC接近零，说明单因子预测力弱，组合收益依赖多方向多样化
- 换手率数据依赖tushare daily_basic的 `turnover_rate_f` 字段

---

## References 参考文献

1. Harvey & Siddique (2000) — Conditional Skewness in Asset Pricing Tests
2. Amaya et al. (2015) — Does Realized Skewness Predict the Cross-Section of Equity Returns?
3. George & Hwang (2004) — The 52-Week High and Momentum Investing
4. WorldQuant 101 Alpha Factor Set
5. Jegadeesh & Titman (1993) — Returns to Buying Winners and Selling Losers
6. Novy-Marx (2012) — Is Momentum Really Momentum?

---

*Generated: 2026-06-24 | Codex Auto-generated Alpha Research System*
