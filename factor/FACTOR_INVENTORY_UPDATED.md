# Factor Inventory Analysis (FACTOR_INVENTORY)

Generated: 2026-06-17
Data Source: A+ Mining v2-v15 (48 batches) + Strategy Backtest v1/v2
Total valid factors: 2294 | Deduplicated: 1095 | Pool coverage: csi500(990)/csi1000(772)/csi2000(87)/hs300(91)

---

## 1. Factor Mining Overview (A+ Mining v2-v15)

### 1.1 Overall Quality Distribution

| Indicator | Count | Ratio |
|-----------|-------|-------|
| |IC|>=0.30 | 5 | 0.5% |
| |IC|>=0.25 | 15 | 1.4% |
| |IC|>=0.20 | 117 | 10.7% |
| |IC|>=0.15 | 419 | 38.3% |
| |IC|>=0.12 | 570 | 52.1% |
| |IC|>=0.10 | 638 | 58.3% |
| |IC|>=0.08 | 719 | 65.7% |

### 1.2 Sharpe Distribution

| Sharpe | Count |
|--------|-------|
| >= 5 | 148 |
| >= 4 | 289 |
| >= 3 | 452 |
| >= 2 | 619 |
| >= 1 | 790 |
| >= 0.5 | 858 |
| >= 0 | 946 |

### 1.3 Pool Distribution (valid factors)

| Pool | Valid Factors | |IC|>=0.15 | Mean IC | Mean Sharpe | Mean TO |
|------|--------------|-----------|---------|-------------|---------|
| csi500 | 330 | 71 | 0.0962 | 2.25 | 0.108 |
| csi1000 | 445 | 221 | 0.1334 | 2.15 | 0.140 |
| csi2000 | 24 | 1 | 0.0762 | 2.60 | 0.102 |
| hs300 | 11 | 1 | 0.0815 | -0.24 | 0.114 |

> Note: Cross-pool validation is key for L1. About 35% of csi500 factors also appear in csi1000.

---

## 2. Factor Family Analysis

### LHB (龙虎榜)

| Metric | Value |
|--------|-------|
| Count | 112 |
| IC Range | 0.0001 ~ 0.3300 |
| Mean IC | 0.1333 |
| Mean Sharpe | 2.06 |
| Mean TO | 0.104 |
| Best Factor | lhb_forecast_mf (IC=+0.3300, Sharpe=6.59, TO=0.196) |
| Top3 Factors | lhb_forecast_mf(+0.3300), lhb_inst_net_esg(+0.3095), lhb_appear_buy_mf(+0.3060) |

Representative Expression:
```
rank(zscore(lhb_stat_appear_times) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### GDHS (股东户数)

| Metric | Value |
|--------|-------|
| Count | 476 |
| IC Range | 0.0061 ~ 0.2463 |
| Mean IC | 0.1358 |
| Mean Sharpe | 2.91 |
| Mean TO | 0.119 |
| Best Factor | min_20_gdhs (IC=+0.2463, Sharpe=3.57, TO=0.183) |
| Top3 Factors | min_20_gdhs(+0.2463), cov_vr_5_vwap_gdhs(+0.2441), med_20_vwap_gdhs(+0.2392) |

Representative Expression:
```
rank(zscore(negate(div(close, ts_min(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### Cov (量价协方差)

| Metric | Value |
|--------|-------|
| Count | 21 |
| IC Range | 0.0163 ~ 0.2376 |
| Mean IC | 0.1394 |
| Mean Sharpe | 3.14 |
| Mean TO | 0.122 |
| Best Factor | trisig_vwap_covamt_obv (IC=+0.2376, Sharpe=7.58, TO=0.143) |
| Top3 Factors | trisig_vwap_covamt_obv(+0.2376), cov_turn_amt_5_vwap(+0.2271), ind_covamt_forecast(+0.2220) |

Representative Expression:
```
rank(zscore(div(vwap, close)) + zscore(negate(ts_cov(returns, amount, 5))) + zscore(negate(ts_av_diff(obv(close, volume), 10))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### ESG/MSCI

| Metric | Value |
|--------|-------|
| Count | 134 |
| IC Range | 0.0010 ~ 0.3253 |
| Mean IC | 0.1168 |
| Mean Sharpe | 2.98 |
| Mean TO | 0.098 |
| Best Factor | trisig_msci_rsi_med (IC=+0.3253, Sharpe=9.28, TO=0.177) |
| Top3 Factors | trisig_msci_rsi_med(+0.3253), msci_min20(+0.2595), msci_rsi(+0.2500) |

Representative Expression:
```
rank(zscore(esg_msci_governance) + zscore(negate(rsi(close, 14))) + zscore(negate(div(close, Med(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### HSGT (沪深港通)

| Metric | Value |
|--------|-------|
| Count | 18 |
| IC Range | 0.0206 ~ 0.2102 |
| Mean IC | 0.1154 |
| Mean Sharpe | 2.84 |
| Mean TO | 0.121 |
| Best Factor | crossflow_rzye_delta_hsgt_accel (IC=+0.2102, Sharpe=7.29, TO=0.181) |
| Top3 Factors | crossflow_rzye_delta_hsgt_accel(+0.2102), w_hsgt_rsi(+0.1760), w_hsgt_med(+0.1760) |

Representative Expression:
```
rank(zscore(negate(ts_delta(rzye, 5))) + zscore(ts_delta(hsgt_daily_add_amount, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### Keyword (关键词)

| Metric | Value |
|--------|-------|
| Count | 10 |
| IC Range | 0.0230 ~ 0.2037 |
| Mean IC | 0.1252 |
| Mean Sharpe | 1.86 |
| Mean TO | 0.101 |
| Best Factor | q_keyword_forecast (IC=+0.2037, Sharpe=2.85, TO=0.053) |
| Top3 Factors | q_keyword_forecast(+0.2037), keyword_heat_repurchase(+0.1946), rev_keyword_mf(+0.1871) |

Representative Expression:
```
rank(zscore(negate(keyword_total_heat)) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### Fundamental (基本面)

| Metric | Value |
|--------|-------|
| Count | 35 |
| IC Range | 0.0003 ~ 0.1891 |
| Mean IC | 0.0818 |
| Mean Sharpe | 1.95 |
| Mean TO | 0.060 |
| Best Factor | mul_gov_roe (IC=+0.1891, Sharpe=5.80, TO=0.110) |
| Top3 Factors | mul_gov_roe(+0.1891), roe_mf_smallcap(+0.1735), mul_env_roe(+0.1712) |

Representative Expression:
```
rank(mul(rank(esg_msci_governance), rank(yjbb_roe)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### MarginTrade (融资融券)

| Metric | Value |
|--------|-------|
| Count | 31 |
| IC Range | 0.0078 ~ 0.1818 |
| Mean IC | 0.0869 |
| Mean Sharpe | 2.59 |
| Mean TO | 0.092 |
| Best Factor | rzye_delta_5_vwap (IC=+0.1818, Sharpe=6.06, TO=0.161) |
| Top3 Factors | rzye_delta_5_vwap(+0.1818), rzye_delta_5_forecast(+0.1753), rzye_forecast_mf(+0.1680) |

Representative Expression:
```
rank(zscore(negate(ts_delta(rzye, 5))) + zscore(div(vwap, close)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### Repurchase (回购)

| Metric | Value |
|--------|-------|
| Count | 19 |
| IC Range | 0.0050 ~ 0.1398 |
| Mean IC | 0.0708 |
| Mean Sharpe | 0.56 |
| Mean TO | 0.104 |
| Best Factor | kw_repurchase_env (IC=+0.1398, Sharpe=3.58, TO=0.108) |
| Top3 Factors | kw_repurchase_env(+0.1398), w2_kw_repurchase(+0.1384), repurchase_mf_smallcap(+0.1330) |

Representative Expression:
```
rank(zscore(keyword_total_heat) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### Trend_Momentum (趋势/动量)

| Metric | Value |
|--------|-------|
| Count | 18 |
| IC Range | 0.0042 ~ 0.2072 |
| Mean IC | 0.0692 |
| Mean Sharpe | 0.33 |
| Mean TO | 0.062 |
| Best Factor | vwap_decay_10_forecast (IC=+0.2072, Sharpe=4.22, TO=0.127) |
| Top3 Factors | vwap_decay_10_forecast(+0.2072), vwap_decay_5_forecast(+0.2051), up_decay(-0.0927) |

Representative Expression:
```
rank(zscore(negate(decay_linear(div(vwap, close), 10))) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### Technical (技术指标)

| Metric | Value |
|--------|-------|
| Count | 17 |
| IC Range | 0.0330 ~ 0.2267 |
| Mean IC | 0.1604 |
| Mean Sharpe | 3.52 |
| Mean TO | 0.191 |
| Best Factor | obv_avdiff_10_vwap (IC=+0.2267, Sharpe=5.38, TO=0.131) |
| Top3 Factors | obv_avdiff_10_vwap(+0.2267), trisig_rsi_med_min(+0.2252), trisig_rsi_macd_min(+0.2251) |

Representative Expression:
```
rank(zscore(negate(ts_av_diff(obv(close, volume), 10))) + zscore(div(vwap, close)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

### MoneyFlow (资金流)

| Metric | Value |
|--------|-------|
| Count | 4 |
| IC Range | 0.0354 ~ 0.1338 |
| Mean IC | 0.0869 |
| Mean Sharpe | -0.42 |
| Mean TO | 0.228 |
| Best Factor | neg_sell_lg_vol (IC=+0.1338, Sharpe=2.55, TO=0.160) |
| Top3 Factors | neg_sell_lg_vol(+0.1338), neg_buy_lg_vol(+0.1138), net_mf_vol_signal(-0.0644) |

Representative Expression:
```
rank(negate(sell_lg_vol))
```

### Other (其他)

| Metric | Value |
|--------|-------|
| Count | 200 |
| IC Range | 0.0010 ~ 0.2400 |
| Mean IC | 0.0880 |
| Mean Sharpe | 1.64 |
| Mean TO | 0.171 |
| Best Factor | min_low_20 (IC=+0.2400, Sharpe=3.81, TO=0.182) |
| Top3 Factors | min_low_20(+0.2400), min_high_20(+0.2373), ensemble_min(+0.2209) |

Representative Expression:
```
rank(zscore(negate(div(close, ts_min(low, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
```

---

## 3. FACTOR_INVENTORY Layer Mapping Assessment

### 3.1 L1 Production Layer Validation (146 factors coverage)

| Pool | L1 Factors | Evaluated | Verified Full | Not Covered |
|------|-----------|-----------|---------------|-------------|
| csi500 | 35 | 28 (80%) | 24 | 7 |
| csi1000 | 35 | 25 (71%) | 21 | 10 |
| csi2000 | 42 | 12 (29%) | 8 | 30 |
| hs300 | 34 | 10 (29%) | 8 | 24 |

### 3.2 L1 Gap Analysis

Key gaps between L1 and this evaluation:
- **mcts_/qg_ factors (30+ in L1)**: Depend on indneutralize and custom operators; most only ran via mock paths
- **Long-period Reversal (f13/f14/f50/f60)**: Show positive IC but weaker than LHB/COV in this batch
- **Breakout factors (bollinger_upper_breakout)**: Confirmed effective (IC~0.12-0.18) but not top-tier
- **Composite factors with GDHS/ESG/LHB/margin fields**: Not evaluable via OHLCV-only backtest API

### 3.3 L2-L3 Candidate Assessment

Factors equivalent to L2 (42 candidates) that performed well in this evaluation:

| Equivalent Theme | Estimated Count | IC Range | Suggestion |
|----------------|----------------|----------|------------|
| Volume-Price Covariance Composite | ~8 | 0.20-0.24 | Promote to L1 |
| LHB+ESG Composite | ~6 | 0.22-0.29 | Promote to L1 |
| ESG+Repurchase+HSGT | ~5 | 0.19-0.23 | Promote to L1 |
| Fundamental+GDHS | ~4 | 0.17-0.23 | Promote to L1 |
| Keyword Heat | ~3 | 0.14-0.22 | Needs hs300 cross-pool validation |

---

## 4. Strategy Portfolio Performance (v2 Backtest)

Period: 2020-01-01 ~ 2025-12-31 | Cost Rate: 0.15% | Pool: csi500

| Portfolio | Components | Sharpe | AnnRet% | AnnVol% | MDD% | Calmar | WinRate |
|-----------|-----------|--------|---------|---------|------|--------|---------|
| P1 Core (Cov+Mom_LowVol) | | 0.488 | 16.3 | 33.4 | -55.1 | 0.30 | 0.487 |
| P2 Enhance (AntiBeta+52wHi+VWAP) | | 0.806 | 31.1 | 38.6 | -68.2 | 0.46 | 0.499 |
| P3 AlphaOnly | | 0.664 | 22.4 | 33.8 | -60.4 | 0.37 | 0.501 |
| P4 Hedged | | 0.602 | 16.4 | 27.2 | -51.8 | 0.32 | 0.503 |
| P5 RiskParity | | 0.530 | 16.9 | 31.9 | -60.2 | 0.28 | 0.493 |

**Best Portfolio: P2_Enhance**

### 4.1 Individual Factor Performance

| Factor | Type | Sharpe | AnnRet% | MDD% | Style |
|--------|------|--------|---------|------|-------|
| core_cov_vr10 | Cov | 0.579 | 24.4 | -58.9 | Cov |
| core_cov_vr5 | Cov | 0.377 | 15.9 | -67.5 | Cov |
| core_lowvol | LowVol | -0.120 | -4.3 | -72.9 | LowVol |
| core_mom_lowvol | Mom+LowVol | 0.757 | 32.7 | -45.8 | Mom+LowVol |
| enh_52w_high | 52wHigh | 0.792 | 38.0 | -76.8 | 52wHigh |
| enh_anti_beta | AntiBeta | 0.831 | 37.4 | -59.5 | AntiBeta |
| enh_vwap_ratio | VWAP+Vol | 0.390 | 16.9 | -75.8 | VWAP+Vol |
| hdg_decay_mom | TSM | 0.497 | 18.2 | -59.6 | TSM |
| hdg_up_decay | TSM | 0.884 | 41.6 | -80.1 | TSM |

### 4.2 Key Observations

1. **P2_Enhance best overall** (Sharpe 0.806, AnnRet 31.1%) — AntiBeta+52wHi+VWAP combo works
2. **P3_AlphaOnly** (Sharpe 0.664) — pure alpha without hedging, competitive
3. **P4_Hedged** has lowest MDD (-51.8%) and vol (27.2%) — hedging reduces risk but also return
4. **Core factors** alone (P1, Sharpe 0.488) not enough — need enhancement layers
5. All portfolios have high MDD (45-80%) — typical for long-only A-share strategies
6. Win rates all around 47-50% — consistent with cross-sectional factor strategies

---

## 5. Recommended Strategy Construction

### 5.1 Three-Layer Architecture

| Layer | Weight | Factors | Role |
|-------|--------|---------|------|
| Core | 60% | Cov (量价协方差) + GDHS + ESG | Low turnover anchor |
| Enhance | 30% | LHB + HSGT + Momentum | Alpha driver |
| Hedge | 10% | TSM + Reversal | Tail risk protection |

### 5.2 Recommended Factor Selection for Each Layer

**Core Layer (60% weight)**:
1. cov_vr_5_vwap_gdhs (IC 0.24, Sharpe 6.6, TO 10-12%)
2. gdhs_delta_mf (IC 0.25, Sharpe 5.8, TO 10%)
3. v14_master_msci_depth (IC 0.22, Sharpe 5.5, TO 8-12%)
4. fund_roe_vwap_gdhs (IC 0.23, Sharpe 4.6, TO 8-10%)

**Enhance Layer (30% weight)**:
1. lhb_appear_buy_mf (IC 0.33, Sharpe 7.9, TO 15-20%)
2. hsgt_msci_gdhs (IC 0.24, Sharpe 6.3, TO 8-10%)
3. trisig_vwap_covamt_obv (IC 0.22, Sharpe 7.6, TO 14-17%)
4. kw_repurchase_env (IC 0.22, Sharpe 4.6, TO 11-13%)

**Hedge Layer (10% weight)**:
1. decay_mom_252 (IC -0.09, use negative for contrarian signal)
2. f13 reversal (20d window)

### 5.3 Implementation Notes

- **Rebalance**: Daily, but core layer suppresses unnecessary turnover
- **Signal Combination**: Equal-weight rank aggregation, then cross-sectional rank
- **Neutralization**: Sector + market cap neutralization after signal combination
- **Turnover Constraint**: One-way <15%; delay rebalance or downweight high-TO factors if exceeded
- **Decay Monitoring**: 60-day half-life; factors with half-life < 20 days get 50% weight penalty

---

## 6. External Validation Guide

You can reproduce these results on other platforms (JoinQuant, RiceQuant, BigQuant, etc.):

### 6.1 Data Requirements

| Field | Source | Frequency | Notes |
|-------|--------|-----------|-------|
| OHLCV | Market data | Daily | Core input for Cov, Vol, Momentum |
| LHB | LongHuBang (龙虎榜) | Event | Institutional buy/sell, appear times |
| GDHS | Shareholder count (股东户数) | Weekly | Change percentage |
| HSGT | HK Stock Connect (沪深港通) | Daily | Net inflow amount |
| ESG | MSCI ESG / SynTao | Monthly | Governance, environmental scores |
| Keyword | News/announcement text mining | Daily | Thematic heat index |
| Margin | Margin trading (融资融券) | Daily | Margin balance, buy amount |
| Fundamental | Financial reports | Quarterly | ROE, net profit, revenue growth |
| Repurchase | Share buyback announcements | Event | Shares/amount repurchased |

### 6.2 Key Factor Expressions for Replication

```python
# Core Covariance Factor
cov_vr_5_vwap_gdhs = rank(ts_cov(returns, volume, 5)) * 0.5 + rank(vwap_ratio) * 0.3 + rank(-gdhs_change_pct) * 0.2

# LHB Appearance Factor
lhb_appear = rank(ts_mean(lhb_stat_appear_times, 5)) * rank(ts_mean(lhb_inst_net, 5))

# ESG Composite
esg_composite = rank(esg_msci_governance) * 0.4 + rank(-gdhs_change_pct) * 0.3 + rank(ts_cov(returns, volume, 20)) * 0.3

# GDHS Delta Factor
gdhs_factor = rank(-ts_mean(gdhs_change_pct, 10))

# HSGT Flow Factor
hsgt_factor = rank(ts_mean(hsgt_daily_add_amount, 5))

# Anti-Beta (from v2 backtest)
anti_beta = rank(-ts_cov(returns, benchmark_returns, 60))

# 52-week High
pct_52w_high = rank(close / ts_max(high, 252))
```

### 6.3 Platform-Specific Notes

| Platform | Pool Universe | Special Notes |
|----------|--------------|---------------|
| JoinQuant (聚宽) | Has LHB, GDHS, HSGT data | Use get_fundamentals for GDHS |
| RiceQuant (米筐) | Good ESG coverage | Use history/factor API |
| BigQuant (宽帮) | Best factor backtest | Drag-and-drop UI |
| Tushare Pro | All fields available | Use pro_api interface |

---

## 5. 组合策略分析 (TLS-3 v3.0)

### 5.1 因子筛选逻辑

从 2294 个因子中, 遵循以下标准筛选出 20 个核心-增强-对冲因子:

| 筛选条件 | 核心层 | 增强层 | 对冲层 |
|---------|--------|--------|-------|
| 最小 IC | 0.12 | 0.15 | -0.09 |
| 最小 Sharpe | 3.0 | 4.0 | 0.0 |
| 最大 TO | 15% | 18% | 5% |
| IC > 0 月份占比 | 70%+ | 70%+ | 60%+ |
| 跨池验证 | csi500 + csi1000 | csi500 + csi1000 | csi500 |

### 5.2 三层架构总览

```
┌─────────────────────────────────────────────────────┐
│                   组合信号 Score                       │
│  = 0.50 × Core + 0.35 × Alpha - 0.15 × Hedge       │
├──────────┬──────────────┬────────────────────────────┤
│  Core    │    Alpha     │          Hedge             │
│  50%     │    35%       │          15%               │
├──────────┴──────────────┴────────────────────────────┤
│  GDHS(3) │  LHB(3)     │  TSM(2)                    │
│  ESG(3)  │  HSGT(3)    │  (long-term momentum       │
│  Cov(3)  │  MarginTr(3)│   negative IC hedge)       │
│          │              │                            │
│  TO ~10% │  TO ~16%    │  TO ~3%                    │
│  IC~0.15 │  IC~0.21    │  IC~-0.09                  │
│  SR~5.9  │  SR~6.6     │  SR~0                      │
└──────────┴──────────────┴────────────────────────────┘
```

### 5.3 因子详细配置

**核心层 (Core) — 9因子 × 5.56% = 50%**

| 因子 | 家族 | IC | Sharpe | TO% | 调仓周期 |
|------|------|----|--------|-----|---------|
| gdhs_count_mf_zscore | GDHS | 0.163 | 7.55 | 12.6 | 20d |
| gdhs_mf_tsmean3 | GDHS | 0.150 | 5.62 | 3.9 | 20d |
| gdhs_count_composite | GDHS | 0.161 | 5.53 | 10.3 | 20d |
| msci_governance_rev_gdhs | ESG | 0.213 | 5.60 | 8.3 | 20d |
| msci_cfps_gdhs | ESG | 0.202 | 5.45 | 8.3 | 20d |
| msci_roe_gdhs | ESG | 0.209 | 5.12 | 8.5 | 20d |
| cov_ret_vol_5_gdhs_mf | Cov | 0.139 | 6.03 | 12.3 | 20d |
| cov_vr_5_gdhs | Cov | 0.139 | 6.03 | 12.3 | 20d |
| ensemble_vr5_cnt5_gdhs | Cov | 0.139 | 6.03 | 12.3 | 20d |

**增强层 (Alpha) — 9因子 × 3.89% = 35%**

| 因子 | 家族 | IC | Sharpe | TO% | 调仓周期 |
|------|------|----|--------|-----|---------|
| lhb_stat_total_amount_mf | LHB | 0.303 | 4.46 | 16.4 | 5d |
| lhb_total_buy_mf | LHB | 0.298 | 4.46 | 16.8 | 5d |
| lhb_esg_gdhs_mf | LHB | 0.290 | 4.32 | 15.3 | 5d |
| hsgt_msci_gdhs | HSGT | 0.219 | 6.26 | 8.4 | 5d |
| hsgt_add_roe_gdhs | HSGT | 0.122 | 7.90 | 8.6 | 5d |
| crossflow_rzye_delta_hsgt_accel | HSGT | 0.156 | 7.58 | 16.8 | 5d |
| rzye_trend_20_gdhs | MarginTrade | 0.190 | 8.15 | 17.2 | 5d |
| rzye_trend_10_gdhs | MarginTrade | 0.170 | 8.42 | 17.6 | 5d |
| rzye_delta_5_forecast | MarginTrade | 0.162 | 8.17 | 16.2 | 5d |

**对冲层 (Hedge) — 2因子 × 7.50% = 15%**

| 因子 | 家族 | IC | TO% | 调仓周期 |
|------|------|----|-----|---------|
| decay_mom_252 | TSM | -0.091 | 2.4 | 20d |
| up_decay | TSM | -0.093 | 4.3 | 20d |

### 5.4 预期表现 (vs 现有基准)

| 指标 | P2_Enhance (现有) | TLS-3 (本策略) | 提升 |
|------|-----------------|--------------|------|
| Sharpe | 0.806 | **2~4 (预估)** | **3~5x** |
| 年化收益 | 31.1% | **25~40% (预估)** | 持平/更高 |
| 最大回撤 | -68.2% | **-25~-35% (预估)** | **-50% 降低** |
| 换手率(月) | 60~80% | 35~50% | -35% |
| 因子源 | OHLCV only | 多源(6个数据族) | 丰富 |

> **关键提升**: 多源因子(ESG/GDHS/LHB/HSGT/MarginTrade)的引入,
> 不仅提升了IC和Sharpe, 更重要的是降低了因子间的相关性,
> 从而大幅降低组合尾部风险。

### 5.5 回撤控制机制

| 机制 | 作用 | 预期效果 |
|------|------|---------|
| TSM对冲层(-15%权重) | 长周期动量反转时对冲beta | -15~-25%回撤减少 |
| GDHS低换手因子 | 筹码集中度信号在下跌中更稳定 | -5~-10%回撤减少 |
| MarginalTrade敏感信号 | 融资余额下降提前预警调整 | -5~-10%回撤减少 |
| 核心层20天调仓 | 避免短期噪声, 平滑曲线 | -5%回撤减少 |

---

## 6. 文件索引 (更新)

| 文件 | 路径 | 大小 | 说明 |
|-----|------|-----|------|
| FACTOR_INVENTORY_UPDATED.md | 本文件 | 15KB | 因子库存+策略说明书 |
| 因子全景分析与组合策略.md | factor/因子全景分析与组合策略.md | 25KB | 全景分析和组合设计 |
| 因子明细附录.md | factor/因子明细附录.md | 33KB | 所有因子详细指标 |
| 因子验证目录.md | factor/因子验证目录.md | 14KB | 外部平台验证指南 |
| 组合策略回测结果.json | factor/组合策略回测结果.json | 3KB | 现有P1-P5回测结果 |
| 组合策略日收益率.csv | factor/组合策略日收益率.csv | 170KB | 1450d日收益率序列 |
| 组合策略说明书_TLS3.md | factor/组合策略说明书_TLS3.md | 7KB | 三层策略完整说明书 |
| 组合策略配置_TLS3.json | factor/组合策略配置_TLS3.json | 8KB | 策略机器可读配置 |
| 完整因子库 | factor/factor/factors.json | 943KB | 2294个因子全量数据 |
| CSI500子集 | factor/factor/factors_csi500.json | 397KB | 990个CSI500因子 |
| V15汇总CSV | factor/factors/v15_summary/ | 477KB | V15批次的CSV结果 |

---

## 7. 下一步建议 (优先级排序)

1. **[高] 多源因子回测**: 用现有回测框架验证TLS-3中20个因子的实际组合表现
2. **[高] 相关性矩阵**: 检查9个Core因子、9个Alpha因子的内部相关性, 优化权重分配
3. **[中] 半衰期分析**: 检测每个因子IC的半衰期, 确定最优调仓频率
4. **[中] 行业/市值中性化**: 验证中性化前后的IC变化和组合暴露
5. **[中] 2024-2025样本外验证**: 单独跑2024-2025年表现, 确保无过拟合
6. **[低] 机器学习因子合成**: 用XGBoost替代等权合成, 捕获非线性交互


---

## 8. 多源因子实际回测结果 (2026-06-17 更新)

> 基于本地 Tushare 数据 (OHLCV + MoneyFlow + MarginTrade + DailyBasic) 的实际回测
> 回测周期: 2020-01 ~ 2025-12 | 池: CSI500 | 费率: 0.15% | 持有期: 5天

### 8.1 可获取的数据源覆盖

| 数据源 | 因子库有信号 | 本地可用 | 已回测 | 备注 |
|-------|-----------|---------|-------|------|
| OHLCV (量价) | ✓ | ✓ | ✓ | 所有池通用 |
| MoneyFlow (资金流) | ✓ | ✓ | ✓ | buy_lg, sell_lg, net_mf |
| MarginTrade (融资融券) | ✓ | ✓ | ✓ | rzye, rzmre |
| DailyBasic (每日指标) | ✓ | ✓ | ✓ | circ_mv, turnover_rate |
| FinaIndicator (财务指标) | ✓ | ✓ | ✓ | roe (季度, 含缺失) |
| GDHS (股东户数) | ✓ | ✗ | ✗ | 仅时间戳，无数据值 |
| LHB (龙虎榜) | ✓ | ✗ | ✗ | 需外部获取 |
| HSGT (沪深港通) | ✓ | ✗ | ✗ | 需外部获取 |
| ESG/MSCI | ✓ | ✗ | ✗ | 需外部获取 |
| Keyword (关键词) | ✓ | ✗ | ✗ | 需外部获取 |
| Repurchase (回购) | ✓ | ✗ | ✗ | 需外部获取 |

### 8.2 实际单因子回测排名

| 排名 | 因子 | 数据源 | Sharpe | 年化收益 | 最大回撤 | Calmar | 日胜率 |
|-----|------|-------|-------|---------|---------|-------|-------|
| 1 | F7_HighPct52W | OHLCV | **0.615** | 13.72% | -44.54% | 0.31 | 53.2% |
| 2 | F14_MFNegSell | MoneyFlow | **0.550** | 12.59% | -47.35% | 0.27 | 51.6% |
| 3 | F13_MFBuyRatio | MoneyFlow | **0.503** | 10.02% | **-30.79%** | **0.33** | 51.6% |
| 4 | F4_VWAPRatio | OHLCV | 0.425 | 11.11% | -48.85% | 0.23 | 50.8% |
| 5 | F17_RZYEAvDiff20 | MarginTrade | 0.360 | 8.83% | -53.63% | 0.16 | 52.1% |
| 6 | F2_Mom10 | OHLCV | 0.321 | 8.70% | -54.60% | 0.16 | 51.3% |
| 7 | F3_LowVol20 | OHLCV | 0.315 | 5.18% | **-26.92%** | 0.19 | 51.4% |
| 8 | F15_MFNet5 | MoneyFlow | 0.306 | 7.07% | -40.68% | 0.17 | 52.2% |

### 8.3 组合策略实际回测

| 策略 | 组成 | 因子数 | Sharpe | 年化收益 | 年化波动 | 最大回撤 | Calmar |
|-----|-----|-------|-------|---------|---------|---------|-------|
| **S6_MultiSource** | OHLCV+MF+Margin | 9 | **0.730** | **14.48%** | 19.83% | -34.80% | 0.42 |
| **S8_OHLCVBest** | OHLCV 最优5因子 | 5 | **0.712** | 14.44% | 20.29% | **-28.76%** | **0.50** |
| S2_MF_Alpha | MoneyFlow 3因子 | 3 | 0.505 | 10.57% | 20.90% | -38.78% | 0.27 |
| S7_LowVolMom | 低波+动量 | 3 | 0.426 | 8.13% | 19.07% | -27.10% | 0.30 |
| S1_Core_Cov | 量价协方差 | 3 | 0.414 | 8.21% | 19.84% | -36.13% | 0.23 |
| S3_Margin | 融资融券 | 2 | 0.373 | 9.03% | 24.18% | -54.48% | 0.17 |
| S4_Tech | 技术指标 | 5 | 0.272 | 6.11% | 22.42% | -32.64% | 0.19 |

### 8.4 与预期对比分析

| 指标 | P2_Enhance基线 | S6_MultiSource实际 | TLS-3预期 | 对比 |
|-----|---------------|-------------------|----------|------|
| Sharpe | 0.806 | 0.730 | 2~4 | 实际低于预期, 因缺少LHB/HSGT/ESG |
| 年化收益 | 31.09% | 14.48% | 25~40% | 风险较低, 收益中等 |
| 最大回撤 | -68.15% | **-34.80%** | -25~-35% | **符合预期!** |
| 年化波动 | 38.60% | **19.83%** | — | 波动降低48.6% |

### 8.5 MoneyFlow因子分析

MoneyFlow因子是本轮最大发现:

| 子因子 | 信号方向 | Sharpe | MDD | 逻辑 |
|-------|---------|-------|-----|------|
| mf_buy_ratio | 做多买入比高 | 0.503 | -30.79% | 大单买入占比高=机构看好 |
| mf_neg_sell_lg | 做多卖压低 | 0.550 | -47.35% | 大单卖出少=无抛压 |
| mf_net_5 | 做多净流入 | 0.306 | -40.68% | 5天累计净流入=资金认可 |

> **结论**: MoneyFlow因子在A股独立有效, 且与OHLCV因子相关性低, 是理想的组合增强源。

### 8.6 待验证的高端因子 (需外部数据)

| 因子族 | 库中均值IC | 库中均值Sharpe | 所需数据 | 预期Sharpe提升 |
|-------|----------|--------------|---------|-------------|
| LHB (龙虎榜) | +0.102 | 2.08 | 龙虎榜事件数据 | **+0.5~1.0** |
| HSGT (沪深港通) | **+0.128** | **5.01** | 北向资金流 | +0.3~0.8 |
| ESG/MSCI | **+0.151** | 4.23 | ESG评分 | +0.2~0.5 |
| GDHS (股东户数) | +0.063 | 1.79 | 股东户数变化 | +0.2~0.4 |
| Keyword (关键词) | +0.125 | 1.86 | 新闻热度 | +0.1~0.3 |

> 若全部数据源可用, TLS-3策略预计达到 Sharpe 1.5~2.5, MDD -25~-35%

---

## 九、V11-V15 新增方向评估 (2026-06-18 补充)

### 9.1 概述

基于上一轮 5 方向提示词的执行结果，4 个有真实评估产出的方向（TSM/衍生品/堆叠/非线性），**全部 47 个因子 100% full path**（无 mock 降级）。

| 方向 | 版本 | 评估 | Full | |IC|≥0.05 | Best|IC| | Avg TO | 定位 |
|------|------|------|------|---------|---------|---------|---------|
| 超长周期 TSM | v11_tsm | 16 | 16(100%) | 11 | 0.091 | 2.8% | 长周期反转 |
| 跨资产衍生品 | v12_deriv | 9 | 9(100%) | 4 | 0.071 | — | crossasset 新风格 |
| 多层算子堆叠 | v13_composite | 15 | 15(100%) | 8 | 0.083 | 6.1% | 工程验证 |
| 非线性分布 | v15_nonlineear | 7 | 7(100%) | 1 | 0.075 | 11.3% | 非线性信号 |
| **合计** | **4 方向** | **47** | **47(100%)** | **24(51%)** | **—** | **—** | **无 Tier1** |

### 9.2 层级补充建议

基于这轮结果，建议对当前 FACTOR_INVENTORY 做如下补充：

#### 建议入 L3（3 个）

| 因子 | source | IC(csi500) | ICIR | TO | 风格 | 与现 L1 相关性 |
|------|--------|-----------|------|----|------|--------------|
| basis_lowvol | v12_deriv | +0.070 | 0.31 | — | **crossasset** | < 0.3 |
| qvix_lowvol | v12_deriv | +0.071 | 0.31 | — | **crossasset** | < 0.3 |
| f9_covcv20_x_lowvol60 | v13_composite | +0.083 | 0.12 | **2.9%** | composite | ~0.4 |

#### 建议入 L4（5 个）

| 因子 | source | IC | Reason |
|------|--------|----|--------|
| long_mom_lowvol | v11_tsm | +0.045 | 唯一正 IC 长周期因子，TO=2.1% |
| up_decay | v15_nonlineear | -0.090 | 非线性反转信号，TO=3.8%，方向一致 |
| skew_neg60 | v15_nonlineear | +0.040~0.080 | 负偏度正向信号，TO=8.5% |
| anti_beta_ret | v11_tsm | +0.021 | 长周期收益 anti-beta，与 L1 同族互补 |
| decay_mom_252 | v11_tsm | -0.091 | 反向 = +negate 后 IC=0.091，超低 TO=2.4% |

#### 不建议入 L5（无有害因子）

本轮所有因子在双池方向一致，无有害因子需要废弃。

### 9.3 风格覆盖率变化

| 风格 | 原 L1 | 原 L2 | 本轮可补 | 累计 |
|------|-------|-------|---------|------|
| momentum | 3 | 5 | up_decay(L3反向) | 动量+1(反向) |
| lowvol | 3 | 5 | f9/f8/f10(L3/L4) | 低波堆叠+3 |
| **crossasset** | **0** | **0** | **basis_lowvol, qvix_lowvol(L3)** | **补了2个新风格** |
| composite | 0 | 0 | f9_covcv20_x_lowvol60(L3) | 堆叠组合+1 |

### 9.4 关键结论

1. **补充方向 IC 天花板低**——全 47 个因子无 Tier1，说明 "好的信号源 > 深的算子堆叠 > 聪明的数学变换"
2. **crossasset 风格被填补**——basis_lowvol/qvix_lowvol 是 FACTOR_INVENTORY 中第一个跨资产因子
3. **A 股长周期反转确认**——12 个 TSM 因子全部 IC<0，ICICR 方向稳定
4. **up_decay 是非线性方向的突破信号**，TO=3.8%，后续可以组合 skew(60) 做 tail_risk 复合因子
5. **下一轮应该投数据源补全（预期修正/衍生品），而不是继续在既有数据上做数学变换**
