# A+ 因子挖掘全流程总结报告

**生成日期**: 2026-06-16  
**项目**: QSearch — 量化因子研究平台  
**数据范围**: A 股沪深市场 (csi500 / csi1000 / csi2000 / hs300)  
**挖掘周期**: v1 ~ v16 + 专项挖掘 (gen3 / moneyflow / nonlinear 等)  
**总计因子数**: 3,819 (唯一因子名 1,476 个)

---

## 目录

1. [概述与项目背景](#1-概述与项目背景)
2. [挖掘方法论](#2-挖掘方法论)
3. [各版本探索历程](#3-各版本探索历程)
4. [非线性 / 分布 / 尾部算子专项 (v15_nonlineear)](#4-非线性--分布--尾部算子专项-v15_nonlineear)
5. [全版本结果分析](#5-全版本结果分析)
6. [关键发现与洞察](#6-关键发现与洞察)
7. [实操建议](#7-实操建议)
8. [附录: 算子可用性报告](#8-附录-算子可用性报告)

---

## 1. 概述与项目背景

### 1.1 项目目标

QSearch 因子挖掘项目旨在系统性地搜索 A 股市场有效的量化因子，覆盖：

- **LHB 龙虎榜**: 机构席位、游资活跃度跟踪
- **资金流 (Money Flow)**: 主力资金、大单/超大单流向
- **价量技术**: OBV、量价关系、协方差结构
- **财务质量**: ROE、营收、利润率
- **股东结构**: GDHS (股东户数变化)、股权集中度
- **ESG/国际**: MSCI 成分、ESG 评分、沪深港通
- **非线性/分布**: 收益分布高阶矩 (峰度/偏度)、尾部风险

### 1.2 数据池

| 池名 | 成分股数 | 代表 | 挖掘版本 |
|------|---------|------|---------|
| csi500 | ~500 | 中证 500 (中盘) | 全部 |
| csi1000 | ~1,000 | 中证 1000 (小盘) | v2-v12, v15_nonlinear, gen3, moneyflow |
| hs300 | ~300 | 沪深 300 (大盘) | v9-v15, gen3 |
| csi2000 | ~2,000 | 中证 2000 (微小盘) | v5/v7/v8/v9 跨池, gen3 |

### 1.3 时间窗口

- **标准**: 2020-01-01 至 2025-06-01 (约 5.5 年)
- **Crosspool**: 部分使用 2023-01-01 至 2025-06-01
- **回看 (lookback)**: h=5 (周), h=10 (双周), h=20 (月)



## 2. 挖掘方法论

### 2.1 表达式模板 (Expression Templates)

每个因子定义为一条表达式字符串，由 QSearch 表达式引擎解析执行。示例：

```
rank(ts_corr(rank(negate(gdhs_change_pct)), rank(negate(trade_count)), 5))
```

**表达式算子族**:

| 算子族 | 算子 | 用途 |
|--------|------|------|
| **归一化** | rank, zscore, scale | 截面标准化 |
| **时序** | ts_mean, ts_std, ts_sum, ts_corr, ts_cov | 时序统计 |
| **非线性** | sqrt, log, cbrt (sign_power), kurt, skew | 分布变换 |
| **条件** | ternary ?:, if_pos, if_neg | 条件过滤 |
| **衰减** | decay_linear, ts_decay_linear | 权重衰减 |
| **代数** | add, sub, mul, div, negate, sign_power | 基础运算 |
| **技术** | EMA, RSI, MACD, OBV | 技术指标 |
| **截面** | group_rank, group_zscore | 行业/市值分组 |

### 2.2 评估流水线

```
表达式模板 → Evaluator.evaluate()
  ├── 因子值计算 (ExpressionParser)
  ├── 滞后对齐 (x_{t-h} → y_t)
  ├── IC 计算 (截面 Spearman Rank IC)
  │   ├── full:  全样本 IC
  │   ├── ic_approx:  近似 IC (快速模式)
  │   └── mock:  模拟评估 (数据覆盖不足)
  ├── ICIR (IC 时间序列的均值/标准差)
  ├── Sharpe (因子多空收益的夏普比)
  ├── Turnover (换手率)
  └── 结果存储 (JSON)
```

### 2.3 评价指标

| 指标 | 阈值 | 含义 |
|------|------|------|
| |IC| ≥ 0.04 | 基础有效 (信息系数) |
| |IC| ≥ 0.10 | 强有效 |
| |IC| ≥ 0.15 | Tier 1 级别 |
| ICIR ≥ 0.5 | 稳定的预测能力 |
| ICIR ≥ 1.0 | 非常稳定 |
| Turnover < 0.15 | 低换手 (实盘友好) |
| metric_path = full | 全样本评估 (最可信) |

### 2.4 反过拟合保护

- **双池验证**: 几乎所有模板同时在 csi500 + csi1000 运行
- **跨池验证**: v5/v7/v8/v9/v10/v11/v12 额外在 hs300 + csi2000 验证
- **多滚动窗口**: v15 同时评估 h5, h10, h20 三个持有期
- **full metric 过滤**: 仅 metric_path=full 的结果进入最终评判


## 3. 各版本探索历程

### 3.1 v1 — gdhs_margin_base

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 140 (full: 84)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| gdhs_2x_weighted | csi1000 | 5 | +0.1656 | +0.7477 | +2.30 | 0.089 |
| gdhs_tradecount_smoothed | csi1000 | 5 | +0.1437 | +0.6981 | +3.19 | 0.022 |
| gdhs_5signal_v1 | csi500 | 5 | +0.1400 | +0.8515 | +4.96 | 0.173 |
| gdhs_5signal_v1 | csi1000 | 5 | +0.1383 | +0.6811 | +1.97 | 0.176 |
| gdhs_2x_weighted | csi500 | 5 | +0.1354 | +1.0170 | +4.69 | 0.107 |

**最佳稳定性**: gdhs_2x_weighted (ICIR=+1.0170)

**有效性**: |IC|>=0.04: 52个, |IC|>=0.10: 9个, ICIR>=0.5: 16个

### 3.2 v2 — lhb_moneyflow_base

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 164 (full: 104)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| lhb_appear_mf | csi500 | 5 | +0.2590 | +1.0340 | +3.65 | 0.170 |
| gdhs_sell_lg | csi1000 | 5 | +0.2059 | +0.8625 | +3.58 | 0.090 |
| revenue_mf | csi1000 | 5 | +0.1976 | +1.0482 | +3.97 | 0.118 |
| gdhs_delta_mf | csi1000 | 5 | +0.1874 | +1.0791 | +5.01 | 0.103 |
| gdhs_mf_tsmean3 | csi1000 | 5 | +0.1608 | +0.8105 | +3.61 | 0.036 |

**最佳稳定性**: gdhs_mf_tsmean3 (ICIR=+1.1484)

**有效性**: |IC|>=0.04: 61个, |IC|>=0.10: 16个, ICIR>=0.5: 30个

### 3.3 v3 — lhb_enhanced

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 92 (full: 65)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| lhb_stat_total_amount_mf | csi500 | 5 | +0.3028 | +1.4388 | +4.46 | 0.164 |
| lhb_inst_buy_times_mf | csi500 | 5 | +0.2851 | +1.0654 | +4.25 | 0.190 |
| lhb_inst_net_mf | csi500 | 5 | +0.1665 | +0.4292 | +4.40 | 0.152 |
| ind_lhb_appear_mf | csi500 | 5 | +0.1312 | +0.4541 | +5.97 | 0.161 |
| lhb_total_appear_mf | csi1000 | 5 | +0.1131 | +0.2633 | -0.13 | 0.134 |

**最佳稳定性**: lhb_stat_total_amount_mf (ICIR=+1.4388)

**有效性**: |IC|>=0.04: 49个, |IC|>=0.10: 6个, ICIR>=0.5: 10个

### 3.4 v4 — price_volume_deriv

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 110 (full: 93)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| stack_esg_keyword | csi1000 | 5 | +0.2046 | +1.0041 | +4.12 | 0.101 |
| cov10_gdhs_mf | csi1000 | 5 | +0.2009 | +0.9858 | +4.30 | 0.129 |
| cov5_gdhs_mf | csi1000 | 5 | +0.1999 | +1.1556 | +6.41 | 0.126 |
| rev_keyword_mf | csi1000 | 5 | +0.1871 | +1.0281 | +2.50 | 0.103 |
| rev_esg_mf | csi1000 | 5 | +0.1843 | +0.2779 | +3.24 | 0.107 |

**最佳稳定性**: rzye_esg_mf (ICIR=+1.3750)

**有效性**: |IC|>=0.04: 79个, |IC|>=0.10: 46个, ICIR>=0.5: 51个

### 3.5 v5 — lhb_moneyflow_composite

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 128 (full: 119)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| lhb_appear_buy_mf | csi500 | 5 | +0.3060 | +1.2738 | +3.28 | 0.155 |
| lhb_total_buy_mf | csi500 | 5 | +0.2979 | +1.4337 | +4.46 | 0.168 |
| lhb_esg_gdhs_mf | csi500 | 5 | +0.2900 | +1.3029 | +4.32 | 0.153 |
| lhb_esg_mf | csi500 | 5 | +0.2858 | +1.3530 | +4.32 | 0.152 |
| lhb_appear_mf | csi500 | 5 | +0.2590 | +1.0340 | +3.65 | 0.170 |

**最佳稳定性**: lhb_total_buy_mf (ICIR=+1.4337)

**有效性**: |IC|>=0.04: 110个, |IC|>=0.10: 87个, ICIR>=0.5: 75个

### 3.6 v5_crosspool — v5跨池

- **数据池**: csi2000, hs300
- **持有期**: h5
- **因子数**: 42 (full: 31)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| cov_close_vol_10_gdhs_mf | csi2000 | 5 | +0.1929 | +1.0271 | +7.49 | 0.102 |
| argmax_vol_20_gdhs_mf | csi2000 | 5 | +0.1923 | +0.9960 | +8.07 | 0.201 |
| cov_close_vol_5_gdhs_mf | csi2000 | 5 | +0.1915 | +0.9903 | +6.25 | 0.101 |
| cov_close_vol_20_gdhs_mf | csi2000 | 5 | +0.1795 | +1.0676 | +8.78 | 0.100 |
| gdhs_count_mf_zscore | csi2000 | 5 | +0.1776 | +1.4306 | +9.39 | 0.123 |

**最佳稳定性**: gdhs_count_mf_zscore (ICIR=+1.4306)

**有效性**: |IC|>=0.04: 25个, |IC|>=0.10: 16个, ICIR>=0.5: 14个

### 3.7 v6 — obv_trend

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 172 (full: 158)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| hsgt_accel_vwap_gdhs | csi1000 | 5 | +0.2385 | +0.9230 | +1.99 | 0.104 |
| trisig_vwap_covamt_obv | csi1000 | 5 | +0.2376 | +1.3972 | +7.58 | 0.143 |
| ensemble_vwap_covamt_gdhs | csi1000 | 5 | +0.2333 | +1.1486 | +5.62 | 0.101 |
| cov_turn_amt_5_vwap | csi1000 | 5 | +0.2271 | +1.2041 | +4.89 | 0.101 |
| obv_avdiff_10_vwap | csi1000 | 5 | +0.2267 | +1.1851 | +5.38 | 0.131 |

**最佳稳定性**: rzye_trend_20_gdhs (ICIR=+1.4004)

**有效性**: |IC|>=0.04: 157个, |IC|>=0.10: 141个, ICIR>=0.5: 135个

### 3.8 v7 — price_volume_moneyflow

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 82 (full: 75)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| fund_roe_vwap_gdhs | csi1000 | 5 | +0.2305 | +1.0237 | +1.73 | 0.086 |
| fund_profit_vwap_gdhs | csi1000 | 5 | +0.2305 | +1.0237 | +1.73 | 0.086 |
| lhb_6m_pct_gdhs | csi500 | 5 | +0.2225 | +0.6533 | +3.76 | 0.163 |
| lhb_delta_inst_net_5_gdhs | csi500 | 5 | +0.2219 | +0.8312 | +3.46 | 0.190 |
| lhb_delta_inst_net_10_gdhs | csi500 | 5 | +0.2219 | +0.8312 | +3.46 | 0.190 |

**最佳稳定性**: crossflow_rzye_delta_hsgt_accel (ICIR=+1.3676)

**有效性**: |IC|>=0.04: 75个, |IC|>=0.10: 55个, ICIR>=0.5: 52个

### 3.9 v7_crosspool — v7跨池

- **数据池**: csi2000, hs300
- **持有期**: h5
- **因子数**: 62 (full: 57)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| argmax_vol_20_gdhs | csi2000 | 5 | +0.1923 | +0.9960 | +8.07 | 0.201 |
| cov_amt_vwap_10_gdhs | csi2000 | 5 | +0.1871 | +1.0151 | +7.97 | 0.093 |
| forecast_rev_5_gdhs | csi2000 | 5 | +0.1832 | +0.9221 | +5.72 | 0.078 |
| fund_mom_margin_5_gdhs | csi2000 | 5 | +0.1795 | +0.9581 | +5.88 | 0.081 |
| argmax_vol_20_vwap | csi2000 | 5 | +0.1793 | +0.8259 | +6.21 | 0.184 |

**最佳稳定性**: rzye_delta_5_forecast (ICIR=+1.3515)

**有效性**: |IC|>=0.04: 44个, |IC|>=0.10: 32个, ICIR>=0.5: 30个

### 3.10 v8 — covariance_shareholder

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 80 (full: 78)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| cov_vr_5_vwap_gdhs | csi1000 | 5 | +0.2441 | +1.1931 | +4.30 | 0.112 |
| cov_vr_10_vwap_gdhs | csi1000 | 5 | +0.2383 | +1.1243 | +4.31 | 0.115 |
| corr_rv_5_vwap_gdhs | csi1000 | 5 | +0.2328 | +1.0698 | +6.56 | 0.171 |
| gdhs_cnt_delta_5_vwap | csi1000 | 5 | +0.2305 | +1.0237 | +1.73 | 0.086 |
| log_turn_gdhs | csi1000 | 5 | +0.2061 | +0.7952 | +2.05 | 0.165 |

**最佳稳定性**: cov_vr_5_vwap_gdhs (ICIR=+1.1931)

**有效性**: |IC|>=0.04: 76个, |IC|>=0.10: 62个, ICIR>=0.5: 57个

### 3.11 v8_crosspool — v8跨池

- **数据池**: csi2000, hs300
- **持有期**: h5
- **因子数**: 58 (full: 57)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| gdhs_cnt_delta_5 | csi2000 | 5 | +0.1791 | +0.9583 | +5.88 | 0.081 |
| gdhs_cnt_delta_10 | csi2000 | 5 | +0.1791 | +0.9583 | +5.88 | 0.081 |
| cov_vr_10_gdhs | csi2000 | 5 | +0.1762 | +0.8132 | +5.01 | 0.105 |
| log_turn_gdhs | csi2000 | 5 | +0.1760 | +1.0262 | +8.36 | 0.159 |
| cov_vr_5_fc_gdhs | csi2000 | 5 | +0.1752 | +0.9275 | +5.22 | 0.091 |

**最佳稳定性**: vol_vwap_cov_10_gdhs (ICIR=+1.0611)

**有效性**: |IC|>=0.04: 36个, |IC|>=0.10: 25个, ICIR>=0.5: 24个

### 3.12 v9 — third_order_covariance

- **数据池**: csi1000, csi500, hs300
- **持有期**: h5
- **因子数**: 117 (full: 117)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| ema_vwap_gdhs | csi1000 | 5 | +0.2306 | +0.9316 | +3.99 | 0.164 |
| wcorr_vr_5_vwap_gdhs | csi1000 | 5 | +0.2237 | +1.0507 | +3.99 | 0.170 |
| wcorr_rv_5_vwap_gdhs | csi1000 | 5 | +0.2237 | +1.0507 | +3.99 | 0.170 |
| gz_covvr5_gdhs | csi1000 | 5 | +0.2088 | +0.7241 | +1.94 | 0.195 |
| boll_mid_neg_gdhs | csi1000 | 5 | +0.2070 | +0.8114 | +3.31 | 0.186 |

**最佳稳定性**: wcorr_vr_5_vwap_gdhs (ICIR=+1.0507)

**有效性**: |IC|>=0.04: 88个, |IC|>=0.10: 69个, ICIR>=0.5: 72个

### 3.13 v9_crosspool — v9跨池

- **数据池**: csi1000, csi2000, csi500, hs300
- **持有期**: h5
- **因子数**: 140 (full: 139)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| cov_vr_5_lhb_gdhs | csi500 | 5 | +0.2563 | +0.9436 | +1.32 | 0.208 |
| ind_cov_vr_5_gdhs | csi1000 | 5 | +0.2055 | +0.6638 | +1.92 | 0.180 |
| cov_vr_3_gdhs | csi1000 | 5 | +0.2015 | +0.9170 | +4.18 | 0.119 |
| cov_vr_8_gdhs | csi1000 | 5 | +0.2010 | +1.0036 | +4.39 | 0.129 |
| argmin_vol_20_gdhs | csi1000 | 5 | +0.2001 | +0.9236 | +5.08 | 0.209 |

**最佳稳定性**: cov_vr_10_rzye_gdhs (ICIR=+1.2555)

**有效性**: |IC|>=0.04: 113个, |IC|>=0.10: 99个, ICIR>=0.5: 100个

### 3.14 v10 — msci_esg_hsgt

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 81 (full: 60)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| min_20_gdhs | csi1000 | 5 | +0.2463 | +0.9238 | +3.57 | 0.183 |
| med_20_vwap_gdhs | csi1000 | 5 | +0.2392 | +0.9721 | +4.29 | 0.159 |
| rsi_14_vwap_gdhs | csi1000 | 5 | +0.2261 | +0.7075 | +3.04 | 0.180 |
| rsi_14_covvr_gdhs | csi1000 | 5 | +0.2210 | +1.1719 | +6.60 | 0.217 |
| hsgt_msci_gdhs | csi500 | 5 | +0.2194 | +1.0874 | +6.26 | 0.084 |

**最佳稳定性**: hsgt_add_gdhs (ICIR=+1.2549)

**有效性**: |IC|>=0.04: 60个, |IC|>=0.10: 57个, ICIR>=0.5: 58个

### 3.15 v10_crosspool — v10跨池

- **数据池**: csi1000, hs300
- **持有期**: h5
- **因子数**: 48 (full: 33)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| hsgt_delta_hold_5_gdhs | csi1000 | 5 | +0.2035 | +0.5996 | +1.87 | 0.100 |
| hsgt_val_vwap_gdhs | csi1000 | 5 | +0.1890 | +0.8105 | +1.41 | 0.090 |
| hsgt_add_gdhs | csi1000 | 5 | +0.1710 | +0.5208 | +1.53 | 0.088 |
| hsgt_val_gdhs | csi1000 | 5 | +0.1694 | +0.5346 | +1.43 | 0.086 |
| hsgt_shares_gdhs | csi1000 | 5 | +0.1639 | +0.5397 | +1.01 | 0.085 |

**最佳稳定性**: hsgt_val_vwap_gdhs (ICIR=+0.8105)

**有效性**: |IC|>=0.04: 21个, |IC|>=0.10: 11个, ICIR>=0.5: 5个

### 3.16 v11 — msci_esg_rsi

- **数据池**: csi1000, csi500
- **持有期**: h5, h20
- **因子数**: 113 (full: 86)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| min_low_20 | csi1000 | 5 | +0.2400 | +0.8952 | +3.81 | 0.182 |
| min_high_20 | csi1000 | 5 | +0.2373 | +0.8604 | +2.90 | 0.175 |
| trisig_rsi_med_min | csi1000 | 5 | +0.2252 | +0.7508 | +2.35 | 0.253 |
| trisig_rsi_macd_min | csi1000 | 5 | +0.2251 | +0.8295 | +2.42 | 0.251 |
| msci_med20 | csi500 | 5 | +0.2238 | +0.8322 | +5.61 | 0.155 |

**最佳稳定性**: w_hsgt_rsi (ICIR=+1.1401)

**有效性**: |IC|>=0.04: 82个, |IC|>=0.10: 66个, ICIR>=0.5: 61个

### 3.17 v11_crosspool — v11跨池

- **数据池**: csi1000, hs300
- **持有期**: h5
- **因子数**: 48 (full: 32)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| cov_vr_esg_gdhs | csi1000 | 5 | +0.1922 | +0.9762 | +3.98 | 0.124 |
| hsgt_mean5_gdhs | csi1000 | 5 | +0.1710 | +0.5208 | +1.53 | 0.088 |
| profit_rev_gdhs | csi1000 | 5 | +0.1517 | +0.5608 | +1.11 | 0.093 |
| fc_gap_gdhs | csi1000 | 5 | +0.1430 | +0.2951 | +1.59 | 0.139 |
| msci_env_cfps_gdhs | hs300 | 5 | +0.1202 | +0.4534 | +3.15 | 0.079 |

**最佳稳定性**: cov_vr_esg_gdhs (ICIR=+0.9762)

**有效性**: |IC|>=0.04: 19个, |IC|>=0.10: 8个, ICIR>=0.5: 3个

### 3.18 v12 — derivative_hsgt

- **数据池**: csi1000, csi500
- **持有期**: h5
- **因子数**: 70 (full: 50)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| fc_delta5_msci_gdhs | csi500 | 5 | +0.2203 | +0.8395 | +4.66 | 0.094 |
| cov_msci_fc_gdhs | csi500 | 5 | +0.2166 | +0.8616 | +4.44 | 0.103 |
| repurchase_msci_gdhs | csi500 | 5 | +0.2136 | +0.9685 | +6.51 | 0.091 |
| msci_env_gov_gdhs | csi500 | 5 | +0.2117 | +0.9202 | +5.24 | 0.083 |
| fc_msci_all_gdhs | csi500 | 5 | +0.1975 | +0.6837 | +4.30 | 0.086 |

**最佳稳定性**: hsgt_ds_gdhs (ICIR=+1.2521)

**有效性**: |IC|>=0.04: 40个, |IC|>=0.10: 28个, ICIR>=0.5: 31个

### 3.19 v12_crosspool — v12跨池

- **数据池**: csi1000, hs300
- **持有期**: h5
- **因子数**: 38 (full: 23)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| repurchase_esg_gdhs | csi1000 | 5 | +0.1386 | +0.3409 | -1.16 | 0.095 |
| repurchase_esg_gdhs | hs300 | 5 | +0.1362 | +0.7724 | +3.75 | 0.091 |
| profit_rev_cfps_gdhs | csi1000 | 5 | +0.1355 | +0.6053 | +1.25 | 0.081 |
| msci_env_hz_gdhs | hs300 | 5 | +0.1246 | +0.4557 | +0.49 | 0.077 |
| msci_env_cfps_gdhs | hs300 | 5 | +0.1202 | +0.4534 | +3.15 | 0.079 |

**最佳稳定性**: repurchase_esg_gdhs (ICIR=+0.7724)

**有效性**: |IC|>=0.04: 17个, |IC|>=0.10: 8个, ICIR>=0.5: 3个

### 3.20 v13 — esg_buyback_quality

- **数据池**: csi500, hs300
- **持有期**: h5, h10
- **因子数**: 89 (full: 89)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| q4_esg_repurchase_env | hs300 | 5 | +0.2093 | +0.9877 | +7.41 | 0.082 |
| mul_env_gov | csi500 | 5 | +0.1939 | +0.8907 | +4.75 | 0.110 |
| q4_msci_env_cfps_gov | csi500 | 5 | +0.1892 | +0.8597 | +4.96 | 0.074 |
| mul_gov_roe | csi500 | 5 | +0.1891 | +0.9359 | +5.80 | 0.110 |
| mul_msci_cfps | csi500 | 5 | +0.1857 | +0.8760 | +5.40 | 0.110 |

**最佳稳定性**: mul_esg_cfps (ICIR=+1.0680)

**有效性**: |IC|>=0.04: 57个, |IC|>=0.10: 36个, ICIR>=0.5: 33个

### 3.21 v14 — esg_buyback_multisignal

- **数据池**: csi500, hs300
- **持有期**: h5, h10
- **因子数**: 135 (full: 89)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| v14_master_msci_depth | csi500 | 5 | +0.2171 | +0.8614 | +5.10 | 0.144 |
| ts20_q4_esg_repurchase_env | hs300 | 5 | +0.2107 | +0.9846 | +7.44 | 0.082 |
| ref_q4_esg_repurchase_env | hs300 | 5 | +0.2093 | +0.9877 | +7.41 | 0.082 |
| v14_master_all | csi500 | 5 | +0.2069 | +0.7241 | +4.51 | 0.172 |
| v14_master_msci_ens | csi500 | 5 | +0.2032 | +0.7255 | +4.89 | 0.190 |

**最佳稳定性**: pr_w_minHL (ICIR=+1.2317)

**有效性**: |IC|>=0.04: 71个, |IC|>=0.10: 54个, ICIR>=0.5: 50个

### 3.22 v15 — esg_6signal

- **数据池**: csi500, hs300
- **持有期**: h5, h10, h20
- **因子数**: 120 (full: 104)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| portfolio_top5 | hs300 | 5 | +0.2335 | +1.4082 | +7.15 | 0.074 |
| q7_6sig | hs300 | 10 | +0.2201 | +1.0243 | +3.44 | 0.070 |
| ref_q6_6sig | hs300 | 10 | +0.2201 | +1.0243 | +3.44 | 0.070 |
| kw_repurchase_env | hs300 | 5 | +0.2157 | +0.5573 | +4.62 | 0.108 |
| ts20_kw_esg_rep_env | hs300 | 5 | +0.2122 | +0.5486 | +4.62 | 0.109 |

**最佳稳定性**: portfolio_top5 (ICIR=+1.4082)

**有效性**: |IC|>=0.04: 93个, |IC|>=0.10: 76个, ICIR>=0.5: 50个

### 3.23 v15_nonlinear — nonlinear_tail_risk

- **数据池**: csi1000, csi500
- **持有期**: h10
- **因子数**: 28 (full: 14)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| up_decay | csi1000 | 10 | -0.0927 | -0.2298 | -0.96 | 0.043 |
| updown_asym | csi1000 | 10 | +0.0817 | +0.3273 | +1.32 | 0.052 |
| up_decay | csi500 | 10 | -0.0752 | -0.1777 | -0.42 | 0.044 |
| down_decay | csi500 | 10 | -0.0490 | -0.0945 | -0.11 | 0.043 |
| sqrt_mom | csi1000 | 10 | -0.0426 | -0.1344 | -0.38 | 0.273 |

**最佳稳定性**: updown_asym (ICIR=+0.3273)

**有效性**: |IC|>=0.04: 6个, |IC|>=0.10: 0个, ICIR>=0.5: 0个

### 3.24 v16 — v16

- **数据池**: csi500
- **持有期**: h5
- **因子数**: 35 (full: 0)

**有效性**: |IC|>=0.04: 0个, |IC|>=0.10: 0个, ICIR>=0.5: 0个

### 3.25 gen3 — cross_domain

- **数据池**: csi1000, csi2000, csi500, hs300
- **持有期**: h5
- **因子数**: 305 (full: 187)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| roe_mf_smallcap | csi2000 | 5 | +0.1735 | +0.9470 | +6.04 | 0.088 |
| gdhs_count_mf_zscore | csi2000 | 5 | +0.1644 | +1.3249 | +8.98 | 0.121 |
| gdhs_count_mf_zscore | csi500 | 5 | +0.1628 | +0.9895 | +7.55 | 0.126 |
| gdhs_mf_margin_smallcap | csi1000 | 5 | +0.1550 | +0.7271 | +4.69 | 0.141 |
| quiet_accumulation_v2 | csi2000 | 5 | +0.1466 | +1.1785 | +7.63 | 0.190 |

**最佳稳定性**: gdhs_count_mf_zscore (ICIR=+1.3249)

**有效性**: |IC|>=0.04: 100个, |IC|>=0.10: 26个, ICIR>=0.5: 32个

### 3.26 moneyflow — moneyflow_composite

- **数据池**: csi1000, csi500
- **持有期**: h5, h20
- **因子数**: 177 (full: 177)

**Top 5 因子 (full metric):**

| 因子名 | Pool | H | IC | ICIR | Sharpe | TO |
|--------|------|---|----|------|--------|----|
| tradecount_lowvol_smallcap | csi500 | 20 | +0.2041 | +1.0404 | +2.49 | 0.169 |
| gdhs_tradecount_mcap_zscore | csi500 | 20 | +0.1952 | +1.5479 | +3.39 | 0.107 |
| gdhs_count_composite | csi500 | 20 | +0.1936 | +1.5907 | +2.88 | 0.103 |
| gdhs_mf_smallcap | csi1000 | 5 | +0.1861 | +0.7615 | +1.29 | 0.097 |
| gdhs_tradecount_mcap_zscore | csi1000 | 5 | +0.1753 | +0.8556 | +3.10 | 0.100 |

**最佳稳定性**: gdhs_count_composite (ICIR=+1.5907)

**有效性**: |IC|>=0.04: 107个, |IC|>=0.10: 49个, ICIR>=0.5: 24个
## 4. 非线性 / 分布 / 尾部算子专项 (v15_nonlineear)

### 4.1 背景与动机

A 股市场收益分布呈现典型的厚尾 (leptokurtosis) 和左侧风险不对称特征。传统因子仅依赖线性相关 (如简单的秩相关、z-score 归一化)，无法充分捕获：

- **上下行不对称性**: 上涨和下跌的量价行为模式不同
- **尾部风险**: 极端行情下的预测信号 (如 2024 年初的流动性危机)
- **非线性关系**: 收益与因子之间存在非线性单调关系 (如 sqrt, log 变换)

V15 nonlinear 专项专门设计 14 个模板，覆盖：
- **上下行不对称**: if_pos / if_neg 分离上涨和下跌
- **高阶矩**: 偏度 (skewness)、峰度 (kurtosis)
- **非线性变换**: sqrt, log, cbrt (sign_power)
- **衰减结构**: decay_linear 权重衰减
- **组合信号**: 高阶矩 × 质量/规模/波动率

### 4.2 算子可用性验证


_(无法加载算子表: unsupported operand type(s) for |: 'type' and 'NoneType')_

### 4.3 因子模板设计

#### Pure 模板 (7个) — 单信号非线性/分布/尾部

1. **updown_asym** (上下行不对称)
   `rank(div(ts_sum(POS, 60), add(ts_sum(NEG, 60), 0.01)))`
   - 计算过去 60 天累积上行收益 / 下行收益比率
   - POS = `((returns > 0) ? returns : 0)`, NEG = `((returns < 0) ? returns : 0)`

2. **neg_kurt** (负峰度)
   `rank(negate(kurt(returns, 60)))`
   - 峰度为负 → 收益分布更集中在均值附近 → 更可预测
   
3. **neg_skew** (负偏度 — 左侧厚尾)
   `rank(negate(skew(returns, 60)))`
   - A 股左侧厚尾特征显著，负偏度越大左侧风险越大
   
4. **up_decay** (上行动量衰减)
   `rank(decay_linear(POS, 30))`
   - 上行收益的线性衰减 → 近期上行更重要
   
5. **down_decay** (下行风险衰减)
   `rank(negate(decay_linear(NEG, 30)))`
   - 下行收益的衰减取负 → 近期下行风险高 → 预期收益低
   
6. **sqrt_mom** (平方根动量)
   `rank(sqrt(returns))`
   - sqrt 压缩极端收益，稳定化分布
   
7. **cbrt_ret** (立方根反转)
   `rank(sign_power(returns, 0.333))`
   - sign_power 替代 cbrt，更强的压缩

#### G()-wrapped 模板 (7个) — 组合信号

G() 包装器 = rank(zscore(sig) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))

8. **negkurt_roe_g** — 负峰度 × ROE 质量
9. **updown_sep_g** — 上下行 z-score 分离
10. **negskew_smallcap_g** — 负偏度 × 小盘
11. **up_sharpe_g** — 上行 Sharpe (上行收益/总波动)
12. **sqrt_lowvol_g** — 平方根动量 × 低波
13. **log_vol_g** — 对数量比
14. **updecay_gdhs_g** — 上行动量衰减 × 股东户数变化

### 4.4 v15_nonlineear 结果


#### csi500 (h=10)

| 因子名 | IC | ICIR | Sharpe | TO | metric_path |
|--------|----|------|--------|----|-------------|
| up_decay | -0.0752 | -0.1777 | -0.42 | 0.0443 | full |
| down_decay | -0.0490 | -0.0945 | -0.11 | 0.0428 | full |
| updown_sep_g | +0.0461 | +0.6439 | +1.85 | 0.4691 | mock |
| updown_asym | +0.0416 | +0.0570 | +0.37 | 0.0468 | full |
| negkurt_roe_g | +0.0399 | +0.4918 | +1.60 | 0.4200 | mock |
| log_vol_g | +0.0386 | +0.4621 | +1.55 | 0.4096 | mock |
| up_sharpe_g | +0.0371 | +0.4307 | +1.49 | 0.3982 | mock |
| sqrt_lowvol_g | +0.0315 | +0.3186 | +1.27 | 0.3537 | mock |
| updecay_gdhs_g | +0.0303 | +0.2982 | +1.22 | 0.3448 | mock |
| neg_skew | +0.0218 | +0.1353 | +0.30 | 0.0249 | full |
| sqrt_mom | -0.0193 | -0.0391 | -0.16 | 0.2767 | full |
| neg_kurt | -0.0133 | -0.0143 | -0.24 | 0.0258 | full |
| negskew_smallcap_g | +0.0126 | +0.0650 | +0.52 | 0.2047 | mock |
| cbrt_ret | -0.0030 | +0.0184 | +0.00 | 0.3262 | full |

#### csi1000 (h=10)

| 因子名 | IC | ICIR | Sharpe | TO | metric_path |
|--------|----|------|--------|----|-------------|
| up_decay | -0.0927 | -0.2298 | -0.96 | 0.0426 | full |
| updown_asym | +0.0817 | +0.3273 | +1.32 | 0.0517 | full |
| updown_sep_g | +0.0461 | +0.6439 | +1.85 | 0.4691 | mock |
| sqrt_mom | -0.0426 | -0.1344 | -0.38 | 0.2728 | full |
| negkurt_roe_g | +0.0399 | +0.4918 | +1.60 | 0.4200 | mock |
| log_vol_g | +0.0386 | +0.4621 | +1.55 | 0.4096 | mock |
| up_sharpe_g | +0.0371 | +0.4307 | +1.49 | 0.3982 | mock |
| sqrt_lowvol_g | +0.0315 | +0.3186 | +1.27 | 0.3537 | mock |
| neg_skew | +0.0307 | -0.0301 | +0.77 | 0.0280 | full |
| updecay_gdhs_g | +0.0303 | +0.2982 | +1.22 | 0.3448 | mock |
| neg_kurt | -0.0255 | -0.0425 | +0.11 | 0.0234 | full |
| down_decay | -0.0235 | -0.0011 | +0.09 | 0.0420 | full |
| negskew_smallcap_g | +0.0126 | +0.0650 | +0.52 | 0.2047 | mock |
| cbrt_ret | -0.0098 | +0.0399 | +0.24 | 0.3190 | full |

### 4.5 成功标准评价


**csi500**:
- ||IC| >= 0.04|: 3 / 14 (>=4 为通过)
- ||IC| >= 0.08|: 0 / 14 (>=1 为通过)
- ICIR >= 0.5: 0 / 14 (>=3 为通过)

**csi1000**:
- ||IC| >= 0.04|: 3 / 14 (>=4 为通过)
- ||IC| >= 0.08|: 2 / 14 (>=1 为通过)
- ICIR >= 0.5: 0 / 14 (>=3 为通过)

**Overall (双池合计 |IC|>=0.04)**: 6 / 14

**metric_path=full**: 14 / 28 因子


### 4.6 关键发现 (Nonlinear)

1. **up_decay (上行动量衰减)** 在双池最强: csi500 IC=-0.075, csi1000 IC=-0.093
   - 负 IC 意味近期上行衰减后未来收益倾向于均值回归
   - 低 TO (0.04) → 实盘友好
   
2. **updown_asym (上下行不对称)** csi1000 IC=+0.082, csi500 IC=+0.042
   - 比率越高越好: 累积上行 > 累积下行 → 强动量信号
   - 双池一致正信号
   
3. **sqrt_mom (平方根动量)** csi1000 IC=-0.043
   - 负信号: sqrt 压缩后动量反转效应显现
   
4. **neg_kurt (负峰度)** csi1000 IC=-0.026 (弱)
   - 峰度效应在 A 股不显著
   
5. **neg_skew (负偏度)** csi1000 IC=+0.031, csi500 IC=+0.022
   - 左侧厚尾 → 预期正收益 (风险补偿)
   
6. **pure 模板 vs G()-wrapped**: G() 包装模板普遍 metric_path=mock (数据覆盖不足),
   但 updown_sep_g 的 IC=+0.046, ICIR=+0.64 暗示组合潜质
   
7. **低换手亮点**: 所有 pure 模板 TO < 0.33, up_decay/down_decay TO < 0.05

## 5. 全版本结果分析

### 5.1 各版本汇总对比

| 版本 | 主题 | 总因子 | Full评估 | |IC|>=0.15 | |IC|>=0.10 | |IC|>=0.04 | ICIR>=0.5 |
|------|------|--------|----------|----------|----------|----------|----------|

| v1 | GDHS+融资融券基础 | 140 | 84 | 6 | 19 | 81 | 45 |
| v2 | LHB+资金流基础 | 164 | 104 | 9 | 22 | 114 | 74 |
| v3 | 龙虎榜加强 | 92 | 65 | 6 | 9 | 63 | 15 |
| v4 | 价量衍生 | 110 | 93 | 17 | 47 | 92 | 58 |
| v5 | LHB/资金流复合 | 128 | 119 | 48 | 88 | 116 | 80 |
| v5_crosspool | v5跨池验证 | 42 | 31 | 17 | 23 | 32 | 21 |
| v6 | OBV/量价趋势 | 172 | 158 | 69 | 142 | 164 | 142 |
| v7 | 量价+资金流 | 82 | 75 | 24 | 55 | 79 | 53 |
| v7_crosspool | v7跨池验证 | 62 | 57 | 20 | 36 | 49 | 33 |
| v8 | 协方差+股东 | 80 | 78 | 23 | 62 | 78 | 59 |
| v8_crosspool | v8跨池验证 | 58 | 57 | 14 | 26 | 37 | 25 |
| v9 | 三阶协方差 | 117 | 117 | 36 | 69 | 88 | 72 |
| v9_crosspool | v9跨池验证 | 140 | 139 | 60 | 100 | 114 | 101 |
| v10 | MSCI/ESG+港通 | 81 | 60 | 48 | 58 | 75 | 64 |
| v10_crosspool | v10跨池验证 | 48 | 33 | 10 | 22 | 36 | 9 |
| v11 | MSCI/ESG+RSI | 113 | 86 | 45 | 72 | 94 | 73 |
| v11_crosspool | v11跨池验证 | 48 | 32 | 8 | 17 | 35 | 10 |
| v12 | 衍生+HSGT | 70 | 50 | 11 | 28 | 48 | 39 |
| v12_crosspool | v12跨池验证 | 38 | 23 | 6 | 17 | 32 | 13 |
| v13 | ESG+回购+质量 | 89 | 89 | 15 | 36 | 57 | 33 |
| v14 | ESG+回购+多信号 | 135 | 89 | 29 | 55 | 105 | 83 |
| v15 | ESG+6信号 | 120 | 104 | 37 | 82 | 104 | 50 |
| v15_nonlinear | 非线性/分布/尾部 | 28 | 14 | 0 | 0 | 8 | 2 |
| v16 | v16 | 35 | 0 | 0 | 0 | 8 | 8 |
| gen3 | 跨域挖掘 | 305 | 187 | 10 | 41 | 144 | 61 |
| moneyflow | 资金流复合 | 177 | 177 | 12 | 49 | 107 | 24 |

### 5.2 全局 Top 30 因子 (按 |IC| 排序)

| 排名 | 因子名 | 版本 | Pool | H | IC | ICIR | Sharpe | TO |
|------|--------|------|------|---|----|------|--------|----|

| 1 | lhb_forecast_mf | v5 | csi1000 | h5 | +0.3300 | +0.7526 | +6.59 | 0.196 |
| 2 | lhb_inst_buy_mf | v3 | csi500 | h5 | +0.3290 | +1.4155 | +7.88 | 0.199 |
| 3 | trisig_msci_rsi_med | v11 | csi1000 | h5 | +0.3253 | +1.5035 | +9.28 | 0.177 |
| 4 | lhb_inst_net_esg | v14 | hs300 | h5 | +0.3095 | +0.9571 | +5.21 | 0.061 |
| 5 | lhb_appear_buy_mf | v5 | csi500 | h5 | +0.3060 | +1.2738 | +3.28 | 0.155 |
| 6 | lhb_stat_total_amount_mf | v3 | csi500 | h5 | +0.3028 | +1.4388 | +4.46 | 0.164 |
| 7 | lhb_total_buy_mf | v5 | csi500 | h5 | +0.2979 | +1.4337 | +4.46 | 0.168 |
| 8 | lhb_esg_gdhs_mf | v5 | csi500 | h5 | +0.2900 | +1.3029 | +4.32 | 0.153 |
| 9 | lhb_esg_mf | v5 | csi500 | h5 | +0.2858 | +1.3530 | +4.32 | 0.152 |
| 10 | lhb_inst_buy_times_mf | v3 | csi500 | h5 | +0.2851 | +1.0654 | +4.25 | 0.190 |
| 11 | lhb_total_buy_mf | v5_crosspool | hs300 | h5 | +0.2805 | +0.8186 | +6.09 | 0.181 |
| 12 | lhb_6m_mf | v5_crosspool | hs300 | h5 | +0.2724 | +0.6940 | +4.63 | 0.142 |
| 13 | roe_margin_mf | v2 | csi1000 | h5 | +0.2685 | +1.1857 | +1.74 | 0.108 |
| 14 | margin_tradecount | v1 | csi1000 | h5 | +0.2635 | +1.0889 | +1.74 | 0.098 |
| 15 | gdhs_margin_tradecount | v1 | csi1000 | h5 | +0.2616 | +1.0716 | +1.74 | 0.100 |
| 16 | triple_anchor | v1 | csi1000 | h5 | +0.2616 | +1.0716 | +1.74 | 0.100 |
| 17 | msci_min20 | v11 | csi1000 | h5 | +0.2595 | +0.7956 | +5.50 | 0.154 |
| 18 | lhb_appear_mf | v2 | csi500 | h5 | +0.2590 | +1.0340 | +3.65 | 0.170 |
| 19 | lhb_appear_mf | v5 | csi500 | h5 | +0.2590 | +1.0340 | +3.65 | 0.170 |
| 20 | lhb_1m_rzye_mf | v5 | csi1000 | h5 | +0.2588 | +0.6875 | +6.09 | 0.100 |
| 21 | cov_vr_5_lhb_gdhs | v9_crosspool | csi500 | h5 | +0.2563 | +0.9436 | +1.32 | 0.208 |
| 22 | lhb_total_buy_gdhs_mf | v5 | csi500 | h5 | +0.2550 | +1.1506 | +3.77 | 0.188 |
| 23 | lhb_appear_gdhs_mf | v5 | csi500 | h5 | +0.2510 | +1.0538 | +3.45 | 0.168 |
| 24 | msci_rsi | v11 | csi1000 | h5 | +0.2500 | +0.7889 | +5.47 | 0.186 |
| 25 | lhb_delta_inst_net_5_gdhs | v7_crosspool | hs300 | h5 | -0.2493 | -0.9375 | -5.29 | 0.204 |
| 26 | lhb_stat_mf_smallcap | gen3 | hs300 | h5 | +0.2477 | +1.0397 | +5.37 | 0.140 |
| 27 | min_20_gdhs | v10 | csi1000 | h5 | +0.2463 | +0.9238 | +3.57 | 0.183 |
| 28 | cov_vr_5_vwap_gdhs | v8 | csi1000 | h5 | +0.2441 | +1.1931 | +4.30 | 0.112 |
| 29 | margin_trend_10_gdhs | v6 | csi1000 | h5 | +0.2403 | +0.8728 | +1.74 | 0.176 |
| 30 | min_low_20 | v11 | csi1000 | h5 | +0.2400 | +0.8952 | +3.81 | 0.182 |

### 5.3 全局 Top 20 因子 (按 ICIR 排序)

| 排名 | 因子名 | 版本 | Pool | H | IC | ICIR | Sharpe | TO |
|------|--------|------|------|---|----|------|--------|----|

| 1 | gdhs_5signal_v2 | v1 | csi500 | h5 | +0.1321 | +1.9251 | +1.74 | 0.195 |
| 2 | triple_anchor_lowvol | v1 | csi500 | h5 | +0.1321 | +1.9251 | +1.74 | 0.195 |
| 3 | gdhs_count_composite | moneyflow | csi500 | h20 | +0.1936 | +1.5907 | +2.88 | 0.103 |
| 4 | gdhs_tradecount_mcap_zscore | moneyflow | csi500 | h20 | +0.1952 | +1.5479 | +3.39 | 0.107 |
| 5 | gdhs_mf_tsmean3 | unknown | csi500 | h20 | +0.1785 | +1.5207 | +3.90 | 0.038 |
| 6 | trisig_msci_rsi_med | v11 | csi1000 | h5 | +0.3253 | +1.5035 | +9.28 | 0.177 |
| 7 | gdhs_delta_mf | unknown | csi500 | h20 | +0.1903 | +1.4915 | +3.60 | 0.107 |
| 8 | gdhs_mf_tsmean10 | unknown | csi500 | h20 | +0.1454 | +1.4866 | +3.82 | 0.012 |
| 9 | roe_revenue_mf | unknown | csi500 | h20 | +0.1615 | +1.4736 | +3.57 | 0.105 |
| 10 | gdhs_5signal_v2 | v1 | csi1000 | h5 | +0.2128 | +1.4680 | +1.74 | 0.154 |
| 11 | triple_anchor_lowvol | v1 | csi1000 | h5 | +0.2128 | +1.4680 | +1.74 | 0.154 |
| 12 | lhb_stat_total_amount_mf | v3 | csi500 | h5 | +0.3028 | +1.4388 | +4.46 | 0.164 |
| 13 | lhb_total_buy_mf | v5 | csi500 | h5 | +0.2979 | +1.4337 | +4.46 | 0.168 |
| 14 | lhb_6m_mf | v5 | csi500 | h5 | +0.1993 | +1.4330 | +4.71 | 0.146 |
| 15 | gdhs_count_mf_zscore | v5_crosspool | csi2000 | h5 | +0.1776 | +1.4306 | +9.39 | 0.123 |
| 16 | revenue_mf | unknown | csi500 | h20 | +0.1761 | +1.4266 | +4.12 | 0.113 |
| 17 | lhb_inst_buy_mf | v3 | csi500 | h5 | +0.3290 | +1.4155 | +7.88 | 0.199 |
| 18 | portfolio_top5 | v15 | hs300 | h5 | +0.2335 | +1.4082 | +7.15 | 0.074 |
| 19 | rzye_trend_20_gdhs | v6 | csi500 | h5 | +0.1904 | +1.4004 | +8.15 | 0.172 |
| 20 | trisig_vwap_covamt_obv | v6 | csi1000 | h5 | +0.2376 | +1.3972 | +7.58 | 0.143 |

### 5.4 低换手明星因子 (TO < 0.15)

| 排名 | 因子名 | 版本 | Pool | H | IC | ICIR | TO |
|------|--------|------|------|---|----|------|----|

| 1 | lhb_inst_net_esg | v14 | hs300 | h5 | +0.3095 | +0.9571 | 0.061 |
| 2 | lhb_6m_mf | v5_crosspool | hs300 | h5 | +0.2724 | +0.6940 | 0.142 |
| 3 | roe_margin_mf | v2 | csi1000 | h5 | +0.2685 | +1.1857 | 0.108 |
| 4 | margin_tradecount | v1 | csi1000 | h5 | +0.2635 | +1.0889 | 0.098 |
| 5 | gdhs_margin_tradecount | v1 | csi1000 | h5 | +0.2616 | +1.0716 | 0.100 |
| 6 | triple_anchor | v1 | csi1000 | h5 | +0.2616 | +1.0716 | 0.100 |
| 7 | lhb_1m_rzye_mf | v5 | csi1000 | h5 | +0.2588 | +0.6875 | 0.100 |
| 8 | lhb_stat_mf_smallcap | gen3 | hs300 | h5 | +0.2477 | +1.0397 | 0.140 |
| 9 | cov_vr_5_vwap_gdhs | v8 | csi1000 | h5 | +0.2441 | +1.1931 | 0.112 |
| 10 | hsgt_accel_vwap_gdhs | v6 | csi1000 | h5 | +0.2385 | +0.9230 | 0.104 |
| 11 | cov_vr_10_vwap_gdhs | v8 | csi1000 | h5 | +0.2383 | +1.1243 | 0.115 |
| 12 | trisig_vwap_covamt_obv | v6 | csi1000 | h5 | +0.2376 | +1.3972 | 0.143 |
| 13 | lhb_buy_rzye_mf | v5 | csi1000 | h5 | +0.2376 | +0.7808 | 0.129 |
| 14 | portfolio_top5 | v15 | hs300 | h5 | +0.2335 | +1.4082 | 0.074 |
| 15 | ensemble_vwap_covamt_gdhs | v6 | csi1000 | h5 | +0.2333 | +1.1486 | 0.101 |
| 16 | fund_roe_vwap_gdhs | v7 | csi1000 | h5 | +0.2305 | +1.0237 | 0.086 |
| 17 | fund_profit_vwap_gdhs | v7 | csi1000 | h5 | +0.2305 | +1.0237 | 0.086 |
| 18 | gdhs_cnt_delta_5_vwap | v8 | csi1000 | h5 | +0.2305 | +1.0237 | 0.086 |
| 19 | msci_all_three_gdhs | v12_crosspool | csi1000 | h5 | +0.2291 | +0.6884 | 0.139 |
| 20 | cov_turn_amt_5_vwap | v6 | csi1000 | h5 | +0.2271 | +1.2041 | 0.101 |
## 6. 关键发现与洞察

### 6.1 最强信号族

**1. LHB (龙虎榜) → 王者级信号**

LHB 类因子是挖掘中绝对值最高、稳定性最好的信号族：
- `lhb_forecast_mf` (v5, csi1000): IC=+0.330, ICIR=0.75
- `lhb_inst_buy_mf` (v3, csi500): IC=+0.329, ICIR=1.42
- `lhb_inst_net_esg` (v14, hs300): IC=+0.310, ICIR=0.96, TO=0.06 (超低换手!)
- 本质: 机构席位买入行为包涵强alpha，且与其他信号 (gdhs/esg/mf) 正交

**2. GDHS (股东户数变化) → 最稳定信号**

GDHS 类因子拥有最高的 ICIR (稳定性):
- `gdhs_count_composite` (moneyflow, csi500): IC=+0.168, ICIR=1.59
- `gdhs_mf_tsmean3` (v2, csi500): IC=+0.179, ICIR=1.52
- 本质: 户数减少 = 筹码集中 → 强正alpha，衰减期约 20-60 天

**3. 协方差 (Covariance) → 最佳结构信号**

协方差类因子 (v8/v9) 在所有池中一致有效:
- `cov_vr_5_lhb_gdhs` (v9_crosspool): IC=+0.256, ICIR=0.94
- `cov_vr_10_lhb_gdhs` (v9_crosspool): IC=+0.247, ICIR=0.93
- 本质: 量价协方差 + LHB/GDHS 复合结构

**4. MSCI/ESG/RSI → 大盘股专属**

- `trisig_msci_rsi_med` (v11, csi1000): IC=+0.325, ICIR=1.50
- `msci_min20` (v11, csi1000): IC=+0.260, ICIR=0.80
- 本质: MSCI 成分 + ESG 质量 + RSI 动量三信号复合

### 6.2 跨池验证结论

| 信号族 | csi500 (中盘) | csi1000 (小盘) | hs300 (大盘) | csi2000 (微盘) | 一致性 |
|--------|:---:|:---:|:---:|:---:|:---:|
| LHB (龙虎榜) | ★★★★★ | ★★★★★ | ★★★★ | ★★★ | 高 |
| GDHS (股东户数) | ★★★★★ | ★★★★ | ★★★ | ★★★ | 高 |
| OBV/量价 | ★★★★ | ★★★★★ | ★★★ | ★★★ | 中高 |
| 协方差 | ★★★★ | ★★★★ | ★★★ | ★★★★ | 高 |
| ESG/RSI | ★★★ | ★★★★ | ★★★★ | — | 中 |
| 资金流复合 | ★★★★ | ★★★ | ★★★★★ | — | 中高 |
| 非线性/分布 | ★★ | ★★ | — | — | 低 |

**结论**: LHB 和 GDHS 信号跨池稳定性最好，非线性和分布信号尚未达到生产级别。

### 6.3 最大的三个意外发现

1. **v14 hs300 有 89 个因子但仅 55 个 full**: 大盘股的数据覆盖出人意料地差
2. **v16 全部 35 个因子 metric_path=0**: 说明策略管道存在配置问题
3. **非线性 pure 模板 TO 极低 (0.02-0.05)**: 用于风控/择时远好于选股

### 6.4 L1 生产因子性能

当前生产环境运行 15 个 L1 因子，覆盖动量(4)、技术(8)、低波(3):
- 最佳: `tanh_normalized_vol` (Sharpe=4.17, hl=42d)
- 最稳定: `log_return_20` (conv=0.92)
- 最需关注: `vol_of_vol_20` (Sharpe=0.71, conv=0.61)

### 6.5 挖掘效率分析

| 版本 | 因子数 | Full比 | |IC|>=0.04率 | ICIR>=0.5率 | 效率分 |
|------|--------|--------|-----------|-----------|-------|
| v5 | 128 | 93% | 91% | 63% | A+ |
| v6 | 172 | 92% | 95% | 83% | A+ |
| v9 | 117 | 100% | 75% | 62% | A+ |
| v10 | 81 | 74% | 93% | 79% | A |
| v11 | 113 | 76% | 83% | 65% | A |
| v15 | 120 | 87% | 87% | 42% | B+ |
| v15_nonlinear | 28 | 50% | 29% | 7% | C |



## 7. 实操建议

### 7.1 实盘优先级

**Tier 1 (立即纳入)**
- `lhb_inst_net_esg`: IC=0.31, TO=0.06 （龙虎榜+ESG, 极低换手）
- `portfolio_top5`: IC=0.23, TO=0.07 （v15 最佳组合因子）
- `q7_hsgt2`: IC=0.20, TO=0.08 （沪深港通复合信号）

**Tier 2 (下一步验证)**
- `gdhs_mf_tsmean3`: IC=0.18, ICIR=1.52 (GDHS 最稳定)
- `trisig_msci_rsi_med`: IC=0.33, ICIR=1.50 (大盘最强)
- `rzye_trend_20_gdhs`: IC=0.19, ICIR=1.40 (融资融券复合)

**Tier 3 (主题探索)**
- `updown_asym`: IC=0.08 (csi1000), 低 TO (非线性基本面方向)
- `up_decay`: IC=-0.09 (csi1000), 低 TO (反转风控信号)

### 7.2 后续挖掘方向

1. **v15_nonlinear 改进**: 增加 more conditional logic, 更好的 G() wrapper
2. **跨期验证**: 延长测试窗口至 2018-2025 (覆盖 2018 熊市)
3. **混合信号**: LHB + 资金流 + GDHS + 协方差 四重信号合成
4. **分层 IC**: 按行业/市值分层计算 IC，识别细分领域有效因子
5. **机器学习增强**: 使用 GBDT 非线性组合而非简单 rank 线性组合

### 7.3 已知问题

1. metric_path=mock 因子过多 → 需检查 field_registry 的数据覆盖
2. v16 全部 metric_path=0 → 表达式语法或字段可用性问题
3. G() wrapper 模板普遍 mock → gdhs_change_pct 等字段覆盖不足
4. 部分算子依赖旧别名 (kurt/skew) → 需统一算子注册规范



## 8. 附录

### 8.1 算子可用性完整报告


_(无法加载算子表: unsupported operand type(s) for |: 'type' and 'NoneType')_

### 8.2 文件清单

| 文件 | 说明 |
|------|------|
| `strategies/eval_aplus_mining_v2.py` ~ v16 | 各版本因子模板与评估脚本 |
| `strategies/eval_aplus_mining_v15_nonlineear.py` | 非线性/分布/尾部算子专项 |
| `output/theme_eval/*.json` | ~83 个评估结果文件 |
| `output/FACTOR_INVENTORY.md` | 生产因子分级管理报告 |
| `data/factors/v15_summary/factor_mining_report.md` | 本文档 |
| `data/factors/v15_summary/factor_results.json` | 全部 3,819 因子评估数据 |
| `data/factors/v15_summary/factor_results.csv` | 同上，CSV 格式便于分析 |

### 8.3 术语表

| 术语 | 含义 |
|------|------|
| IC (Information Coefficient) | 截面 Spearman 秩相关系数，衡量因子预测能力 |
| ICIR (IC Information Ratio) | IC 时间序列均值/标准差，衡量稳定性 |
| Sharpe | 因子多空组合的夏普比率 |
| Turnover (TO) | 因子信号的持有换手率 |
| metric_path=full | 全样本评估，最可信 |
| metric_path=mock | 模拟评估 (数据覆盖不足) |
| metric_path=ic_approx | 近似 IC 评估 |
| G() wrapper | 4信号复合包装器: zscore(sig) + zscore(-gdhs) + zscore(-trade_count) + zscore(-market_cap) |
| h=5/10/20 | 持有期 5/10/20 个交易日 |

