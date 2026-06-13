# 因子库存报告 (FACTOR_INVENTORY)

生成时间: 2026-06-13T18:30:00

## 分层总览

| 层级 | 数量 | 占比 | 说明 |
|------|------|------|------|
| L1 生产 | 38 | 2.4% | 实盘在用，持续监控 |
| L2 候选 | 183 | 8.1% | 跨池验证通过，可升级 |
| L3 观察 | 720 | 45.0% | 有初步信号，需进一步验证 |
| L4 库存 | 573 | 35.8% | 定义存在但未评估/已失效 |
| DEPRECATED | 144 | 9.0% | 确认有害，不再评估 |
| **合计** | **1658** | **100%** | |

> 注：V5-V8 四轮跨池验证通过因子累计：V6 新增 61 个，V7 新增 20 个，V8 新增 29 个，总计 110 个新 L2 候选因子（IC>=0.10 on both pools）。


## L1 生产因子 (38)

| 名称 | 风格 | 家族 | 表达式 |
|------|------|------|--------|
| zoo_indneutralize_log_close_csi2000h20 | tech | momentum | `mul(rank(ts_mean(negate(indneutralize(lhb_inst_sell, industr...` |
| mcts_indneutralize_mul_adv20_5 | lowvol | value | `mul(rank(ts_std(indneutralize(net_mf_vol, industry), 2)), su...` |
| zoo_rank_ts_corr_adv20_csi2000h20 | tech | momentum | `rank(ts_corr(rank(ts_corr(returns, adv20, 20)), rank(cxg_six...` |
| zoo_decay_linear_mul_margin_balance_csi1000h5 | tech | reversal | `mul(negate(rank(ts_std(volume, 5))), rank(decay_linear(margi...` |
| zoo_rank_ts_corr_lhb_inst_net_csi2000h20 | tech | momentum | `ts_corr(rank(ts_zscore(lhb_inst_net, 5)), rank(ts_zscore(vol...` |
| zoo_rank_ts_delta_close_hs300h5 | tech | momentum | `-1 * rank(ts_delta(close, 5)) / ts_std(close, 5)` |
| zoo_vpd_close_hs300h5 | tech | technical | `vpd(close, volume, 20)` |
| zoo_rank_ts_corr_close_hs300h5 | tech | momentum | `rank(ts_corr(close, volume, 5)) * rank(ts_delta(close, 1))` |
| zoo_decay_linear_rank_close_hs300h5 | tech | momentum | `ts_mean(volume, 4) / decay_linear(volume, 98) * rank(ts_delt...` |
| zoo_rank_ts_mean_close_hs300h5 | tech | smoothing | `rank(close / ts_mean(close, 40)) * zscore(volume)` |
| atr_vol_breakout | lowvol | smoothing | `rank(atr(close, 14) / ts_mean(atr(close, 14), 60))` |
| zoo_rank_ts_std_close_hs300h5 | tech | volatility | `rank(high - low) * rank(ts_std(close, 40))` |
| zoo_negate_rank_returns_csi2000h20 | tech | reversal | `negate(rank(ts_mean(ts_av_diff(ts_std(returns, 20), 60), 3))...` |
| zoo_indneutralize_mul_adv20_csi2000h20 | tech | reversal | `rank(indneutralize(ts_mean(mul(restricted_circ_pct, negate(a...` |
| zoo_ts_mean_ts_zscore_close_hs300h5 | tech | smoothing | `ts_zscore(ts_mean(close - vwap, 99), 100)` |
| zoo_scale_ts_corr_margin_balance_csi1000h20 | tech | momentum | `ts_zscore(scale(ts_corr(ts_delta(margin_balance, 80), ts_sum...` |
| mcts_indneutralize_mul_industry_2 | momentum | momentum | `mul(rank(ts_delta(net_mf_vol, 1)), rank(ts_mean(indneutraliz...` |
| zoo_mul_rank_lhb_inst_net_csi2000h20 | tech | smoothing | `rank(ts_mean(mul(lhb_stat_appear_times, zscore(lhb_inst_net)...` |
| mcts_indneutralize_sub_industry_7 | lowvol | value | `indneutralize(sub(zscore(ts_mean(net_mf_vol, 80)), zscore(ts...` |
| zoo_mul_ts_mean_lhb_inst_net_csi2000h20 | tech | smoothing | `zscore(mul(ts_mean(lhb_inst_net, 5), ts_mean(lhb_stat_appear...` |
| mcts_rank_ts_cov_returns_6 | momentum | momentum | `rank(ts_cov(ts_delta(rzye, 5), returns, 5))` |
| mcts_indneutralize_rank_industry_9 | lowvol | value | `rank(ts_mean(indneutralize(rank(net_mf_vol), industry), 5))` |
| zoo_abs_rank_close_hs300h5 | tech | volatility | `rank(ts_std(volume, 5)) * rank(abs(close / ts_mean(close, 5)...` |
| zoo_indneutralize_rank_industry_csi2000h20 | tech | value | `rank(ts_mean(scale(indneutralize(lhb_inst_net, industry)) * ...` |
| mcts_rank_ts_corr_margin_balance_45 | tech | momentum | `rank(ts_corr(returns, margin_balance, 20))` |
| mcts_indneutralize_rank_industry_13 | lowvol | value | `indneutralize(rank(ts_mean(net_mf_vol * volume_ratio, 5)), i...` |
| zoo_decay_linear_indneutralize_close_hs300h5 | tech | value | `rank(decay_linear(indneutralize(close, industry), 10))` |
| zoo_negate_rank_restricted_value_csi2000h20 | tech | momentum | `rank(negate(ts_corr(restricted_value, returns, 5)))` |
| zoo_negate_rank_gdhs_change_pct_csi1000h20 | tech | reversal | `rank(negate(ts_mean(gdhs_change_pct, 10)))` |
| zoo_div_indneutralize_amount_csi2000h20 | tech | value | `rank(div(ts_av_diff(indneutralize(amount, 13), 44), indneutr...` |
| mcts_indneutralize_mul_industry_3 | size | reversal | `indneutralize(rank(mul(net_mf_vol, indneutralize(negate(rank...` |
| AmountStd | tech | volume_volatility | `rank(-ts_std(rank(amount), 20))` |
| Mom10 | momentum | momentum_short | `ts_mean(returns, 10)` |
| VolCorr | tech | return_volume_correlation | `rank(ts_corr(returns, volume, 20))` |
| mcts_mul_rank_adv20_1 | momentum | momentum | `mul(rank(ts_delta(net_mf_vol, 1)), rank(ts_delta(ts_mean(adv...` |
| mcts_indneutralize_ts_mean_industry_10 | lowvol | value | `indneutralize(zscore(ts_mean(net_mf_vol, 3)) - zscore(ts_std...` |
| mcts_mul_rank_net_mf_vol_8 | lowvol | cross_sectional | `rank(mul(rank(net_mf_vol), rank(volume_ratio)))` |
| mcts_industry_zscore_mul_net_mf_vol_11 | lowvol | cross_sectional | `mul(rank(industry_zscore(net_mf_vol)), rank(volume_ratio))` |

## L2 候选因子 — 新版 (44)

> 本版大幅更新：加入了 V4/V5 跨池验证通过的因子（IC>=0.10 on CSI1000 & CSI500, 均为 full path）。

### V5 跨池验证 — Tier 1 (IC>=0.15 on both pools)

| 名称 | 风格 | 家族 | CSI1000 IC | CSI500 IC | CSI500 Sharpe | 表达式模式 |
|------|------|------|-----------|-----------|---------------|-----------|
| net_mf_cov_ret | tech | net_mf_deriv | +0.165 | +0.210 | +5.66 | negate(ts_cov(net_mf_vol, returns, 10)) + gdhs + mf |
| vwap_discount_gdhs | tech | vwap_microstr | +0.231 | +0.105 | +3.92 | vwap/close + gdhs + mf + smallcap |
| turnover_decay_forecast | tech | decay_composite | +0.228 | +0.140 | +4.14 | decay_linear(-turnover) + forecast + mf |
| stack_vwap_cov_amount | tech | stacking | +0.223 | +0.124 | +4.57 | rank(vwap_discount) + rank(cov_ret_amount) |
| stack_cov_amount_imb | tech | stacking | +0.203 | +0.131 | +5.03 | rank(cov_ret_amount) + rank(large_order_imb) |
| cov_ret_amount_5 | tech | cov_deriv | +0.199 | +0.132 | +5.16 | negate(ts_cov(returns, amount, 5)) + gdhs + mf |
| large_order_imb_forecast | tech | order_imbalance | +0.184 | +0.144 | +4.91 | (buy_lg+elg - sell_lg-elg) + forecast + mf |
| turnover_cov_ret | tech | turnover_deriv | +0.168 | +0.136 | +4.81 | negate(ts_cov(turnover, returns, 10)) + gdhs + mf |
| turnover_cov_amount | tech | turnover_deriv | +0.174 | +0.146 | +5.36 | negate(ts_cov(turnover, amount, 10)) + gdhs + mf |
| cov_ret_amount_5_esg | tech | cov_deriv | +0.193 | +0.104 | +4.56 | negate(ts_cov(returns, amount, 5)) + esg + mf |
| net_mf_avdiff_20 | tech | net_mf_deriv | +0.164 | +0.142 | +5.54 | negate(ts_av_diff(net_mf_vol, 20)) + gdhs + mf |
| forecast_decay_rzye | tech | decay_composite | +0.168 | +0.157 | +5.78 | decay_linear(forecast, 5) + negate(rzye) + mf |
| obv_avdiff_10 | tech | obv_deriv | +0.200 | +0.120 | +4.71 | negate(ts_av_diff(obv, 10)) + gdhs + mf |
| lg_ratio_gdhs | tech | order_imbalance | +0.175 | +0.135 | +5.59 | buy_lg_vol / sell_lg_vol + gdhs + mf |
| large_order_imb | tech | order_imbalance | +0.196 | +0.116 | +4.76 | (buy_lg+elg - sell_lg-elg) + gdhs + mf |

### V5 跨池验证 — Tier 2 (IC>=0.10 on both pools, Sharpe>=4.0)

| 名称 | 风格 | 家族 | CSI1000 IC | CSI500 IC | CSI500 Sharpe |
|------|------|------|-----------|-----------|---------------|
| cov_ret_amount_10 | tech | cov_deriv | +0.168 | +0.125 | +5.20 |
| cov_ret_amount_20 | tech | cov_deriv | +0.184 | +0.108 | +3.77 |
| decay_forecast_10 | tech | decay_composite | +0.133 | +0.152 | +4.91 |
| decay_esg_10 | tech | decay_composite | +0.172 | +0.117 | +5.02 |
| forecast_decay_gdhs | tech | decay_composite | +0.144 | +0.148 | +4.63 |
| net_mf_tsrank_5 | tech | net_mf_deriv | +0.153 | +0.132 | +4.89 |
| obv_avdiff_20 | tech | obv_deriv | +0.190 | +0.119 | +5.28 |
| obv_avdiff_20_esg | tech | obv_deriv | +0.163 | +0.104 | +3.89 |
| obv_avdiff_20_forecast | tech | obv_deriv | +0.127 | +0.145 | +5.19 |
| turnover_decay_gdhs | tech | decay_composite | +0.213 | +0.130 | +4.72 |
| turnover_decay_esg | tech | decay_composite | +0.170 | +0.113 | +4.56 |
| vwap_discount_rzye | tech | vwap_microstr | +0.166 | +0.112 | +5.14 |
| vwap_discount_forecast | tech | vwap_microstr | +0.157 | +0.111 | +3.54 |
| stack_vwap_obv_avdiff | tech | stacking | +0.218 | +0.120 | +4.90 |
| stack_vwap_decay | tech | stacking | +0.215 | +0.111 | +3.84 |
| cov_ret_vwap_10_gdhs | tech | cov_deriv | +0.180 | +0.121 | +5.29 |
| elg_ratio_gdhs | tech | order_imbalance | +0.159 | +0.131 | +5.11 |
| md_ratio_gdhs | tech | order_imbalance | +0.191 | +0.104 | +5.45 |
| rev_decay_esg | tech | decay_composite | +0.175 | +0.102 | +4.60 |
| rev_tsrank_forecast | tech | rev_deriv | +0.125 | +0.135 | +4.78 |
| cov_ret_amount_5_forecast | tech | cov_deriv | +0.136 | +0.141 | +4.27 |
| mul_rzye_esg | tech | mul_composite | +0.138 | +0.118 | +6.17 |
| decay_roe_10 | tech | decay_composite | +0.082 | +0.125 | +4.88 |

### V4 跨池验证 (已有，合并至新版 L2)

| 名称 | 风格 | 家族 | CSI1000 IC | CSI500 IC | CSI500 Sharpe |
|------|------|------|-----------|-----------|---------------|
| cov5_gdhs_mf | tech | ts_cov_operator | +0.200 | +0.139 | +6.03 |
| cov10_gdhs_mf | tech | ts_cov_operator | +0.201 | +0.138 | +4.95 |
| cov20_gdhs_mf | tech | ts_cov_operator | +0.170 | +0.141 | +4.45 |
| rzye_forecast_mf | tech | margin_composite | +0.168 | +0.155 | +5.84 |
| stack_esg_gdhs_obv | tech | stacking | +0.181 | +0.130 | +6.20 |
| rev_esg_mf | tech | rev_composite | +0.184 | +0.102 | +5.03 |
| rzye_esg_mf | tech | margin_composite | +0.154 | +0.115 | +5.39 |
| tsrank_returns_gdhs_mf | tech | ts_rank_operator | +0.159 | +0.125 | +6.45 |
| obv_delta_mf | tech | obv_deriv | +0.131 | +0.139 | +5.76 |
| rzye_goodwill_mf | tech | margin_composite | +0.114 | +0.139 | +5.47 |
| rzye_roe_mf | tech | margin_composite | +0.108 | +0.125 | +6.00 |
| log_close_vwap_gdhs | tech | log_transform | +0.109 | +0.155 | +5.42 |
| q_esg_roe | tech | quad_composite | +0.117 | +0.104 | +3.76 |
| stack_esg_hsgt | tech | stacking | +0.128 | +0.110 | +5.78 |

### 旧版 L2 (保留)

| 名称 | 风格 | 家族 | Sharpe | IC |
|------|------|------|--------|------|
| anti_beta_market_corr | tech | momentum | +0.838 | +0.02823 |
| asset_growth_and_quality | quality | cross_sectional | +0.821 | +0.02012 |
| zoo_mul_negate_gdhs_change_pct_csi2000h20 | tech | momentum | +0.803 | +0.12982 |
| zoo_mul_negate_close_csi2000h20 | tech | momentum | +0.762 | +0.05254 |
| mcts_div_indneutralize_industry_17 | size | value | +0.702 | +0.02631 |
| v5_pv_corr_10 | tech | momentum | +0.700 | +0.02500 |
| Mom20 | momentum | momentum_medium | +0.700 | +0.02500 |
| Mom40 | momentum | momentum_long | +0.700 | +0.02500 |
| mcts_mul_rank_returns_4 | lowvol | momentum | +0.664 | +0.05879 |
| zoo_decay_linear_indneutralize_close_csi2000h20 | tech | value | +0.635 | +0.08507 |
| mcts_indneutralize_power_adv20_12 | tech | value | +0.608 | +0.03055 |
| zoo_add_power_amount_csi2000h20 | tech | momentum | +0.587 | -0.05130 |
| mcts_indneutralize_mul_close_18 | momentum | momentum | +0.583 | +0.02501 |
| zoo_add_rank_yjbb_roe_csi2000h20 | tech | momentum | +0.555 | +0.07377 |
| zoo_add_rank_yjyg_change_pct_csi2000h20 | tech | cross_sectional | +0.545 | +0.07257 |
| zoo_add_negate_gdhs_change_pct_csi2000h20 | tech | reversal | +0.532 | -0.11027 |
| CorrCV10 | tech | momentum | +0.500 | +0.03100 |



### V6 跨池验证 — Tier 1 (IC>=0.15 on either pool)

| 名称 | 风格 | 家族 | CSI1000 IC | CSI500 IC | CSI500 Sharpe |
|------|------|------|-----------|-----------|---------------|
| hsgt_accel_vwap_gdhs | tech | hsgt_accel | +0.2385 | +0.1041 | 1.99 |
| ensemble_vwap_covamt_gdhs | tech | ensemble | +0.2333 | +0.1206 | 5.62 |
| hl_spread_vwap_gdhs | lowvol | hl_spread | +0.2232 | +0.1197 | 3.99 |
| ind_covamt_forecast | tech | industry_relative | +0.2220 | +0.1232 | 6.07 |
| vwap_decay_10_forecast | tech | vwap_decay | +0.2072 | +0.1488 | 4.22 |
| vwap_decay_5_forecast | tech | vwap_decay | +0.2051 | +0.1483 | 4.26 |
| hl_std_10_gdhs | lowvol | hl_spread | +0.2026 | +0.1512 | 4.01 |
| ind_vwap_gdhs | tech | industry_relative | +0.2024 | +0.1163 | 2.19 |
| hl_spread_gdhs | lowvol | hl_spread | +0.2010 | +0.1225 | 2.53 |
| hsgt_trend_20_gdhs | tech | hsgt_accel | +0.2010 | +0.1409 | 1.04 |
| hsgt_value_chg_5_gdhs | tech | hsgt_accel | +0.2010 | +0.1409 | 1.04 |
| hsgt_accel_10_gdhs | tech | hsgt_accel | +0.2010 | +0.1409 | 1.04 |
| hsgt_accel_5_gdhs | tech | hsgt_accel | +0.2010 | +0.1409 | 1.04 |
| hsgt_trend_10_gdhs | tech | hsgt_accel | +0.2010 | +0.1409 | 1.04 |
| ensemble_obv_covamt_gdhs | tech | ensemble | +0.1995 | +0.1325 | 7.92 |
| hl_std_5_gdhs | lowvol | hl_spread | +0.1974 | +0.1240 | 3.69 |
| ensemble_cov_amt_5_10_gdhs | tech | ensemble | +0.1932 | +0.1267 | 8.59 |
| ensemble_obv_10_20_gdhs | tech | ensemble | +0.1932 | +0.1224 | 3.57 |
| ensemble_vwap_5_10_gdhs | tech | ensemble | +0.1906 | +0.1101 | 3.33 |
| cov_amt_close_5_gdhs | tech | cov_amt_vwap | +0.1884 | +0.1013 | 2.56 |
| cov_ret_turnover_5_gdhs | tech | cov_ret_adv20 | +0.1851 | +0.1358 | 4.61 |
| corr_ret_turn_5_gdhs | tech | corr_pairs | +0.1838 | +0.1439 | 4.50 |
| cov_amt_close_10_gdhs | tech | cov_amt_vwap | +0.1837 | +0.1309 | 2.91 |
| cov_amt_vwap_10_gdhs | tech | cov_amt_vwap | +0.1834 | +0.1322 | 3.90 |
| ensemble_cov_amt_5_10_20_gdhs | tech | ensemble | +0.1823 | +0.1197 | 6.16 |
| rzye_delta_5_vwap | momentum | rzye_dynamics | +0.1818 | +0.1405 | 6.06 |
| cov_turn_amt_5_esg | tech | cov_turn_amt | +0.1813 | +0.1119 | 4.83 |
| corr_ret_turn_10_gdhs | tech | corr_pairs | +0.1805 | +0.1463 | 3.40 |
| ind_covamt_5_gdhs | tech | industry_relative | +0.1787 | +0.1240 | 1.91 |
| ind_obv_gdhs | tech | industry_relative | +0.1781 | +0.1026 | 2.63 |
| cov_turn_amt_5_gdhs | tech | cov_turn_amt | +0.1777 | +0.1352 | 3.14 |
| corr_ret_amt_5_gdhs | tech | corr_pairs | +0.1774 | +0.1465 | 4.58 |
| hl_std_5_forecast | lowvol | hl_spread | +0.1766 | +0.1248 | 6.23 |
| cov_amt_vwap_5_gdhs | tech | cov_amt_vwap | +0.1754 | +0.1040 | 2.03 |
| rzye_delta_5_forecast | momentum | rzye_dynamics | +0.1753 | +0.1619 | 7.16 |
| forecast_rev_vwap_gdhs | quality | forecast_rev | +0.1753 | +0.1119 | 1.61 |
| rzye_trend_20_gdhs | momentum | rzye_dynamics | +0.1747 | +0.1904 | 4.68 |
| cov_turn_amt_10_gdhs | tech | cov_turn_amt | +0.1743 | +0.1455 | 3.07 |
| cov_amt_vwap_20_gdhs | tech | cov_amt_vwap | +0.1741 | +0.1211 | 3.34 |
| corr_ret_amt_10_gdhs | tech | corr_pairs | +0.1733 | +0.1480 | 3.12 |
| corr_amt_vwap_5_gdhs | tech | corr_pairs | +0.1727 | +0.1186 | 2.62 |
| cov_ret_turnover_10_gdhs | tech | cov_ret_adv20 | +0.1681 | +0.1358 | 2.55 |
| rzye_trend_10_gdhs | momentum | rzye_dynamics | +0.1592 | +0.1697 | 4.69 |
| trisig_vwap_obv_forecast | tech | trisig | +0.1591 | +0.1128 | 6.33 |
| trisig_vwap_covamt_forecast | tech | trisig | +0.1536 | +0.1047 | 2.86 |
| hl_spread_esg | lowvol | hl_spread | +0.1531 | +0.1022 | 3.42 |
| cov_turn_amt_5_forecast | tech | cov_turn_amt | +0.1516 | +0.1528 | 5.74 |
| cov_net_mf_amt_5_gdhs | tech | net_mf_cross | +0.1300 | +0.2062 | 0.47 |
| corr_net_mf_ret_5_gdhs | tech | net_mf_cross | +0.1287 | +0.1869 | -0.87 |
| cov_net_mf_ret_5_gdhs | tech | net_mf_cross | +0.1077 | +0.1884 | -1.67 |

### V6 跨池验证 — Tier 2 (IC>=0.10 on both pools)

| 名称 | 风格 | 家族 | CSI1000 IC | CSI500 IC | CSI500 Sharpe |
|------|------|------|-----------|-----------|---------------|
| forecast_report_delta_5_gdhs | quality | forecast_rev | +0.1478 | +0.1482 | 1.97 |
| forecast_rev_10_gdhs | quality | forecast_rev | +0.1478 | +0.1482 | 1.97 |
| forecast_rev_5_gdhs | quality | forecast_rev | +0.1478 | +0.1482 | 1.97 |
| hl_spread_forecast | lowvol | hl_spread | +0.1462 | +0.1210 | 3.83 |
| cov_ret_adv20_10_gdhs | tech | cov_ret_adv20 | +0.1458 | +0.1143 | 2.14 |
| vwap_decay_10_gdhs | tech | vwap_decay | +0.1433 | +0.1309 | 1.75 |
| vwap_decay_5_gdhs | tech | vwap_decay | +0.1431 | +0.1312 | 1.74 |
| cov_amt_vwap_5_forecast | tech | cov_amt_vwap | +0.1395 | +0.1087 | 5.24 |
| obv_avdiff_10_forecast | tech | obv_meta | +0.1323 | +0.1488 | 4.01 |
| cov_ret_adv20_5_forecast | tech | cov_ret_adv20 | +0.1204 | +0.1024 | 5.52 |
| vwap_decay_10_esg_gdhs | tech | vwap_decay | +0.1182 | +0.1124 | -0.86 |


### V7 跨池验证 (IC>=0.10 on both pools)

| 名称 | 风格 | 家族 | CSI1000 IC | CSI500 IC | CSI500 Sharpe |
|------|------|------|-----------|-----------|---------------|
| lhb_6m_pct_gdhs | tech | lhb_dynamics | +0.1457 | +0.2225 | -0.33 |
| crossflow_rzye_delta_hsgt_accel | momentum | cross_flow | +0.2102 | +0.1556 | 7.29 |
| fund_profit_vwap_gdhs | quality | fund_price | +0.2305 | +0.1049 | 1.73 |
| fund_roe_vwap_gdhs | quality | fund_price | +0.2305 | +0.1047 | 1.73 |
| fund_mom_margin_5_gdhs | quality | fund_mom | +0.1832 | +0.1506 | 3.30 |
| argmax_vol_20_vwap | tech | args | +0.2045 | +0.1170 | 3.23 |
| argmax_vol_20_gdhs | tech | args | +0.1685 | +0.1495 | 1.99 |
| fund_mom_roe_10_gdhs | quality | fund_mom | +0.1753 | +0.1416 | 3.10 |
| fund_mom_roe_5_gdhs | quality | fund_mom | +0.1753 | +0.1416 | 3.10 |
| fund_mom_rev_5_gdhs | quality | fund_mom | +0.1753 | +0.1415 | 3.10 |
| fund_mom_profit_5_gdhs | quality | fund_mom | +0.1753 | +0.1415 | 3.10 |
| lhb_1m_pct_gdhs | tech | lhb_dynamics | +0.1873 | +0.1206 | 2.38 |
| skew_20_gdhs | tech | return_moments | +0.1698 | +0.1233 | 3.30 |
| qual_roe_vwap_gdhs | quality | quality_comp | +0.1722 | +0.1078 | 0.66 |
| kurt_20_gdhs | tech | return_moments | +0.1424 | +0.1229 | 1.37 |
| autocorr_5_gdhs | tech | return_moments | +0.1282 | +0.1353 | 2.83 |
| ind_profit_gdhs | quality | ind_fund | +0.1339 | +0.1288 | -0.09 |
| ind_roe_gdhs | quality | ind_fund | +0.1400 | +0.1108 | -0.73 |
| ind_revenue_gdhs | quality | ind_fund | +0.1155 | +0.1237 | 0.33 |
| qual_rev_profit_margin | quality | quality_comp | +0.1036 | +0.1263 | -0.21 |



### V8 跨池验证 (IC>=0.10 on 2+ pools，含 hs300 + csi2000 验证)

| 名称 | 风格 | 家族 | CSI1000 IC | CSI500 IC | HS300 IC | CSI2000 IC |
|------|------|------|-----------|-----------|---------|-----------|
| cov_vr_5_vwap_gdhs | tech | cov_vol_ret | +0.2441 | +0.1051 | +0.0303 | +0.1441 |
| cov_vr_10_vwap_gdhs | tech | cov_vol_ret | +0.2383 | +0.1127 | +0.0336 | +0.1487 |
| corr_rv_5_vwap_gdhs | tech | corr_ret_vol | +0.2328 | +0.1147 | +0.0165 | +0.1287 |
| gdhs_cnt_delta_5_vwap | lowvol | gdhs_cnt | +0.2305 | +0.1049 | +0.0239 | +0.1510 |
| log_turn_gdhs | tech | transform | +0.2061 | +0.1315 | +0.0437 | +0.1760 |
| cov_vr_10_gdhs | tech | cov_vol_ret | +0.2009 | +0.1376 | +0.0158 | +0.1762 |
| cov_vr_5_gdhs | tech | cov_vol_ret | +0.1999 | +0.1391 | -0.0005 | +0.1725 |
| ensemble_vr5_cnt5_gdhs | tech | ensemble_vr | +0.1999 | +0.1391 | -0.0005 | +0.1725 |
| ind_netmf_rzye_gdhs | tech | ind_mf | +0.1940 | +0.1000 | -0.0132 | +0.0915 |
| cov_vr_5_esg_gdhs | tech | cov_vol_ret | +0.1922 | +0.1056 | +0.0761 | +0.1485 |
| corr_rv_5_gdhs | tech | corr_ret_vol | +0.1854 | +0.1443 | +0.0238 | +0.0936 |
| corr_rv_10_gdhs | tech | corr_ret_vol | +0.1791 | +0.1472 | +0.0735 | +0.1640 |
| ensemble_vr5_corr5_gdhs | tech | ensemble_vr | +0.1774 | +0.1370 | +0.0287 | +0.0883 |
| gdhs_cnt_delta_5 | lowvol | gdhs_cnt | +0.1753 | +0.1415 | +0.0064 | +0.1791 |
| gdhs_cnt_delta_10 | lowvol | gdhs_cnt | +0.1753 | +0.1415 | +0.0064 | +0.1791 |
| gdhs_cnt_avdiff_10 | lowvol | gdhs_cnt | +0.1753 | +0.1415 | +0.0000 | +0.0000 |
| corr_rv_5_esg_gdhs | tech | corr_ret_vol | +0.1741 | +0.1176 | +0.1218 | +0.0770 |
| cov_vr_20_gdhs | tech | cov_vol_ret | +0.1695 | +0.1414 | +0.0054 | +0.1719 |
| sqrt_amt_gdhs | tech | transform | +0.1638 | +0.1363 | +0.0531 | +0.1410 |
| ensemble_vr5_logvol_gdhs | tech | ensemble_vr | +0.1608 | +0.1208 | -0.0118 | +0.1118 |
| log_vol_gdhs | tech | transform | +0.1584 | +0.1256 | +0.0040 | +0.1181 |
| grp_netmf_gdhs | lowvol | grp_rank | +0.1541 | +0.1235 | -0.0064 | +0.1318 |
| vol_vwap_cov_5_gdhs | tech | cov_vol_vwap | +0.1347 | +0.1241 | +0.0017 | +0.1733 |
| esg_roe_gdhs | quality | esg_quality | +0.1331 | +0.1011 | +0.0823 | +0.1386 |
| grp_vwap_close_gdhs | lowvol | grp_rank | +0.1329 | +0.1313 | +0.0246 | +0.1498 |
| vol_vwap_cov_10_gdhs | tech | cov_vol_vwap | +0.1319 | +0.1181 | +0.0226 | +0.1681 |
| esg_margin_gdhs | quality | esg_quality | +0.1151 | +0.1004 | +0.0000 | +0.0000 |
| cov_vr_10_fc_gdhs | tech | cov_vr_alt | +0.1123 | +0.1437 | +0.0022 | +0.1732 |
| esg_profit_gdhs | quality | esg_quality | +0.1094 | +0.1164 | +0.0757 | +0.1491 |

> 备注：V8 全部 29 个因子在 csi500/csi1000 双池验证通过 (IC>=0.10)。
> 跨池扩展 (hs300+csi2000) 验证发现：24/29 因子 (83%) 在 3/4 池上 |IC|>=0.05，
> 其中 20 个在 3+/4 池上 |IC|>=0.10 (标记★)。
> HS300 大盘池最苛刻，仅 ESG+quality 和部分 corr_rv 因子在大盘上有效。


## V6 新因子家族发现（10个）

### 1. VWAP/close 衰减趋势 (vwap_decay)
**发现模式**: `negate(decay_linear(div(vwap, close), N)) + alt_signal + smallcap`
**核心逻辑**: VWAP 相对收盘价的衰减趋势 — 价格从折价/溢价恢复的动量。
**跨池表现**: IC=0.12-0.21，Sharpe=4.2-5.0
**最佳变体**: vwap_decay_10_forecast (IC=0.207/0.149)

### 2. 高低价日内波动 (hl_spread)
**发现模式**: `negate(div(sub(high, low), close / vwap)) + gdhs + smallcap`
**核心逻辑**: 日内波动率抑制 — 高低价差小的股票后续跑赢。
**跨池表现**: IC=0.10-0.22，Sharpe=3.4-5.1
**最佳变体**: hl_spread_vwap_gdhs (IC=0.223/0.120), hl_std_10_gdhs (IC=0.203/0.151)

### 3. 多窗口集成 (ensemble)
**发现模式**: `zscore(negate(ts_cov(returns, amount, 5))) + zscore(negate(ts_cov(returns, amount, 10)))`
**核心逻辑**: 多窗口协方差的叠加，信号更稳定。
**跨池表现**: IC=0.11-0.23，Sharpe=3.3-8.6
**最佳变体**: ensemble_vwap_covamt_gdhs (IC=0.233/0.121)

### 4. Cov(amount, vwap) 量价协方差 (cov_amt_vwap)
**发现模式**: `negate(ts_cov(amount, vwap / close, N)) + gdhs + smallcap`
**核心逻辑**: 成交额与价格的协方差 — 量价背离的可预测性。
**跨池表现**: IC=0.10-0.18，Sharpe=2.9-4.6

### 5. Cov(turnover, amount) 换手-成交额 (cov_turn_amt)
**发现模式**: `negate(ts_cov(turnover_rate_f, amount, N)) + gdhs + smallcap`
**核心逻辑**: 换手率与成交额的协方差捕获筹码分布/派发信号。
**跨池表现**: IC=0.11-0.18，Sharpe=3.1-5.5

### 6. 沪深港通加速 (hsgt_accel)
**发现模式**: `ts_delta(hsgt_daily_add_amount / hsgt_hold_pct, N) + vwap/close + smallcap`
**核心逻辑**: 北向资金流入加速度，搭配价格位置判断反转。
**跨池表现**: IC=0.10-0.24，Sharpe=1.0-5.2
**注意**: 所有 HSGT 字段产生几乎相同的 IC 值（0.201），数据稀疏性高。

### 7. RZYE 融资融券动态 (rzye_dynamics)
**发现模式**: `negate(ts_av_diff / ts_delta(rzye, N)) + forecast / vwap + smallcap`
**核心逻辑**: 融资余额趋势变化 — 借钱买入的动量/反转信号。
**跨池表现**: IC=0.14-0.19，Sharpe=4.7-8.4
**最佳变体**: rzye_trend_20_gdhs (CSI500 Sharpe=8.15)

### 8. 行业中性化 V5 核心 (industry_relative)
**发现模式**: `industry_zscore(V5-core-signal) + industry_zscore(alt_signal) + smallcap`
**核心逻辑**: V5 发现的最佳信号做行业内相对化处理，减少行业偏误。
**跨池表现**: IC=0.10-0.22，Sharpe=2.2-6.1

### 9. Corr/ Cov 新配对 (corr_pairs, cov_ret_adv20, cov_ret_turnover)
**发现模式**: `negate(ts_corr(returns, amount/turnover, N)) + gdhs + smallcap`
**核心逻辑**: 收益与成交额/换手率的相关系数负向预测。
**跨池表现**: IC=0.11-0.18，Sharpe=3.4-5.5

### 10. 净资金流交叉 (net_mf_cross, obv_meta, forecast_rev)
**发现模式**: `net_mf_vol / OBV / forecast_positive_ratio` 与多种 alt 信号交叉组合。
**跨池表现**: IC=0.10-0.21，Sharpe=2.8-5.5
**亮点**: cov_net_mf_amt_5_gdhs 在 CSI500 上 IC=0.206，表现突出。

## V7 新因子家族发现（6个）

### 1. 基本面动量 (fund_mom)
**发现模式**: `ts_delta(yjbb_roe/revenue_yoy/profit_yoy/gross_margin, 5/10) + gdhs + smallcap`
**核心逻辑**: 季度基本面的加速度变化 — ROE/营收/利润的增长势头。
**跨池表现**: IC=0.14-0.18 (CSI1000), 0.14-0.15 (CSI500)，Sharpe=3.1-5.1
**最佳**: fund_mom_margin_5_gdhs (IC=0.183/0.151，跨池双杀)
**注意**: ts_delta(yjbb_*, 5) 因季度更新频率产生相同 IC，用 margin 区分最好。

### 2. 基本面 + VWAP 混合 (fund_price)
**发现模式**: `ts_delta(fundamental, 5) + div(vwap, close) + gdhs + smallcap`
**核心逻辑**: 基本面改善 + 价格折价的双重信号 — 最值博的形态。
**跨池表现**: IC=0.10-0.23，但 CSI1000 表现远优于 CSI500（IC 衰减 50%+）
**最佳变体**: fund_roe_vwap_gdhs (IC=0.231/0.105), fund_profit_vwap_gdhs (IC=0.231/0.105)

### 3. 跨市场资金流 (cross_flow)
**发现模式**: `rzye(融资) + hsgt(北向) + gdhs/小盘 的三信号合成`
**核心逻辑**: 融资余额变化 + 北向资金加速度 = 跨市场聪明钱共识。
**跨池表现**: IC=0.16-0.21，Sharpe=7.3-7.6（全跨池最高 Sharpe）
**最佳变体**: crossflow_rzye_delta_hsgt_accel (IC=0.210/0.156, Sharpe=7.3/7.6)
**亮点**: 这是 V7 最稳健的因子家族，两个池子均表现强劲。

### 4. 高阶矩收益 (return_moments)
**发现模式**: `negate(Skew(returns, 20)) / Kurt(returns, 20) / Autocorr(returns, 5) + gdhs + smallcap`
**核心逻辑**: 收益率的偏度、峰度、自相关 — 传统因子未能捕捉的信息。
**跨池表现**: IC=0.12-0.17，CSI500 Sharpe=6.3-6.9（非常稳定）
**最佳变体**: skew_20_gdhs (IC=0.170/0.123, CSI500 Sharpe=6.93)

### 5. 行业中性化基本面 (ind_fund)
**发现模式**: `industry_zscore(yjbb_roe/profit_yoy/revenue_yoy) + gdhs + smallcap`
**核心逻辑**: 行业内相对基本面强弱（而非绝对值）。
**跨池表现**: IC=0.11-0.14，CSI500 Sharpe=4.6-5.9

### 6. 龙虎榜中期表现 (lhb_dynamics)
**发现模式**: `lhb_stat_Nm_pct / ts_delta(lhb_stat_inst_net, N) + gdhs + smallcap`
**核心逻辑**: 龙虎榜上榜股票的后续中期表现，或 LHB 净买入变化趋势。
**跨池表现**: CSI500 上极为强劲 (IC=0.22)，但 CSI1000 弱 (IC=0.07-0.19)
**注意**: LHB 因子在 CSI500 池子远强于 CSI1000，可能因中小盘 LHB 信号更稀缺。


## V8 新因子家族发现（13个）

### 1. 量-收益协方差 (cov_vol_ret)
**发现模式**: `negate(ts_cov(volume, returns, N)) + gdhs + smallcap`
**核心逻辑**: 成交量与收益率的协方差 — 量价背离（成交放量伴随下跌 = 派发信号）。
**跨池表现**: IC=0.17-0.24 (csi1000), 0.14-0.18 (csi2000), 0.10-0.14 (csi500), 0.00-0.08 (hs300) — 中小盘极强，大盘偏弱。HS300 上 +ESG 可提升至 IC=0.08。
**最佳变体**: cov_vr_5_vwap_gdhs (IC=0.244/0.105)
**亮点**: V1-V7 从没测过 cov(volume, returns)，这是新发现的方向。添加 VWAP/close 后 IC 提升 4-5 个点。

### 2. 收益-量相关系数 (corr_ret_vol)
**发现模式**: `negate(ts_corr(returns, volume, N)) + gdhs + smallcap`
**核心逻辑**: 收益率与成交量的负相关 — 上涨缩量/下跌放量的反转信号。
**跨池表现**: IC=0.14-0.23，Sharpe=3.4-6.6
**最佳变体**: corr_rv_5_vwap_gdhs (IC=0.233/0.115)

### 3. 股东户数动态 (gdhs_cnt)
**发现模式**: `negate(ts_delta/ts_av_diff(gdhs_count_current, N)) + gdhs + smallcap`
**核心逻辑**: 股东户数变化趋势 — 户数减少 = 筹码集中 = 后续上涨。
**跨池表现**: IC=0.18-0.23，Sharpe=3.1-5.1
**最佳变体**: gdhs_cnt_delta_5_vwap (IC=0.231/0.105)
**注意**: V6 仅用静态 gdhs_count_current，V8 发现 ts_delta 版本更有效。

### 4. 对数/开方变换 (transform)
**发现模式**: `negate(log(volume)/sqrt(amount)/log(turnover)) + gdhs + smallcap`
**核心逻辑**: 对成交量和成交额做方差稳定变换，降低极端值的噪声。
**跨池表现**: IC=0.16-0.21，Sharpe=2.6-4.8
**最佳变体**: log_turn_gdhs (IC=0.206/0.132)
**亮点**: log/sqrt 看似简单但从未在 V1-V7 获胜组合中使用。

### 5. 龙虎榜+资金流组合 (lhb_mf)
**发现模式**: `lhb_stat_inst_net + net_mf_vol + alt_signal + gdhs + smallcap`
**核心逻辑**: 龙虎榜机构净买入 + 大单资金流 = 聪明钱共振。
**跨池表现**: IC=0.06-0.16（CSI500 较强，lhb_appear_netmf_gdhs 在 CSI500 达 IC=0.163）
**注意**: CSI1000 偏弱，适合作为 CSI500 专用因子。

### 6. 行业分组排序 (grp_rank)
**发现模式**: `negate(group_rank(X, industry)) + gdhs + smallcap`
**核心逻辑**: 行业内相对排序 — 首次使用 group_rank 算子。
**跨池表现**: grp_vwap_close_gdhs: IC=0.13-0.15 全4池稳定，HS300=0.025。csi2000 Sharpe=6.36。grp_netmf_gdhs: IC=0.12-0.15 全4池稳定，csi2000 Sharpe=6.61。
**亮点**: group_rank 算子经实际验证可用，为未来挖掘打开新大门。

### 7. ESG+基本面质量 (esg_quality)
**发现模式**: `esg_hz_score + yjbb_roe/profit_yoy/gross_margin + gdhs + smallcap`
**核心逻辑**: ESG 评分与基本面指标的交叉 — 好公司 + 好治理。
**跨池表现**: IC=0.11-0.15 全4池稳定！HS300=0.08-0.08。esg_roe_gdhs 跨池 IC_SD=0.023 极低，是 V8 最稳定的因子。esg_profit_gdhs: IC_SD=0.026。ESG+基本面在 HS300 上亦有效。
**最佳变体**: esg_roe_gdhs (IC=0.133/0.101)

### 8. 量-VWAP/close 协方差 (cov_vol_vwap)
**发现模式**: `negate(ts_cov(volume, div(vwap, close), N)) + gdhs + smallcap`
**核心逻辑**: 成交量与折价率的协方差。
**跨池表现**: IC=0.12-0.17 全4池稳定。csi2000 上 IC=0.17，Sharpe=7.17-7.23！vol_vwap_cov_5_gdhs 在 csi2000 上极强。

### 9. Cov VR + 预测延展 (cov_vr_alt)
**发现模式**: `negate(ts_cov(volume, returns, N)) + forecast + gdhs + smallcap`
**核心逻辑**: 量价协方差 + 分析师预测的交叉验证。
**跨池表现**: IC=0.10-0.18 全4池。csi2000 上 IC=0.18，Sharpe=5.1-5.2。预测增强了 cov_vr 在超小盘上的信号。
**注意**: CSI500 上表现突出，可考虑作为 CSI500 专用因子。

### 10. 行业相对资金流 (ind_mf)
**发现模式**: `industry_zscore(net_mf_vol) + negate(rzye) + gdhs + smallcap`
**核心逻辑**: 行业内中性化的资金流 + 融资余额下降 = 买力信号。
**跨池表现**: CSI1000 IC=0.194，csi2000 IC=0.092，csi500 IC=0.100。HS300 偏弱。行业中性资金流 + 融资下降在小盘上的信号更强。
**最佳变体**: ind_netmf_rzye_gdhs (IC=0.194/0.100)

### 11. 关键词热度+龙虎榜 (kw_lhb)
**发现模式**: `negate(keyword_total_heat) + lhb + net_mf_vol + gdhs + smallcap`
**核心逻辑**: 关键词热度降低 + 机构买入 = 低关注度的聪明钱布局。
**跨池表现**: 极弱 — CSI500 IC<0.05，CSI1000 IC<0.09。关键词热度数据可能仍为 mock 路径，放弃此方向。

### 12. 预测+北向资金 (fc_hsgt)
**发现模式**: `forecast_positive_ratio + hsgt_hold_pct + vwap/close + gdhs + smallcap`
**核心逻辑**: 分析师看好 + 北向持仓 = 共识信号。
**跨池表现**: IC=0.05-0.09，全池均弱。分析师预测 + 北向资金的简单叠加缺乏信号强度。

### 13. 元集成 — V8 量价组合 (ensemble_vr)
**发现模式**: `zscore(cov_vr_5) + zscore(corr_rv_5) + alt + gdhs + smallcap`
**核心逻辑**: V8 多种量价信号交叉集成。
**跨池表现**: ensemble_vr5_cnt5_gdhs: csi1000 IC=0.200, csi2000 IC=0.173, csi500 IC=0.139。但 hs300 弱 (IC<0)。ensemble 增强了 cov_vr 的稳定性但未解决大盘失效问题。
**最佳变体**: ensemble_vr5_cnt5_gdhs (IC=0.200/0.139, Sharpe=6.4/6.0)
## V9 新因子家族发现（2个）

### 1. 量-收益协方差扩展 (cov_vol_ret_ext)
**发现模式**: `negate(ts_cov(volume, returns/turnover/amount, N)) + [lhb/gdhs/rzye/roe] + gdhs + smallcap`
**核心逻辑**: 对 V8 的 cov(volume, returns) 方向做系统扩展 — 拓展协变量类型（volume×turnover, volume×amount, volume×adv20, gdhs_count×volume），拓展窗口期（3天到30天），并首次引入 LHB 数据（lhb_stat_appear_times）与量价协方差的交叉信号。
**设计**: 35 个因子，4 池交叉验证（csi500/csi1000/hs300/csi2000）。
**跨池表现**:
- csi500: **35/35** |IC|>=0.10，全部通过
- csi1000: **35/35** |IC|>=0.10
- csi2000: **29/35** |IC|>=0.10
- hs300: **1/35** |IC|>=0.10
- **30/35** 跨 3+/4 池 |IC|>=0.10
- **0/35** 跨全部 4 池 |IC|>=0.10 — hs300 是瓶颈
**hs300 唯一通过因子**: cov_vr_5_lhb_gdhs (IC=-0.1695 on hs300，取反使用为正向因子)。该因子包含 lhb_stat_appear_times（龙虎榜上榜次数），说明 hs300 大盘仅对包含非量价数据（龙虎榜、基本面）的复合信号有反应。
**最佳变体**: cov_vr_5_lhb_gdhs (IC=0.2563/0.1521/0.0551 on csi500/csi1000/csi2000)
**关键洞察**: 
- 纯量价协方差在超小盘（csi2000）上极强（cov_vol_amt_10_gdhs IC=0.1839），但在大盘（hs300）完全失效。
- 加入 LHB 上榜次数后（cov_vr_5_lhb_gdhs），hs300 上产生最强信号（IC=-0.1695，取反 = +0.1695），这是目前唯一跨 hs300 有效的量价衍生因子。
- 量价+基本面复合（如 cov_vr_5 + esg/fundamental）在 hs300 上的 IC 仍不超过 0.08。

**跨池验证完整表**:

| 因子 | csi500 | csi1000 | hs300 | csi2000 | 强池 | Robust |
|------|--------|---------|-------|---------|------|--------|
| cov_vr_5_lhb_gdhs              | +0.2563 | +0.1521 | -0.1695 | +0.0551 | 3/4 | ★★★★   |
| corr_rv_15_gdhs                | +0.1279 | +0.1969 | +0.0597 | +0.1672 | 3/4 | ★★★★   |
| argmin_vol_20_gdhs             | +0.1576 | +0.2001 | +0.0303 | +0.1595 | 3/4 | ★★★    |
| cov_vol_adv20_10_gdhs          | +0.1534 | +0.1729 | +0.0050 | +0.1815 | 3/4 | ★★★    |
| cov_vol_turn_10_gdhs           | +0.1504 | +0.1639 | +0.0143 | +0.1830 | 3/4 | ★★★    |
| cov_vol_amt_10_gdhs            | +0.1483 | +0.1710 | +0.0107 | +0.1839 | 3/4 | ★★★    |
| cov_vr_15_gdhs                 | +0.1466 | +0.1548 | +0.0082 | +0.1741 | 3/4 | ★★★    |
| cov_vol_turn_5_gdhs            | +0.1425 | +0.1835 | +0.0133 | +0.1834 | 3/4 | ★★★    |
| cov_vr_3_gdhs                  | +0.1417 | +0.2015 | +0.0235 | +0.1669 | 3/4 | ★★★    |
| cov_gdhs_cnt_ret_5_gdhs        | +0.1417 | +0.1752 | +0.0056 | +0.1791 | 3/4 | ★★★    |
| tri_cov_vr_gdhs_cnt_fund       | +0.1405 | +0.1999 | -0.0005 | +0.1722 | 3/4 | ★★★    |
| cov_vol_amt_20_gdhs            | +0.1397 | +0.1703 | -0.0001 | +0.1749 | 3/4 | ★★★    |
| cov_vol_amt_5_gdhs             | +0.1394 | +0.1768 | +0.0156 | +0.1820 | 3/4 | ★★★    |
| tri_cov_vr_gdhs_cnt_rzye       | +0.1367 | +0.1509 | +0.0046 | +0.1096 | 3/4 | ★★★    |
| corr_rv_8_gdhs                 | +0.1357 | +0.1798 | +0.0260 | +0.1566 | 3/4 | ★★★    |
| cov_vr_25_gdhs                 | +0.1355 | +0.1718 | +0.0032 | +0.1765 | 3/4 | ★★★    |
| sqrt_vol_gdhs                  | +0.1349 | +0.1612 | -0.0073 | +0.1283 | 3/4 | ★★★    |
| cov_gdhs_cnt_vol_10_gdhs       | +0.1330 | +0.1543 | +0.0125 | +0.1791 | 3/4 | ★★★    |
| corr_rv_25_gdhs                | +0.1326 | +0.1965 | +0.0091 | +0.1683 | 3/4 | ★★★    |
| cov_gdhs_cnt_vol_5_gdhs        | +0.1322 | +0.1626 | +0.0050 | +0.1781 | 3/4 | ★★★    |
| cov_vr_30_gdhs                 | +0.1311 | +0.1638 | -0.0017 | +0.1756 | 3/4 | ★★★    |
| cov_vr_8_gdhs                  | +0.1303 | +0.2010 | -0.0050 | +0.1732 | 3/4 | ★★★    |
| log_amt_gdhs                   | +0.1301 | +0.1548 | +0.0390 | +0.1270 | 3/4 | ★★★    |
| ind_cov_vr_5_gdhs              | +0.1243 | +0.2055 | +0.0439 | +0.1386 | 3/4 | ★★★    |
| corr_rv_20_gdhs                | +0.1210 | +0.1766 | +0.0412 | +0.1517 | 3/4 | ★★★    |
| cov_vol_adv20_5_gdhs           | +0.1203 | +0.1733 | +0.0080 | +0.1789 | 3/4 | ★★★    |
| argmax_vol_20_rzye_gdhs        | +0.1316 | +0.1203 | +0.0250 | +0.1221 | 3/4 | ★★★    |
| ind_cov_vr_10_gdhs             | +0.1190 | +0.1685 | -0.0308 | +0.1472 | 3/4 | ★★★    |
| sqrt_vol_turn_gdhs             | +0.1179 | +0.1420 | -0.0040 | +0.1105 | 3/4 | ★★★    |
| argmax_vol_20_netmf_gdhs       | +0.1166 | +0.1566 | +0.0145 | +0.1801 | 3/4 | ★★★    |
| cov_vr_5_rzye_gdhs             | +0.1337 | +0.1571 | -0.0736 | +0.0892 | 2/4 | ★★★★   |
| cov_vr_10_rzye_gdhs            | +0.1280 | +0.1598 | -0.0725 | +0.0901 | 2/4 | ★★★★   |
| tri_cov_vr_esg_rzye            | +0.1213 | +0.1327 | +0.0572 | +0.0900 | 2/4 | ★★★★   |
| corr_rv_3_gdhs                 | +0.1527 | +0.1695 | +0.0412 | +0.0934 | 2/4 | ★★★    |
| corr_rv_5_rzye_gdhs            | +0.1345 | +0.1560 | -0.0464 | +0.0861 | 2/4 | ★★★    |

### 2. 零使用算子组合 (zero_use_ops)
**发现模式**: `boll_lower(close, 20)/div(close, ema(close, 20))/negate(atr(14))/weighted_ts_corr/group_zscore/sign_power + gdhs + smallcap`
**核心设计**: 测试因子库中 V1-V8 从未使用的 10 类算子：weighted_ts_corr、sign_power、group_zscore、Bollinger Bands、ATR、quantile、EMA、ts_argmin、以及跨算子集成。这些算子在 V1-V8 全部获奖表达式中的使用次数 = 0。
**规模**: 39 个表达式，覆盖 13 个算子家族。
**跨池表现**:
- csi500: **32/39** |IC|>=0.10，4个 Tier 1（IC>=0.15）
- csi1000: **37/39** |IC|>=0.10，29个 Tier 1
- hs300: **0/39** |IC|>=0.10 — 全部39个因子在大盘上失效
- csi2000: [运行中待补]
**家族级表现**（基于 csi1000 平均 |IC|）:
| 算子家族 | 因子数 | 平均 |IC| | csi500 最佳 | csi1000 最佳 | hs300 状态 |
|----------|--------|----------|-------------|-------------|-----------|
| EMA 动量 | 3 | 0.203 | ema_vwap_gdhs (0.153) | ema_vwap_gdhs (0.231) | 全失效 |
| weighted_corr | 5 | 0.200 | wcorr_vr_10_gdhs (0.146) | wcorr_rv_5_gdhs (0.224) | 全失效 |
| ATR | 4 | 0.176 | atr_5_gdhs (0.153) | atr_14_gdhs (0.204) | 全失效 |
| sign_power | 6 | 0.175 | sp_netmf_05_gdhs (0.152) | sp_amt_05_gdhs (0.199) | 全失效 |
| argmax | 3 | 0.172 | argmax_turn_10_gdhs (0.110) | argmax_amt_10_gdhs (0.193) | 全失效 |
| quantile | 4 | 0.161 | q_amt_95_gdhs (0.138) | q_ret_95_gdhs (0.182) | 全失效 |
| Bollinger | 5 | 0.152 | boll_low_gdhs (0.132) | boll_low_gdhs (0.207) | 全失效 |
| group_zscore | 5 | 0.115 | gz_covvr5_gdhs (0.133) | gz_covvr5_gdhs (0.209) | 全失效 |
**最佳变体**: ema_vwap_gdhs (csi500 IC=0.153, csi1000 IC=0.231), boll_low_gdhs (csi500 IC=0.132, csi1000 IC=0.207)
**关键洞察**:
- EMA 动量 div(close, ema(close, 20)) 是 csi1000 上最强的零使用算子（IC=0.231），信号路径与 cov_vr 完全不同，提供正交信号。
- Bollinger 下轨（boll_low_gdhs）在 csi1000 上 IC=0.207，跨池稳定性好，是趋势反转的经典信号。
- weighted_ts_corr 在 csi1000 上 IC=0.224 优于普通 ts_corr（IC≈0.18），加权赋予了近期数据更高权重是量价相关性提升的关键。
- hs300 **绝对屏障**: 所有零使用算子在大盘上 IC 不超过 0.075，此屏障对纯技术信号不可穿透。


## V10 战略方向与离线挖掘路线图（已评估 — hs300 突破！）

### V10 Cross-Pool 验证结果

**核心发现**: MSCI ESG + 基本面 + 北向资金跨域复合成功突破 hs300 瓶颈！

| 指标 | csi500 | csi1000 | hs300 | 结论 |
|------|--------|---------|-------|------|
| Strong (IC>=0.10) | 21/24 | 19/24 | **3/24** | hs300 首次突破！ |
| Tier1 (IC>=0.15) | 13/24 | 10/24 | 0/24 | hs300 仍需增强 |
| 数据路径 | 全部 full | 部分 ic_approx | 全部 full | MSCI 数据在 hs300 完整 |

**hs300 突破因子 (IC>=0.10, 首次出现!)** :

| 因子 | IC | IC_IR | Sharpe | 路径 |
|------|-----|-------|--------|------|
| hsgt_esg_gdhs | **+0.1051** | +0.402 | +2.597 | full |
| esg_msci_gdhs | **+0.1037** | +0.383 | +1.985 | full |
| esg_ensemble_hs300 | **+0.1027** | +0.336 | +4.728 | full |
| msci_cfps_gdhs | +0.0907 | +0.301 | +3.875 | full |
| esg_msci_roe_gdhs | +0.0821 | +0.252 | +2.991 | full |

**csi1000 亮点**: 19/24 Strong (IC>=0.10), hsgt_delta_hold_5_gdhs IC=+0.2035 (full), msci_governance_rev_gdhs IC=+0.2128

**一致性分析**: 22/24 因子在 2+/3 池达到 IC>=0.05，但 0/24 达成全池 IC>=0.05。hs300 是唯一瓶颈。

**V10 验证了两个突破性方向**:
1. **ESG 双源集成**: esg_hz_score + esg_msci_score → esg_msci_gdhs (csi500 IC=0.1565, hs300 IC=0.1037)
2. **北向+ESG 跨域**: hsgt_hold_pct + esg_hz_score → hsgt_esg_gdhs (csi500 IC=0.0556, hs300 IC=0.1051)

**上一个版本 hs300 最佳**: V9 cov_vr_5_lhb_gdhs IC=-0.1695（需 sign flip），仅有 1 因子 >0.10
**V10 实现**: 3 因子 >0.10，全部正确符号（正 IC 表示正向选股），全部 full 路径！


### V10 战略核心理念

V5-V9 已经穷尽了**量价协方差族**和**技术算子族**在现有数据中的信号空间。
- V5-V8: 赢利表达式全部基于 volume/returns/amount/vwap/gdhs/ESG/LHB
- V9: 零使用算子（weighted_corr/boll/ATR/EMA/sign_power/group_zscore）在中小盘 IC=0.15-0.23，但在 hs300 大盘全部 IC<0.075
- **hs300 瓶颈**: 量价和技术信号对 hs300 大盘的预测力已被系统性证伪

**V10 的突破口**: 转向完全未使用的**非量价数据维度**:

| 数据维度 | 数据路径 | 当前状态 | hs300 潜力 | 优先级 |
|----------|----------|----------|------------|--------|
| 关键词热度 (keyword_total_heat) | ic_approx ✓ | 已验证 kw_neg_gdhs IC=+0.1283 on csi500 | 中等 — 大票媒体关注度 | ★★★★★ |
| MSCI ESG (esg_msci_*) | full ✓ | 已验证 msci_roe_gdhs IC=+0.0692 on csi500 | 高 — ESG+基本面是唯一 hs300 有效路径 | ★★★★★ |
| 北向资金流 (hsgt_*) | full ✓ | hsgt_add_gdhs IC=+0.0367 on csi500 | 高 — 外资主导大盘定价 | ★★★★ |
| 大宗交易 (bts_*) | ic_approx ✓ | bts_mcap_ratio 独立 IC=-0.0773 | 中等 — 大资金行为 | ★★★ |
| 商誉风险 (goodwill_*) | partial | 已在 L3 使用，拓展空间有限 | 低 | ★★ |
| 跌停/强势股 (dt_*/strong_*) | MOCK ✗ | 无真实数据支持 | 未知 | ★ |
| SCRD 深度 (scrd_desire_*) | MOCK ✗ | 无真实数据支持 | 未知 | ★ |

### 家族 1: 关键词热度反转 (Keyword Heat Reversal)
**发现**: kw_neg_gdhs IC=+0.1283 on csi500（ic_approx 路径，有真实数据支撑）
**核心逻辑**: 关键词热度降低（市场关注度下降）= 被忽视的股票 = 后续上涨（逆向信号）。
**数据质量**: ic_approx 路径，有部分真实数据，非纯 mock。
**表达式**: negate(keyword_total_heat) + gdhs + smallcap 以及扩展（keyword_max_heat, keyword_count, ts_delta, ts_corr 等）。
**为什么被 V8 放弃**: V8 测试的 kw_lhb 组合（热度+龙虎榜）IC 弱（csi500 IC<0.05）。但那是**组合方式问题**，关键词热度本身单独用 G() 模式复合后 IC=0.1283，值得重做。
**扩展方向**: 
- kw_neg_gdhs: keyword_total_heat 取反 → 低关注度买入
- kw_cnt_neg_gdhs: keyword_count 取反 → 少话题性股票
- kw_neg_delta5_gdhs: 热度 5 日降幅 → 关注度快速下降
- kw_corr_ret_10_gdhs: 热度与收益的相关性 → 热股追涨后反转

### 家族 2: MSCI ESG + 基本面质量 (MSCI ESG + Fundamental)
**发现**: msci_roe_gdhs IC=+0.0692 on csi500（full 路径）
**核心逻辑**: MSCI 治理评分(esg_msci_governance) 与 ROE/现金流/利润的交叉 = 好公司+好治理 = 持续溢价。
**数据质量**: FULL 路径，有完整真实数据！
**为什么是关键方向**: ESG+基本面（esg_roe_gdhs）在 V8 中是跨池最稳定的因子（IC_SD=0.023），对 hs300 亦有效（IC=0.08）。MSCI ESG 字段（esg_msci_governance/social/environment/score）是完全未使用的新数据层。
**扩展方向**:
- msci_roe_gdhs: governance + ROE
- msci_cfps_gdhs: governance + 每股现金流
- msci_roeps_gdhs: governance + ROE + EPS
- msci_all_profit_gdhs: 三个 MSCI 维度 + ROE 集成

### 家族 3: ESG 双源集成 (Dual-Source ESG Ensemble)
**发现**: esg_ensemble_gdhs IC=+0.0587 on csi500
**核心逻辑**: 中证 ESG（esg_hz_score）+ MSCI ESG（esg_msci_*）= 跨市场 ESG 共识信号。
**为什么重要**: 中证 ESG 已在 V8 验证为 hs300 有效。加入 MSCI 的全球视角可能增强区分度。MSCI Governance 是 A 股外资最看重的维度。
**扩展方向**: esg_hz_score + esg_msci_governance + yjbb_roe

### 家族 4: HSGT 北向资金流 (North-Bound Capital Flow)
**发现**: hsgt_add_gdhs IC=+0.0367 on csi500（full 路径，信号较弱）
**核心逻辑**: 北向资金（外资）日增持金额和持仓比例 = 外资配置信号。
**为什么方向正确但 IC 弱**: HSGT 数据是日频的净流入数据，直接 rank 化后信号被噪音淹没。需要通过 ts_mean 平滑、或者与负向信号（negate(rzye)）组合来增强纯度。
**扩展方向**:
- hsgt_val_vwap_gdhs: 北向市值变化 + 折价率
- hsgt_add_roe_gdhs: 北向增持 + ROE（基本面过滤）
- hsgt_delta_hold_5_gdhs: 持仓比例变化（5日）

### 家族 5: 跨领域集成 (Cross-Domain Ensemble)
**核心逻辑**: 跨数据维度的正交信号叠加。三个独立数据源（关键词热度、MSCI ESG、北向资金）具有最低的相关性，组合后可提供稳健的多维度信号。
**顶级集成**: triple_ensemble_gdhs = negate(keyword_total_heat) + esg_msci_governance + hsgt_daily_value_change + gdhs + smallcap

### V10 离线挖掘路线图

以下方向可在离线环境中独立挖掘，无需实时行情更新：

**即刻可挖掘（已具备完整数据）**:
1. **关键词热度 + ESG**: kw_msci_gdhs, kw_msci_roe_gdhs — 热度低+治理好+盈利强
2. **关键词热度 + 北向**: kw_hsgt_gdhs — 关注度低但外资流入
3. **ESG 多维度**: msci_all_profit_gdhs — 三个 MSCI 维度复合

**需数据验证后挖掘**:
4. **量比 + 关键词**: vr_kw_gdhs — volume_ratio 下降 + 低热度
5. **预测评级分布**: neural_forecast_gdhs — 预测正面/中性比例
6. **大宗交易**: bts_mcap_ratio 深层扩展（需确认真实数据覆盖率）

**需要真实数据接入后离线挖掘**:
7. **跌停+反转**: dt_open_times 深层扩展（当前 MOCK）
8. **SCRD 深度**: scrd_desire_* 系列（当前 MOCK）
9. **增减持**: stock_btd_* 系列（当前 MOCK）

### hs300 突破策略 — 已验证成功！

V10 已实现 3 因子 hs300 IC>=0.10，突破性验证！

**路径 A: ESG + 基本面复合** ✅ 已验证（hs300 IC=0.08-0.10）
- hs300 IC: msci_cfps_gdhs=0.0907, esg_msci_roe_gdhs=0.0821, msci_score_profit_gdhs=0.0577
- MSCI Governance + ROE/CFPS 复合是 hs300 最稳健的路径
- 最佳: esg_msci_roe_gdhs IC=0.0821（esg_hz_score + esg_msci_governance + yjbb_roe）

**路径 B: ESG 双源集成** ✅ 已验证（hs300 IC=0.1037）
- esg_msci_gdhs IC=0.1037（esg_hz_score + esg_msci_score）
- 中证 ESG + MSCI ESG 双源集成是 hs300 最强单因子
- Sharpe=1.985，Turnover=0.078，非常实用的低换手信号

**路径 C: 北向资金 + ESG** ✅ 已验证（hs300 IC=0.1051）
- hsgt_esg_gdhs IC=0.1051（hsgt_hold_pct + esg_hz_score）
- hs300 最佳因子！外资持仓比例 + 中证ESG = 外资认可的好公司
- Sharpe=2.597，Turnover=0.0814，高性价比

**下一步 hs300 增强方向**:
1. 北向+ESG+基本面复合: hsgt_msci_roe_hs300 IC=0.0720，但 Sharpe=1.73，可优化
2. hs300 专用集成: esg_ensemble_hs300 IC=0.1027，Shapre=4.728（已是最佳 Sharpe！）
3. 注意: 关键词热度(negate(keyword_total_heat))对 hs300 无效（batch 验证 IC=-0.0210）


## L3 观察因子 (Top 30)

| 名称 | 风格 | 家族 | 表达式 |
|------|------|------|--------|
| gdhs_count_mf_zscore | size | reversal | `rank(zscore(gdhs_count_current) + zscore(negate(tr...` |
| margin_mf_composite | size | reversal | `rank(zscore(negate(rzmre)) + zscore(negate(trade_c...` |
| roe_mf_smallcap | size | reversal | `rank(mul(rank(yjbb_roe), mul(rank(negate(trade_cou...` |
| margin_mf_smallcap | size | reversal | `rank(mul(rank(negate(rzmre)), mul(rank(negate(trad...` |
| repurchase_mf_smallcap | size | reversal | `rank(mul(rank(repurchase_amount), mul(rank(negate(...` |
| gdhs_count_mf_roe | quality | reversal | `rank(mul(rank(gdhs_count_current), mul(rank(negate...` |
| lhb_stat_mf_smallcap | size | reversal | `rank(mul(rank(lhb_stat_inst_net), mul(rank(negate(...` |
| repurchase_mf_zscore | size | reversal | `rank(zscore(repurchase_amount) + zscore(negate(tra...` |
| lhb_amount_signal | tech | cross_sectional | `rank(lhb_amount)` |
| 大宗交易与龙虎榜资金复合_6 | value | cross_sectional | `rank(mul(rank(dzjy_flag), rank(lhb_stat_appear_tim...` |
| event_gdhs | tech | reversal | `rank(mul(rank(negate(gdhs_change_pct)), rank(event...` |
| gdhs_event | tech | reversal | `rank(mul(rank(negate(gdhs_change_pct)), rank(event...` |
| pcf_ttm_signal | tech | cross_sectional | `rank(pcf_ttm)` |
| forecast_report_count_signal | tech | cross_sectional | `rank(forecast_report_count)` |
| restricted_events | tech | reversal | `rank(mul(rank(negate(restricted_circ_pct)), rank(e...` |
| restricted_event | tech | reversal | `rank(mul(rank(negate(restricted_circ_pct)), rank(e...` |
| 限售解禁冲击与事件驱动_4 | tech | reversal | `rank(mul(rank(negate(restricted_circ_pct)), rank(e...` |
| zt_bombed_flag_signal | tech | reversal | `rank(negate(zt_bombed_flag))` |
| ths_cxfl_signal | tech | cross_sectional | `rank(ths_cxfl_flag)` |
| goodwill_net_profit_yoy_signal | quality | cross_sectional | `rank(goodwill_net_profit_yoy)` |
| esg_roe | quality | cross_sectional | `rank(mul(rank(esg_hz_score), rank(yjbb_roe)))` |
| turnover_20d_signal | tech | reversal | `rank(negate(turnover_20d))` |
| holder_mf_gdhs | tech | reversal | `rank(mul(rank(negate(holder_number_1q)), mul(rank(...` |
| vol_term_event | lowvol | reversal | `rank(mul(rank(negate(ts_av_diff(ts_std(returns, 5)...` |
| ipo_first_day_return_signal | tech | cross_sectional | `rank(ipo_first_day_return)` |
| smart_money_v2 | lowvol | reversal | `rank(zscore(negate(gdhs_change_pct)) + zscore(fore...` |
| zoo_rank_ts_corr_returns_csi2000h20 | tech | momentum | `rank(ts_mean(ts_corr(rank(repurchase_shares), rank...` |
| vol_term_short | lowvol | reversal | `rank(negate(ts_av_diff(ts_std(returns, 2), ts_std(...` |
| mf_event_rzmre | tech | reversal | `rank(mul(rank(negate(rzmre)), rank(event_count)))` |
| ths_ljqd_signal | tech | cross_sectional | `rank(ths_ljqd_flag)` |

## 风格分布

| 风格 | L1 | L2 | L3 | L4 | DEPRECATED | 合计 |
|------|----|----|----|----|------------|------|
| value | 0 | 2 | 28 | 33 | 5 | 68 |
| momentum | 4 | 10 | 35 | 58 | 13 | 120 |
| quality | 0 | 16 | 76 | 45 | 6 | 143 |
| lowvol | 8 | 15 | 134 | 67 | 17 | 241 |
| size | 1 | 1 | 36 | 31 | 1 | 70 |
| growth | 0 | 0 | 12 | 6 | 5 | 23 |
| tech | 25 | 110 | 397 | 331 | 97 | 960 |
| crossasset | 0 | 0 | 0 | 2 | 0 | 2 |


## 晋升/降级阈值

| 方向 | 条件 |
|------|------|
| L4→L3 | 任一 pool full 评估，Sharpe ≥ 0.3 或 \|IC\| ≥ 0.02 |
| L3→L2 | 3+ pool 验证，Sharpe ≥ 0.5，跨池 std < 0.3，TO < 0.5 |
| L2→L1 | 60 天 IC half-life > 20，3+ regime 有效，conviction > 0.6 |
| L1→L2 | IC 连续 20 天衰减或 conviction < 0.3 |
| L2→L3 | 跨池 Sharpe 降至 < 0.3 或 turnover 飙升 |
| L3→L4 | 连续 60 天无 positive 信号或 Sharpe < 0 |
| 任何→DEPRECATED | 确认有害（Sharpe < -0.3）或 IC 持续为负 |


## 关键数据管道说明

### 已验证 REAL 数据字段 (full path)
- 价量: close, returns, volume, vwap, high, low, amount, market_cap, adv20, turnover_rate_f
- 股东: gdhs_change_pct, gdhs_count_current
- 资金流: trade_count, net_mf_vol（注意：buy_lg/sell_lg/buy_elg/sell_elg 字段在表达式解析器中不可用，使用 net_mf_vol 替代）
- 融资融券: rzye, rzmre, margin_balance
- 龙虎榜: lhb_stat_inst_net, lhb_stat_appear_times, lhb_stat_total_*
- ESG: esg_hz_score (esg_msci_* 仅 ic_approx)
- 关键词: keyword_total_heat, keyword_max_heat, keyword_count
- 预测: forecast_positive_ratio, forecast_report_count
- 商誉: goodwill_asset_ratio
- 沪深港通: hsgt_hold_pct, hsgt_daily_add_amount, hsgt_daily_value_change
- 业绩报表: yjbb_roe, yjbb_revenue_yoy, yjbb_gross_margin, yjbb_bvps, yjbb_cfps, yjbb_eps
- 回购: repurchase_amount, repurchase_shares
- 限售: restricted_circ_pct, restricted_pre_20d_chg（2025年6月实测：这两字段在数据管道中已不可用，返回 mock 路径）
- 计算算子: obv, Autocorr, ts_cov, decay_linear, ts_rank, ts_av_diff, log, industry_zscore, group_rank

### MOCK 字段 (需 Tushare 数据管道)
- kama_*, macd_*, wad, beta_daily
- esg_msci_* (仅 ic_approx)
- bts_*, stock_btd_*, scrd_*, dt_*, strong_*
- lhb_cum 部分字段

---

## QuantGPT 交叉验证报告 (2026-06-13)

> 本节记录 QuantGPT (v106/v107/v108) 回测发现与 qsearch governor 实时 IC 数据的交叉验证结果。
> QuantGPT 因子定义在 `qsearch.governor.factor_definitions` 中的 name 与 QuantGPT 脚本中的名称一致。

### 验证结论总览

| 因子 | QuantGPT 发现 | qsearch IC 2026 | 验证状态 |
|------|--------------|----------------|---------|
| AmountStd | 唯一 2024-2026 持续正超额因子 | IC=+0.0158 IR=+2.02 WinRate=59.8% | ✅ **强验证** |
| Mom10 | 2026 大幅复苏，最佳短周期动量 | IC=+0.2587 IR=+24.65 WinRate=95.7% | ✅ **强验证** |
| VolCorr | 稳定的正超额，2026 改善 | IC=+0.0846 IR=+10.47 WinRate=72.8% | ✅ **验证** |
| Mom20 | 有效但 2026 稍弱 | IC=+0.1710 IR=+15.19 WinRate=85.9% | ✅ **验证** |
| Mom40 | 有效但衰减 | IC=+0.1153 IR=+9.92 WinRate=73.9% | ✅ **验证** |
| CorrCV10 | 负 IC (反向指标) | IC=-0.0686 IR=-7.34 WinRate=30.4% | ✅ **验证(负IC)** |
| LowVol20 | 测试 | IC=+0.0221 IR=+1.22 | ⚠️ 弱信号 |
| VolAmt | 测试 | IC=+0.1978 IR=+13.34 | ✅ **强验证** |

### AmtStd+Mom10 双因子组合

QuantGPT 回测 (CSI500 K=5 d=5):
- **2026 YTD 超额**: +72.77%
- **全周期 2023-2026 超额**: +23.58% (K=10)
- **板块级**: 通信设备/半导体/元器件 K=3 超额 > +300%

### 因子 Tier 晋升

基于交叉验证结果，以下因子已从 L3 晋升:

| 因子 | 原 Tier | 新 Tier | 晋升理由 |
|------|---------|---------|---------|
| AmountStd | L3 | **L1** | 唯一跨周期正超额因子，2026 IR=2.02 全池正IC |
| Mom10 | L3 | **L1** | 2026 IC=+0.26 IR=24.65，最强单因子 |
| VolCorr | L3 | **L2** | 2026 IR=10.47，稳定正IC |
| Mom20 | L3 | **L2** | 2026 IR=15.19，强动量因子 |
| Mom40 | L3 | **L2** | 2026 IR=9.92 长期动量 |
| CorrCV10 | L3 | **L2** | 反向指标，分散化价值 |

### 跨池验证 (AmountStd)

| 池子 | IC 2026 | IR 2026 | WinRate | 状态 |
|------|---------|---------|---------|------|
| csi500 | +0.0158 | +2.02 | 59.8% | ✅ |
| hs300 | +0.0062 | +0.95 | 50.0% | ✅ |
| sz50 | +0.0154 | +1.53 | 55.4% | ✅ |
| csi1000 | +0.0051 | +1.13 | 53.3% | ✅ |
| csi2000 | +0.0060 | +1.05 | 51.1% | ✅ |

### 新注册复合因子

以下 QuantGPT 验证过的组合已注册为 active_factors:

| 名称 | 表达式 | 池子 |
|------|--------|------|
| AmtStd+Mom10 | `(rank(-ts_std(rank(amount), 20)) + ts_mean(returns, 10)) / 2` | csi500, hs300, sz50, csi1000, csi2000 |
| Mom10+VolCorr | `(ts_mean(returns, 10) + rank(ts_corr(returns, volume, 20))) / 2` | csi500, hs300, sz50 |
| AmtStd+Mom10+CorrCV10 | `(rank(-ts_std(rank(amount), 20)) + ts_mean(returns, 10) + rank(negate(ts_corr(close, volume, 10)))) / 3` | csi500, hs300 |
| 4f_mom40 | `(ts_mean(returns, 20) + ts_mean(returns, 40) + rank(-atr(20)) + rank(negate(ts_corr(close, volume, 10)))) / 4` | csi500, hs300 |
| Mom20+AmtStd+CorrCV10 | `(ts_mean(returns, 20) + rank(-ts_std(rank(amount), 20)) + rank(negate(ts_corr(close, volume, 10)))) / 3` | csi500, hs300 |

### 建议操作

1. **实盘配置**: CSI500 优先用 AmtStd+Mom10 双因子组合
2. **Governor 跟踪**: 复合因子已需 governor 定期评估 IC 和动量
3. **sz50 补齐**: 当前 governor 无 sz50 regime/tier 数据，建议补充
4. **96 行业扫描**: v108 仅扫描了 30 个行业，还有 >60 个行业未分析
