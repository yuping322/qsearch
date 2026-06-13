# 因子库存报告 (FACTOR_INVENTORY)

> 生成时间: 2026-06-13T21:32:28.717132

## 分层总览

| 层级 | 数量 | 占比 | 说明 |
|------|------|------|------|
| L1 | 17 | 2.9% | 生产，实盘在用，持续监控 |
| L2 | 29 | 5.0% | 候选，跨池验证通过，可升级 |
| L3 | 45 | 7.8% | 观察，有初步信号，需进一步验证 |
| L4 | 471 | 81.3% | 库存，定义存在但未评估/已失效 |
| L5 | 17 | 2.9% | 废弃，确认有害，不再评估 |
| **合计** | **579** | **100%** | |

来源: governor.db（2026-06-13 21:32）

## L1 生产因子 (17)

| 名称 | 风格 | 家族 | Best Sharpe | Best IC | 跨池均值 | 池数 | IC Half-life | 表达式 |
|------|------|------|-----------|--------|---------|------|-------------|--------|
| atr_vol_low | lowvol | cross_sectional | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(-1 * atr(close, 14))` |
| dt_eps_growth_trend | value | smoothing | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(dt_eps / ts_mean(dt_eps, 4) - 1)` |
| ema_5d_20d_cross | tech | smoothing | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(ema(close, 5) - ema(close, 20))` |
| eps_ttm_ind_neut | value | value | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(indneutralize(eps_ttm, industry))` |
| industry_zscore_momentum | momentum | momentum | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(industry_zscore(ts_delta(close, 20)))` |
| industry_zscore_pe | value | cross_sectional | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(industry_zscore(-1 * pe))` |
| industry_zscore_roe | quality | cross_sectional | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(industry_zscore(roe))` |
| macd_bar_delta | tech | momentum | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(ts_delta(macd(close, 20), 5))` |
| market_cap_industry_adj | size | value | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(indneutralize(-1 * market_cap, industry))` |
| power_03_momentum | momentum | momentum | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(sign_power(ts_delta(close, 20), 0.3))` |
| return_20d_momentum | momentum | smoothing | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(ts_mean(returns, 20))` |
| revenue_yoy_growth | growth | value | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(indneutralize(revenue_yoy, industry))` |
| roe_waa_industry_adj | quality | value | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(indneutralize(roe_waa, industry))` |
| roe_waa_stability | quality | volatility | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(-1 * ts_std(roe_waa, 4))` |
| rsi_14d_oversold | tech | cross_sectional | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(rsi(close, 14) - 50)` |
| sigmoid_volatility | lowvol | cross_sectional | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(sigmoid(ts_zscore(close, 20)))` |
| vol_std_reversal | lowvol | volatility | 0.000 | 0.00000 | 0.000 | 1 | 0.0 | `rank(-1 * ts_std(close, 20))` |

## L2 候选因子 (29)

| 名称 | 风格 | 家族 | Best Sharpe | Best IC | 池数 | 表达式 |
|------|------|------|-----------|--------|------|--------|
| bollinger_upper_breakout | tech | cross_sectional | 0.000 | 0.00000 | 1 | `rank(close / boll_mid(close, 20) - 1)` |
| bps_book_value | value | cross_sectional | 0.000 | 0.00000 | 1 | `rank(bps)` |
| debt_to_assets_risk | lowvol | cross_sectional | 0.000 | 0.00000 | 1 | `rank(-1 * debt_to_assets)` |
| dt_eps_quality | quality | cross_sectional | 0.000 | 0.00000 | 1 | `rank(dt_eps)` |
| dt_netprofit_yoy_growth | growth | cross_sectional | 0.000 | 0.00000 | 1 | `rank(dt_netprofit_yoy)` |
| ema_20d_60d_trend | tech | smoothing | 0.000 | 0.00000 | 1 | `rank(ema(close, 20) / ema(close, 60) - 1)` |
| eps_growth_momentum | value | cross_sectional | 0.000 | 0.00000 | 1 | `rank(eps_growth)` |
| eps_ttm_growth | value | cross_sectional | 0.000 | 0.00000 | 1 | `rank(eps_ttm)` |
| grossprofit_margin_ind_neut | quality | value | 0.000 | 0.00000 | 1 | `rank(indneutralize(grossprofit_margin, industry))` |
| grossprofit_margin_quality | quality | cross_sectional | 0.000 | 0.00000 | 1 | `rank(grossprofit_margin)` |
| kurt_tail_risk_60 | lowvol | cross_sectional | 0.000 | 0.00000 | 1 | `rank(-1 * ts_kurtosis(close, 60))` |
| macd_ema_hybrid | tech | smoothing | 0.000 | 0.00000 | 1 | `rank(ema(close, 12) / ema(close, 26) - 1)` |
| market_cap_momentum | size | cross_sectional | 0.000 | 0.00000 | 1 | `rank(-1 * market_cap * ts_rank(close, 20))` |
| market_cap_small | size | cross_sectional | 0.000 | 0.00000 | 1 | `rank(-1 * market_cap)` |
| np_yoy_growth | growth | cross_sectional | 0.000 | 0.00000 | 1 | `rank(netprofit_yoy)` |
| pb_lf_value | value | cross_sectional | 0.000 | 0.00000 | 1 | `rank(-1 * pb_lf)` |
| pe_ttm_value | value | cross_sectional | 0.000 | 0.00000 | 1 | `rank(-1 * pe_ttm)` |
| power_05_return_vol | lowvol | cross_sectional | 0.000 | 0.00000 | 1 | `rank(sign_power(returns, 0.5))` |
| roe_ind_neut | quality | value | 0.000 | 0.00000 | 1 | `rank(indneutralize(roe, industry))` |
| roe_waa_quality | quality | cross_sectional | 0.000 | 0.00000 | 1 | `rank(roe_waa)` |
| tanh_normalized_vol | lowvol | cross_sectional | 0.000 | 0.00000 | 1 | `rank(tanh(ts_zscore(close, 60)))` |
| ts_decay_close_trend | momentum | momentum | 0.000 | 0.00000 | 1 | `rank(ts_decay_linear(ts_delta(close, 1), 10))` |
| ts_decay_ret_momentum | momentum | smoothing | 0.000 | 0.00000 | 1 | `rank(ts_decay_linear(returns, 10))` |
| ts_rank_momentum20 | momentum | cross_sectional | 0.000 | 0.00000 | 1 | `rank(ts_rank(close, 20))` |
| ts_rank_momentum5 | momentum | cross_sectional | 0.000 | 0.00000 | 1 | `rank(ts_rank(close, 5))` |
| ts_rank_momentum60 | momentum | cross_sectional | 0.000 | 0.00000 | 1 | `rank(ts_rank(close, 60))` |
| vol_of_vol_20 | lowvol | volatility | 0.000 | 0.00000 | 1 | `rank(-1 * ts_std(ts_std(returns, 5), 20))` |
| volume_20d_mean_ratio | tech | smoothing | 0.000 | 0.00000 | 1 | `rank(volume / ts_mean(volume, 20))` |
| volume_surge_ratio | tech | smoothing | 0.000 | 0.00000 | 1 | `rank(volume / ts_mean(volume, 5))` |

## L3 观察因子 (45)

| 名称 | 风格 | 家族 | Sharpe | IC | 来源 | 表达式 |
|------|------|------|--------|------|------|--------|
| atr_vol_breakout | lowvol | smoothing | 0.000 | 0.00000 | factors_master.yaml | `rank(atr(close, 14) / ts_mean(atr(close, 14),...` |
| atr_vol_normalized | lowvol | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(-1 * ts_zscore(atr(close, 14), 20))` |
| big_order_signal | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(big_order_net_pct)` |
| current_ratio_liquidity | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(current_ratio)` |
| downside_vol_ratio | lowvol | volatility | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_mean(returns, 20) / ts_std(returns, 2...` |
| eps_surprise | quality | smoothing | 0.000 | 0.00000 | factors_master.yaml | `rank(eps / ts_mean(eps, 4) - 1)` |
| grossprofit_margin_trend | quality | momentum | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_delta(grossprofit_margin, 4))` |
| group_zscore_close | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(group_zscore(close, industry))` |
| group_zscore_returns | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(group_zscore(returns, industry))` |
| group_zscore_volume | tech | smoothing | 0.000 | 0.00000 | factors_master.yaml | `rank(group_zscore(volume / ts_mean(volume, 5)...` |
| growth_value_combo | value | value | 0.000 | 0.00000 | factors_master.yaml | `rank(indneutralize(roe_waa, industry) * 0.5 +...` |
| industry_zscore_close | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(industry_zscore(close))` |
| industry_zscore_returns | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(industry_zscore(returns))` |
| lowvol_quality_combo | quality | volatility | 0.000 | 0.00000 | factors_master.yaml | `rank(-1 * ts_std(returns, 20) * 0.5 + rank(ro...` |
| lowvol_value_combo | value | volatility | 0.000 | 0.00000 | factors_master.yaml | `rank(-1 * ts_std(returns, 20) + rank(-1 * pe_...` |
| margin_balance_slope | quality | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_zscore(margin_balance, 20))` |
| margin_buy_intensity | quality | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(margin_buy_amount / amount)` |
| margin_buy_momentum | momentum | momentum | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_delta(margin_buy_amount, 5))` |
| mid_order_reversal | momentum | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(-1 * mid_order_net_pct)` |
| momentum_quality_hybrid | momentum | momentum | 0.000 | 0.00000 | factors_master.yaml | `rank(industry_zscore(ts_delta(close, 20)) * 0...` |
| netprofit_margin_quality | quality | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(netprofit_margin)` |
| north_avg_flow_5d_trend | momentum | momentum | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_delta(north_avg_inflow_5d, 5))` |
| north_flow_intensity | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(north_net_inflow / amount)` |
| north_flow_momentum | tech | momentum | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_delta(north_net_inflow, 5))` |
| north_flow_trend | tech | smoothing | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_mean(north_net_inflow, 5))` |
| nprofit_margin_trend | quality | momentum | 0.000 | 0.00000 | factors_master.yaml | `rank(ts_delta(netprofit_margin, 4))` |
| ocf_quality | quality | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(ocf_to_profit)` |
| ocf_turn_positive_signal | quality | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(ocf_turn_positive)` |
| pool_rank_returns | tech | cross_sectional | 0.000 | 0.00000 | factors_master.yaml | `rank(zscore(returns))` |
| pool_rank_volume_corr | tech | momentum | 0.000 | 0.00000 | factors_master.yaml | `rank(zscore(ts_corr(close, volume, 20)))` |
| ... | ... | ... | ... | ... | ... | *共 45 个因子，仅显示前 30* |

## L4 库存因子 (471)

| 名称 | 风格 | 来源 | 表达式 |
|------|------|------|--------|
| L10_adv60_corr_60h | tech | factors.yaml | `rank(negate(ts_corr(close, adv60, 20)))` |
| L7_eps_corr_60h | tech | factors.yaml | `rank(negate(ts_corr(close, eps, 20)))` |
| L9_adv20_corr_60h | tech | factors.yaml | `rank(negate(ts_corr(close, adv20, 20)))` |
| a2_mcap_vol_20 | size | factors.yaml | `-1 * rank(ts_std(market_cap, 20))` |
| a8_mcap_argmin20 | size | factors.yaml | `rank(ts_argmin(market_cap, 20))` |
| a9_mcap_av_diff20 | size | factors.yaml | `-1 * rank(ts_av_diff(market_cap, 20))` |
| amount_momentum | momentum | factors.yaml | `rank(ts_delta(amount, 10) / ts_std(amount, 20...` |
| anti_beta | tech | factors.yaml | `rank(-ts_corr(close, ts_mean(close, 252), 60)...` |
| anti_beta_market_corr | tech | research_factors.yaml | `rank(-1 * ts_corr(returns, ts_mean(returns, 2...` |
| anti_beta_vol_adjusted | lowvol | research_factors.yaml | `rank(-1 * ts_corr(returns, ts_mean(returns, 2...` |
| asset_growth | growth | factors.yaml | `rank(-assets_yoy)` |
| asset_growth_and_quality | quality | factor_templates_gap.yaml | `rank(asset_growth_ind_neutral + roa_effect_ra...` |
| asset_growth_effect | growth | research_factors.yaml | `rank(-1 * assets_yoy)` |
| asset_growth_ind_neutral | growth | research_factors.yaml | `rank(indneutralize(-assets_yoy, industry))` |
| asset_growth_momentum | growth | factors.yaml | `rank(ts_sum(returns, 20)) * rank(-assets_yoy)` |
| asset_growth_momentum_refined | momentum | research_factors.yaml | `rank(-1 * assets_yoy) * rank(ts_delta(close, ...` |
| atr_volatility_adj | lowvol | factor_templates_gap.yaml | `rank(-1 * atr(close, 14) / close)` |
| autocorr_reversal | tech | factor_templates_gap.yaml | `rank(-1 * autocorr(returns, 10))` |
| b10_adv20_argmax | tech | factors.yaml | `-1 * rank(ts_argmax(adv20, 20))` |
| b11_adv20_zscore | tech | factors.yaml | `-1 * rank(ts_zscore(adv20, 30))` |
| ... | ... | ... | *共 471 个因子，仅显示前 20* |

## L5 废弃因子 (17)

| 名称 | 风格 | 来源 | 原因 |
|------|------|------|------|
| bollinger_lower_reversal | tech | factors_master.yaml | DEPRECATED (status=harmful) |
| group_rank_close | tech | factors_master.yaml | DEPRECATED (status=harmful) |
| group_rank_returns | tech | factors_master.yaml | DEPRECATED (status=harmful) |
| group_rank_volume_surge | tech | factors_master.yaml | DEPRECATED (status=harmful) |
| margin_balance_trend | momentum | factors_master.yaml | DEPRECATED (status=harmful) |
| north_margin_combo | quality | factors_master.yaml | DEPRECATED (status=harmful) |
| north_margin_converge | quality | factors_master.yaml | DEPRECATED (status=harmful) |
| north_margin_sync | quality | factors_master.yaml | DEPRECATED (status=harmful) |
| return_60d_momentum_adj | momentum | factors_master.yaml | DEPRECATED (status=harmful) |
| rsi_20d_divergence | tech | factors_master.yaml | DEPRECATED (status=harmful) |
| skew_close_60 | tech | factors_master.yaml | DEPRECATED (status=harmful) |
| skew_risk_return | lowvol | factors_master.yaml | DEPRECATED (status=harmful) |
| sma_trend_reversal | momentum | factors_master.yaml | DEPRECATED (status=harmful) |
| tanh_margin_balance | quality | factors_master.yaml | DEPRECATED (status=harmful) |
| turnover_stability | tech | factors_master.yaml | DEPRECATED (status=harmful) |
| vol_normalized_power | lowvol | factors_master.yaml | DEPRECATED (status=harmful) |
| vol_stability_multi | lowvol | factors_master.yaml | DEPRECATED (status=harmful) |

## 风格分布

| 风格 | L1 | L2 | L3 | L4 | L5 | 合计 |
|------|----|----|----|----|----|------|
| value | 3 | 5 | 4 | 27 | 0 | 39 |
| momentum | 3 | 5 | 6 | 51 | 3 | 68 |
| quality | 3 | 5 | 10 | 42 | 4 | 64 |
| lowvol | 3 | 5 | 3 | 62 | 3 | 76 |
| size | 1 | 2 | 0 | 33 | 0 | 36 |
| growth | 1 | 2 | 0 | 8 | 0 | 11 |
| tech | 3 | 5 | 22 | 246 | 7 | 283 |
| crossasset | 0 | 0 | 0 | 2 | 0 | 2 |

## 晋升/降级阈值

| 方向 | 条件 |
|------|------|
| L5→L4 | 重新评估后确认有信号（Sharpe ≥ 0） |
| L4→L3 | 任一 pool full 评估，Sharpe ≥ 0.3 或 |IC| ≥ 0.02 |
| L3→L2 | 3+ pool 验证，Sharpe ≥ 0.5，跨池 std < 0.3，TO < 0.5 |
| L2→L1 | 60 天 IC half-life > 20，3+ regime 有效，conviction ≥ 0.6 |
| L1→L2 | IC 连续 20 天衰减或 conviction < 0.3 |
| L2→L3 | 跨池 Sharpe 降至 < 0.3 或 turnover 飙升 |
| L3→L4 | 连续 60 天无 positive 信号或 Sharpe < 0 |
| 任何→L5 | 确认有害（Sharpe < -0.3）或 IC 持续为负 |
