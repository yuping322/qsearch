# 因子库存报告 (FACTOR_INVENTORY)

生成时间: 2026-06-13T16:02:58.134316

## 分层总览

| 层级 | 数量 | 占比 | 说明 |
|------|------|------|------|
| L1 生产 | 15 | 2.6% | 实盘在用，持续监控 |
| L2 候选 | 0 | 0.0% | 跨池验证通过，可升级 |
| L3 观察 | 126 | 21.8% | 有初步信号，需进一步验证 |
| L4 库存 | 421 | 72.7% | 定义存在但未评估/已失效 |
| DEPRECATED | 17 | 2.9% | 确认有害，不再评估 |
| **合计** | **579** | **100%** | |

## L1 生产因子

| 名称 | 风格 | 家族 | 表达式 |
|------|------|------|--------|
| rsi_14d_oversold | tech | cross_sectional | `rank(rsi(close, 14) - 50)` |
| volume_20d_mean_ratio | tech | smoothing | `rank(volume / ts_mean(volume, 20))` |
| return_20d_momentum | momentum | smoothing | `rank(ts_mean(returns, 20))` |
| bollinger_upper_breakout | tech | cross_sectional | `rank(close / boll_mid(close, 20) - 1)` |
| sigmoid_volatility | lowvol | cross_sectional | `rank(sigmoid(ts_zscore(close, 20)))` |
| tanh_normalized_vol | lowvol | cross_sectional | `rank(tanh(ts_zscore(close, 60)))` |
| sqrt_volume_surge | tech | smoothing | `rank(sqrt(volume / ts_mean(volume, 20)))` |
| power_03_momentum | momentum | momentum | `rank(sign_power(ts_delta(close, 20), 0.3))` |
| ts_rank_momentum5 | momentum | cross_sectional | `rank(ts_rank(close, 5))` |
| ts_rank_momentum20 | momentum | cross_sectional | `rank(ts_rank(close, 20))` |
| ts_rank_momentum60 | momentum | cross_sectional | `rank(ts_rank(close, 60))` |
| ts_cov_return_volume | tech | momentum | `rank(ts_cov(returns, volume, 20))` |
| ts_decay_ret_momentum | momentum | smoothing | `rank(ts_decay_linear(returns, 10))` |
| margin_buy_intensity | quality | cross_sectional | `rank(margin_buy_amount / amount)` |
| downside_vol_ratio | lowvol | volatility | `rank(ts_mean(returns, 20) / ts_std(returns, 20))` |

## L2 候选因子

(暂无)

## L3 观察因子 (Top 30)

| 名称 | 风格 | 家族 | 表达式 |
|------|------|------|--------|
| L10_adv60_corr_60h | tech | momentum | `rank(negate(ts_corr(close, adv60, 20)))` |
| L7_eps_corr_60h | tech | momentum | `rank(negate(ts_corr(close, eps, 20)))` |
| L9_adv20_corr_60h | tech | momentum | `rank(negate(ts_corr(close, adv20, 20)))` |
| a2_mcap_vol_20 | size | volatility | `-1 * rank(ts_std(market_cap, 20))` |
| a8_mcap_argmin20 | size | cross_sectional | `rank(ts_argmin(market_cap, 20))` |
| a9_mcap_av_diff20 | size | cross_sectional | `-1 * rank(ts_av_diff(market_cap, 20))` |
| amount_momentum | momentum | momentum | `rank(ts_delta(amount, 10) / ts_std(amount, 20))` |
| anti_beta | tech | momentum | `rank(-ts_corr(close, ts_mean(close, 252), 60))` |
| anti_beta_market_corr | tech | momentum | `rank(-1 * ts_corr(returns, ts_mean(returns, 20), 6...` |
| anti_beta_vol_adjusted | lowvol | momentum | `rank(-1 * ts_corr(returns, ts_mean(returns, 20), 6...` |
| asset_growth | growth | cross_sectional | `rank(-assets_yoy)` |
| asset_growth_and_quality | quality | cross_sectional | `rank(asset_growth_ind_neutral + roa_effect_raw) * ...` |
| asset_growth_effect | growth | cross_sectional | `rank(-1 * assets_yoy)` |
| asset_growth_ind_neutral | growth | value | `rank(indneutralize(-assets_yoy, industry))` |
| asset_growth_momentum | growth | cross_sectional | `rank(ts_sum(returns, 20)) * rank(-assets_yoy)` |
| asset_growth_momentum_refined | momentum | momentum | `rank(-1 * assets_yoy) * rank(ts_delta(close, 60) /...` |
| atr_vol_breakout | lowvol | smoothing | `rank(atr(close, 14) / ts_mean(atr(close, 14), 60))` |
| atr_vol_low | lowvol | cross_sectional | `rank(-1 * atr(close, 14))` |
| atr_vol_normalized | lowvol | cross_sectional | `rank(-1 * ts_zscore(atr(close, 14), 20))` |
| atr_volatility_adj | lowvol | cross_sectional | `rank(-1 * atr(close, 14) / close)` |
| autocorr_reversal | tech | volatility | `rank(-1 * autocorr(returns, 10))` |
| b10_adv20_argmax | tech | cross_sectional | `-1 * rank(ts_argmax(adv20, 20))` |
| b11_adv20_zscore | tech | cross_sectional | `-1 * rank(ts_zscore(adv20, 30))` |
| b2_turn_vol_20 | lowvol | volatility | `-1 * rank(ts_std(turnover_rate, 20))` |
| b4_adv60_neut_vol | lowvol | value | `rank(indneutralize(-ts_std(adv60, 10), industry))` |
| b5_turn_delta_corr | tech | momentum | `rank(negate(ts_corr(ts_delta(close, 5), ts_delta(t...` |
| b6_adv120_neut_vol | lowvol | value | `rank(indneutralize(-ts_std(adv120, 10), industry))` |
| b6_turn_divergence | tech | momentum | `rank(negate(ts_delta(close, 5) * ts_delta(turnover...` |
| b7_adv20_av_diff | tech | cross_sectional | `-1 * rank(ts_av_diff(adv20, 20))` |
| b7_turn_delta60 | momentum | momentum | `-1 * rank(ts_delta(turnover_rate, 60))` |

## DEPRECATED 因子

| 名称 | 来源 | 表达式 |
|------|------|--------|
| rsi_20d_divergence | factors_master.yaml | `rank(-1 * ts_corr(rsi(close, 20), close, 20))` |
| sma_trend_reversal | factors_master.yaml | `rank(sma(close, 20) / sma(close, 5) - 1)` |
| turnover_stability | factors_master.yaml | `rank(-1 * (volume / adv20))` |
| return_60d_momentum_adj | factors_master.yaml | `rank(ts_mean(returns, 60) - ts_mean(returns, 20))` |
| bollinger_lower_reversal | factors_master.yaml | `rank(-1 * (close / boll_lower(close, 20) - 1))` |
| vol_normalized_power | factors_master.yaml | `rank(sign_power(-1 * ts_std(returns, 20), 0.7))` |
| tanh_margin_balance | factors_master.yaml | `rank(tanh(ts_zscore(margin_balance, 20)))` |
| group_rank_close | factors_master.yaml | `rank(group_rank(close, industry))` |
| group_rank_returns | factors_master.yaml | `rank(group_rank(returns, industry))` |
| group_rank_volume_surge | factors_master.yaml | `rank(group_rank(volume / ts_mean(volume, 20), indu...` |
| margin_balance_trend | factors_master.yaml | `rank(ts_delta(margin_balance, 20))` |
| north_margin_converge | factors_master.yaml | `rank(ts_corr(north_net_inflow, margin_balance, 20)...` |
| north_margin_sync | factors_master.yaml | `rank(north_net_inflow / ts_mean(north_net_inflow, ...` |
| north_margin_combo | factors_master.yaml | `rank(ts_corr(north_avg_inflow_5d, margin_buy_amoun...` |
| skew_risk_return | factors_master.yaml | `rank(-1 * ts_skewness(returns, 20))` |
| skew_close_60 | factors_master.yaml | `rank(-1 * ts_skewness(close, 60))` |
| vol_stability_multi | factors_master.yaml | `rank(-1 * (ts_std(returns, 5) + ts_std(returns, 20...` |

## 风格分布

| 风格 | L1 | L2 | L3 | L4 | DEPRECATED | 合计 |
|------|----|----|----|----|------------|------|
| value | 0 | 0 | 12 | 27 | 0 | 39 |
| momentum | 6 | 0 | 13 | 46 | 3 | 68 |
| quality | 1 | 0 | 18 | 41 | 4 | 64 |
| lowvol | 3 | 0 | 15 | 55 | 3 | 76 |
| size | 0 | 0 | 7 | 29 | 0 | 36 |
| growth | 0 | 0 | 7 | 4 | 0 | 11 |
| tech | 5 | 0 | 54 | 217 | 7 | 283 |
| crossasset | 0 | 0 | 0 | 2 | 0 | 2 |

## 晋升/降级阈值

| 方向 | 条件 |
|------|------|
| L4→L3 | 任一 pool full 评估，Sharpe ≥ 0.3 或 |IC| ≥ 0.02 |
| L3→L2 | 3+ pool 验证，Sharpe ≥ 0.5，跨池 std < 0.3，TO < 0.5 |
| L2→L1 | 60 天 IC half-life > 20，3+ regime 有效，conviction > 0.6 |
| L1→L2 | IC 连续 20 天衰减或 conviction < 0.3 |
| L2→L3 | 跨池 Sharpe 降至 < 0.3 或 turnover 飙升 |
| L3→L4 | 连续 60 天无 positive 信号或 Sharpe < 0 |
| 任何→DEPRECATED | 确认有害（Sharpe < -0.3）或 IC 持续为负 |
