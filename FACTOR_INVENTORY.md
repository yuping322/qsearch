# 因子库存报告 (FACTOR_INVENTORY)

生成时间: 2026-06-14T02:49:15

---

## 分层总览

| 层级 | 数量 | 占比 | 说明 |
|------|------|------|------|
| L1 | 146 | 3.2% | 实盘在用，持续监控 |
| L2 | 42 | 0.9% | 跨池验证通过，可升级 |
| L3 | 377 | 8.3% | 有初步信号，需进一步验证 |
| L4 | 3675 | 80.9% | 定义存在但未评估/已失效 |
| DEPRECATED | 305 | 6.7% | 确认有害，不再评估 |
| **合计** | **4545** | **100%** | |

## L1 因子全景

**总计: 146 因子**

池子: csi1000=35=csi2000=42=csi500=35=hs300=34
风格: cross_sectional=44=momentum=22=value=21=smoothing=18=quantgpt=18=volatility=12=unknown=8=reversal=3
周期: 5d=137=20d=9
来源: FACTOR_INVENTORY_L1

## L1 生产因子详情

### csi1000

**35 因子**

| 名称 | 风格 | 周期 | 表达式 |
|------|------|------|--------|
| VolCorr | cross_sectional | 5d | `rank(ts_corr(returns, volume, 20))` |
| bollinger_upper_breakout | cross_sectional | 5d | `rank(close / boll_mid(close, 20) - 1)` |
| c18_obv | cross_sectional | 5d | `rank(obv(close, volume))` |
| margin_buy_intensity | cross_sectional | 5d | `rank(margin_buy_amount / amount)` |
| rsi_14d_oversold | cross_sectional | 5d | `rank(rsi(close, 14) - 50)` |
| sigmoid_volatility | cross_sectional | 5d | `rank(sigmoid(ts_zscore(close, 20)))` |
| tanh_normalized_vol | cross_sectional | 5d | `rank(tanh(ts_zscore(close, 60)))` |
| ts_rank_momentum20 | cross_sectional | 5d | `rank(ts_rank(close, 20))` |
| ts_rank_momentum5 | cross_sectional | 5d | `rank(ts_rank(close, 5))` |
| ts_rank_momentum60 | cross_sectional | 5d | `rank(ts_rank(close, 60))` |
| v8r2_zs_close_20 | cross_sectional | 5d | `rank(ts_zscore(close, 20))` |
| f15 | momentum | 20d | `ts_zscore(scale(ts_corr(ts_delta(margin_balance, 80), ts_sum(volume, 80), 20)), 78)` |
| Mom10 | momentum | 5d | `ts_mean(returns, 10)` |
| mcts_indneutralize_mul_industry_2 | momentum | 5d | `mul(rank(ts_delta(net_mf_vol, 1)), rank(ts_mean(indneutralize(zscore(sub(net_mf_vol, sell_lg_vol)...` |
| power_03_momentum | momentum | 5d | `rank(sign_power(ts_delta(close, 20), 0.3))` |
| ts_cov_return_volume | momentum | 5d | `rank(ts_cov(returns, volume, 20))` |
| qg_bps_val_mom | quantgpt | 5d | `rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yo...` |
| qg_mpc_margin_mom_13 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 13), ts_sum(returns, 13), 10))` |
| qg_mpc_margin_mom_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_sum(returns, 5), 10))` |
| qg_mpc_price_conv_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 8))` |
| f60 | reversal | 20d | `rank(negate(ts_mean(gdhs_change_pct, 10)))` |
| return_20d_momentum | smoothing | 5d | `rank(ts_mean(returns, 20))` |
| sqrt_volume_surge | smoothing | 5d | `rank(sqrt(volume / ts_mean(volume, 20)))` |
| ts_decay_ret_momentum | smoothing | 5d | `rank(ts_decay_linear(returns, 10))` |
| volume_20d_mean_ratio | smoothing | 5d | `rank(volume / ts_mean(volume, 20))` |
| Mom5 | unknown | 5d | `ts_mean(returns, 5)` |
| Mom60 | unknown | 5d | `ts_mean(returns, 60)` |
| mcts_indneutralize_mul_adv20_5 | value | 5d | `mul(rank(ts_std(indneutralize(net_mf_vol, industry), 2)), sub(sigmoid(ts_zscore(volume_ratio, 100...` |
| mcts_indneutralize_rank_industry_13 | value | 5d | `indneutralize(rank(ts_mean(net_mf_vol * volume_ratio, 5)), industry)` |
| mcts_indneutralize_rank_industry_9 | value | 5d | `rank(ts_mean(indneutralize(rank(net_mf_vol), industry), 5))` |
| mcts_indneutralize_sub_industry_7 | value | 5d | `indneutralize(sub(zscore(ts_mean(net_mf_vol, 80)), zscore(ts_std(volume_ratio, 22))), industry)` |
| mcts_indneutralize_ts_mean_industry_10 | value | 5d | `indneutralize(zscore(ts_mean(net_mf_vol, 3)) - zscore(ts_std(volume_ratio, 5)), industry)` |
| AmountStd | volatility | 5d | `rank(-ts_std(rank(amount), 20))` |
| VolStd10 | volatility | 5d | `rank(volume/ts_mean(volume, 10))` |
| downside_vol_ratio | volatility | 5d | `rank(ts_mean(returns, 20) / ts_std(returns, 20))` |

### csi2000

**42 因子**

| 名称 | 风格 | 周期 | 表达式 |
|------|------|------|--------|
| VolCorr | cross_sectional | 5d | `rank(ts_corr(returns, volume, 20))` |
| bollinger_upper_breakout | cross_sectional | 5d | `rank(close / boll_mid(close, 20) - 1)` |
| c18_obv | cross_sectional | 5d | `rank(obv(close, volume))` |
| margin_buy_intensity | cross_sectional | 5d | `rank(margin_buy_amount / amount)` |
| rsi_14d_oversold | cross_sectional | 5d | `rank(rsi(close, 14) - 50)` |
| sigmoid_volatility | cross_sectional | 5d | `rank(sigmoid(ts_zscore(close, 20)))` |
| tanh_normalized_vol | cross_sectional | 5d | `rank(tanh(ts_zscore(close, 60)))` |
| ts_rank_momentum20 | cross_sectional | 5d | `rank(ts_rank(close, 20))` |
| ts_rank_momentum5 | cross_sectional | 5d | `rank(ts_rank(close, 5))` |
| ts_rank_momentum60 | cross_sectional | 5d | `rank(ts_rank(close, 60))` |
| v8r2_zs_close_20 | cross_sectional | 5d | `rank(ts_zscore(close, 20))` |
| f1 | momentum | 20d | `mul(rank(ts_mean(negate(indneutralize(lhb_inst_sell, industry)), 80)), ts_mean(ts_delta(log(close...` |
| f12 | momentum | 20d | `ts_corr(rank(ts_zscore(lhb_inst_net, 5)), rank(ts_zscore(volume, 5)), 10)` |
| Mom10 | momentum | 5d | `ts_mean(returns, 10)` |
| mcts_indneutralize_mul_industry_2 | momentum | 5d | `mul(rank(ts_delta(net_mf_vol, 1)), rank(ts_mean(indneutralize(zscore(sub(net_mf_vol, sell_lg_vol)...` |
| mcts_rank_ts_cov_returns_6 | momentum | 5d | `rank(ts_cov(ts_delta(rzye, 5), returns, 5))` |
| power_03_momentum | momentum | 5d | `rank(sign_power(ts_delta(close, 20), 0.3))` |
| ts_cov_return_volume | momentum | 5d | `rank(ts_cov(returns, volume, 20))` |
| qg_bps_val_mom | quantgpt | 5d | `rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yo...` |
| qg_mpc_margin_mom_13 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 13), ts_sum(returns, 13), 10))` |
| qg_mpc_margin_mom_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_sum(returns, 5), 10))` |
| qg_mpc_price_conv_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 8))` |
| qg_roe_mom_20 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(roe, 20), ts_sum(returns, 20), 5))` |
| f13 | reversal | 20d | `negate(rank(ts_mean(ts_av_diff(ts_std(returns, 20), 60), 3)))` |
| f14 | reversal | 20d | `rank(indneutralize(ts_mean(mul(restricted_circ_pct, negate(adv20)), 5), industry))` |
| f24 | smoothing | 20d | `rank(ts_mean(mul(lhb_stat_appear_times, zscore(lhb_inst_net)), 10))` |
| f33 | smoothing | 20d | `zscore(mul(ts_mean(lhb_inst_net, 5), ts_mean(lhb_stat_appear_times, 5)))` |
| return_20d_momentum | smoothing | 5d | `rank(ts_mean(returns, 20))` |
| sqrt_volume_surge | smoothing | 5d | `rank(sqrt(volume / ts_mean(volume, 20)))` |
| ts_decay_ret_momentum | smoothing | 5d | `rank(ts_decay_linear(returns, 10))` |
| volume_20d_mean_ratio | smoothing | 5d | `rank(volume / ts_mean(volume, 20))` |
| Mom5 | unknown | 5d | `ts_mean(returns, 5)` |
| Mom60 | unknown | 5d | `ts_mean(returns, 60)` |
| f50 | value | 20d | `rank(ts_mean(scale(indneutralize(lhb_inst_net, industry)) * ts_mean(indneutralize(lhb_stat_appear...` |
| mcts_indneutralize_mul_adv20_5 | value | 5d | `mul(rank(ts_std(indneutralize(net_mf_vol, industry), 2)), sub(sigmoid(ts_zscore(volume_ratio, 100...` |
| mcts_indneutralize_rank_industry_13 | value | 5d | `indneutralize(rank(ts_mean(net_mf_vol * volume_ratio, 5)), industry)` |
| mcts_indneutralize_rank_industry_9 | value | 5d | `rank(ts_mean(indneutralize(rank(net_mf_vol), industry), 5))` |
| mcts_indneutralize_sub_industry_7 | value | 5d | `indneutralize(sub(zscore(ts_mean(net_mf_vol, 80)), zscore(ts_std(volume_ratio, 22))), industry)` |
| mcts_indneutralize_ts_mean_industry_10 | value | 5d | `indneutralize(zscore(ts_mean(net_mf_vol, 3)) - zscore(ts_std(volume_ratio, 5)), industry)` |
| AmountStd | volatility | 5d | `rank(-ts_std(rank(amount), 20))` |
| VolStd10 | volatility | 5d | `rank(volume/ts_mean(volume, 10))` |
| downside_vol_ratio | volatility | 5d | `rank(ts_mean(returns, 20) / ts_std(returns, 20))` |

### csi500

**35 因子**

| 名称 | 风格 | 周期 | 表达式 |
|------|------|------|--------|
| VolCorr | cross_sectional | 5d | `rank(ts_corr(returns, volume, 20))` |
| bollinger_upper_breakout | cross_sectional | 5d | `rank(close / boll_mid(close, 20) - 1)` |
| c18_obv | cross_sectional | 5d | `rank(obv(close, volume))` |
| margin_buy_intensity | cross_sectional | 5d | `rank(margin_buy_amount / amount)` |
| rsi_14d_oversold | cross_sectional | 5d | `rank(rsi(close, 14) - 50)` |
| sigmoid_volatility | cross_sectional | 5d | `rank(sigmoid(ts_zscore(close, 20)))` |
| tanh_normalized_vol | cross_sectional | 5d | `rank(tanh(ts_zscore(close, 60)))` |
| ts_rank_momentum20 | cross_sectional | 5d | `rank(ts_rank(close, 20))` |
| ts_rank_momentum5 | cross_sectional | 5d | `rank(ts_rank(close, 5))` |
| ts_rank_momentum60 | cross_sectional | 5d | `rank(ts_rank(close, 60))` |
| v8r2_zs_close_20 | cross_sectional | 5d | `rank(ts_zscore(close, 20))` |
| Mom10 | momentum | 5d | `ts_mean(returns, 10)` |
| mcts_indneutralize_mul_industry_2 | momentum | 5d | `mul(rank(ts_delta(net_mf_vol, 1)), rank(ts_mean(indneutralize(zscore(sub(net_mf_vol, sell_lg_vol)...` |
| mcts_rank_ts_cov_returns_6 | momentum | 5d | `rank(ts_cov(ts_delta(rzye, 5), returns, 5))` |
| power_03_momentum | momentum | 5d | `rank(sign_power(ts_delta(close, 20), 0.3))` |
| ts_cov_return_volume | momentum | 5d | `rank(ts_cov(returns, volume, 20))` |
| qg_bps_val_mom | quantgpt | 5d | `rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yo...` |
| qg_mpc_margin_mom_13 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 13), ts_sum(returns, 13), 10))` |
| qg_mpc_margin_mom_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_sum(returns, 5), 10))` |
| qg_mpc_price_conv_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 8))` |
| qg_roe_mom_20 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(roe, 20), ts_sum(returns, 20), 5))` |
| return_20d_momentum | smoothing | 5d | `rank(ts_mean(returns, 20))` |
| sqrt_volume_surge | smoothing | 5d | `rank(sqrt(volume / ts_mean(volume, 20)))` |
| ts_decay_ret_momentum | smoothing | 5d | `rank(ts_decay_linear(returns, 10))` |
| volume_20d_mean_ratio | smoothing | 5d | `rank(volume / ts_mean(volume, 20))` |
| Mom5 | unknown | 5d | `ts_mean(returns, 5)` |
| Mom60 | unknown | 5d | `ts_mean(returns, 60)` |
| mcts_indneutralize_mul_adv20_5 | value | 5d | `mul(rank(ts_std(indneutralize(net_mf_vol, industry), 2)), sub(sigmoid(ts_zscore(volume_ratio, 100...` |
| mcts_indneutralize_rank_industry_13 | value | 5d | `indneutralize(rank(ts_mean(net_mf_vol * volume_ratio, 5)), industry)` |
| mcts_indneutralize_rank_industry_9 | value | 5d | `rank(ts_mean(indneutralize(rank(net_mf_vol), industry), 5))` |
| mcts_indneutralize_sub_industry_7 | value | 5d | `indneutralize(sub(zscore(ts_mean(net_mf_vol, 80)), zscore(ts_std(volume_ratio, 22))), industry)` |
| mcts_indneutralize_ts_mean_industry_10 | value | 5d | `indneutralize(zscore(ts_mean(net_mf_vol, 3)) - zscore(ts_std(volume_ratio, 5)), industry)` |
| AmountStd | volatility | 5d | `rank(-ts_std(rank(amount), 20))` |
| VolStd10 | volatility | 5d | `rank(volume/ts_mean(volume, 10))` |
| downside_vol_ratio | volatility | 5d | `rank(ts_mean(returns, 20) / ts_std(returns, 20))` |

### hs300

**34 因子**

| 名称 | 风格 | 周期 | 表达式 |
|------|------|------|--------|
| VolCorr | cross_sectional | 5d | `rank(ts_corr(returns, volume, 20))` |
| bollinger_upper_breakout | cross_sectional | 5d | `rank(close / boll_mid(close, 20) - 1)` |
| c18_obv | cross_sectional | 5d | `rank(obv(close, volume))` |
| margin_buy_intensity | cross_sectional | 5d | `rank(margin_buy_amount / amount)` |
| rsi_14d_oversold | cross_sectional | 5d | `rank(rsi(close, 14) - 50)` |
| sigmoid_volatility | cross_sectional | 5d | `rank(sigmoid(ts_zscore(close, 20)))` |
| tanh_normalized_vol | cross_sectional | 5d | `rank(tanh(ts_zscore(close, 60)))` |
| ts_rank_momentum20 | cross_sectional | 5d | `rank(ts_rank(close, 20))` |
| ts_rank_momentum5 | cross_sectional | 5d | `rank(ts_rank(close, 5))` |
| ts_rank_momentum60 | cross_sectional | 5d | `rank(ts_rank(close, 60))` |
| v8r2_zs_close_20 | cross_sectional | 5d | `rank(ts_zscore(close, 20))` |
| Mom10 | momentum | 5d | `ts_mean(returns, 10)` |
| mcts_indneutralize_mul_industry_2 | momentum | 5d | `mul(rank(ts_delta(net_mf_vol, 1)), rank(ts_mean(indneutralize(zscore(sub(net_mf_vol, sell_lg_vol)...` |
| mcts_rank_ts_cov_returns_6 | momentum | 5d | `rank(ts_cov(ts_delta(rzye, 5), returns, 5))` |
| power_03_momentum | momentum | 5d | `rank(sign_power(ts_delta(close, 20), 0.3))` |
| ts_cov_return_volume | momentum | 5d | `rank(ts_cov(returns, volume, 20))` |
| qg_bps_val_mom | quantgpt | 5d | `rank(rank(rank(-1*ts_corr(ts_delta(bps,20),ts_delta(close,20),60))) + rank(rank(rank(netprofit_yo...` |
| qg_mpc_margin_mom_13 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 13), ts_sum(returns, 13), 10))` |
| qg_mpc_margin_mom_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_sum(returns, 5), 10))` |
| qg_mpc_price_conv_5 | quantgpt | 5d | `rank(-1 * ts_corr(ts_delta(margin_buy_amount, 5), ts_delta(close, 5), 8))` |
| return_20d_momentum | smoothing | 5d | `rank(ts_mean(returns, 20))` |
| sqrt_volume_surge | smoothing | 5d | `rank(sqrt(volume / ts_mean(volume, 20)))` |
| ts_decay_ret_momentum | smoothing | 5d | `rank(ts_decay_linear(returns, 10))` |
| volume_20d_mean_ratio | smoothing | 5d | `rank(volume / ts_mean(volume, 20))` |
| Mom5 | unknown | 5d | `ts_mean(returns, 5)` |
| Mom60 | unknown | 5d | `ts_mean(returns, 60)` |
| mcts_indneutralize_mul_adv20_5 | value | 5d | `mul(rank(ts_std(indneutralize(net_mf_vol, industry), 2)), sub(sigmoid(ts_zscore(volume_ratio, 100...` |
| mcts_indneutralize_rank_industry_13 | value | 5d | `indneutralize(rank(ts_mean(net_mf_vol * volume_ratio, 5)), industry)` |
| mcts_indneutralize_rank_industry_9 | value | 5d | `rank(ts_mean(indneutralize(rank(net_mf_vol), industry), 5))` |
| mcts_indneutralize_sub_industry_7 | value | 5d | `indneutralize(sub(zscore(ts_mean(net_mf_vol, 80)), zscore(ts_std(volume_ratio, 22))), industry)` |
| mcts_indneutralize_ts_mean_industry_10 | value | 5d | `indneutralize(zscore(ts_mean(net_mf_vol, 3)) - zscore(ts_std(volume_ratio, 5)), industry)` |
| AmountStd | volatility | 5d | `rank(-ts_std(rank(amount), 20))` |
| VolStd10 | volatility | 5d | `rank(volume/ts_mean(volume, 10))` |
| downside_vol_ratio | volatility | 5d | `rank(ts_mean(returns, 20) / ts_std(returns, 20))` |

## L2 候选因子

| 名称 | 风格 | 池子 | Sharpe | IC | Turnover | 表达式 |
|------|------|------|--------|------|----------|--------|
| asset_growth_and_quality | cross_sectional | csi1000 | 0.8206 | +0.02012 | 0.2641 | `rank(asset_growth_ind_neutral + roa_effect_raw) * 0.5` |
| mcts_div_indneutralize_industry_17 | value | csi1000 | 0.7021 | +0.02631 | 0.1006 | `indneutralize(rank(sub(indneutralize(div(net_mf_vol, volume), industry), indn...` |
| Mom20 | momentum | csi1000 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 20)` |
| Mom40 | momentum | csi1000 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 40)` |
| mcts_mul_rank_returns_4 | momentum | csi1000 | 0.6643 | +0.05879 | 0.1470 | `sub(0, mul(rank(ts_corr(rzye, returns, 3)), scale(zscore(ts_std(rzye, 5)))))` |
| mcts_indneutralize_power_adv20_12 | value | csi1000 | 0.6080 | +0.03055 | 0.0821 | `rank(indneutralize(power(dt_eps + 1, -1) * volume * adv20, industry)) * rank(...` |
| mcts_indneutralize_mul_close_18 | momentum | csi1000 | 0.5834 | +0.02501 | 0.1509 | `indneutralize(scale(rank(mul(negate(ts_std(rzye, 10)), ts_delta(close, 5)))),...` |
| CorrCV10 | momentum | csi1000 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| v5_pv_corr_10 | momentum | csi1000 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| asset_growth_and_quality | cross_sectional | csi2000 | 0.8206 | +0.02012 | 0.2641 | `rank(asset_growth_ind_neutral + roa_effect_raw) * 0.5` |
| f102 | momentum | csi2000 | 0.8034 | +0.12982 | 0.1271 | `mul(rank(ts_corr(rank(negate(ts_mean(gdhs_change_pct, 5))), rank(ts_mean(lhb_...` |
| f103 | momentum | csi2000 | 0.7624 | +0.05254 | 0.2082 | `mul(rank(ts_mean(negate(ts_delta(close,5)),31)), rank(ts_delta(returns, 13)))` |
| mcts_div_indneutralize_industry_17 | value | csi2000 | 0.7021 | +0.02631 | 0.1006 | `indneutralize(rank(sub(indneutralize(div(net_mf_vol, volume), industry), indn...` |
| Mom20 | momentum | csi2000 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 20)` |
| Mom40 | momentum | csi2000 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 40)` |
| mcts_mul_rank_returns_4 | momentum | csi2000 | 0.6643 | +0.05879 | 0.1470 | `sub(0, mul(rank(ts_corr(rzye, returns, 3)), scale(zscore(ts_std(rzye, 5)))))` |
| f136 | value | csi2000 | 0.6355 | +0.08507 | 0.1595 | `rank(decay_linear(indneutralize(mul(rank(decay_linear(indneutralize(close, in...` |
| mcts_indneutralize_power_adv20_12 | value | csi2000 | 0.6080 | +0.03055 | 0.0821 | `rank(indneutralize(power(dt_eps + 1, -1) * volume * adv20, industry)) * rank(...` |
| f145 | momentum | csi2000 | 0.5874 | -0.05130 | 0.0949 | `rank(add(power(rank(ts_corr(rank(repurchase_shares), rank(returns), 80)), 20)...` |
| mcts_indneutralize_mul_close_18 | momentum | csi2000 | 0.5834 | +0.02501 | 0.1509 | `indneutralize(scale(rank(mul(negate(ts_std(rzye, 10)), ts_delta(close, 5)))),...` |
| f154 | momentum | csi2000 | 0.5547 | +0.07377 | 0.2333 | `add(rank(zscore(yjbb_roe)), rank(ts_std(ts_delta(zscore(yjbb_gross_margin), 1...` |
| zoo_add_rank_yjyg_change_pct_csi2000h20 | cross_sectional | csi2000 | 0.5455 | +0.07257 | 0.2252 | `add(rank(zscore(yjbb_revenue_yoy)), rank(zscore(yjyg_change_pct)))` |
| f156 | reversal | csi2000 | 0.5322 | -0.11027 | 0.0555 | `add(scale(negate(ts_std(gdhs_change_pct, 30))), zscore(volume))` |
| CorrCV10 | momentum | csi2000 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| v5_pv_corr_10 | momentum | csi2000 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| asset_growth_and_quality | cross_sectional | csi500 | 0.8206 | +0.02012 | 0.2641 | `rank(asset_growth_ind_neutral + roa_effect_raw) * 0.5` |
| mcts_div_indneutralize_industry_17 | value | csi500 | 0.7021 | +0.02631 | 0.1006 | `indneutralize(rank(sub(indneutralize(div(net_mf_vol, volume), industry), indn...` |
| Mom20 | momentum | csi500 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 20)` |
| Mom40 | momentum | csi500 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 40)` |
| mcts_mul_rank_returns_4 | momentum | csi500 | 0.6643 | +0.05879 | 0.1470 | `sub(0, mul(rank(ts_corr(rzye, returns, 3)), scale(zscore(ts_std(rzye, 5)))))` |
| mcts_indneutralize_power_adv20_12 | value | csi500 | 0.6080 | +0.03055 | 0.0821 | `rank(indneutralize(power(dt_eps + 1, -1) * volume * adv20, industry)) * rank(...` |
| mcts_indneutralize_mul_close_18 | momentum | csi500 | 0.5834 | +0.02501 | 0.1509 | `indneutralize(scale(rank(mul(negate(ts_std(rzye, 10)), ts_delta(close, 5)))),...` |
| CorrCV10 | momentum | csi500 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| v5_pv_corr_10 | momentum | csi500 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| asset_growth_and_quality | cross_sectional | hs300 | 0.8206 | +0.02012 | 0.2641 | `rank(asset_growth_ind_neutral + roa_effect_raw) * 0.5` |
| mcts_div_indneutralize_industry_17 | value | hs300 | 0.7021 | +0.02631 | 0.1006 | `indneutralize(rank(sub(indneutralize(div(net_mf_vol, volume), industry), indn...` |
| Mom20 | momentum | hs300 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 20)` |
| Mom40 | momentum | hs300 | 0.7000 | +0.02500 | 1.0000 | `ts_mean(returns, 40)` |
| mcts_mul_rank_returns_4 | momentum | hs300 | 0.6643 | +0.05879 | 0.1470 | `sub(0, mul(rank(ts_corr(rzye, returns, 3)), scale(zscore(ts_std(rzye, 5)))))` |
| mcts_indneutralize_power_adv20_12 | value | hs300 | 0.6080 | +0.03055 | 0.0821 | `rank(indneutralize(power(dt_eps + 1, -1) * volume * adv20, industry)) * rank(...` |
| mcts_indneutralize_mul_close_18 | momentum | hs300 | 0.5834 | +0.02501 | 0.1509 | `indneutralize(scale(rank(mul(negate(ts_std(rzye, 10)), ts_delta(close, 5)))),...` |
| CorrCV10 | momentum | hs300 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| v5_pv_corr_10 | momentum | hs300 | 0.5000 | +0.03100 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| Mom20 | momentum | sz50 | 0.7000 | +0.02500 | 0.2000 | `ts_mean(returns, 20)` |
| Mom40 | momentum | sz50 | 0.7000 | +0.02500 | 0.2000 | `ts_mean(returns, 40)` |
| CorrCV10 | momentum | sz50 | 0.5000 | +0.01800 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |
| v5_pv_corr_10 | momentum | sz50 | 0.5000 | +0.01800 | 0.2500 | `rank(negate(ts_corr(close, volume, 10)))` |

## 风格分布

| 风格 | L1 | L2 | L3 | L4 | DEPRECATED | 合计 |
|------|----|----|----|----|------------|------|
| cross_sectional | 44 | 5 | 131 | 1211 | 71 | 1462 |
| momentum | 22 | 27 | 60 | 673 | 84 | 866 |
| value | 21 | 9 | 23 | 241 | 15 | 309 |
| smoothing | 18 | 0 | 18 | 183 | 20 | 239 |
| quantgpt | 18 | 0 | 6 | 0 | 0 | 24 |
| volatility | 12 | 0 | 55 | 348 | 13 | 428 |
| unknown | 8 | 0 | 4 | 31 | 0 | 43 |
| reversal | 3 | 1 | 71 | 986 | 102 | 1163 |
| arithmetic | 0 | 0 | 5 | 0 | 0 | 5 |
| field | 0 | 0 | 2 | 0 | 0 | 2 |
| transform | 0 | 0 | 1 | 0 | 0 | 1 |
| volume | 0 | 0 | 1 | 0 | 0 | 1 |
| technical | 0 | 0 | 0 | 2 | 0 | 2 |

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