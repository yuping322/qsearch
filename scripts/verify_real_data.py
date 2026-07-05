 #!/usr/bin/env python3
 """从真实Parquet数据验证QSearch因子相关性和IC"""
 
 import pandas as pd, numpy as np, json
 
 f = pd.read_parquet('/Users/yuping/Downloads/git/qsearch/output/factors/csi500_factors_2021_2026.parquet')
 f['trade_date'] = pd.to_datetime(f['trade_date'])
 
 print(f"数据: {len(f)}行, {f['stock_code'].nunique()}只股票")
 print(f"日期: {f['trade_date'].min()} ~ {f['trade_date'].max()}")
 
 pairs = [
     ('F1_mom_5','mom_5','F2_mom_10','mom_10','F1(5日动量)×F2(10日动量)',0.80,1.00),
     ('F10_anti_beta','anti_beta','F8_cov_ret_vol','cov_ret_vol_5','F10(AntiBeta)×F8(协方差)',0.80,1.00),
     ('F15_neg_buy','neg_buy_lg_vol','F3_lowvol_20','low_vol_20','F15(资金流)×F3(低波动)',-0.20,0.40),
     ('F7_high_pct_52w','high_pct_52w','F2_mom_10','mom_10','F7(52周新高)×F2(10日动量)',0.70,1.00),
     ('F12_buy_ratio','buy_ratio','F3_lowvol_20','low_vol_20','F12(买入比)×F3(低波动)',-0.30,0.40),
     ('F15_neg_buy','neg_buy_lg_vol','F7_high_pct_52w','high_pct_52w','F15(资金流)×F7(52周新高)',0.20,0.60),
 ]
 
 print("\n" + "="*60)
 print("📊 因子相关性 (每日截面秩相关, 取时间序列均值)")
 print("="*60)
 results = {}
 for fn1, c1, fn2, c2, desc, lo, hi in pairs:
     if c1 not in f.columns or c2 not in f.columns:
         print(f"  ⚠️  列缺失: {c1}/{c2}"); continue
     def daily_spearman(g):
         if len(g) < 10: return np.nan
         return g[c1].rank().corr(g[c2].rank())
     corrs = f.groupby('trade_date', group_keys=False).apply(daily_spearman).dropna()
     mean_r = float(np.mean(corrs))
     std_r = float(np.std(corrs))
     pctiles = np.percentile(corrs, [5,25,50,75,95])
     in_range = lo <= mean_r <= hi
     status = "✅ PASS" if in_range else "⚠️ WARN"
     results[f"{fn1}_x_{fn2}"] = {'mean_r':mean_r,'std_r':std_r,'pctiles':{k:float(v) for k,v in zip(['p5','p25','p50','p75','p95'],pctiles)},'expected':(lo,hi),'pass':in_range}
     print(f"  {status} r={mean_r:.4f}±{std_r:.4f} [p5={pctiles[0]:.3f} p50={pctiles[2]:.3f} p95={pctiles[4]:.3f}] | 预期[{lo:.2f},{hi:.2f}] | {desc}")
 
 print("\n" + "="*60)
 print("📈 因子IC (截面Rank IC): 每日rank(factor) vs rank(next_day_return)")
 print("="*60)
 f = f.sort_values(['stock_code','trade_date'])
 f['ret_1d'] = f.groupby('stock_code')['close_position'].diff().fillna(0)
 f['ret_next'] = f.groupby('stock_code')['ret_1d'].shift(-1)
 
 factor_cols = ['mom_5','mom_10','low_vol_20','low_vol_60','vwap_ratio','zs_close_20',
     'bollinger','high_pct_52w','cov_ret_vol_5','anti_beta','buy_ratio','sell_reverse',
     'neg_buy_lg_vol','net_inflow_5','low_turnover_20','pe_inv','rzye_delta_5','rzye_avdiff_10']
 avail_cols = [c for c in factor_cols if c in f.columns]
 print(f"可用因子数: {len(avail_cols)}")
 
 def calc_factor_ic(g):
     if len(g) < 20: return pd.Series()
     ics = {}
     for c in avail_cols:
         r1 = g[c].rank(); r2 = g['ret_next'].rank()
         ics[c] = r1.corr(r2)
     return pd.Series(ics)
 
 daily_ics = f.groupby('trade_date', group_keys=False).apply(calc_factor_ic).dropna(how='all')
 print(f"计算完成: {len(daily_ics)}天")
 
 ic_summary = {}
 for c in avail_cols:
     if c not in daily_ics.columns: continue
     vals = daily_ics[c].dropna()
     mean_ic = float(vals.mean())
     std_ic = float(vals.std())
     ir = float(mean_ic / std_ic * np.sqrt(252)) if std_ic > 0 else 0
     pos_pct = float((vals > 0).mean())
     ic_summary[c] = {'mean_ic':mean_ic,'std_ic':std_ic,'ir':ir,'pos_pct':pos_pct}
 
 ic_sorted = sorted(ic_summary.items(), key=lambda x: -abs(x[1]['mean_ic']))
 print(f"{'因子':<20} {'Mean_IC':>8} {'Std_IC':>8} {'IR':>8} {'Pos%':>6}")
 print("-"*55)
 for fc, s in ic_sorted:
     print(f"  {fc:<18} {s['mean_ic']:>8.4f} {s['std_ic']:>8.4f} {s['ir']:>8.2f} {s['pos_pct']:>6.1%}")
 
 output = {'correlations':results,'ic_summary':ic_summary,
     'data_info':{'rows':len(f),'stocks':int(f['stock_code'].nunique()),'date_start':str(f['trade_date'].min().date()),'date_end':str(f['trade_date'].max().date())}}
 out_p = '/Users/yuping/Downloads/git/qsearch/best_for_live_trading/reports/real_data_verify.json'
 with open(out_p, 'w') as jf: json.dump(output, jf, indent=2, ensure_ascii=False)
 print(f"\n结果保存到 {out_p}")
 
 passed = sum(1 for v in results.values() if v['pass'])
 print(f"\n{'='*60}")
 print(f"📋 验证结论: 相关性 {passed}/{len(results)} 通过")
 print(f"{'='*60}")
