#!/usr/bin/env python3
"""Evaluate new factor expressions targeting unexplored data fields."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NEW_EXPRESSIONS_V2 = [
    # === 融资融券 (margin) ===
    ("short_sell_pressure", "rank(negate(short_sell_vol))"),
    ("margin_balance_low", "rank(negate(margin_balance))"),
    ("margin_buy_momentum", "rank(margin_buy_amount)"),
    ("margin_repay_signal", "rank(negate(margin_repay_amount))"),
    ("short_value_pressure", "rank(negate(short_value))"),
    ("margin_total_balance_low", "rank(negate(margin_total_balance))"),
    ("margin_buy_short", "rank(mul(rank(margin_buy_amount), rank(negate(short_sell_vol))))"),
    ("margin_lowvol", "rank(mul(rank(negate(margin_balance)), rank(negate(ts_std(returns, 20)))))"),
    ("margin_smallcap", "rank(mul(rank(negate(margin_balance)), rank(negate(market_cap))))"),
    ("margin_gdhs", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(margin_balance))))"),
    ("margin_roe", "rank(mul(rank(yjbb_roe), rank(negate(margin_balance))))"),
    # === 融资融券明细 ===
    ("rzye_signal", "rank(negate(rzye))"),
    ("rzmre_signal", "rank(negate(rzmre))"),
    ("rzye_rzmre_composite", "rank(zscore(negate(rzye)) + zscore(negate(rzmre)))"),
    # === 个股事件 ===
    ("event_count_signal", "rank(event_count)"),
    ("event_restructuring_signal", "rank(negate(event_restructuring))"),
    ("event_pledge_signal", "rank(negate(event_pledge))"),
    ("event_acquisition_signal", "rank(event_acquisition)"),
    ("event_lowvol", "rank(mul(rank(event_count), rank(negate(ts_std(returns, 20)))))"),
    ("event_gdhs", "rank(mul(rank(negate(gdhs_change_pct)), rank(event_count)))"),
    ("event_momentum", "rank(mul(rank(event_count), rank(ts_mean(returns, 5))))"),
    # === IPO打新 ===
    ("ipo_first_day_return_signal", "rank(ipo_first_day_return)"),
    ("ipo_opening_premium_signal", "rank(negate(ipo_opening_premium))"),
    ("ipo_lottery_rate_signal", "rank(negate(ipo_lottery_rate))"),
    ("ipo_composite", "rank(zscore(ipo_first_day_return) + zscore(negate(ipo_opening_premium)))"),
    # === 分析师预测 ===
    ("forecast_rating_buy_signal", "rank(forecast_rating_buy)"),
    ("forecast_eps_2025_signal", "rank(forecast_eps_2025)"),
    ("forecast_report_count_signal", "rank(forecast_report_count)"),
    ("forecast_positive_ratio_signal", "rank(forecast_positive_ratio)"),
    ("forecast_roe", "rank(mul(rank(forecast_rating_buy), rank(yjbb_roe)))"),
    ("forecast_gdhs", "rank(mul(rank(negate(gdhs_change_pct)), rank(forecast_rating_buy)))"),
    # === ESG ===
    ("esg_score_signal", "rank(esg_hz_score)"),
    ("esg_environment_signal", "rank(negate(esg_hz_environment))"),
    ("esg_social_signal", "rank(esg_hz_social)"),
    ("esg_governance_signal", "rank(esg_hz_governance)"),
    ("esg_composite", "rank(zscore(esg_hz_score) + zscore(esg_hz_social) + zscore(esg_hz_governance))"),
    ("esg_roe", "rank(mul(rank(esg_hz_score), rank(yjbb_roe)))"),
    ("esg_lowvol", "rank(mul(rank(esg_hz_score), rank(negate(ts_std(returns, 20)))))"),
    # === 商誉 ===
    ("goodwill_asset_ratio_signal", "rank(negate(goodwill_asset_ratio))"),
    ("goodwill_change_pct_signal", "rank(negate(goodwill_change_pct))"),
    ("goodwill_net_profit_yoy_signal", "rank(goodwill_net_profit_yoy)"),
    ("goodwill_composite", "rank(zscore(negate(goodwill_asset_ratio)) + zscore(negate(goodwill_change_pct)))"),
    ("goodwill_roe", "rank(mul(rank(yjbb_roe), rank(negate(goodwill_asset_ratio))))"),
    # === 关键词热度 ===
    ("keyword_heat_signal", "rank(keyword_total_heat)"),
    ("keyword_max_heat_signal", "rank(keyword_max_heat)"),
    ("keyword_count_signal", "rank(keyword_count)"),
    ("keyword_composite", "rank(zscore(keyword_total_heat) + zscore(keyword_max_heat))"),
    # === 板块信号 ===
    ("ths_cxfl_signal", "rank(ths_cxfl_flag)"),
    ("ths_cxsl_signal", "rank(ths_cxsl_flag)"),
    ("ths_ljqd_signal", "rank(ths_ljqd_flag)"),
    ("ths_ljqs_signal", "rank(ths_ljqs_flag)"),
    ("ths_lxsz_signal", "rank(ths_lxsz_flag)"),
    ("ths_lxxd_signal", "rank(ths_lxxd_flag)"),
    ("ths_bull_composite", "rank(zscore(ths_cxfl_flag) + zscore(ths_ljqd_flag) + zscore(ths_lxsz_flag))"),
    ("ths_bear_composite", "rank(zscore(ths_cxsl_flag) + zscore(ths_ljqs_flag) + zscore(ths_lxxd_flag))"),
    # === SCRD评分 ===
    ("scrd_score_signal", "rank(scrd_score)"),
    ("scrd_desire_signal", "rank(scrd_desire)"),
    ("scrd_focus_signal", "rank(scrd_focus)"),
    ("scrd_inst_pct_signal", "rank(negate(scrd_inst_pct))"),
    ("scrd_composite", "rank(zscore(scrd_score) + zscore(scrd_desire) + zscore(scrd_focus))"),
    ("scrd_gdhs", "rank(mul(rank(negate(gdhs_change_pct)), rank(scrd_score)))"),
    ("scrd_roe", "rank(mul(rank(yjbb_roe), rank(scrd_score)))"),
    # === Enhanced gdhs with new co-factors ===
    ("gdhs_margin", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(margin_balance))))"),
    ("gdhs_event", "rank(mul(rank(negate(gdhs_change_pct)), rank(event_count)))"),
    ("gdhs_forecast", "rank(mul(rank(negate(gdhs_change_pct)), rank(forecast_rating_buy)))"),
    ("gdhs_esg", "rank(mul(rank(negate(gdhs_change_pct)), rank(esg_hz_score)))"),
    ("gdhs_scrd", "rank(mul(rank(negate(gdhs_change_pct)), rank(scrd_score)))"),
    ("gdhs_keyword", "rank(mul(rank(negate(gdhs_change_pct)), rank(keyword_total_heat)))"),
    ("gdhs_goodwill", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(goodwill_asset_ratio))))"),
    ("gdhs_short", "rank(mul(rank(negate(gdhs_change_pct)), rank(negate(short_sell_vol))))"),
    # === Enhanced composites ===
    ("gdhs_margin_composite", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(margin_balance)) + zscore(negate(market_cap)))"),
    ("gdhs_event_composite", "rank(zscore(negate(gdhs_change_pct)) + zscore(event_count) + zscore(negate(ts_std(returns, 20))))"),
    ("gdhs_forecast_composite", "rank(zscore(negate(gdhs_change_pct)) + zscore(forecast_rating_buy) + zscore(yjbb_roe))"),
    ("quality_event_composite", "rank(zscore(yjbb_roe) + zscore(negate(goodwill_asset_ratio)) + zscore(event_count))"),
    ("smart_money_v2", "rank(zscore(negate(gdhs_change_pct)) + zscore(forecast_rating_buy) + zscore(negate(short_sell_vol)))"),
    ("lowvol_quality_event", "rank(zscore(negate(ts_std(returns, 20))) + zscore(yjbb_roe) + zscore(event_count))"),
    # === 龙虎榜 new angles ===
    ("lhb_deviation_signal", "rank(negate(lhb_deviation))"),
    ("lhb_amount_signal", "rank(lhb_amount)"),
    ("lhb_is_limit_up_signal", "rank(lhb_is_limit_up)"),
    ("lhb_consecutive_signal", "rank(lhb_consecutive)"),
    ("lhb_deviation_lowvol", "rank(mul(rank(negate(lhb_deviation)), rank(negate(ts_std(returns, 20)))))"),
    ("lhb_amount_gdhs", "rank(mul(rank(lhb_amount), rank(negate(gdhs_change_pct))))"),
    # === 涨停封板 new angles ===
    ("zt_first_seal_time_signal", "rank(negate(zt_first_seal_time_num))"),
    ("zt_sealing_momentum", "rank(mul(rank(zt_sealing_funds), rank(ts_mean(returns, 5))))"),
    ("zt_bombed_flag_signal", "rank(negate(zt_bombed_flag))"),
    ("zt_previous_flag_signal", "rank(zt_previous_flag)"),
    ("zt_sealing_lowvol_smallcap", "rank(mul(rank(zt_sealing_funds), mul(rank(negate(ts_std(returns, 10))), rank(negate(market_cap)))))"),
    # === 限售解禁 new angles ===
    ("restricted_pre_20d_chg_signal", "rank(negate(restricted_pre_20d_chg))"),
    ("restricted_close_before_signal", "rank(negate(restricted_close_before))"),
    ("restricted_value_gdhs", "rank(mul(rank(negate(restricted_value)), rank(negate(gdhs_change_pct))))"),
    ("restricted_margin", "rank(mul(rank(negate(restricted_circ_pct)), rank(negate(margin_balance))))"),
    ("restricted_event", "rank(mul(rank(negate(restricted_circ_pct)), rank(event_count)))"),
    # === 创新高与回购 new angles ===
    ("cxg_six_month_signal", "rank(cxg_six_month_flag)"),
    ("cxg_margin", "rank(mul(rank(cxg_year_flag), rank(negate(margin_balance))))"),
    ("cxg_event", "rank(mul(rank(cxg_year_flag), rank(event_count)))"),
    ("cxg_short", "rank(mul(rank(cxg_year_flag), rank(negate(short_sell_vol))))"),
    ("repurchase_short", "rank(mul(rank(repurchase_amount), rank(negate(short_sell_vol))))"),
    ("repurchase_event", "rank(mul(rank(repurchase_amount), rank(event_count)))"),
    ("repurchase_margin", "rank(mul(rank(repurchase_amount), rank(negate(margin_balance))))"),
    # === 业绩超预期 new angles ===
    ("yjbb_cfps_signal", "rank(yjbb_cfps)"),
    ("yjbb_bvps_signal", "rank(yjbb_bvps)"),
    ("yjbb_eps_signal", "rank(yjbb_eps)"),
    ("yjyg_pred_value_signal", "rank(yjyg_pred_value)"),
    ("yjyg_type_code_signal", "rank(yjyg_type_code)"),
    ("yjbb_profit_yoy_signal", "rank(yjbb_profit_yoy)"),
    ("roe_cfps", "rank(mul(rank(yjbb_roe), rank(yjbb_cfps)))"),
    ("roe_bvps", "rank(mul(rank(yjbb_roe), rank(yjbb_bvps)))"),
    ("eps_roe", "rank(mul(rank(yjbb_eps), rank(yjbb_roe)))"),
    ("profit_yoy_roe", "rank(mul(rank(yjbb_profit_yoy), rank(yjbb_roe)))"),
    ("yjyg_yjbb_composite", "rank(zscore(yjyg_change_pct) + zscore(yjbb_roe) + zscore(yjbb_cfps))"),
    # === 波动率 new angles ===
    ("vol_term_short", "rank(negate(ts_av_diff(ts_std(returns, 2), ts_std(returns, 10))))"),
    ("vol_term_margin", "rank(mul(rank(negate(ts_av_diff(ts_std(returns, 5), ts_std(returns, 20)))), rank(negate(margin_balance))))"),
    ("vol_term_event", "rank(mul(rank(negate(ts_av_diff(ts_std(returns, 5), ts_std(returns, 20)))), rank(event_count)))"),
    ("vol_of_vol_margin", "rank(mul(rank(negate(ts_std(ts_std(returns, 5), 20))), rank(negate(margin_balance))))"),
    # === Tushare factor pro ===
    ("kama_10d_signal", "rank(kama_10d)"),
    ("kama_20d_signal", "rank(kama_20d)"),
    ("macd_bar_signal", "rank(macd_bar_10d_20d)"),
    ("macd_dif_signal", "rank(macd_dif_10d_20d)"),
    ("rsi_14d_signal", "rank(rsi_14d)"),
    ("rsi_20d_signal", "rank(rsi_20d)"),
    ("wad_signal", "rank(wad)"),
    ("beta_daily_signal", "rank(negate(beta_daily))"),
    ("qfa_roe_signal", "rank(qfa_roe)"),
    ("qfa_roe_yoy_signal", "rank(qfa_roe_yoy)"),
    ("qfa_net_profit_yoy_signal", "rank(qfa_net_profit_yoy)"),
    ("qfa_revenue_yoy_signal", "rank(qfa_revenue_yoy)"),
    ("roa_ttm_signal", "rank(roa_ttm)"),
    ("net_profit_ttm_signal", "rank(net_profit_ttm)"),
    ("oper_profit_ttm_signal", "rank(oper_profit_ttm)"),
    ("gross_margin_ttm_signal", "rank(gross_margin_ttm)"),
    ("pcf_ttm_signal", "rank(pcf_ttm)"),
    ("turnover_20d_signal", "rank(negate(turnover_20d))"),
    ("turnover_60d_signal", "rank(negate(turnover_60d))"),
    ("volume_20d_signal", "rank(negate(volume_20d))"),
    ("volume_60d_signal", "rank(negate(volume_60d))"),

]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print(f"Evaluating {len(NEW_EXPRESSIONS_V2)} new expressions on {args.pool} h={args.horizon}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in NEW_EXPRESSIONS_V2]
    names = [e[0] for e in NEW_EXPRESSIONS_V2]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        d = {
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"new_fields_v2_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*80}")
    print(f"  New Fields V2 Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))

    for d in output_results:
        print(f"  {d['name'][:35]:<36s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.02)
    print(f"\n  Full pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()