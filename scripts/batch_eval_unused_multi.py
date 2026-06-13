"""Batch evaluation of all unused fields loaded by the evaluator."""
import logging, json, os, sys, time
from datetime import datetime
logging.disable(logging.CRITICAL)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qsearch.engine.evaluator import Evaluator
from qsearch.data.provider import DataProvider

# Fields loaded by evaluator but NOT used in any L1/L3 factor
# Verified by checking FACTOR_INVENTORY.md
UNUSED_FIELDS = [
    # Tushare daily_basic
    'total_mv', 'circ_mv', 'turnover_rate_f', 'volume_ratio', 'limit_status',
    'free_share', 'total_share', 'float_share',
    # Tushare moneyflow
    'net_mf_vol', 'buy_lg_vol', 'sell_lg_vol', 'buy_elg_vol', 'sell_elg_vol',
    'buy_sm_vol', 'sell_sm_vol', 'buy_md_vol', 'sell_md_vol', 'trade_count',
    # Tushare stk_limit
    'up_limit', 'down_limit',
    # Tushare margin_detail
    'rzye', 'rzmre',
    # Alt-cache: gdhs
    'gdhs_change_pct', 'gdhs_count_current',
    # Alt-cache: repurchase
    'repurchase_shares', 'repurchase_amount',
    # Alt-cache: cxg (创新高)
    'cxg_all_time_flag', 'cxg_year_flag', 'cxg_six_month_flag',
    # Alt-cache: yjbb (业绩报表)
    'yjbb_eps', 'yjbb_revenue_yoy', 'yjbb_profit', 'yjbb_profit_yoy',
    'yjbb_bvps', 'yjbb_roe', 'yjbb_cfps', 'yjbb_revenue', 'yjbb_gross_margin',
    # Alt-cache: lhb stats
    'lhb_stat_3m_pct', 'lhb_stat_1m_pct', 'lhb_stat_6m_pct', 'lhb_stat_1y_pct',
    'lhb_stat_appear_times', 'lhb_stat_net_buy', 'lhb_stat_total_buy', 'lhb_stat_total_sell',
    'lhb_stat_inst_net', 'lhb_stat_inst_buy', 'lhb_stat_inst_sell',
    'lhb_inst_buy', 'lhb_inst_sell', 'lhb_inst_net',
    'lhb_total_appear', 'lhb_total_buy', 'lhb_total_sell', 'lhb_total_net',
    # Alt-cache: restricted
    'restricted_shares', 'restricted_value', 'restricted_circ_pct',
    # Alt-cache: ipo
    'ipo_first_day_return', 'ipo_opening_premium', 'ipo_lottery_rate',
    # Alt-cache: events
    'event_count', 'event_restructuring', 'event_pledge', 'event_acquisition',
    # Alt-cache: forecast
    'forecast_positive_ratio', 'forecast_report_count',
    # Alt-cache: margin
    'margin_repay_amount', 'short_balance_vol', 'short_sell_vol', 'short_value', 'margin_total_balance',
    # Alt-cache: yjkb
    'yjkb_eps', 'yjkb_revenue_yoy', 'yjkb_profit', 'yjkb_profit_yoy', 'yjkb_bvps', 'yjkb_roe', 'yjkb_revenue',
    # Alt-cache: yjyg
    'yjyg_change_pct', 'yjyg_pred_value',
    # Alt-cache: zt_pools (涨停)
    'zt_flag', 'zt_consecutive', 'zt_sealing_funds', 'zt_amount', 'zt_pct_chg',
    'zt_bomb_times', 'zt_first_seal_time_num',
    # Alt-cache: lhb_daily
    'lhb_amount', 'lhb_volume', 'lhb_deviation',
    # Alt-cache: strong
    'strong_flag', 'strong_pct_chg', 'strong_turnover', 'strong_speed', 'strong_vol_ratio',
    # Alt-cache: ths concept
    'ths_cxfl_flag', 'ths_cxsl_flag', 'ths_ljqd_flag', 'ths_ljqs_flag', 'ths_lxsz_flag', 'ths_lxxd_flag',
    # Alt-cache: dzjy (大宗交易)
    'dzjy_price', 'dzjy_volume', 'dzjy_amount',
    # Alt-cache: bts (股权质押)
    'bts_amount', 'bts_volume', 'bts_count', 'bts_discount', 'bts_mcap_ratio',
    # Alt-cache: stock_btd
    'stock_btd_amount', 'stock_btd_volume', 'stock_btd_count', 'stock_btd_discount', 'stock_btd_flag',
    # Alt-cache: scrd/esg
    'scrd_score', 'scrd_desire', 'scrd_focus', 'scrd_inst_pct',
    'esg_hz_score',
    # Alt-cache: keyword
    'keyword_total_heat', 'keyword_max_heat', 'keyword_count',
    # Alt-cache: goodwill
    'goodwill_asset_ratio', 'goodwill_change_pct', 'goodwill_net_profit_yoy',
    # Alt-cache: forecast
    'forecast_eps_2025', 'forecast_eps_2026', 'forecast_eps_2027', 'forecast_eps_2028',
    # Already in df but unused
    'hsgt_hold_pct', 'hsgt_daily_add_shares', 'hsgt_daily_add_amount',
]

# Unused operators
UNUSED_OPS = [
    ("rank(ts_autocorr(close, 10))", "autocorr_close_10"),
    ("rank(ts_autocorr(returns, 10))", "autocorr_ret_10"),
    ("rank(-1 * Kurt(close, 20))", "kurt_close_20"),
    ("rank(-1 * Kurt(returns, 20))", "kurt_ret_20"),
    ("rank(Skew(close, 20))", "skew_close_20"),
    ("rank(Skew(returns, 20))", "skew_ret_20"),
    ("rank(close - Med(close, 20))", "med_close_20"),
    ("rank(returns - Med(returns, 20))", "med_ret_20"),
    ("rank(-1 * Vari(close, 20))", "vari_close_20"),
    ("rank(-1 * Vari(returns, 20))", "vari_ret_20"),
    ("rank(add(rank(close), rank(volume)))", "add_close_vol"),
    ("rank(add(rank(returns), rank(volume)))", "add_ret_vol"),
    ("rank(sub(rank(close), rank(volume)))", "sub_close_vol"),
    ("rank(sub(rank(returns), rank(volume)))", "sub_ret_vol"),
    ("rank(max(rank(close), rank(volume)))", "max_close_vol"),
    ("rank(max(rank(returns), rank(volume)))", "max_ret_vol"),
    ("rank(min(rank(close), rank(volume)))", "min_close_vol"),
    ("rank(min(rank(returns), rank(volume)))", "min_ret_vol"),
    ("rank(div(close, ts_mean(close, 20)))", "div_close_ma20"),
    ("rank(div(volume, ts_mean(volume, 20)))", "div_vol_ma20"),
    ("rank(exp(zscore(close)))", "exp_close"),
    ("rank(exp(zscore(returns)))", "exp_ret"),
    ("rank(sign(returns))", "sign_ret"),
    ("rank(sign(ts_delta(close, 5)))", "sign_delta_close"),
    ("rank(clip(zscore(close), -2, 2))", "clip_close"),
    ("rank(clip(zscore(returns), -2, 2))", "clip_ret"),
    ("rank(pool_rank(close, industry))", "pool_rank_close"),
    ("rank(pool_rank(returns, industry))", "pool_rank_ret"),
    ("rank(where(close > ts_mean(close, 20), close, ts_mean(close, 20)))", "where_close"),
]

def eval_expr(ev, expr, label, field_name):
    try:
        entry = ev.evaluate(expr)
        if entry is None:
            return {'field': field_name, 'label': label, 'expr': expr, 'error': 'None entry'}
        m = entry.metrics
        return {
            'field': field_name, 'label': label, 'expr': expr,
            'rank_ic': float(m.get('rank_ic', 0) or 0),
            'ic_ir': float(m.get('ic_ir', 0) or 0),
            'sharpe': float(m.get('sharpe', 0) or 0),
            'turnover': float(m.get('turnover', 0) or 0),
            'metric_path': str(m.get('metric_path', 'unknown')),
            'n_stocks': int(m.get('n_stocks_evaluated', 0) or 0),
            'n_dates': int(m.get('n_dates_evaluated', 0) or 0),
            'ic_half_life': float(m.get('ic_half_life', 0) or 0),
        }
    except Exception as e:
        return {'field': field_name, 'label': label, 'expr': expr, 'error': str(e)[:200]}

def run_batch(pool, start, end, horizon, label):
    print(f"\n{'='*70}")
    print(f"BATCH: {label} | pool={pool} horizon={horizon}")
    print(f"{'='*70}")
    
    ev = Evaluator(data_provider=DataProvider(), universe=pool, start_date=start, end_date=end, horizon=horizon, use_mock_fallback=False)
    results = []
    
    # Templates for field evaluation
    templates = [
        ("rank({field})", "raw"),
        ("rank(ts_delta({field}, 5))", "d5"),
        ("rank(ts_mean({field}, 20))", "m20"),
        ("rank(ts_corr({field}, close, 20))", "cc20"),
        ("rank(ts_corr({field}, returns, 20))", "cr20"),
        ("rank(ts_zscore({field}, 20))", "z20"),
        ("rank(ts_delta({field}, 20))", "d20"),
        ("rank(-1 * {field})", "neg"),
        ("rank({field}) - rank(close)", "sub_c"),
        ("rank({field}) - rank(returns)", "sub_r"),
    ]
    
    count = 0
    for field in UNUSED_FIELDS:
        for tmpl, tlabel in templates:
            r = eval_expr(ev, tmpl.replace("{field}", field), f"{field}_{tlabel}", field)
            results.append(r)
            count += 1
            if r.get('error'):
                print(f"  ERR {field}/{tlabel}: {r['error'][:80]}")
    
    # Test unused operators
    for expr, op_label in UNUSED_OPS:
        r = eval_expr(ev, expr, op_label, 'operator')
        results.append(r)
        if r.get('error'):
            print(f"  ERR op/{op_label}: {r['error'][:80]}")
    
    print(f"  Total evaluations: {count}")
    return results

def print_top(results, pool, horizon, top_n=40):
    valid = [r for r in results if not r.get('error') and abs(r.get('rank_ic', 0)) > 0.01]
    valid.sort(key=lambda r: -abs(r.get('rank_ic', 0)))
    
    print(f"\n--- TOP {top_n} (pool={pool}, h={horizon}) ---")
    print(f"{'#':>3} {'Field':>25} {'Label':>25} {'RankIC':>8} {'ICIR':>8} {'Sharpe':>8} {'TO':>7} {'Path':>10}")
    print("-"*95)
    for i, r in enumerate(valid[:top_n]):
        print(f"{i+1:>3} {r.get('field','')[:25]:>25} {r.get('label','')[:25]:>25} "
              f"{r.get('rank_ic',0):>+8.4f} {r.get('ic_ir',0):>+8.4f} "
              f"{r.get('sharpe',0):>+8.4f} {r.get('turnover',0):>7.3f} "
              f"{r.get('metric_path',''):>10}")
    return valid

if __name__ == '__main__':
    start = "2024-01-01"
    end = "2026-06-12"
    all_results = {}
    
    r1 = run_batch("hs300", start, end, 5, "hs300_h5")
    all_results["hs300_h5"] = r1
    v1 = print_top(r1, "hs300", 5)
    
    r2 = run_batch("csi500", start, end, 5, "csi500_h5")
    all_results["csi500_h5"] = r2
    v2 = print_top(r2, "csi500", 5)
    
    r3 = run_batch("csi1000", start, end, 5, "csi1000_h5")
    all_results["csi1000_h5"] = r3
    v3 = print_top(r3, "csi1000", 5)
    
    r4 = run_batch("csi500", start, end, 20, "csi500_h20")
    all_results["csi500_h20"] = r4
    v4 = print_top(r4, "csi500", 20)
    
    r5 = run_batch("csi1000", start, end, 20, "csi1000_h20")
    all_results["csi1000_h20"] = r5
    v5 = print_top(r5, "csi1000", 20)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = f"results/unused_fields_batch_{timestamp}.json"
    with open(outpath, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {outpath}")
    
    # Summary
    print("\n\n========== SUMMARY ==========")
    for key, results in all_results.items():
        valid = [r for r in results if not r.get('error') and abs(r.get('rank_ic', 0)) > 0.02]
        print(f"\n{key}: {len(valid)} with |RankIC| > 0.02")
        for r in sorted(valid, key=lambda x: -abs(x.get('rank_ic',0)))[:20]:
            print(f"  {r.get('field','')[:25]:>25} {r.get('label','')[:25]:>25} "
                  f"ric={r.get('rank_ic',0):>+8.4f} ir={r.get('ic_ir',0):>+8.4f} "
                  f"sharpe={r.get('sharpe',0):>+8.4f} to={r.get('turnover',0):>.3f}")
