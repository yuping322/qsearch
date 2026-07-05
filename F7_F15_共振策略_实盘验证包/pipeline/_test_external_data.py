#!/usr/bin/env python3
"""Comprehensive external data integration test for all 11 factor families."""
import sys, time, warnings, os, glob
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')

from qsearch.data.provider import DataProvider
from qsearch.lib.expression import compute_factor_values

POOL = "csi500"
START = "2021-01-01"
END = "2026-06-20"
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
log = print

def from_ts_code(ts_code):
    if '.' not in ts_code: return ts_code
    num, suffix = ts_code.split('.')
    return f"{suffix.lower()}.{num}"

def to_ts_code(bs_code):
    if '.' not in bs_code:
        return f"{bs_code}.SH" if bs_code.startswith('6') else f"{bs_code}.SZ"
    prefix, num = bs_code.split('.')
    return f"{num}.{prefix.upper()}"

def _load_tushare_data(api_name, start_date, end_date):
    data_dir = DATA_DIR / "tushare" / api_name
    if not data_dir.exists(): return pd.DataFrame()
    parts = []
    for fpath in sorted(data_dir.glob("*.parquet"))[:150]:
        try:
            pdf = pd.read_parquet(fpath)
            if pdf.empty: continue
            if 'trade_date' in pdf.columns:
                pdf['trade_date'] = pd.to_datetime(pdf['trade_date'])
                pdf = pdf[(pdf['trade_date'] >= pd.Timestamp(start_date)) & (pdf['trade_date'] <= pd.Timestamp(end_date))]
            if len(pdf) > 0: parts.append(pdf)
        except Exception: pass
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

def load_lhb_data():
    parts = []
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/lhb_stat/*.parquet"))):
        try:
            df = pd.read_parquet(fpath)
            if len(df) == 0: continue
            rename = {
                '代码': 'stock_code_raw', '上榜次数': 'lhb_stat_appear',
                '龙虎榜净买额': 'lhb_total_net', '龙虎榜买入额': 'lhb_stat_total_buy',
                '龙虎榜卖出额': 'lhb_stat_total_sell', '龙虎榜总成交额': 'lhb_stat_total_amount',
                '买方机构次数': 'lhb_inst_buy_times', '卖方机构次数': 'lhb_inst_sell_times',
                '机构买入净额': 'lhb_stat_inst_net', '机构买入总额': 'lhb_stat_inst_buy',
                '机构卖出总额': 'lhb_stat_inst_sell',
                '近1个月涨跌幅': 'lhb_stat_1m_pct', '近3个月涨跌幅': 'lhb_stat_3m_pct',
                '近6个月涨跌幅': 'lhb_stat_6m_pct', '近1年涨跌幅': 'lhb_stat_1y_pct',
                '最近上榜日': 'lhb_last_appear_date',
            }
            df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
            if 'stock_code_raw' in df.columns:
                df['stock_code'] = df['stock_code_raw'].apply(lambda x: f"sh.{x}" if str(x).startswith('6') else f"sz.{x}")
            if 'lhb_last_appear_date' in df.columns: df['lhb_last_appear_date'] = pd.to_datetime(df['lhb_last_appear_date'])
            df = df.drop(columns=[c for c in df.columns if c in ['序号','名称','收盘价','涨跌幅','stock_code_raw']], errors='ignore')
            parts.append(df)
        except Exception as e:
            log(f"  LHB error: {e}")
    if not parts: return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    result = result.sort_values('lhb_last_appear_date', ascending=False).drop_duplicates('stock_code', keep='first')
    if 'lhb_stat_inst_net' in result.columns: result['lhb_inst_net'] = result['lhb_stat_inst_net']
    if 'lhb_stat_inst_buy' in result.columns: result['lhb_inst_buy'] = result['lhb_stat_inst_buy']
    if 'lhb_stat_inst_sell' in result.columns: result['lhb_inst_sell'] = result['lhb_stat_inst_sell']
    if 'lhb_stat_appear' in result.columns:
        result['lhb_stat_appear_times'] = result['lhb_stat_appear']
        result['lhb_total_appear'] = result['lhb_stat_appear']
    log(f"  LHB: {len(result)} stocks")
    return result

def load_esg_data():
    parts = []
    hz_path = DATA_DIR / "tushare/esg/esg_hz_sina.parquet"
    if hz_path.exists():
        df = pd.read_parquet(hz_path)
        if len(df) > 0:
            df['stock_code'] = df['股票代码'].apply(lambda x: from_ts_code(x))
            df['esg_hz_score'] = pd.to_numeric(df['ESG评分'], errors='coerce')
            parts.append(df[['stock_code','esg_hz_score']])
    msci_path = DATA_DIR / "tushare/esg/esg_msci_sina.parquet"
    if msci_path.exists():
        df = pd.read_parquet(msci_path)
        if len(df) > 0:
            score_map = {'AAA':7,'AA':6,'A':5,'BBB':4,'BB':3,'B':2,'CCC':1}
            df['stock_code'] = df['股票代码'].apply(lambda x: from_ts_code(x))
            df['esg_msci_score'] = df['ESG评分'].map(score_map)
            if '环境总评' in df.columns: df['esg_msci_environment'] = pd.to_numeric(df['环境总评'], errors='coerce')
            if '社会责任总评' in df.columns: df['esg_msci_social'] = pd.to_numeric(df['社会责任总评'], errors='coerce')
            if '治理总评' in df.columns: df['esg_msci_governance'] = pd.to_numeric(df['治理总评'], errors='coerce')
            keep = ['stock_code'] + [c for c in ['esg_msci_score','esg_msci_environment','esg_msci_social','esg_msci_governance'] if c in df.columns]
            parts.append(df[keep])
    if not parts: return pd.DataFrame()
    result = parts[0]
    for p in parts[1:]: result = result.merge(p, on='stock_code', how='outer')
    log(f"  ESG: {len(result)} stocks")
    return result

def load_hsgt_data():
    fpath = DATA_DIR / "tushare/hsgt_top10/hsgt_top10.parquet"
    if not fpath.exists(): return pd.DataFrame()
    df = pd.read_parquet(fpath)
    if len(df) == 0: return pd.DataFrame()
    df['stock_code'] = df['ts_code'].apply(lambda x: from_ts_code(x))
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    rename = {'net_amount':'hsgt_daily_add_amount','buy':'hsgt_daily_buy','sell':'hsgt_daily_sell','amount':'hsgt_daily_total_amount'}
    df = df.rename(columns={k:v for k,v in rename.items() if k in df.columns})
    if 'hsgt_daily_add_amount' in df.columns and 'close' in df.columns:
        df['hsgt_daily_add_shares'] = df['hsgt_daily_add_amount'].abs() / df['close'].clip(lower=1)
    keep = ['stock_code','trade_date','hsgt_daily_add_amount','hsgt_daily_add_shares','hsgt_daily_buy','hsgt_daily_sell','hsgt_daily_total_amount']
    keep = [c for c in keep if c in df.columns]
    log(f"  HSGT: {len(df)} rows, {df['stock_code'].nunique()} stocks")
    return df[keep]

def load_repurchase_data():
    fpath = DATA_DIR / "tushare/repurchase/repurchase.parquet"
    if not fpath.exists(): return pd.DataFrame()
    df = pd.read_parquet(fpath)
    if len(df) == 0: return pd.DataFrame()
    df['stock_code'] = df['ts_code'].apply(lambda x: from_ts_code(x))
    df['trade_date'] = pd.to_datetime(df['ann_date'])
    df = df.rename(columns={'vol':'repurchase_shares','amount':'repurchase_amount'})
    keep = [c for c in ['stock_code','trade_date','repurchase_shares','repurchase_amount'] if c in df.columns]
    log(f"  Repurchase: {len(df)} rows, {df['stock_code'].nunique()} stocks")
    return df[keep]

def load_keyword_data():
    parts = []
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/keyword/*.parquet"))):
        try:
            df = pd.read_parquet(fpath)
            if len(df) == 0: continue
            if '发布时间' in df.columns and 'stock_code' in df.columns:
                # stock_code is numeric like '000001' - needs prefix
                df['stock_code'] = df['stock_code'].apply(lambda x: f"sh.{x}" if str(x).startswith('6') else f"sz.{x}")
                df['pub_date'] = pd.to_datetime(df['发布时间']).dt.date
                heat = df.groupby(['stock_code','pub_date']).size().reset_index(name='keyword_daily_count')
                parts.append(heat)
        except Exception: pass
    if not parts: return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    result = result.rename(columns={'pub_date':'trade_date'})
    result['trade_date'] = pd.to_datetime(result['trade_date'])
    log(f"  Keyword: {len(result)} rows")
    return result

def load_gdhs_data(token):
    from qsearch.data.tushare_fetcher import _get_ts_pro
    sample = sorted(glob.glob(str(DATA_DIR / "tushare/stk_holdernumber/*.parquet")))[:5]
    has_holder = False
    for f in sample:
        df = pd.read_parquet(f)
        if 'holder_num' in df.columns: has_holder = True; break
    if has_holder:
        parts = []
        for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/stk_holdernumber/*.parquet"))):
            try:
                df = pd.read_parquet(fpath)
                if 'holder_num' in df.columns: parts.append(df)
            except: pass
        if parts:
            result = pd.concat(parts, ignore_index=True)
            log(f"  GDHS cached: {len(result)} rows")
            return result
    if not token:
        log(f"  GDHS: No token, skipping re-fetch")
        return pd.DataFrame()
    log("  GDHS: Re-fetching stk_holdernumber with holder_num...")
    try:
        import tushare as ts
        pro = ts.pro_api(token)
        basic = pd.read_parquet(DATA_DIR / "tushare/stock_basic/stock_basic.parquet")
        ts_codes = basic['stock_code'].apply(lambda x: to_ts_code(x)).tolist()[:200]
        all_parts = []
        for i in range(0, len(ts_codes), 50):
            batch = ts_codes[i:i+50]
            for ts_code in batch:
                try:
                    df = pro.stk_holdernumber(ts_code=ts_code, start_date='20200101', end_date='20260623',
                                              fields='ts_code,ann_date,end_date,holder_num,holder_change')
                    if df is not None and len(df) > 0:
                        df['stock_code'] = df['ts_code'].apply(lambda x: from_ts_code(x))
                        all_parts.append(df)
                except Exception: pass
            log(f"    GDHS fetched {min(i+50,len(ts_codes))}/{len(ts_codes)}")
        if all_parts:
            result = pd.concat(all_parts, ignore_index=True)
            result['ann_date'] = pd.to_datetime(result['ann_date'])
            result['holder_num'] = pd.to_numeric(result['holder_num'], errors='coerce')
            result.to_parquet(DATA_DIR / "tushare/stk_holdernumber/_holder_num_cache.parquet", index=False)
            nan_ratio = result['holder_num'].isna().mean()
            log(f"  GDHS fetched: {len(result)} rows, {result['stock_code'].nunique()} stocks, {nan_ratio:.0%} NaN")
            if nan_ratio > 0.9:
                log("  WARNING: Most holder_num are NaN - API may not return this field with current permissions")
            return result
    except Exception as e:
        log(f"  GDHS re-fetch error: {e}")
    return pd.DataFrame()

def main():
    t_start = time.time()
    token = os.environ.get("TUSHARE_TOKEN", "")
    log("=" * 70)
    log("External Data Integration Test - All 11 Factor Families")
    log(f"  Pool: {POOL}  Date: {START} ~ {END}")
    log(f"  TUSHARE_TOKEN: {'set' if token else 'NOT SET'}")
    log("=" * 70)

    log("\n[1] Loading base price data...")
    dp = DataProvider(cache_dir=str(DATA_DIR))
    df = dp.load_price_data(POOL, START, END)
    log(f"  Base: {len(df):,} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates")

    log("\n[2] Merging core data sources...")
    basic_df = _load_tushare_data("daily_basic", START, END)
    basic_cols = ['stock_code','trade_date','pe','pe_ttm','pb','ps_ttm','total_mv','circ_mv','turnover_rate_f','volume_ratio']
    have_basic = [c for c in basic_cols if c in basic_df.columns]
    if have_basic: df = df.merge(basic_df[have_basic], on=['stock_code','trade_date'], how='left')
    log(f"  daily_basic: {len(have_basic)} cols ({have_basic})")

    fina_df = _load_tushare_data("fina_indicator", START, END)
    fina_cols = ['stock_code','roe','roe_waa','grossprofit_margin','eps','dt_eps','netprofit_yoy','equity_yoy','assets_yoy','debt_to_assets','bps','ocfps']
    have_fina = [c for c in fina_cols if c in fina_df.columns]
    if have_fina: df = df.merge(fina_df[have_fina], on=['stock_code'], how='left')
    log(f"  fina_indicator: {len(have_fina)} cols")

    margin_df = _load_tushare_data("margin_detail", START, END)
    margin_cols = ['stock_code','trade_date','rzye','rzmre']
    have_margin = [c for c in margin_cols if c in margin_df.columns]
    if have_margin: df = df.merge(margin_df[have_margin], on=['stock_code','trade_date'], how='left')
    log(f"  margin_detail: {len(have_margin)} cols")

    flow_df = _load_tushare_data("moneyflow", START, END)
    flow_cols = ['stock_code','trade_date','buy_lg_amount','sell_lg_amount','buy_elg_vol','sell_elg_vol','net_mf_amount','net_mf_vol']
    have_flow = [c for c in flow_cols if c in flow_df.columns]
    if have_flow: df = df.merge(flow_df[have_flow], on=['stock_code','trade_date'], how='left')
    log(f"  moneyflow: {len(have_flow)} cols")

    log("\n[3] Merging external data sources...")
    lhb_df = load_lhb_data()
    if len(lhb_df) > 0: df = df.merge(lhb_df, on='stock_code', how='left')
    esg_df = load_esg_data()
    if len(esg_df) > 0: df = df.merge(esg_df, on='stock_code', how='left')
    hsgt_df = load_hsgt_data()
    if len(hsgt_df) > 0: df = df.merge(hsgt_df, on=['stock_code','trade_date'], how='left')
    repur_df = load_repurchase_data()
    if len(repur_df) > 0: df = df.merge(repur_df, on=['stock_code','trade_date'], how='left', suffixes=('','_rep'))
    kw_df = load_keyword_data()
    if len(kw_df) > 0: df = df.merge(kw_df, on=['stock_code','trade_date'], how='left')

    gdhs_df = load_gdhs_data(token)
    if len(gdhs_df) > 0:
        date_col = 'ann_date' if 'ann_date' in gdhs_df.columns else 'end_date' if 'end_date' in gdhs_df.columns else 'trade_date'
        gdhs_df['merge_date'] = pd.to_datetime(gdhs_df[date_col])
        df = df.merge(gdhs_df[['stock_code','merge_date','holder_num']], left_on=['stock_code','trade_date'], right_on=['stock_code','merge_date'], how='left')
        df = df.drop(columns=['merge_date'], errors='ignore')
        df = df.sort_values(['stock_code','trade_date'])
        df['holder_num'] = df.groupby('stock_code')['holder_num'].ffill()
        df['holder_num_prev'] = df.groupby('stock_code')['holder_num'].shift(1)
        df['gdhs_change_pct'] = (df['holder_num'] - df['holder_num_prev']) / df['holder_num_prev'].clip(lower=1) * 100
        df['gdhs_count_current'] = df['holder_num']

    df = df.sort_values(['stock_code','trade_date']).reset_index(drop=True)
    log(f"\n  Final: {len(df):,} rows x {len(df.columns)} cols")
    log(f"  Columns: {sorted(df.columns.tolist())}")

    log("\n[4] Computing factors...")
    df['ret_fwd_5d'] = df.groupby('stock_code')['close'].transform(lambda x: x.pct_change(-5).shift(-5))
    df['ret_fwd_1d'] = df.groupby('stock_code')['close'].transform(lambda x: x.pct_change(-1).shift(-1))

    test_factors = {
        'Cov量价协方差': [
            ('cov_ret_vol_5', 'ts_corr(returns, volume, 5)'),
            ('cov_vr_10', 'ts_corr(volume, returns, 10)'),
        ],
        'Technical技术': [
            ('mom_20', 'ts_mean(returns, 20)'),
            ('low_vol_20', '-ts_std(returns, 20)'),
            ('high_pct_52w', 'close / ts_max(high, 252)'),
            ('volume_ratio_5', 'volume / ts_mean(volume, 5)'),
            ('short_term_reversal', '-ts_mean(returns, 5)'),
            ('amihud_illiq', 'abs(returns) / (amount / 1e8).clip(lower=1e-6)'),
        ],
        'Fundamental基本面': [
            ('pe_inv', '1 / pe_ttm.clip(lower=1)'),
            ('pb_inv', '1 / pb.clip(lower=1)'),
            ('roe_factor', 'roe / 100'),
            ('profit_yoy', 'netprofit_yoy / 100'),
        ],
        'MoneyFlow资金流': [
            ('net_mf_signal', 'buy_lg_amount - sell_lg_amount'),
            ('net_inflow_5', 'ts_mean(buy_lg_amount - sell_lg_amount, 5)'),
            ('net_mf_vol_signal', 'net_mf_vol'),
        ],
        'MarginTrade融资融券': [
            ('rzye_delta_5', 'ts_delta(rzye, 5)'),
            ('rzye_mom_20', 'ts_mean(rzye, 20) / ts_mean(rzye, 60).clip(lower=1) - 1'),
        ],
        'LHB龙虎榜': [
            ('lhb_inst_net_factor', 'lhb_stat_inst_net'),
            ('lhb_appear_factor', 'lhb_stat_appear_times'),
            ('lhb_1m_ret', 'lhb_stat_1m_pct / 100'),
            ('lhb_buy_factor', 'lhb_stat_total_buy'),
        ],
        'ESG/MSCI': [
            ('esg_hz', 'esg_hz_score / 100'),
            ('esg_msci', 'esg_msci_score / 7'),
            ('esg_govern', 'esg_msci_governance / 10'),
        ],
        'HSGT沪深港通': [
            ('hsgt_net', 'hsgt_daily_add_amount / 1e8'),
            ('hsgt_ratio', 'hsgt_daily_buy / (hsgt_daily_sell.abs()).clip(lower=1)'),
        ],
        'Repurchase回购': [
            ('repurchase_amt', 'repurchase_amount / 1e8'),
        ],
        'GDHS股东户数': [
            ('gdhs_change', 'gdhs_change_pct'),
        ],
        'Keyword关键词': [
            ('keyword_heat', 'keyword_daily_count'),
        ],
    }

    all_factors = []
    for family, factors in test_factors.items():
        ok = 0
        for name, expr in factors:
            t0 = time.time()
            try:
                vals = compute_factor_values(expr, df)
                if vals is None or vals.nunique() <= 1:
                    continue
                dt = time.time() - t0
                cov = vals.notna().mean() * 100
                mask = vals.notna() & df['ret_fwd_5d'].notna()
                ic = vals[mask].corr(df.loc[mask, 'ret_fwd_5d']) if mask.sum() > 30 else float('nan')
                all_factors.append({'family':family,'name':name,'ic_5d':ic,'coverage':cov,'time_s':round(dt,2)})
                ok += 1
            except Exception as e:
                pass
        log(f"  {family:20s}: {ok}/{len(factors)} factors")

    log("\n" + "=" * 70)
    log("RESULTS BY FAMILY")
    log("=" * 70)
    rf = pd.DataFrame(all_factors)
    if len(rf) > 0:
        for fam in rf['family'].unique():
            sub = rf[rf['family'] == fam]
            mean_ic = sub['ic_5d'].mean()
            abs_ic = sub['ic_5d'].abs().mean()
            cov = sub['coverage'].mean()
            log(f"  {fam:20s} | {len(sub):2d} factors | IC={mean_ic:+.4f} | |IC|={abs_ic:.4f} | cov={cov:.0f}%")
        log(f"\n  Overall: {len(rf)} factors | Mean IC={rf['ic_5d'].mean():+.4f} | |IC|={rf['ic_5d'].abs().mean():.4f}")
        rf.to_csv(OUTPUT_DIR / "external_data_test_results.csv", index=False)
        log(f"  Saved: {OUTPUT_DIR / 'external_data_test_results.csv'}")
    log(f"\n  Total time: {time.time()-t_start:.0f}s")
    log("Done!")

if __name__ == '__main__':
    main()
