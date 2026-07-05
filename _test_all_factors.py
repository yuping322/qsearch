#!/usr/bin/env python3
"""Comprehensive test for all 11 factor families - with akshare alternatives."""
import sys, time, warnings, os, glob
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qsearch.data.provider import DataProvider
from qsearch.lib.expression import compute_factor_values

POOL = "csi500"
START = "2021-01-01"
END = "2026-06-20"
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
log = print

def from_ts_code(ts_code):
    """Convert '000001.SZ' -> 'sz.000001'"""
    if '.' not in ts_code: return ts_code
    num, suffix = ts_code.split('.')
    return f"{suffix.lower()}.{num}"

def load_gdhs_data():
    """GDHS from gdhs_daily_rebuilt.parquet (already has proper columns)."""
    fpath = DATA_DIR / "tushare/gdhs_daily_rebuilt.parquet"
    if not fpath.exists():
        log("  GDHS: file not found")
        return pd.DataFrame()
    df = pd.read_parquet(fpath)
    if not len(df): return pd.DataFrame()
    needed = [c for c in ['gdhs_count_current','gdhs_change_pct','holder_number_1q','stock_code','trade_date'] if c in df.columns]
    keep = ['stock_code','trade_date'] + [c for c in needed if c != 'stock_code' and c != 'trade_date']
    df = df[keep].copy()
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df[(df['trade_date'] >= START) & (df['trade_date'] <= END)].reset_index(drop=True)
    log(f"  GDHS: {len(df):,} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates")
    return df

def load_lhb_detail_data():
    """LHB from daily detail file."""
    fpath = DATA_DIR / "tushare/lhb_detail/lhb_detail_full.parquet"
    if not fpath.exists(): return pd.DataFrame()
    df = pd.read_parquet(fpath)
    if not len(df): return pd.DataFrame()
    df['上榜日'] = pd.to_datetime(df['上榜日'])
    df = df[(df['上榜日'] >= START) & (df['上榜日'] <= END)].copy()
    df['stock_code'] = df['代码'].apply(lambda x: f"sh.{x}" if str(x).startswith('6') else f"sz.{x}")
    # daily aggregation
    agg_cols = {
        '龙虎榜净买额': ['sum', 'mean'],
        '龙虎榜买入额': 'sum',
        '龙虎榜卖出额': 'sum',
    }
    daily_lhb = df.groupby(['stock_code', '上榜日']).agg(agg_cols)
    daily_lhb.columns = ['lhb_daily_net_buy', 'lhb_daily_net_buy_mean', 'lhb_daily_buy', 'lhb_daily_sell']
    daily_lhb = daily_lhb.reset_index()
    daily_lhb = daily_lhb.rename(columns={'上榜日': 'trade_date'})
    daily_lhb['trade_date'] = pd.to_datetime(daily_lhb['trade_date'])
    log(f"  LHB daily: {len(daily_lhb):,} rows, {daily_lhb['stock_code'].nunique()} stocks, {daily_lhb['trade_date'].nunique()} dates")
    return daily_lhb

def load_lhb_stat_data():
    """LHB stat (cumulative per stock)."""
    parts = []
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/lhb_stat/*.parquet"))):
        try:
            df = pd.read_parquet(fpath)
            if not len(df): continue
            df['stock_code'] = df['代码'].apply(lambda x: f"sh.{x}" if str(x).startswith('6') else f"sz.{x}")
            rename = {
                '上榜次数': 'lhb_stat_appear',
                '龙虎榜净买额': 'lhb_stat_total_net',
                '机构买入净额': 'lhb_stat_inst_net',
                '买方机构次数': 'lhb_inst_buy_times', '卖方机构次数': 'lhb_inst_sell_times',
                '近1个月涨跌幅': 'lhb_stat_1m_pct', '近3个月涨跌幅': 'lhb_stat_3m_pct',
            }
            df = df.rename(columns={k:v for k,v in rename.items() if k in df.columns})
            parts.append(df)
        except Exception as e:
            log(f"  LHB stat error: {e}")
    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    result = result.sort_values('最近上榜日', ascending=False).drop_duplicates('stock_code', keep='first')
    log(f"  LHB stat: {len(result)} stocks")
    return result

def load_esg_data():
    """ESG from local sina cache."""
    parts = []
    for name, fname in [('hz','esg_hz_sina'), ('msci','esg_msci_sina'), ('zd','esg_zd_sina'), ('rft','esg_rft_sina')]:
        fpath = DATA_DIR / f"tushare/esg/{fname}.parquet"
        if not fpath.exists(): continue
        df = pd.read_parquet(fpath)
        if not len(df): continue
        df['stock_code'] = df['股票代码'].apply(lambda x: from_ts_code(x))
        if name == 'hz' and 'ESG评分' in df.columns:
            df['esg_hz_score'] = pd.to_numeric(df['ESG评分'], errors='coerce')
            parts.append(df[['stock_code','esg_hz_score']])
        elif name == 'msci' and 'ESG评分' in df.columns:
            score_map = {'AAA':7,'AA':6,'A':5,'BBB':4,'BB':3,'B':2,'CCC':1}
            df['esg_msci_score'] = df['ESG评分'].map(score_map)
            parts.append(df[['stock_code','esg_msci_score']])
        elif name == 'zd' and '环境评分' in df.columns:
            df['esg_zd_environment'] = pd.to_numeric(df['环境评分'], errors='coerce')
            parts.append(df[['stock_code','esg_zd_environment']])
    if not parts: return pd.DataFrame()
    result = parts[0]
    for p in parts[1:]: result = result.merge(p, on='stock_code', how='outer')
    log(f"  ESG: {len(result)} stocks")
    return result

def load_hsgt_data():
    """HSGT from local top10."""
    fpath = DATA_DIR / "tushare/hsgt_top10/hsgt_top10.parquet"
    if not fpath.exists(): return pd.DataFrame()
    df = pd.read_parquet(fpath)
    if not len(df): return pd.DataFrame()
    df['stock_code'] = df['ts_code'].apply(lambda x: from_ts_code(x))
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df[(df['trade_date'] >= START) & (df['trade_date'] <= END)].copy()
    rename = {'net_amount':'hsgt_daily_add_amount','buy':'hsgt_daily_buy','sell':'hsgt_daily_sell','amount':'hsgt_daily_total_amount'}
    df = df.rename(columns={k:v for k,v in rename.items() if k in df.columns})
    log(f"  HSGT top10: {len(df):,} rows, {df['stock_code'].nunique()} stocks")
    return df

def load_repurchase_data():
    fpath = DATA_DIR / "tushare/repurchase/repurchase.parquet"
    if not fpath.exists(): return pd.DataFrame()
    df = pd.read_parquet(fpath)
    if not len(df): return pd.DataFrame()
    df['stock_code'] = df['ts_code'].apply(lambda x: from_ts_code(x))
    df['trade_date'] = pd.to_datetime(df['ann_date'])
    df = df[(df['trade_date'] >= START) & (df['trade_date'] <= END)].copy()
    df = df.rename(columns={'vol':'repurchase_shares','amount':'repurchase_amount'})
    log(f"  Repurchase: {len(df):,} rows, {df['stock_code'].nunique()} stocks")
    return df

def load_keyword_data():
    """Keyword from local cached news files."""
    parts = []
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/keyword/news_*.parquet"))):
        try:
            df = pd.read_parquet(fpath)
            if not len(df): continue
            df['stock_code'] = df['stock_code'].apply(lambda x: f"sh.{x}" if str(x).startswith('6') else f"sz.{x}")
            df['pub_date'] = pd.to_datetime(df['发布时间']).dt.date
            heat = df.groupby(['stock_code','pub_date']).size().reset_index(name='keyword_daily_count')
            parts.append(heat)
        except Exception as e:
            log(f"  Keyword error: {e}")
    if not parts: return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    result = result.rename(columns={'pub_date':'trade_date'})
    result['trade_date'] = pd.to_datetime(result['trade_date'])
    result = result[(result['trade_date'] >= START) & (result['trade_date'] <= END)]
    log(f"  Keyword: {len(result):,} rows, {result['stock_code'].nunique()} stocks")
    return result

def test_akshare_lhb():
    """Test akshare LHB as alternative source."""
    try:
        import akshare as ak
        lhb = ak.stock_lhb_detail_em(start_date='20260601', end_date='20260620')
        stocks = lhb['代码'].nunique() if '代码' in lhb.columns else 0
        log(f"  akshare LHB: {len(lhb)} rows, {stocks} stocks - ✅ can supplement local data")
        return True
    except Exception as e:
        log(f"  akshare LHB: ❌ failed ({e})")
        return False

def test_akshare_hsgt():
    """Test akshare HSGT individual stock holdings."""
    try:
        import akshare as ak
        hsgt = ak.stock_hsgt_individual_em()
        log(f"  akshare HSGT individual: {len(hsgt)} rows - ✅ stock-level holdings available")
        log(f"    cols: {hsgt.columns.tolist()[:6]}")
        return True
    except Exception as e:
        log(f"  akshare HSGT: ❌ failed ({e})")
        return False

def test_akshare_keyword():
    """Test akshare hot keyword."""
    try:
        import akshare as ak
        kw = ak.stock_hot_keyword_em()
        log(f"  akshare HotKeyword: {len(kw)} concepts - ✅ concept-level heat available")
        return True
    except Exception as e:
        log(f"  akshare HotKeyword: ❌ failed ({e})")
        return False

def main():
    t_start = time.time()
    log("=" * 70)
    log("Comprehensive Factor Data Integration Test - All 11 Families")
    log(f"  Pool: {POOL}  Date: {START} ~ {END}")
    log("=" * 70)

    # ---- Step 1: Load base price data ----
    log("\n[1] Loading base price data...")
    dp = DataProvider(cache_dir=str(DATA_DIR))
    df = dp.load_price_data(POOL, START, END)
    log(f"  Base: {len(df):,} rows, {df['stock_code'].nunique()} stocks, {df['trade_date'].nunique()} dates")

    # ---- Step 2: Load core data sources ----
    log("\n[2] Loading core data sources...")

    # daily_basic
    basic_df = pd.DataFrame()
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/daily_basic/*.parquet")))[:150]:
        try:
            pdf = pd.read_parquet(fpath)
            if not len(pdf): continue
            if 'trade_date' in pdf.columns:
                pdf['trade_date'] = pd.to_datetime(pdf['trade_date'])
                pdf = pdf[(pdf['trade_date'] >= START) & (pdf['trade_date'] <= END)]
            if len(pdf): basic_df = pd.concat([basic_df, pdf], ignore_index=True)
        except: pass
    basic_cols = ['stock_code','trade_date','pe','pe_ttm','pb','total_mv','circ_mv','turnover_rate_f','volume_ratio','ps_ttm']
    have_basic = [c for c in basic_cols if c in basic_df.columns]
    if have_basic: df = df.merge(basic_df[have_basic], on=['stock_code','trade_date'], how='left')
    log(f"  daily_basic: {len(have_basic)} cols ({have_basic})")

    # moneyflow
    flow_df = pd.DataFrame()
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/moneyflow/*.parquet")))[:150]:
        try:
            pdf = pd.read_parquet(fpath)
            if not len(pdf): continue
            if 'trade_date' in pdf.columns:
                pdf['trade_date'] = pd.to_datetime(pdf['trade_date'])
                pdf = pdf[(pdf['trade_date'] >= START) & (pdf['trade_date'] <= END)]
            if len(pdf): flow_df = pd.concat([flow_df, pdf], ignore_index=True)
        except: pass
    flow_cols = ['stock_code','trade_date','buy_lg_amount','sell_lg_amount','buy_elg_vol','sell_elg_vol','net_mf_amount','net_mf_vol']
    have_flow = [c for c in flow_cols if c in flow_df.columns]
    if have_flow: df = df.merge(flow_df[have_flow], on=['stock_code','trade_date'], how='left')
    log(f"  moneyflow: {len(have_flow)} cols")

    # margin_detail
    margin_df = pd.DataFrame()
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/margin_detail/*.parquet")))[:150]:
        try:
            pdf = pd.read_parquet(fpath)
            if not len(pdf): continue
            if 'trade_date' in pdf.columns:
                pdf['trade_date'] = pd.to_datetime(pdf['trade_date'])
                pdf = pdf[(pdf['trade_date'] >= START) & (pdf['trade_date'] <= END)]
            if len(pdf): margin_df = pd.concat([margin_df, pdf], ignore_index=True)
        except: pass
    margin_cols = ['stock_code','trade_date','rzye','rzmre']
    have_margin = [c for c in margin_cols if c in margin_df.columns]
    if have_margin: df = df.merge(margin_df[have_margin], on=['stock_code','trade_date'], how='left')
    log(f"  margin_detail: {len(have_margin)} cols")

    # fina_indicator
    fina_df = pd.DataFrame()
    for fpath in sorted(glob.glob(str(DATA_DIR / "tushare/fina_indicator/*.parquet")))[:150]:
        try:
            pdf = pd.read_parquet(fpath)
            if not len(pdf): continue
            fina_df = pd.concat([fina_df, pdf], ignore_index=True)
        except: pass
    fina_cols = ['stock_code','roe','roe_waa','grossprofit_margin','eps','dt_eps','netprofit_yoy','bps','ocfps']
    have_fina = [c for c in fina_cols if c in fina_df.columns]
    if have_fina: df = df.merge(fina_df[have_fina], on=['stock_code'], how='left')
    log(f"  fina_indicator: {len(have_fina)} cols")

    # ---- Step 3: Load external data sources ----
    log("\n[3] Loading external data sources...")

    gdhs_df = load_gdhs_data()
    if len(gdhs_df) > 0:
        df = df.merge(gdhs_df, on=['stock_code','trade_date'], how='left')
        # forward-fill within stock
        df = df.sort_values(['stock_code','trade_date'])
        df['gdhs_count_current'] = df.groupby('stock_code')['gdhs_count_current'].ffill()
        df['gdhs_change_pct'] = df.groupby('stock_code')['gdhs_change_pct'].ffill()
        log("  → GDHS merged + forward-filled")

    lhb_df = load_lhb_detail_data()
    if len(lhb_df) > 0: df = df.merge(lhb_df, on=['stock_code','trade_date'], how='left')
    lhb_stat_df = load_lhb_stat_data()
    if len(lhb_stat_df) > 0: df = df.merge(lhb_stat_df[['stock_code','lhb_stat_appear','lhb_stat_total_net','lhb_stat_inst_net','lhb_stat_1m_pct']], on='stock_code', how='left')

    esg_df = load_esg_data()
    if len(esg_df) > 0: df = df.merge(esg_df, on='stock_code', how='left')

    hsgt_df = load_hsgt_data()
    if len(hsgt_df) > 0: df = df.merge(hsgt_df, on=['stock_code','trade_date'], how='left')

    repur_df = load_repurchase_data()
    if len(repur_df) > 0: df = df.merge(repur_df, on=['stock_code','trade_date'], how='left', suffixes=('','_rep'))

    kw_df = load_keyword_data()
    if len(kw_df) > 0: df = df.merge(kw_df, on=['stock_code','trade_date'], how='left')

    df = df.sort_values(['stock_code','trade_date']).reset_index(drop=True)
    # Fix merge column naming: close may be suffixed
    if 'close_x' in df.columns:
        df['close'] = df['close_x']
        df = df.drop(columns=['close_x', 'close_y'], errors='ignore')

    log(f"\n  Final merged: {len(df):,} rows x {len(df.columns)} cols")
    log(f"  All columns: {sorted(df.columns.tolist())}")

    # ---- Step 4: Factor computation ----
    log("\n[4] Computing factors for all 11 families...")
    df['ret_fwd_5d'] = df.groupby('stock_code')['close'].transform(lambda x: x.pct_change(-5).shift(-5))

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
            ('eps_factor', 'dt_eps / close.clip(lower=1)'),
        ],
        'MoneyFlow资金流': [
            ('net_mf_signal', 'buy_lg_amount - sell_lg_amount'),
            ('net_inflow_5', 'ts_mean(buy_lg_amount - sell_lg_amount, 5)'),
            ('net_mf_vol_signal', 'net_mf_vol'),
        ],
        'MarginTrade融资融券': [
            ('rzye_delta_5', 'ts_delta(rzye, 5)'),
            ('rzye_mom_20', '(ts_mean(rzye, 20) / ts_mean(rzye, 60).clip(lower=1) - 1)'),
        ],
        'LHB龙虎榜': [
            ('lhb_net_factor', 'lhb_daily_net_buy / 1e8'),
            ('lhb_buy_factor', 'lhb_daily_buy / 1e8'),
            ('lhb_stat_appear', 'lhb_stat_appear'),
            ('lhb_1m_ret', 'lhb_stat_1m_pct / 100'),
        ],
        'ESG/MSCI': [
            ('esg_hz', 'esg_hz_score / 100'),
            ('esg_msci', 'esg_msci_score / 7'),
        ],
        'HSGT沪深港通': [
            ('hsgt_net', 'hsgt_daily_add_amount / 1e8'),
            ('hsgt_ratio', 'hsgt_daily_buy / (hsgt_daily_sell.abs()).clip(lower=1)'),
        ],
        'GDHS股东户数': [
            ('gdhs_change', 'gdhs_change_pct / 100'),
            ('gdhs_count', '-gdhs_count_current'),
        ],
        'Repurchase回购': [
            ('repurchase_amt', 'repurchase_amount / 1e8'),
        ],
        'Keyword关键词': [
            ('keyword_heat', 'keyword_daily_count'),
        ],
    }

    all_results = []
    for family, factors in test_factors.items():
        ok = 0
        fail = 0
        results = []
        for name, expr in factors:
            t0 = time.time()
            try:
                vals = compute_factor_values(expr, df)
                if vals is None or vals.nunique() <= 1:
                    fail += 1; continue
                dt = time.time() - t0
                cov = vals.notna().mean() * 100
                mask = vals.notna() & df['ret_fwd_5d'].notna()
                ic = vals[mask].corr(df.loc[mask, 'ret_fwd_5d']) if mask.sum() > 30 else float('nan')
                ic_abs = abs(ic) if pd.notna(ic) else float('nan')
                results.append({'family':family,'name':name,'ic_5d':ic,'|ic|':ic_abs,'coverage':round(cov,1),'time_s':round(dt,2)})
                ok += 1
            except Exception as e:
                fail += 1
        all_results.extend(results)

        # Summary
        if results:
            ics = [r['ic_5d'] for r in results if pd.notna(r['ic_5d'])]
            mean_ic = np.mean(ics) if ics else float('nan')
            mean_abs_ic = np.mean([abs(x) for x in ics]) if ics else float('nan')
            cov = np.mean([r['coverage'] for r in results])
            log(f"  {family:18s}: {ok}/{ok+fail} OK | IC={mean_ic:+.4f} | |IC|={mean_abs_ic:.4f} | cov={cov:.0f}%")
        else:
            log(f"  {family:18s}: 0/{ok+fail} OK | COULD NOT COMPUTE")

    # ---- Overall Results ----
    log("\n" + "=" * 70)
    log("RESULTS SUMMARY")
    log("=" * 70)
    rf = pd.DataFrame(all_results)
    if len(rf) > 0:
        for fam in rf['family'].unique():
            sub = rf[rf['family'] == fam]
            ics = sub['ic_5d'].dropna()
            mean_ic = ics.mean() if len(ics) > 0 else float('nan')
            mean_abs_ic = sub['|ic|'].dropna().mean() if len(sub['|ic|'].dropna()) > 0 else float('nan')
            max_abs = ics.abs().max() if len(ics) > 0 else float('nan')
            cov = sub['coverage'].mean()
            log(f"  {fam:18s} | {len(sub)} factors | IC={mean_ic:+.4f} | |IC|={mean_abs_ic:.4f} | max|IC|={max_abs:.4f} | cov={cov:.0f}%")
        log(f"\n  Overall: {len(rf)} factors | Mean IC={rf['ic_5d'].dropna().mean():+.4f} | |IC|={rf['|ic|'].dropna().mean():.4f}")
        rf.to_csv(OUTPUT_DIR / "all_factors_test_results.csv", index=False)
        log(f"  Saved: {OUTPUT_DIR / 'all_factors_test_results.csv'}")

    # ---- Step 5: Test akshare alternatives ----
    log("\n" + "=" * 70)
    log("AKSHARE ALTERNATIVE SOURCES TEST")
    log("=" * 70)
    test_akshare_lhb()
    test_akshare_hsgt()
    test_akshare_keyword()

    log(f"\n  Total time: {time.time()-t_start:.0f}s")
    log("Done!")

if __name__ == "__main__":
    main()
