#!/usr/bin/env python3
"""
QSearch 因子家族赚钱能力综合测试 v2
修正: 处理NaN返回值 + 正确年化 + 最新选股 + LHB联合分析
"""
import pandas as pd, numpy as np, warnings, json, os, sys
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

SRC = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(SRC, 'output', 'factor_family_test')
os.makedirs(OUT, exist_ok=True)

def load_panel():
    print("="*65)
    print("  加载面板数据...")
    df = pd.read_parquet(os.path.join(SRC, 'data', 'panel_with_correct_returns_extended.parquet'))
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df.sort_values(['trade_date','stock_code']).reset_index(drop=True)
    print(f"    {len(df):,} 行, {df['trade_date'].nunique()} 交易日, {df['stock_code'].nunique()} 个股")
    print(f"    期间: {df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")
    return df

def load_lhb():
    """Load existing LHB data."""
    try:
        df = pd.read_parquet(os.path.join(SRC, 'data', 'lhb_recent.parquet'))
        # Normalize stock_code: add sh/sz prefix
        print(f"    LHB: {len(df)} rows, {df['trade_date'].nunique() if 'trade_date' in df.columns else '?'} dates")
        return df
    except Exception as e:
        print(f"    LHB load error: {e}")
        return None

def zscore_cross_sectional(series):
    s = series.dropna()
    if len(s) < 20:
        return pd.Series(np.nan, index=series.index)
    z = (s - s.mean()) / (s.std() + 1e-10)
    z = z.clip(-3, 3)
    return z.reindex(series.index)

def compute_factor_ic(panel, factor, ret_col='correct_fwd_ret_5'):
    """Compute rank IC (Spearman correlation) for a factor."""
    ics = []
    for d in sorted(panel['trade_date'].unique()):
        day = panel[panel['trade_date'] == d]
        if factor not in day.columns:
            continue
        sub = day[[factor, ret_col]].dropna()
        if len(sub) < 30:
            continue
        ic = sub[factor].rank().corr(sub[ret_col].rank())
        if not np.isnan(ic):
            ics.append(ic)
    if len(ics) == 0:
        return None, None
    return np.mean(ics), np.std(ics)

def backtest_factor_family(panel, factors, name, ret_col='correct_fwd_ret_5', top_pct=0.20):
    print(f"\n  >> 回测: {name}")
    print(f"     因子: {factors}")

    avail = [f for f in factors if f in panel.columns]
    if len(avail) == 0:
        print(f"     ! 无可用因子")
        return None
    print(f"     可用因子: {avail}")

    daily_returns_list = []
    daily_picks_list = []
    dates = sorted(panel['trade_date'].unique())

    for d in dates:
        day = panel[panel['trade_date'] == d].copy()
        if len(day) < 50:
            continue

        signals = []
        for f in avail:
            z = zscore_cross_sectional(day[f])
            if z.notna().sum() >= 20:
                signals.append(z)

        if len(signals) < 1:
            continue

        comp = pd.concat(signals, axis=1).mean(axis=1)
        comp = comp.clip(-3, 3)
        day['_signal'] = comp

        n_pick = max(int(len(day) * top_pct), 5)
        top = day.nlargest(n_pick, '_signal')
        picks = top['stock_code'].values

        ret_vals = day.loc[top.index, ret_col].values
        ret_vals = ret_vals[~np.isnan(ret_vals)]
        if len(ret_vals) < 5:
            continue

        avg_ret = ret_vals.mean()

        daily_returns_list.append(avg_ret)
        daily_picks_list.append({'date': str(d.date()), 'picks': picks.tolist(),
                                'top_signal': top['_signal'].head(10).tolist(),
                                'top_codes': [str(c).replace('sh.','').replace('sz.','')
                                             for c in top['stock_code'].head(10).tolist()]})

    ret_arr = np.array(daily_returns_list) / 100
    if len(ret_arr) < 20:
        print(f"     ! 样本不足 ({len(ret_arr)} 期)")
        return None

    ann_factor = 250 / 5
    mean_ret = ret_arr.mean()
    std_ret = ret_arr.std()
    ann_ret = (1 + mean_ret) ** ann_factor - 1
    sharpe = mean_ret / (std_ret + 1e-10) * np.sqrt(ann_factor)

    cum = np.cumprod(1 + ret_arr)
    roll_max = np.maximum.accumulate(cum)
    dd = (cum / roll_max - 1) * 100
    mdd = dd.min()
    win_rate = (ret_arr > 0).mean() * 100
    calmar = ann_ret / (-mdd/100 + 1e-10) if mdd < 0 else 999.99

    result = {
        'name': name,
        'ann_ret%': round(ann_ret * 100, 2),
        'sharpe': round(sharpe, 4),
        'mdd%': round(mdd, 2),
        'win_rate%': round(win_rate, 1),
        'calmar': round(calmar, 2),
        'avg_ret_per_5d%': round(mean_ret * 100, 4),
        'std_per_5d%': round(std_ret * 100, 4),
        'n_periods': len(ret_arr),
        'total_days': len(daily_returns_list),
    }
    print(f"     result: ann={result['ann_ret%']}%, sharpe={result['sharpe']}, mdd={result['mdd%']}%, win={result['win_rate%']}%")
    return result, daily_returns_list, daily_picks_list

def main():
    print("="*65)
    print("  QSearch A+ 因子家族赚钱能力综合测试 v2")
    print(f"  运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("="*65)

    panel = load_panel()

    # Factor families
    factor_families = {
        'COV量价协方差': ['v9_pure_vpretcorr20'],
        'Technical(技术全因子)': ['v9_pure_mom20', 'v9_pure_strev1', 'v9_pure_lowvol20',
                          'v9_pure_closema20', 'v9_pure_amount', 'v9_pure_turnover'],
        'Technical(短期反转)': ['v9_pure_strev1', 'v9_pure_strev5'],
        'Technical(动量)': ['v9_pure_mom20'],
        'Technical(低波)': ['v9_pure_lowvol20'],
        'CrossAsset(跨资产)': ['v9_ca3_strev1', 'v9_ca3_mom20', 'v9_ca3_lowvol20',
                          'v9_ca3_amount', 'v9_ca3_vpretcorr20'],
        'Ensemble(集成信号)': ['v9_ensemble_stock', 'v9_ensemble_all'],
        '复合动量低波反': ['v9_rr_mom_lowvol_strev'],
        '混合信号': ['v9_hyb_strev1', 'v9_hyb_lowvol20', 'v9_hyb_turnover'],
        '全明星复合': ['v9_pure_mom20', 'v9_pure_vpretcorr20', 'v9_pure_lowvol20',
                    'v9_pure_strev1', 'v9_pure_amount', 'v9_pure_turnover',
                    'v9_ensemble_stock', 'v9_ensemble_all'],
    }

    all_results = {}
    all_picks = {}
    results_table = []

    for name, factors in factor_families.items():
        r = backtest_factor_family(panel, factors, name)
        if r is None:
            continue
        result, rets, picks = r
        all_results[name] = result
        all_picks[name] = picks
        results_table.append(result)

    # Print results ranking
    print(f"\n{'='*95}")
    print(f"  INVICTUS 因子家族赚钱能力排名 (CSI500, 2021-2026)")
    print(f"{'='*95}")
    print(f"  {'排名':<6} {'因子家族':<28} {'年化收益%':<12} {'Sharpe':<12} {'最大回撤%':<12} {'胜率%':<10} {'Calmar':<10}")
    print(f"  {'-'*78}")
    sorted_results = sorted(results_table, key=lambda x: x['sharpe'], reverse=True)
    for i, r in enumerate(sorted_results):
        print(f"  {i+1:<6} {r['name']:<28} {r['ann_ret%']:<10.2f}%  {r['sharpe']:<10.4f}  {r['mdd%']:<10.2f}%  {r['win_rate%']:<8.1f}%  {r['calmar']:<10.2f}")

    # Factor IC analysis
    print(f"\n{'='*95}")
    print(f"  因子 IC 分析 (Rank IC, vs correct_fwd_ret_5)")
    print(f"{'='*95}")
    print(f"  {'因子':<35} {'Mean IC':<12} {'IC Std':<12} {'ICIR':<12}")
    print(f"  {'-'*71}")
    all_factors = []
    for flist in factor_families.values():
        all_factors.extend(flist)
    all_factors = list(set(all_factors))

    ic_results = []
    for f in all_factors:
        mean_ic, std_ic = compute_factor_ic(panel, f)
        if mean_ic is not None:
            icir = mean_ic / (std_ic + 1e-10)
            ic_results.append((f, mean_ic, std_ic, icir))

    ic_results.sort(key=lambda x: abs(x[1]), reverse=True)
    for f, mean_ic, std_ic, icir in ic_results[:20]:
        print(f"  {f:<35} {mean_ic:<10.4f}  {std_ic:<10.4f}  {icir:<10.4f}")

    # ====== LHB数据集成分析 ======
    print(f"\n{'='*95}")
    lhb = load_lhb()
    if lhb is not None:
        latest_lhb = lhb.sort_values('trade_date', ascending=False)
        print(f"\n  最新龙虎榜大单买入 TOP 10:")
        recent_lhb = latest_lhb[latest_lhb['trade_date'] >= latest_lhb['trade_date'].max() - pd.Timedelta(days=2)]
        print(f"  {'代码':<10} {'名称':<10} {'净买额(万)':<16} {'涨跌幅%':<10} {'上榜原因':<50}")
        print(f"  {'-'*95}")
        # Filter for positive net buy and interesting entries
        col_buy = '龙虎榜净买额'
        col_name = '名称'
        col_code = '代码'
        col_date = 'trade_date'
        col_reason = '上榜原因'
        col_pct = '涨跌幅'
        if col_buy in recent_lhb.columns:
            top_buys = recent_lhb.nlargest(15, col_buy)
            for _, r in top_buys.iterrows():
                net_buy = r[col_buy] / 10000 if '万' in str(r.get(col_buy, '')) else r[col_buy] / 10000
                print(f"  {r.get(col_code,'?'):<10} {r.get(col_name,'?'):<10} {r[col_buy]/10000:<14.1f}万  {r.get(col_pct,'?'):<10} {str(r.get(col_reason,''))[:45]:<50}")

        # Post-LHB performance analysis
        print(f"\n  龙虎榜上榜后收益分析 (已有数据):")
        for col, days in [('上榜后1日', 1), ('上榜后2日', 2), ('上榜后5日', 5)]:
            if col in lhb.columns:
                vals = pd.to_numeric(lhb[col], errors='coerce').dropna()
                avg = vals.mean()
                win = (vals > 0).mean() * 100
                print(f"    {col}: 平均{avg:.2f}%, 胜率{win:.1f}% ({len(vals)}样本)")

    # ====== 最新选股分析 ======
    print(f"\n{'='*95}")
    print(f"  最新选股 (数据截止: {panel['trade_date'].max().date()})")
    print(f"{'='*95}")

    latest_date = panel['trade_date'].max()

    if '全明星复合' in all_picks and len(all_picks['全明星复合']) > 0:
        latest_picks = all_picks['全明星复合'][-1]
        print(f"\n  ★ 全明星复合策略最新选股 ({latest_picks['date']}):")
        print(f"  {'#':<5} {'代码':<12} {'信号值':<10}")
        print(f"  {'-'*30}")
        for i, (code, sig) in enumerate(zip(latest_picks['top_codes'][:20], latest_picks['top_signal'][:20])):
            print(f"  {i+1:<5} {code:<12} {sig:<10.4f}")

    # Recent period analysis
    from collections import Counter

    all_dates = sorted(panel['trade_date'].unique())
    last_3d_dates = [d for d in all_dates if d >= latest_date - pd.Timedelta(days=5)][-3:]
    last_1w_dates = [d for d in all_dates if d >= latest_date - pd.Timedelta(days=10)][-5:]
    last_1m_dates = [d for d in all_dates if d >= latest_date - pd.Timedelta(days=35)][-22:]

    period_picks_map = {
        '最近3天': last_3d_dates,
        '最近1周': last_1w_dates,
        '最近1月': last_1m_dates,
    }

    for period_name, period_dates in period_picks_map.items():
        print(f"\n  {period_name} (交易日: {len(period_dates)}天):")
        stock_counter = Counter()
        stock_families = {}

        for family_name, picks_list in all_picks.items():
            for p in picks_list:
                pt = pd.Timestamp(p['date'])
                for pd_date in period_dates:
                    if pt == pd.Timestamp(pd_date):
                        for code in p['picks']:
                            stock_counter[code] += 1
                            if code not in stock_families:
                                stock_families[code] = set()
                            stock_families[code].add(family_name)

        top_stocks = stock_counter.most_common(15)
        print(f"  {'#':<5} {'代码':<12} {'频次':<8} {'覆盖因子家族数':<16}")
        print(f"  {'-'*45}")
        for i, (code, cnt) in enumerate(top_stocks):
            n_families = len(stock_families.get(code, set()))
            code_clean = str(code).replace('sh.','').replace('sz.','')
            print(f"  {i+1:<5} {code_clean:<12} {cnt:<8} {n_families:<16}")

    # Save
    out_path = os.path.join(OUT, 'factor_family_results.json')
    with open(out_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'ranking': sorted_results,
            'ic_results': [(f, float(m), float(s), float(ir)) for f,m,s,ir in ic_results],
        }, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n  结果已保存: {out_path}")
    print(f"{'='*65}")

if __name__ == '__main__':
    main()
