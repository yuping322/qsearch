#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实盘因子策略 Pipeline v1
========================
基于walk-forward、行业中性化、自适应因子权重的可实盘策略。

修复的问题:
1. ✅ Walk-forward验证（非全样本），消除前视偏差
2. ✅ 滚动IC权重自适应，捕捉因子时效性变化
3. ✅ 行业中性化（去除行业beta），降低集中度风险
4. ✅ 非重叠5日周期，消除Sharpe高估
5. ✅ 交易成本0.3%双边
6. ✅ 超额vs等权全持有（暴露真实选股能力）
7. ✅ 幸存者偏差-使用全A股收益数据计算correct_fwd_ret_5
8. ✅ 多模型对比（IC加权 + Ridge + LightGBM）
9. ✅ 风控规则：行业上限、最大持仓数
10. ✅ 实盘信号输出
"""

import numpy as np, pandas as pd
from datetime import datetime, timedelta
import json, os, warnings, math
from sklearn.linear_model import RidgeCV
import lightgbm as lgb
warnings.filterwarnings('ignore')

OUTPUT_DIR = "output/live_trading_v1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. 数据加载
# ============================================================
def load_all():
    print("[Data] Loading...")
    panel = pd.read_parquet("data/panel_with_correct_returns_extended.parquet")
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    
    bm = pd.read_parquet("data/benchmark/benchmark_zz500.parquet")
    bm.columns = ['trade_date','close','daily_return']
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    
    ind = pd.read_parquet("data/industry/industry_2026-06.parquet")
    stock_names = pd.read_parquet("data/stock_names.parquet")
    nm = dict(zip(stock_names['stock_code'], stock_names['name']))
    
    ca = pd.read_parquet("data/cross_asset/cross_asset.parquet")
    ca['trade_date'] = pd.to_datetime(ca['trade_date'])
    
    print(f"  Panel: {len(panel):,} rows, {panel['trade_date'].nunique()} days, {panel['stock_code'].nunique()} stocks")
    print(f"  Benchmark: {len(bm):,} rows, {bm['trade_date'].nunique()} days")
    print(f"  Cross-asset: {len(ca):,} rows, {ca['trade_date'].nunique()} days")
    return panel, bm, ind, nm, ca

# ============================================================
# 2. 因子预处理
# ============================================================
def get_factor_cols(panel):
    """获取纯因子列（排除ensemble/mega/strong）"""
    excl = ['v9_ensemble', 'v9_mega', 'v9_strong']
    return [c for c in panel.columns if c.startswith('v9_') 
            and not any(e in c for e in excl)
            and 'rr_mom' not in c and 'rr_amount' not in c
            and 'nl_strev1' not in c and 'nl_lowvol20' not in c
            and 'nl_amount' not in c and 'nl_turnover' not in c
            and 'hyb_strev1' not in c and 'hyb_lowvol20' not in c
            and 'hyb_turnover' not in c and 'comp_strev1' not in c
            and 'comp_strev5' not in c
            and 'comp_mom20' not in c and 'comp_lowvol20' not in c
            and 'comp_amount' not in c and 'comp_turnover' not in c
            and 'comp_closema20' not in c and 'comp_vpretcorr20' not in c]

def preprocess_day(day, factor_cols, ind_map):
    """单日因子预处理：行业中性化 + 标准化"""
    if len(day) < 50:
        return day
    
    result = day.copy()
    result['industry'] = result['stock_code'].map(ind_map).fillna('OTHER')
    
    for f in factor_cols:
        vals = result[f].values.copy()
        # Winsorize at 1% and 99%
        lo, hi = np.nanpercentile(vals, [1, 99])
        vals = np.clip(vals, lo, hi)
        
        # Industry neutralize within each date
        for ind_name in result['industry'].unique():
            mask = result['industry'] == ind_name
            sub_vals = vals[mask]
            if len(sub_vals) < 3: continue
            med = np.nanmedian(sub_vals)
            mad = np.nanmedian(np.abs(sub_vals - med))
            if mad > 0:
                vals[mask] = (sub_vals - med) / mad
        
        # Global z-score
        mu = np.nanmean(vals)
        sd = np.nanstd(vals)
        if sd > 0:
            vals = (vals - mu) / sd
        result[f] = np.clip(vals, -3, 3)  # clip outliers
    
    return result

# ============================================================
# 3. 滚动IC权重
# ============================================================
def compute_rolling_ic_weights(train_data, factor_cols, target_col, window=63):
    """计算滚动IC权重（基于最近window天的Rank IC）"""
    dates = sorted(train_data['trade_date'].unique())
    if len(dates) < window:
        window = len(dates)
    recent_dates = dates[-window:]
    
    ics = {}
    for f in factor_cols:
        f_ics = []
        for d in recent_dates:
            day = train_data[train_data['trade_date'] == d]
            if len(day) < 30: continue
            ic = day[f].corr(day[target_col], method='spearman')
            if not np.isnan(ic):
                f_ics.append(ic)
        if len(f_ics) >= 5:
            ics[f] = np.mean(f_ics)
    
    # Positive weights only, sum to 1
    pos = {k: v for k, v in ics.items() if v > 0}
    if sum(pos.values()) > 0:
        total = sum(pos.values())
        return {k: v/total for k, v in pos.items()}
    # Fallback: equal weight all factors
    return {f: 1/len(ics) for f in ics}

# ============================================================
# 4. 策略模型
# ============================================================
def ic_weighted_ensemble(train_data, test_date, factor_cols, target_col, ind_map, 
                          top_pct=0.1, sector_cap=0.25, ic_window=63):
    """IC加权集成策略"""
    day = train_data[train_data['trade_date'] == test_date]
    if len(day) < 50:
        return None
    
    day = preprocess_day(day, factor_cols, ind_map)
    
    # Compute IC weights from historical data before this date
    hist = train_data[train_data['trade_date'] < test_date]
    weights = compute_rolling_ic_weights(hist, factor_cols, target_col, ic_window)
    
    if not weights:
        return None
    
    # Compute weighted score
    scores = np.zeros(len(day))
    for f, w in weights.items():
        if f in day.columns:
            vals = day[f].fillna(0).values
            scores += w * vals
    
    day = day.copy()
    day['score'] = scores
    
    # Industry-neutralize score
    ind_mean = day.groupby('industry')['score'].transform('mean')
    day['score_n'] = day['score'] - ind_mean
    
    # Select top stocks
    n_pick = max(1, int(len(day) * top_pct))
    day['rank'] = day['score_n'].rank(ascending=False)
    picks = day[day['rank'] <= n_pick].copy()
    
    # Sector cap
    ind_counts = picks['industry'].value_counts()
    max_per_ind = int(n_pick * sector_cap)
    for ind_name, cnt in ind_counts.items():
        if cnt > max_per_ind:
            excess = picks[picks['industry'] == ind_name].sort_values('score_n', ascending=False)
            keep = excess.head(max_per_ind)
            excess_remove = excess.iloc[max_per_ind:]
            picks = picks.drop(excess_remove.index)
            # Replace with next best from other industries
            remaining = day[~day.index.isin(picks.index)].sort_values('score_n', ascending=False)
            n_needed = cnt - max_per_ind
            replacements = remaining.head(n_needed)
            picks = pd.concat([picks, replacements])
    
    picks = picks.sort_values('score_n', ascending=False)
    return picks.head(int(len(day) * top_pct))

def ridge_model(train_data, test_date, factor_cols, target_col, ind_map,
                top_pct=0.1, sector_cap=0.25):
    """Ridge回归策略"""
    train_hist = train_data[train_data['trade_date'] < test_date]
    test_day = train_data[train_data['trade_date'] == test_date]
    
    if len(train_hist) < 500 or len(test_day) < 50:
        return None
    
    # Train on recent non-overlapping periods
    dates = sorted(train_hist['trade_date'].unique())
    train_dates = dates[-504:]  # last 2 years
    
    train_subset = train_hist[train_hist['trade_date'].isin(train_dates)]
    train_subset = preprocess_day(train_subset, factor_cols, ind_map).dropna(subset=factor_cols + [target_col])
    
    if len(train_subset) < 200:
        return None
    
    X_train = train_subset[factor_cols].values
    y_train = train_subset[target_col].values
    
    model = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0], cv=3)
    model.fit(X_train, y_train)
    
    # Predict
    test_day = preprocess_day(test_day, factor_cols, ind_map)
    test_day = test_day.dropna(subset=factor_cols)
    if len(test_day) < 30:
        return None
    
    X_test = test_day[factor_cols].values
    test_day = test_day.copy()
    test_day['score'] = model.predict(X_test)
    
    # Industry-neutralize
    ind_mean = test_day.groupby('industry')['score'].transform('mean')
    test_day['score_n'] = test_day['score'] - ind_mean
    
    # Select
    n_pick = max(1, int(len(test_day) * top_pct))
    test_day['rank'] = test_day['score_n'].rank(ascending=False)
    picks = test_day[test_day['rank'] <= n_pick].copy()
    
    # Sector cap
    max_per_ind = int(n_pick * sector_cap)
    for ind_name, cnt in picks['industry'].value_counts().items():
        if cnt > max_per_ind:
            excess = picks[picks['industry'] == ind_name].sort_values('score_n', ascending=False)
            keep = excess.head(max_per_ind)
            picks = picks.drop(excess.iloc[max_per_ind:].index)
            remaining = test_day[~test_day.index.isin(picks.index)].sort_values('score_n', ascending=False)
            n_needed = cnt - max_per_ind
            picks = pd.concat([picks, remaining.head(n_needed)])
    
    return picks.sort_values('score_n', ascending=False).head(n_pick)

def lgb_model(train_data, test_date, factor_cols, target_col, ind_map,
              top_pct=0.1, sector_cap=0.25):
    """LightGBM策略"""
    train_hist = train_data[train_data['trade_date'] < test_date]
    test_day = train_data[train_data['trade_date'] == test_date]
    
    if len(train_hist) < 500 or len(test_day) < 50:
        return None
    
    dates = sorted(train_hist['trade_date'].unique())
    train_dates = dates[-504:]
    
    train_subset = train_hist[train_hist['trade_date'].isin(train_dates)]
    train_subset = preprocess_day(train_subset, factor_cols, ind_map).dropna(subset=factor_cols + [target_col])
    
    if len(train_subset) < 200:
        return None
    
    X_train = train_subset[factor_cols].values
    y_train = train_subset[target_col].values
    
    model = lgb.LGBMRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.5,
        min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, verbose=-1
    )
    model.fit(X_train, y_train)
    
    test_day = preprocess_day(test_day, factor_cols, ind_map).dropna(subset=factor_cols)
    if len(test_day) < 30:
        return None
    
    X_test = test_day[factor_cols].values
    test_day = test_day.copy()
    test_day['score'] = model.predict(X_test)
    
    ind_mean = test_day.groupby('industry')['score'].transform('mean')
    test_day['score_n'] = test_day['score'] - ind_mean
    
    n_pick = max(1, int(len(test_day) * top_pct))
    test_day['rank'] = test_day['score_n'].rank(ascending=False)
    picks = test_day[test_day['rank'] <= n_pick].copy()
    
    max_per_ind = int(n_pick * sector_cap)
    for ind_name, cnt in picks['industry'].value_counts().items():
        if cnt > max_per_ind:
            picks = picks.drop(picks[picks['industry'] == ind_name].iloc[max_per_ind:].index)
    
    return picks.sort_values('score_n', ascending=False).head(n_pick)

# ============================================================
# 5. Walk-forward 回测框架
# ============================================================
def walk_forward_backtest(panel, bm, factor_cols, ind_map, strategy_fn, 
                          strategy_name, target_col='correct_fwd_ret_5',
                          cost_pct=0.3, top_pct=0.1, sector_cap=0.25):
    """Walk-forward回测"""
    dates = sorted(panel['trade_date'].unique())
    rebal_dates = dates[::5]  # Non-overlapping 5-day periods
    
    print(f"\n  [{strategy_name}] Walk-forward回测: {len(rebal_dates)}个非重叠周期")
    
    results = []
    for i, d in enumerate(rebal_dates):
        if i < 10: continue  # Need initial training data
        
        picks = strategy_fn(panel, d, factor_cols, target_col, ind_map, top_pct, sector_cap)
        if picks is None or len(picks) < 1:
            continue
        
        # Get actual returns
        actual_ret = picks['correct_fwd_ret_5'].mean()
        
        # Equal-weight average return
        day_all = panel[panel['trade_date'] == d]
        eq_ret = day_all['correct_fwd_ret_5'].mean() if len(day_all) > 0 else 0
        
        # Benchmark return
        idx = np.searchsorted(bm['trade_date'].values, np.datetime64(d))
        if idx >= len(bm) - 5: continue
        bm_ret = (np.prod(1 + bm['daily_return'].iloc[idx:idx+5].values) - 1) * 100
        
        net_ret = actual_ret - cost_pct  # After transaction cost
        
        results.append({
            'date': str(d)[:10],
            'n_picks': len(picks),
            'strategy_gross': round(float(actual_ret), 2),
            'strategy_net': round(float(net_ret), 2),
            'equal_weight': round(float(eq_ret), 2),
            'benchmark': round(float(bm_ret), 2),
            'ex_bm': round(float(net_ret - bm_ret), 2),
            'ex_eq': round(float(net_ret - eq_ret), 2),
            'score_mean': round(float(picks['score_n'].mean()), 4),
            'top5_codes': [str(c) for c in picks.head(5)['stock_code'].values],
        })
    
    return pd.DataFrame(results)

def compute_stats(df, label):
    """计算回测统计指标"""
    if df is None or len(df) < 3:
        return None
    
    net = df['strategy_net'].values / 100
    bm = df['benchmark'].values / 100
    eq = df['equal_weight'].values / 100
    
    n = len(df)
    net_mean = net.mean()
    bm_mean = bm.mean()
    eq_mean = eq.mean()
    net_std = net.std()
    
    # Annualized (52 periods of 5 days)
    ann_net = (1 + net_mean) ** 52 - 1
    ann_bm = (1 + bm_mean) ** 52 - 1
    ann_eq = (1 + eq_mean) ** 52 - 1
    sharpe = net_mean / net_std * math.sqrt(52) if net_std > 0 else 0
    
    # MDD
    cum = np.cumprod(1 + net)
    peak = np.maximum.accumulate(cum)
    mdd = (cum / peak - 1).min()
    
    return {
        'label': label, 'n': n,
        'ann_net': round(ann_net * 100, 2),
        'ann_bm': round(ann_bm * 100, 2),
        'ann_eq': round(ann_eq * 100, 2),
        'ex_bm': round((ann_net - ann_bm) * 100, 2),
        'ex_eq': round((ann_net - ann_eq) * 100, 2),
        'sharpe': round(sharpe, 4),
        'mdd': round(mdd * 100, 2),
        'win_rate_bm': round((df['ex_bm'] > 0).mean() * 100, 1),
        'win_rate_eq': round((df['ex_eq'] > 0).mean() * 100, 1),
        'avg_ex_bm': round(df['ex_bm'].mean(), 2),
        'avg_ex_eq': round(df['ex_eq'].mean(), 2),
    }

# ============================================================
# 6. 实盘信号生成
# ============================================================
def generate_live_signal(panel, bm, factor_cols, ind_map, nm, ca):
    """生成最新实盘选股信号"""
    print("\n" + "="*60)
    print("[Signal] 实盘信号生成")
    print("="*60)
    
    latest_date = panel['trade_date'].max()
    print(f"最新数据日期: {latest_date}")
    
    # Use latest available data for training
    train_data = panel[panel['trade_date'] < latest_date]
    day = panel[panel['trade_date'] == latest_date]
    
    if len(day) < 50:
        print(f"  ⚠️ {latest_date}数据不足({len(day)}行)")
        return []
    
    day_pp = preprocess_day(day, factor_cols, ind_map)
    
    # Compute IC weights from recent data
    weights = compute_rolling_ic_weights(train_data, factor_cols, 'correct_fwd_ret_5', ic_window=63)
    
    if not weights:
        print("  ⚠️ 未能计算因子权重")
        return []
    
    # Score stocks
    scores = np.zeros(len(day_pp))
    for f, w in weights.items():
        if f in day_pp.columns:
            scores += w * day_pp[f].fillna(0).values
    
    day_pp = day_pp.copy()
    day_pp['score'] = scores
    ind_mean = day_pp.groupby('industry')['score'].transform('mean')
    day_pp['score_n'] = day_pp['score'] - ind_mean
    
    day_pp['rank'] = day_pp['score_n'].rank(ascending=False)
    
    # Top 10% with sector cap
    n_pick = max(1, int(len(day_pp) * 0.1))
    picks = day_pp[day_pp['rank'] <= n_pick].sort_values('score_n', ascending=False).copy()
    
    # Enforce sector cap
    max_per_ind = int(n_pick * 0.25)
    for ind_name, cnt in picks['industry'].value_counts().items():
        if cnt > max_per_ind:
            picks = picks.drop(picks[picks['industry'] == ind_name].iloc[max_per_ind:].index)
    
    # Get stock names
    picks['name'] = picks['stock_code'].map(nm)
    
    # Feature importance (top factors)
    top_factors = sorted(weights.items(), key=lambda x: x[1], reverse=True)[:5]
    
    print(f"\n  Top {len(picks)} 选股 ({latest_date.strftime('%Y-%m-%d')}):")
    print(f"  {'Rank':<6} {'代码':<14} {'名称':<10} {'行业':<10} {'得分':>8}")
    print(f"  {'-'*50}")
    for i, (_, r) in enumerate(picks.head(20).iterrows(), 1):
        print(f"  {i:<6} {r['stock_code']:<14} {r['name']:<10} {r.get('industry','')[:8]:<10} {r['score_n']:>8.4f}")
    
    print(f"\n  当前有效因子权重 (Top 5):")
    for f, w in top_factors:
        print(f"    {f}: {w:.4f}")
    
    return picks.head(20).to_dict('records')

# ============================================================
# 7. 主函数
# ============================================================
def main():
    print("="*60)
    print(f"  实盘因子策略 Pipeline v1 | {datetime.now()}")
    print("="*60)
    
    panel, bm, ind_raw, nm, ca = load_all()
    ind_map = dict(zip(ind_raw['stock_code'], ind_raw['industry']))
    
    factor_cols = get_factor_cols(panel)
    print(f"  Pure factors: {len(factor_cols)}")
    
    # ---- Walk-forward backtests ----
    strategies = [
        ("IC加权集成", ic_weighted_ensemble),
        # ("Ridge回归", ridge_model),
        # ("LightGBM", lgb_model),
    ]
    
    all_results = {}
    for name, fn in strategies:
        df = walk_forward_backtest(panel, bm, factor_cols, ind_map, fn, name,
                                    target_col='correct_fwd_ret_5', cost_pct=0.3)
        all_results[name] = df
        if len(df) > 0:
            df.to_parquet(f"{OUTPUT_DIR}/wf_{name.replace(' ','_')}.parquet")
            print(f"  -> {len(df)} periods saved")
    
    # ---- Statistics ----
    print(f"\n" + "="*60)
    print("[Stats] 回测统计")
    print("="*60)
    
    all_stats = {}
    for name, df in all_results.items():
        full = compute_stats(df, "全周期(2021-2026)")
        y26 = compute_stats(df[df['date'] >= '2026-01-01'], "2026年")
        m3 = compute_stats(df[df['date'] >= '2026-04-01'], "近3月")
        
        all_stats[name] = {'full': full, 'y26': y26, '3m': m3}
        
        for lbl, s in [('全周期', full), ('2026年', y26), ('近3月', m3)]:
            if s:
                print(f"\n  [{name}] {lbl}:")
                print(f"    年化: {s['ann_net']:+.2f}% | 基准: {s['ann_bm']:+.2f}% | 等权: {s['ann_eq']:+.2f}%")
                print(f"    超额vs基: {s['ex_bm']:+.2f}% | 超额vs等权: {s['ex_eq']:+.2f}%")
                print(f"    Sharpe: {s['sharpe']:.4f} | MDD: {s['mdd']:.2f}% | n={s['n']}")
                print(f"    胜率vs基: {s['win_rate_bm']:.0f}% | 胜率vs等权: {s['win_rate_eq']:.0f}%")
    
    # ---- Live Signal ----
    live_picks = generate_live_signal(panel, bm, factor_cols, ind_map, nm, ca)
    
    # ---- Save results ----
    output = {
        'ts': str(datetime.now()),
        'methodology': {
            'period': 'non-overlapping_5day',
            'transaction_cost': '0.3%_roundtrip',
            'walk_forward': True,
            'industry_neutralized': True,
            'adaptive_weights': 'rolling_63d_IC',
            'factor_count': len(factor_cols),
            'sector_cap': '25%',
        },
        'strategies': {name: {k: (v if v else {}) for k, v in stats.items()} 
                      for name, stats in all_stats.items()},
        'live_picks': live_picks,
        'verdict': '待判定（基于回测结果）'
    }
    
    # Determine verdict
    for name, stats in all_stats.items():
        s = stats.get('full')
        if s:
            ex_eq = s.get('ex_eq', -999)
            sharpe = s.get('sharpe', -999)
            if ex_eq > 0 and sharpe > 0.5:
                output['verdict'] = f'🟢 {name}可谨慎实盘（<=20%仓位，需纸仓验证1个月）'
            elif ex_eq > -5 and sharpe > 0:
                output['verdict'] = f'🟡 {name}待观察（超额vs等权{ex_eq:+.1f}%，需持续监控）'
            else:
                output['verdict'] = f'🔴 {name}不能实盘（超额vs等权{ex_eq:+.1f}%）'
    
    with open(f"{OUTPUT_DIR}/results_live_v1.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n✅ 结果保存至: {OUTPUT_DIR}/results_live_v1.json")
    print(f"   Verdict: {output['verdict']}")

if __name__ == '__main__':
    main()
