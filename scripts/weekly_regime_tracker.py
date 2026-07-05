#!/usr/bin/env python3
"""
QSearch Weekly Regime Factor Tracker v1.0
长期跟踪框架：每周监控ca_composite信号变化，以及各因子在恐慌/乐观状态下的IC表现

Usage:
    python scripts/weekly_regime_tracker.py                    # 完整运行
    python scripts/weekly_regime_tracker.py --update-only      # 仅更新信号
    python scripts/weekly_regime_tracker.py --output-dir output/regime_tracker
"""
import argparse, json, os, sys, time, warnings
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "output" / "regime_tracker"

def build_ca_composite(data_dir: Path, min_period: int = 252) -> pd.DataFrame:
    """重建 ca_composite 信号（使用完整历史计算z-score）"""
    ca = pd.read_parquet(data_dir / "cross_asset" / "cross_asset.parquet")
    vars_needed = ['if_basis_csi500', 'qvix_300', 'pcr_50etf']
    ca = ca[['trade_date'] + vars_needed].copy()
    ca = ca[ca['trade_date'] >= '2019-01-01'].copy()
    
    for col in vars_needed:
        mu = ca[col].rolling(60, min_periods=min_period).mean()
        sd = ca[col].rolling(60, min_periods=min_period).std().clip(lower=1e-8)
        ca[f'z_{col}'] = (ca[col] - mu) / sd
    
    ca['ca_composite'] = -ca['z_if_basis_csi500'] - ca['z_qvix_300'] - ca['z_pcr_50etf']
    ca = ca.dropna(subset=['ca_composite']).reset_index(drop=True)
    
    # 动态阈值：使用分位数而不是0
    neg = ca[ca['ca_composite'] < 0]['ca_composite']
    pos = ca[ca['ca_composite'] > 0]['ca_composite']
    lower_thresh = neg.quantile(0.20) if len(neg) > 20 else -0.5
    upper_thresh = pos.quantile(0.80) if len(pos) > 20 else 0.5
    
    ca['regime'] = 'neutral'
    ca.loc[ca['ca_composite'] < lower_thresh, 'regime'] = 'optimism'
    ca.loc[ca['ca_composite'] > upper_thresh, 'regime'] = 'panic'
    ca['regime_intensity'] = 0
    ca.loc[ca['regime'] == 'optimism', 'regime_intensity'] = -1
    ca.loc[ca['regime'] == 'panic', 'regime_intensity'] = 1
    # 强度乘以幅度
    ca.loc[ca['regime'] == 'panic', 'regime_intensity'] *= ca['ca_composite'].clip(upper=3) / upper_thresh
    ca.loc[ca['regime'] == 'optimism', 'regime_intensity'] *= ca['ca_composite'].clip(lower=-3).abs() / abs(lower_thresh)
    
    return ca

def compute_regime_ics(factor_df: pd.DataFrame, ca: pd.DataFrame, 
                       factor_cols: list, regime_col: str = 'regime') -> pd.DataFrame:
    """对每个因子按regime计算IC"""
    merged = factor_df.merge(ca[['trade_date', regime_col, 'ca_composite']], on='trade_date', how='inner')
    
    results = []
    for fname in factor_cols:
        row = {'factor': fname, 'n_obs': len(merged[merged[fname].notna()])}
        full_ics = []
        for regime_name in ['panic', 'optimism', 'neutral']:
            sub = merged[merged[regime_col] == regime_name].dropna(subset=[fname, 'fwd_ret_1'])
            daily_ics = []
            for dt, grp in sub.groupby('trade_date'):
                if len(grp) < 30: continue
                vals, rets = grp[fname].values, grp['fwd_ret_1'].values
                if np.std(vals) < 1e-10 or np.std(rets) < 1e-10: continue
                ic, _ = spearmanr(vals, rets)
                daily_ics.append(ic)
            ic_mean = np.mean(daily_ics) if daily_ics else np.nan
            ic_std = np.std(daily_ics) if daily_ics else np.nan
            row[f'{regime_name}_ic'] = ic_mean
            row[f'{regime_name}_ir'] = ic_mean / ic_std if ic_std > 0 else 0
            row[f'{regime_name}_days'] = len(daily_ics)
            full_ics.extend(daily_ics)
        row['full_ic'] = np.mean(full_ics) if full_ics else np.nan
        results.append(row)
    return pd.DataFrame(results).sort_values('factor')

def build_regime_report(ca: pd.DataFrame, factor_ics: pd.DataFrame, 
                        output_dir: Path, as_of_date: str = None) -> dict:
    """生成轮动状态报告"""
    latest = ca.iloc[-1]
    current_regime = latest['regime']
    current_ca = latest['ca_composite']
    
    # 最近20个交易日regime分布
    recent = ca[ca['trade_date'] >= pd.Timestamp(as_of_date) - pd.Timedelta(days=40)].tail(20)
    regime_counts = recent['regime'].value_counts()
    
    # 探测regime转折
    regime_series = ca.set_index('trade_date')['regime']
    changes = (regime_series != regime_series.shift(1)).sum()
    last_change = regime_series[regime_series != regime_series.shift(1)].index[-1] if changes > 0 else None
    
    # 连续regime天数
    current_streak = 1
    for i in range(len(ca)-2, -1, -1):
        if ca.iloc[i]['regime'] == current_regime:
            current_streak += 1
        else:
            break
    
    # Factor regime profile summary
    panic_best = factor_ics.sort_values('panic_ic', ascending=False).head(5)
    optim_best = factor_ics.sort_values('optimism_ic', ascending=False).head(5)
    
    # 找到在相反regime下反转的因子
    factor_ics['mode_switch'] = (factor_ics['panic_ic'].fillna(0) > 0) & (factor_ics['optimism_ic'].fillna(0) < 0)
    factor_ics['regime_diff'] = factor_ics['panic_ic'].fillna(0) - factor_ics['optimism_ic'].fillna(0)
    
    report = {
        'as_of': as_of_date or str(latest['trade_date'].date()),
        'current_regime': current_regime,
        'ca_composite': round(current_ca, 4),
        'regime_components': {
            'z_if_basis_csi500': round(latest.get('z_if_basis_csi500', 0), 4),
            'z_qvix_300': round(latest.get('z_qvix_300', 0), 4),
            'z_pcr_50etf': round(latest.get('z_pcr_50etf', 0), 4),
        },
        'current_streak_days': current_streak,
        'last_regime_change': str(last_change.date()) if last_change else None,
        'recent_20d_regime': regime_counts.to_dict(),
        'total_regime_changes': int(changes),
        'panic_best_factors': panic_best[['factor', 'panic_ic']].to_dict('records'),
        'optimism_best_factors': optim_best[['factor', 'optimism_ic']].to_dict('records'),
        'mode_switching_factors': factor_ics[factor_ics['mode_switch']][['factor', 'panic_ic', 'optimism_ic']].to_dict('records'),
    }
    
    # 保存报告
    report_path = output_dir / f"regime_report_{as_of_date}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # 保存因子IC跟踪表
    factor_ics.to_csv(output_dir / f"factor_ics_{as_of_date}.csv", index=False)
    
    return report

def print_report(report: dict):
    """打印报告摘要"""
    print(f"\n{'='*70}")
    print(f"  因子轮动周报 — {report['as_of']}")
    print(f"{'='*70}")
    print(f"  当前状态: {report['current_regime'].upper()}")
    print(f"  ca_composite: {report['ca_composite']:+.3f}")
    print(f"  连续天数: {report['current_streak_days']}天")
    print(f"  历史切换次数: {report['total_regime_changes']}次")
    print(f"  最近一次切换: {report['last_regime_change']}")
    print(f"\n  Regime Components:")
    for k, v in report.get('regime_components', {}).items():
        print(f"    {k}: {v:+.3f}")
    print(f"\n  最近20日Regime分布: {report.get('recent_20d_regime', {})}")
    print(f"\n  恐慌期最佳因子(Top5):")
    for f in report.get('panic_best_factors', [])[:5]:
        print(f"    {f['factor']:30s} IC={f['panic_ic']:+.4f}")
    print(f"\n  乐观期最佳因子(Top5):")
    for f in report.get('optimism_best_factors', [])[:5]:
        print(f"    {f['factor']:30s} IC={f['optimism_ic']:+.4f}")
    print(f"\n  模式切换因子(符号反转):")
    for f in report.get('mode_switching_factors', []):
        print(f"    {f['factor']:30s} panic={f['panic_ic']:+.4f} optim={f['optimism_ic']:+.4f}")

def load_factor_data(use_v11: bool = True) -> tuple:
    """加载因子数据"""
    ROOT = Path(__file__).resolve().parent.parent
    if use_v11:
        csv_path = ROOT / "output" / "daily_factors_v11_csi500.csv"
        header = pd.read_csv(csv_path, nrows=0)
        fnames = [c for c in header.columns if c not in ('trade_date', 'stock_code')]
        # 优先加载ensemble因子
        fnames.sort(key=lambda x: (0 if 'ens' in x or 'strong' in x or 'mega' in x else 1, x))
        cols = ['trade_date', 'stock_code'] + fnames[:30]  # 限30个因子避免OOM
        df = pd.read_csv(csv_path, usecols=cols, parse_dates=['trade_date'])
    else:
        # 从核心因子数据加载
        fp = ROOT / "output" / "research" / "factor_data" / "all_stocks_factors_5y.parquet"
        df = pd.read_parquet(fp)
        fnames = [c for c in df.columns if c not in ('trade_date', 'stock_code', 'universe')]
        df = df[['trade_date', 'stock_code'] + fnames[:30]]
    
    # 计算fwd_ret_1
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(ROOT / "data"))
    price = dp.load_price_data("csi500", "2021-01-01", "2026-06-18")
    price = price.sort_values(["stock_code", "trade_date"])
    price['fwd_ret_1'] = price.groupby("stock_code")['pct_change'].shift(-1)
    df = df.merge(price[['trade_date', 'stock_code', 'fwd_ret_1']], on=['trade_date', 'stock_code'], how='left')
    
    return df, [c for c in fnames if c in df.columns]

def load_v11_ensemble_ics() -> dict:
    """从已存在的V11评估数据加载ensemble IC"""
    ics = {}
    try:
        v11_analysis = pd.read_csv(ROOT / "output" / "regime_analysis" / "v11_regime_analysis.csv")
        for _, r in v11_analysis.iterrows():
            if 'ens' in r['factor'] and not pd.isna(r['full_ic']):
                ics[r['factor']] = {
                    'full_ic': r['full_ic'], 'panic_ic': r['panic_ic'], 'optimism_ic': r['optimism_ic'],
                    'regime_diff': abs(r['panic_ic'] - r['optimism_ic']) if not (pd.isna(r['panic_ic']) or pd.isna(r['optimism_ic'])) else 0,
                }
    except:
        pass
    return ics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--update-only', action='store_true', help='仅更新信号')
    parser.add_argument('--output-dir', default=str(ROOT / "output" / "regime_tracker"))
    parser.add_argument('--as-of', default=None, help='截止日期 yyyy-mm-dd')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    as_of = args.as_of or datetime.now().strftime('%Y-%m-%d')
    print(f"QSearch Weekly Regime Tracker v1.0")
    print(f"Date: {as_of}")
    
    # Phase 1: 构建/更新ca_composite信号
    print("\n[Phase 1] 构建ca_composite信号...")
    t0 = time.time()
    ca = build_ca_composite(ROOT / "data", min_period=60)
    print(f"  Period: {ca['trade_date'].min().date()} ~ {ca['trade_date'].max().date()}")
    total = len(ca)
    panic_pct = (ca['regime'] == 'panic').sum() / total * 100
    optim_pct = (ca['regime'] == 'optimism').sum() / total * 100
    neut_pct = (ca['regime'] == 'neutral').sum() / total * 100
    print(f"  Total: {total} days (panic={panic_pct:.0f}%, optim={optim_pct:.0f}%, neut={neut_pct:.0f}%)")
    
    # 保存最新信号
    ca.to_parquet(output_dir / f"ca_signal_{as_of}.parquet")
    print(f"  Time: {time.time()-t0:.1f}s")
    
    if args.update_only:
        print(f"\n[UPDATE ONLY] 最新信号已保存至 {output_dir / f'ca_signal_{as_of}.parquet'}")
        return
    
    # Phase 2: 计算因子IC在regime下的表现
    print("\n[Phase 2] 加载因子数据并计算Regime IC...")
    t1 = time.time()
    try:
        df, factor_cols = load_factor_data(use_v11=True)
        print(f"  Loaded: {len(factor_cols)} factors, {len(df):,} rows")
        
        factor_ics = compute_regime_ics(df, ca, factor_cols)
        print(f"  Computed: {len(factor_ics)} factor-regime ICs ({time.time()-t1:.1f}s)")
    except Exception as e:
        print(f"  因子数据加载失败: {e}，使用已缓存的V11评估数据")
        # 使用已有缓存
        v11_ics = load_v11_ensemble_ics()
        if v11_ics:
            factor_ics = pd.DataFrame.from_dict(v11_ics, orient='index')
        else:
            print("  WARNING: 无可用因子数据")
            return
    
    # Phase 3: 生成报告
    print("\n[Phase 3] 生成轮动状态报告...")
    report = build_regime_report(ca, factor_ics, output_dir, as_of)
    print_report(report)
    
    # Phase 4: 保存全景跟踪数据
    tracker_path = output_dir / f"regime_tracker_{as_of}.json"
    tracker_data = {
        'as_of': as_of,
        'signal': {
            'ca_composite': report['ca_composite'],
            'regime': report['current_regime'],
            'components': report['regime_components'],
        },
        'factor_count': len(factor_ics),
        'mode_switching_count': len(report['mode_switching_factors']),
    }
    with open(tracker_path, 'w') as f:
        json.dump(tracker_data, f, indent=2, default=str)
    
    print(f"\n{'='*70}")
    print(f"  Done. 报告: {output_dir}/")
    print(f"{'='*70}")

if __name__ == '__main__':
    main()
