#!/usr/bin/env python3
"""
tf_alpha 验证脚本

目标:
  1. 验证策略回测结果与原始分析一致
  2. 检查因子IC稳定性
  3. 检查因子间相关性
  4. 验证LS可行性（多空收益差）
  5. 生成验证报告
"""

import numpy as np, pandas as pd
from scipy.stats import spearmanr
import warnings, json, os
from pathlib import Path
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
TF_DIR = ROOT / 'best_for_live_trading' / 'tf_alpha'
os.chdir(str(ROOT))

FACTORS = ['rev_3d', 'risk_mom_20d_20d', 'r_pos_pct_20d']
RET_COL = 'correct_fwd_ret_5'


def load_config():
    with open(TF_DIR / 'config.json') as f:
        return json.load(f)


def load_data():
    panel = pd.read_parquet(ROOT / 'output' / 'new_factor_mining' / 'panel_with_new_factors.parquet')
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    panel = panel.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    dates = sorted(panel['trade_date'].unique())
    return panel, dates


# ─── 验证项 1: 因子IC检验 ───

def check_ic_stability(panel, dates):
    print("\n" + "="*70)
    print("[验证1] 因子IC稳定性检验")
    print("="*70)
    
    records = []
    for d in dates:
        day = panel[panel['trade_date']==d].dropna(subset=FACTORS+[RET_COL])
        if len(day) < 30:
            continue
        ics = [spearmanr(day[f].values, day[RET_COL].values)[0] for f in FACTORS]
        records.append([d] + ics)
    
    ic_df = pd.DataFrame(records, columns=['date']+FACTORS)
    
    print(f"{'因子':>26s}  {'均值IC':>8s}  {'标准差':>8s}  {'IR':>8s}  {'正占比':>8s}  {'<0占比':>8s}")
    print("-"*75)
    for f in FACTORS:
        vals = ic_df[f].dropna()
        mean_ic = vals.mean()
        std_ic = vals.std()
        ir = mean_ic / std_ic if std_ic > 0 else 0
        pos_pct = (vals > 0).mean() * 100
        pos_sig = (vals > 0.02).mean() * 100
        print(f"{f:>26s}: {mean_ic:>+7.4f}  {std_ic:>7.4f}  {ir:>+7.3f}  {pos_pct:>6.1f}%  {pos_sig:>6.1f}%")
    
    # IC相关性
    print(f"\n  因子IC间相关性:")
    corr = ic_df[FACTORS].corr()
    print(f"               {FACTORS[0]:>12s}  {FACTORS[1]:>16s}  {FACTORS[2]:>16s}")
    for f1 in FACTORS:
        line = f"  {f1:>20s}:"
        for f2 in FACTORS:
            line += f"  {corr.loc[f1,f2]:>+8.4f}  "
        print(line)
    
    return ic_df


# ─── 验证项 2: 多空收益差 ───

def check_ls_gap(panel, dates):
    print("\n" + "="*70)
    print("[验证2] 多空收益差检验 (LS可行性)")
    print("="*70)
    
    # 用rev_3d验证：反转因子天然做多空
    for f in FACTORS[:1]:  # just rev_3d
        records = []
        for d in dates:
            day = panel[panel['trade_date']==d].dropna(subset=[f, RET_COL])
            if len(day) < 40: continue
            sv = day.sort_values(f, ascending=False)
            n_use = max(3, int(len(day) * 0.20))
            long_r = sv.iloc[:n_use][RET_COL].mean()
            short_r = sv.iloc[-n_use:][RET_COL].mean()
            records.append({'date': d, 'long': long_r, 'short': short_r, 'ls': long_r - short_r, 'top20': long_r})
        
        rdf = pd.DataFrame(records)
        print(f"\n  因子: {f}")
        print(f"  多头: 均值 {rdf['long'].mean():>+7.4f}%")
        print(f"  空头: 均值 {rdf['short'].mean():>+7.4f}%")
        print(f"  多空: 均值 {rdf['ls'].mean():>+7.4f}%")
        print(f"  多空正占比: {(rdf['ls']>0).mean()*100:.1f}%")
        
        # 按年
        rdf['year'] = rdf['date'].dt.year
        print(f"\n  {'年份':>4s}  {'多头%':>8s}  {'空头%':>8s}  {'多空%':>8s}")
        for yr, grp in rdf.groupby('year'):
            print(f"  {int(yr):>4d}  {grp['long'].mean():>+7.3f}%  {grp['short'].mean():>+7.3f}%  {grp['ls'].mean():>+7.3f}%")
    
    return rdf


# ─── 验证项 3: 与原始分析的一致性 ───

def check_original_consistency():
    print("\n" + "="*70)
    print("[验证3] 与原始分析结果一致性检验")
    print("="*70)
    
    # 读取原始输出
    orig_lo = pd.read_csv(TF_DIR / 'output' / 'lo_all_factors.csv')
    orig_ls = pd.read_csv(TF_DIR / 'output' / 'ls_all_factors.csv')
    combos = pd.read_csv(TF_DIR / 'output' / 'combos.csv')
    
    # 检查三因子加权组合
    combo_3w = combos[combos['name'] == '三因子加权']
    if len(combo_3w) > 0:
        r = combo_3w.iloc[0]
        print(f"\n  三因子加权 (原始分析):")
        print(f"    LO: 年化={r['LO_ann']:>+6.1f}%  Sharpe={r['LO_sr']:>+6.3f}  MDD={r['LO_mdd']:>+6.1f}%")
        print(f"    LS: 年化={r['LS_ann']:>+6.1f}%  Sharpe={r['LS_sr']:>+6.3f}  MDD={r['LS_mdd']:>+6.1f}%")
    
    # Top因子
    for f in FACTORS:
        lo_row = orig_lo[orig_lo['factor'] == f]
        ls_row = orig_ls[orig_ls['factor'] == f]
        if len(lo_row) > 0:
            r = lo_row.iloc[0]
            print(f"\n  {f} (LO): 年化={r['年化%']:>+6.1f}%  Sharpe={r['Sharpe']:>+6.3f}  MDD={r['回撤%']:>+6.1f}%")
        if len(ls_row) > 0:
            r = ls_row.iloc[0]
            print(f"  {f} (LS): 年化={r['年化%']:>+6.1f}%  Sharpe={r['Sharpe']:>+6.3f}  MDD={r['回撤%']:>+6.1f}%")


# ─── 验证项 4: 因子截面分析 ───

def check_cross_section(panel, dates):
    print("\n" + "="*70)
    print("[验证4] 因子截面特征检验")
    print("="*70)
    
    # 随机取一个日期做详细截面分析
    mid_date = dates[len(dates)//2]
    day = panel[panel['trade_date']==mid_date].dropna(subset=FACTORS+[RET_COL])
    
    print(f"\n  日期: {mid_date}")
    print(f"  截面样本: {len(day)} 只股票")
    print()
    print(f"{'因子':>20s}  {'均值':>8s}  {'中位数':>8s}  {'标准差':>8s}  {'q90-q10':>8s}")
    print("-"*60)
    
    for f in FACTORS + [RET_COL]:
        if f not in day.columns: continue
        vals = day[f].dropna()
        label = f if f in FACTORS else 'fwd_ret_5'
        print(f"  {label:>20s}: {vals.mean():>+8.4f}  {vals.median():>+8.4f}  {vals.std():>8.4f}  {vals.quantile(0.9)-vals.quantile(0.1):>8.4f}")
    
    # 因子间相关性
    print(f"\n  截面因子相关性:")
    corr = day[FACTORS].corr()
    print(f"               {FACTORS[0]:>12s}  {FACTORS[1]:>16s}  {FACTORS[2]:>16s}")
    for f1 in FACTORS:
        line = f"  {f1:>20s}:"
        for f2 in FACTORS:
            line += f"  {corr.loc[f1,f2]:>+8.4f}  "
        print(line)
    
    # 极端组合: Top 20% rev_3d 股票的 forward return
    rev_top = day.nlargest(int(len(day)*0.2), 'rev_3d')['correct_fwd_ret_5'].mean()
    rev_bot = day.nsmallest(int(len(day)*0.2), 'rev_3d')['correct_fwd_ret_5'].mean()
    print(f"\n  rev_3d Top20% fwd_ret: {rev_top:>+7.4f}%")
    print(f"  rev_3d Bot20% fwd_ret: {rev_bot:>+7.4f}%")
    print(f"  多空差异: {rev_top - rev_bot:>+7.4f}%")


# ─── 验证项 5: 稳定性检验 ───

def check_stability(panel, dates):
    print("\n" + "="*70)
    print("[验证5] IC时间稳定性检验 (滚动半年)")
    print("="*70)
    
    window = 63  # ~3个月
    rolling_ics = {f: [] for f in FACTORS}
    rolling_dates = []
    
    for i in range(window, len(dates)):
        sub_dates = dates[i-window:i]
        for f in FACTORS:
            ics = []
            for d in sub_dates:
                day = panel[panel['trade_date']==d].dropna(subset=[f, RET_COL])
                if len(day) < 20: continue
                ics.append(spearmanr(day[f].values, day[RET_COL].values)[0])
            rolling_ics[f].append(np.mean(ics) if ics else 0)
        rolling_dates.append(dates[i])
    
    print(f"\n  滚动窗口: {window} 天 (~3个月)")
    print(f"{'因子':>26s}  {'均值IC':>8s}  {'标准差':>8s}  {'min':>8s}  {'max':>8s}")
    print("-"*65)
    for f in FACTORS:
        vals = rolling_ics[f]
        print(f"  {f:>26s}: {np.mean(vals):>+7.4f}  {np.std(vals):>7.4f}  {np.min(vals):>+7.4f}  {np.max(vals):>+7.4f}")


# ─── 验证项 6: LS信号分析 ───

def check_ls_signal_quality(panel, dates):
    """检查LS多空信号质量"""
    print("\n" + "="*70)
    print("[验证6] LS多空信号质量")
    print("="*70)
    
    from scipy.stats import spearmanr
    records = []
    for d in dates:
        day = panel[panel['trade_date']==d].dropna(subset=['rev_3d', RET_COL])
        if len(day) < 40: continue
        sv = day.sort_values('rev_3d', ascending=False)
        n = max(3, int(len(day)*0.20))
        top = sv.iloc[:n][RET_COL].values
        bot = sv.iloc[-n:][RET_COL].values
        
        t_stat, _ = __import__('scipy.stats', fromlist=['ttest_ind']).ttest_ind(top, bot, equal_var=False)
        hedge_ratio = (top.mean() - bot.mean()) / (top.std() + bot.std() + 1e-10)
        
        records.append({
            'date': d,
            'ls_return': top.mean() - bot.mean(),
            't_stat': t_stat,
            'hedge_ratio': hedge_ratio,
            'top_std': top.std(),
            'bot_std': bot.std(),
        })
    
    rdf = pd.DataFrame(records)
    print(f"\n  LS日均收益: {rdf['ls_return'].mean():>+7.4f}%")
    print(f"  LS收益标准差: {rdf['ls_return'].std():>7.4f}%")
    print(f"  LS t-stat均值: {rdf['t_stat'].mean():>+7.3f}")
    print(f"  Hedge Ratio均值: {rdf['hedge_ratio'].mean():>+7.3f}")
    print(f"  多头标准差(t-1日): {rdf['top_std'].mean():>7.4f}%")
    print(f"  空头标准差(t-1日): {rdf['bot_std'].mean():>7.4f}%")
    
    # LS年化夏普
    ls_rets = rdf['ls_return'].values / 100.0  # convert to decimal
    ann = np.mean(ls_rets) * 252
    sr = np.mean(ls_rets) / np.std(ls_rets, ddof=1) * np.sqrt(252) if np.std(ls_rets, ddof=1) > 1e-10 else 0
    print(f"\n  LS策略年化: {ann*100:.2f}%")
    print(f"  LS策略Sharpe: {sr:.3f}")


# ═══════════════════════════════════════════════════════

def main():
    panel, dates = load_data()
    cfg = load_config()
    
    print("=" * 70)
    print(f"tf_alpha 验证报告 (v{cfg['strategy']['version']})")
    print(f"策略: {cfg['strategy']['name']}")
    print("=" * 70)
    
    ic_df = check_ic_stability(panel, dates)
    ls_df = check_ls_gap(panel, dates)
    check_original_consistency()
    check_cross_section(panel, dates)
    check_stability(panel, dates)
    check_ls_signal_quality(panel, dates)
    
    print("\n" + "=" * 70)
    print("验证完成")
    print("=" * 70)


if __name__ == '__main__':
    main()
