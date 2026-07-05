#!/usr/bin/env python3
"""
V9 Ensemble 每日选股 (实盘用)
============================
基于V9因子面板 + 行业中性化的每日选股流水线

用法:
 python daily_stock_picks_v9.py              # 当天选股
 python daily_stock_picks_v9.py --date 2026-06-22  # 指定日期
 python daily_stock_picks_v9.py --update     # 先更新数据再选股

输出:
 results/latest_selection.csv    — 完整选股清单
 results/selection_log.csv       — 历史选股记录 (追加)
"""

import argparse, sys, os, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ── 路径配置 ──
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
RESULT_DIR = ROOT / 'results'
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 外部数据源 (qsearch项目)
QSEARCH = Path(os.environ.get('QSEARCH_DIR', '/Users/yuping/Downloads/git/qsearch'))

# 信号配置: (列名, 是否取负, 显示名)
SIGNAL_OPTIONS = {
    'ens_ind_demean': ('ens_ind_demean', False, 'ens_ind_demean (行业中性, 默认)'),
    'mega_ensemble': ('v9_mega_ensemble', True, '-mega_ensemble (IC最佳: 0.053)'),
}


def load_panel(target_date=None):
   """加载V9因子面板，如有必要则重建。
   优先使用预计算面板，如不可用则从因子+回报数据实时合并。
   """
   # 尝试加载预计算面板 (含ens_ind_demean)
   panel_path = QSEARCH / 'output/panel_with_returns_v9.parquet'
   if not panel_path.exists():
       panel_path = RESULT_DIR / 'panel_with_returns_v9.parquet'
   
   if panel_path.exists():
       panel = pd.read_parquet(panel_path)
       panel['trade_date'] = pd.to_datetime(panel['trade_date'])
       # 如缺ens_ind_demean则实时计算
       if 'ens_ind_demean' not in panel.columns:
           print("  [INFO] computing ens_ind_demean...")
           panel['ens_ind_demean'] = panel.groupby(['trade_date','industry'])['v9_ensemble_stock'].transform(
               lambda x: (x - x.mean()) / (x.std() + 1e-10))
       return panel
   
   # 从因子+回报文件实时合并
   factor_path = QSEARCH / 'output/final_v9_analysis/v9_factors_5y_daily.parquet'
   ret_path = QSEARCH / 'output/stock_returns_v9.parquet'
   ca_path = QSEARCH / 'data/cross_asset/cross_asset.parquet'
   
   if not (factor_path.exists() and ret_path.exists()):
       raise FileNotFoundError(
           f"因子面板和回报文件未找到。\n"
           f"  需要: {factor_path}\n"
           f"  需要: {ret_path}\n"
           f"请确保QSEARCH_DIR环境变量指向正确的qsearch项目目录")
   
   print("  [INFO] merging panel from factor + return data...")
   facts = pd.read_parquet(factor_path)
   facts['trade_date'] = pd.to_datetime(facts['trade_date'])
   sr = pd.read_parquet(ret_path)
   sr['trade_date'] = pd.to_datetime(sr['trade_date'])
   panel = facts.merge(sr, on=['trade_date','stock_code'], how='left')
   
   if ca_path.exists():
       ca = pd.read_parquet(ca_path)
       ca['trade_date'] = pd.to_datetime(ca['trade_date'])
       panel = panel.merge(ca, on='trade_date', how='left')
   
   panel['ens_ind_demean'] = panel.groupby(['trade_date','industry'])['v9_ensemble_stock'].transform(
       lambda x: (x - x.mean()) / (x.std() + 1e-10))
   return panel


def select_stocks(panel, date, top_pct=0.30, min_stocks=5, signal_name='ens_ind_demean'):
   """按指定信号选股：返回Top pct%的股票DataFrame"""
   day = panel[panel['trade_date'] == pd.Timestamp(date)].copy()
   if len(day) == 0:
       raise ValueError(f"日期 {date} 无数据 (可用日期: {panel['trade_date'].min().date()} ~ {panel['trade_date'].max().date()})")
   
   col_name, flip, _ = SIGNAL_OPTIONS[signal_name]
   valid = day.dropna(subset=[col_name])
   sig = -valid[col_name] if flip else valid[col_name]
   threshold = sig.quantile(1 - top_pct)
   selected = valid.loc[sig >= threshold].copy()
   selected['_signal_used'] = sig.loc[sig >= threshold]
   selected = selected.sort_values('_signal_used', ascending=False)
   
   if len(selected) < min_stocks:
       print(f"  [WARN] 仅选出{len(selected)}只股票 (不足{min_stocks})")
   
   return selected


def save_selection(selected, date):
   """保存选股结果"""
   cols = ['trade_date','stock_code','industry','_signal_used','ens_ind_demean',
           'v9_ensemble_stock','v9_mega_ensemble','v9_ensemble_all',
           'v9_pure_mom20','v9_pure_lowvol20','v9_pure_strev1']
   avail = [c for c in cols if c in selected.columns]
   out = selected[avail].copy()
   out.columns = [c.replace('v9_pure_','').replace('v9_','') for c in out.columns]
   
   csv_path = RESULT_DIR / 'latest_selection.csv'
   out.to_csv(csv_path, index=False, encoding='utf-8-sig')
   print(f"  [SAVED] {csv_path} ({len(out)} stocks)")
   
   # 追加到历史日志
   log_path = RESULT_DIR / 'selection_log.csv'
   if log_path.exists():
       old = pd.read_csv(log_path, encoding='utf-8')
       combined = pd.concat([old, out], ignore_index=True)
       combined.to_csv(log_path, index=False, encoding='utf-8-sig')
   else:
       out.to_csv(log_path, index=False, encoding='utf-8-sig')
   print(f"  [LOG] {log_path}")
   
   return out


def print_summary(selected, date, signal_name='ens_ind_demean'):
   """打印选股汇总"""
   print(f"\n{'='*55}")
   label = SIGNAL_OPTIONS[signal_name][2]
   print(f"  V9 选股 ({label}) | {date}")
   print(f"{'='*55}")
   print(f"  总样本: {len(selected)} stocks (Top 30%)")
   
   # Top 10
   print(f"\n  ── Top 10 ──")
   for i, (_, r) in enumerate(selected.head(10).iterrows()):
       signal = r.get('_signal_used', 0) or r.get('ens_ind_demean', 0)
       ind = r.get('industry', '?') or '?'
       mom = r.get('v9_pure_mom20', 0)
       strev = r.get('v9_pure_strev1', 0)
       print(f"  {i+1:2d}. {r['stock_code']:10s} {ind:8s} signal={signal:.2f} mom={mom:.2f} rev={strev:.2f}")
   
   # Industry distribution
   if 'industry' in selected.columns:
       print(f"\n  ── 行业分布 ──")
       ind_dist = selected['industry'].value_counts()
       if '_signal_used' in selected.columns:
           ind_signal = selected.groupby('industry')['_signal_used'].mean()
       for ind, cnt in ind_dist.head(8).items():
           avg_s = f" signal={ind_signal[ind]:.2f}" if '_signal_used' in selected.columns and ind in ind_signal.index else ''
           pct = cnt / len(selected) * 100
           bar = '█' * max(1, int(pct / 3))
           print(f"  {ind:12s}: {cnt:3d} ({pct:4.1f}%) {bar}")
   
   # Factor exposure
   panel = load_panel()
   day = panel[panel['trade_date'] == pd.Timestamp(date)]
   print(f"\n  ── 风格特征 ──")
   for name, col in [('短反转','v9_pure_strev1'),('短反转5','v9_pure_strev5'),
                      ('动量20','v9_pure_mom20'),('低波20','v9_pure_lowvol20'),
                      ('换手率','v9_pure_turnover'),('成交额','v9_pure_amount'),
                      ('量价相关','v9_pure_vpretcorr20'),('均线比','v9_pure_closema20')]:
       if col not in selected.columns: continue
       sv = selected[col].mean()
       uv = day[col].mean()
       arrow = '↑' if sv > uv else '↓'
       print(f"  {name:8s}: 选股={sv:+.4f} 全样本={uv:+.4f} {arrow}")


def main():
   parser = argparse.ArgumentParser(description='V9 Ensemble 每日选股')
   parser.add_argument('--date', default=None, help='选股日期 (默认最新交易日)')
   parser.add_argument('--top', type=float, default=0.30, help='选股比例 (默认0.30=Top30%)')
   parser.add_argument('--signal', default='ens_ind_demean',
                       choices=list(SIGNAL_OPTIONS.keys()),
                       help='选股信号 (默认: ens_ind_demean)')
   parser.add_argument('--update', action='store_true', help='先更新数据')
   parser.add_argument('--no-save', action='store_true', help='仅打印不保存')
   parser.add_argument('--compare-signals', action='store_true', help='同时展示两个信号的选股结果')
   args = parser.parse_args()
   
   print("[1/3] 加载因子面板...")
   panel = load_panel()
   print(f"  {len(panel)} rows, {panel['trade_date'].nunique()} dates", flush=True)
   print(f"  使用信号: {SIGNAL_OPTIONS[args.signal][2]}", flush=True)
   
   date = args.date if args.date else str(panel['trade_date'].max().date())
   print(f"\n[2/3] 选股: {date}")
   selected = select_stocks(panel, date, top_pct=args.top, signal_name=args.signal)
   
   if not args.no_save:
       print(f"\n[3/3] 保存结果...")
       save_selection(selected, date)
   
   print_summary(selected, date, signal_name=args.signal)


if __name__ == '__main__':
   main()
