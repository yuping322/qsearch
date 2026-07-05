#!/usr/bin/env python3
"""
V9 衍生品方向因子 — 全流程更新脚本
用法:
  python scripts/update_all.py              # 仅运行分析
  python scripts/update_all.py --update-data # 下载新数据+全流程
  python scripts/update_all.py --quick       # 仅选股
"""
import argparse, os, sys, warnings
from pathlib import Path

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent

def run_analysis():
    print("="*55)
    print("  [1/3] 运行全量分析...")
    print("="*55)
    script = ROOT/'code'/'run_analysis.py'
    ret = os.system(f'"{sys.executable}" "{script}" --save')
    return ret

def run_picks(signal='ens_ind_demean'):
    print(f"\n{'='*55}")
    print(f"  [2/3] 选股: {signal}...")
    print("="*55)
    script = ROOT/'code'/'daily_stock_picks_v9.py'
    ret = os.system(f'"{sys.executable}" "{script}" --signal {signal}')
    return ret

def update_data():
    print("="*55)
    print("  [数据更新] 下载新数据...")
    print("="*55)
    dl_script = ROOT/'scripts'/'batch_download_data.py'
    ret = os.system(f'"{sys.executable}" "{dl_script}" --max-stocks 100')
    return ret

def main():
    parser=argparse.ArgumentParser(description='V9全流程更新')
    parser.add_argument('--update-data',action='store_true',help='先下载新数据')
    parser.add_argument('--quick',action='store_true',help='仅选股+简表')
    args=parser.parse_args()
    if args.update_data: update_data()
    if args.quick:
        run_picks('ens_ind_demean')
        run_picks('mega_ensemble')
    else:
        run_analysis()
        run_picks('ens_ind_demean')
        run_picks('mega_ensemble')
    print(f"\n{'='*55}")
    print("  完成！")
    print(f"  分析结果: output/analysis_results.json")
    print(f"  选股结果: results/latest_selection.csv")
    print(f"  详细报告: docs/comprehensive_report.md")
    print("="*55)

if __name__=='__main__':
    main()
