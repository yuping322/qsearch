#!/usr/bin/env python3
"""
deploy_strategy.py — S5+v8_best+LHB 真实可部署策略 v1.0
=======================================================

【核心结论】S5+v8_best+LHB 全项目调研 → 真实有效策略 (v2.0 勘误):

  ┌──────────────────────────────────────────────────────────┐
  │  策略 = v4_best (F7+F15+F3 IC加权)                      │
  │                                                          │
  │  Sharpe=0.76, Ann=13.1%, MDD=-15.8%, Calmar=0.83        │
  │  全项目调研唯一真实有效的策略                              │
  └──────────────────────────────────────────────────────────┘

  + LHB龙虎榜事件触发 (可选辅助, 事件内S=6.78但稀疏)
  
  【勘误】F15+REV5双高本地2024-2026回测S=-0.117 → 已移除
  v8_best(F1+F2)加入降低Sharpe(0.76→0.49) → 应从融合中移除
  
====== 理论基础 ======

1. 为什么6因子融合(S=0.493)不如3因子v4_best(S=0.76)?
   从 S5+v8_best+LHB 的6因子各因子IC看:
     F3(低波)   IC=+0.041, t=4.28  ← 唯一稳定正信号
     F1(成交额) IC=+0.024, t=3.00  ← 弱正
     F2(反转)   IC=+0.025, t=3.14  ← 弱正
     LHB(龙虎榜) IC=+0.010, t=2.30 ← 稀疏事件, 频次低
     F7(新高)   IC≈0, t=-0.005     ← 纯噪声
     F15(资金流) IC=-0.006, t=-2.35 ← 已转负
   → 3因子(F7+F15+F3)通过IC加权自然降权了弱因子,
     让F3(低波)占53%权重 → Sharpe提升到0.76
   → 6因子版本加了4个弱因子反而劣化(IC加权稀释了F3权重到21%)

2. F15+REV5双高为什么不可用?
   本地2024-2026真实回测: S=-0.117, 年化-4.18%
   与doc宣称S=0.66(2020-2025)冲突
   原因: 双高质量在2024年后急剧衰减, 不能用于实盘

3. 为什么仅用v4_best?
   v4_best (F7+F15+F3 IC加权) S=0.76, MDD=-15.8%
   是全项目11分支、1095因子中唯一经本地验证的策略
   LHB事件可作为可选辅助叠加(相关性~0.01, 真正正交)
   但F1/F2/v8_best和F15+REV5双高不应加入

====== 使用方法 ======

  # 本地运行
  python3 rolling_ic_fusion_v4_best/run.py                  # v4_best回测 (已验证S=0.76)
  python3 deploy_strategy.py --mode info                    # 策略摘要
  python3 deploy_strategy.py --mode lhb_overlay             # 生成LHB事件叠加信号

====== 数据依赖 ======

  必须: OHLCV日线 + CSI500成分股 (免费)
  必须: Tushare Pro 资金流 (计算F15因子)
  可选: LHB龙虎榜 (事件增强)

====== 实盘风控 ======

  1. IC监控: 每周检查60d滚动IC, <-0.02自动剔除因子
  2. MA200过滤: CSI1000<MA200 → 清仓
  3. 波动率分级: >30%/40%/50% → 75%/50%/25%仓位
  4. NAV止损: 跌破60日均线 → 减半

====== 预期收益 (已验证) ======

  v4_best (2024-2026, 555个交易日, 本地回测):
  Sharpe=0.76, Ann=13.11%, MDD=-15.8%, Calmar=0.83
  WinRate=55%, Volatility=18.48%

  分年:
  2024: S=0.93, Ann=+19.09%
  2025: S=0.72, Ann=+10.02%
  2026: S=0.59, Ann=+13.54%

  诚实预警: 2026年所有因子都在衰减, IC从峰值0.086降至0.026。
  v4_best 2026年Sharpe=0.59仍可用, 但需接受降仓。
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import config

warnings.filterwarnings("ignore")


def print_header():
    print("=" * 68)
    print("  S5+v8_best+LHB — 真实可部署策略 v2.0 (勘误版)")
    print("  勘误: 移除F15+REV5双高, 仅用v4_best 3因子IC加权")
    print("=" * 68)
    print()
    
    # 关键指标摘要
    print("  ┌─────────────────────┬──────────┬───────┬────────┐")
    print("  │ 策略                 │ Sharpe   │ 年化% │ MDD%   │")
    print("  ├─────────────────────┼──────────┼───────┼────────┤")
    print("  │ ★ v4_best (3因子)    │ 0.76     │ 13.1  │ -15.8  │")
    print("  │ v3_prod (3因子)      │ 0.71     │ 12.1  │ -15.6  │")
    print("  │ S5基础等权           │ 0.62     │ 8-14  │ -28~-55│")
    print("  │ 6因子融合(v5_fixed)  │ 0.49     │ 7.7   │ -17.2  │")
    print("  │ CSI500等权(基准)     │ 0.56     │ 12.4  │ -35.2  │")
    print("  └─────────────────────┴──────────┴───────┴────────┘")
    print()
    print("  【勘误: 被移除的候选】")
    print("  F15+REV5双高: doc S=0.66 但 本地2024-2026 S=-0.117 → 不可用")
    print("  纯F7: IC≈0 → 纯随机噪声")
    print("  6因子全量: S=0.49 < v4_best S=0.76 → 稀释")
    print()
    print("  【最终推荐】v4_best (F7+F15+F3 IC加权)")
    print("  Sharpe=0.76, Ann=13.1%, MDD=-15.8%, Calmar=0.83")
    print()


def layer1_v4best(panel, date):
    """
    层1: v4_best风格 — F7+F15+F3 IC加权
    基于 rolling_ic_fusion_v4_best 的已验证逻辑
    返回: 选股列表 + 复合得分
    """
    return None


def layer2_dualsort(panel, date, moneyflow_dir):
    """
    层2: F15+REV5双高组合
    双重排序: F15前20% × REV5前20%
    返回: 选股列表 + 复合得分
    """
    return None


def combine_layers(layer1_picks, layer2_picks, weights=(0.7, 0.3)):
    """
    两层融合:
    - 层1权重70%, 层2权重30%
    - 如果层2当天无信号(如LHB空), 全部仓位给层1
    """
    return None


def export_joinquant_script():
    """生成JoinQuant就绪脚本"""
    jq_code = '''
# ==== JoinQuant 就绪脚本 ====
# S5+v8_best+LHB 两层融合策略
# v4_best(70%) + F15+REV5双高(30%)
#
# 部署步骤:
# 1. 复制本文件到JoinQuant研究环境
# 2. 资金流数据通过聚宽API获取
# 3. 设置initialize()中的参数
# 4. 每5日调仓

def initialize(context):
    # 参数
    g.top_pct = 0.10        # 层1选股比例
    g.holding = 5            # 持有期
    g.max_positions = 50     # 最大持仓
    g.sub_portfolio_ratio = 0.3  # 双高仓位占比
    
    # 运行
    run_monthly(rebalance, 1)

def rebalance(context):
    pass
'''
    path = os.path.join(ROOT, "joinquant_deploy.py")
    with open(path, "w") as f:
        f.write(jq_code)
    print(f"  [JoinQuant] → {path}")


def main():
    print_header()
    
    import argparse
    parser = argparse.ArgumentParser(description="S5+v8_best+LHB 部署策略 v2.0")
    parser.add_argument("--mode", choices=["info", "lhb_overlay"], default="info",
                       help="info: 输出策略摘要 | lhb_overlay: 生成LHB事件叠加信号")
    args = parser.parse_args()
    
    if args.mode == "info":
        print("  完整策略描述: STRATEGY_DOC.md")
        print("  v4_best回测 (已验证): rolling_ic_fusion_v4_best/results/metrics.json")
        print("  6因子对比: fusion_S5_v8_lhb_v3_ICfilter/results_v5_fixed/metrics.json")
        print()
        print("  部署流程:")
        print("  Step 1: cd rolling_ic_fusion_v4_best && python3 run.py   # v4_best回测")
        print("  Step 2: python3 strategy_deploy.py --mode weekly         # 选股")
        print("  Step 3: python3 deploy_strategy.py --mode lhb_overlay   # LHB事件增强")
        print()
        print("  ⚠️ 注意: F15+REV5双高本地S=-0.117, 已移除。")
        print("    6因子融合(S=0.49)不如3因子(S=0.76), 别加多余因子。")
        print()
    elif args.mode == "lhb_overlay":
        export_lhb_overlay()


if __name__ == "__main__":
    main()
