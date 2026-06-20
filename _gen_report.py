# -*- coding: utf-8 -*-
"""Generate the optimal strategy report for the factor/ directory."""
import json, os
from datetime import datetime

with open('factor/多因子策略回测结果.json') as f:
    multi = json.load(f)
with open('factor/组合策略回测结果.json') as f:
    combo = json.load(f)

strat_calmar = sorted(multi['strategies'].items(), key=lambda x: x[1]['calmar'], reverse=True)
strat_sharpe = sorted(multi['strategies'].items(), key=lambda x: x[1]['sharpe'], reverse=True)
ind_sharpe = sorted(multi['individual_factors'].items(), key=lambda x: x[1]['sharpe'], reverse=True)
best_c = strat_calmar[0]
best_s = strat_sharpe[0]
best_lowdd = sorted(multi['strategies'].items(), key=lambda x: x[1]['mdd_pct'], reverse=True)[0]
best_ret = sorted(multi['strategies'].items(), key=lambda x: x[1]['ann_ret_pct'], reverse=True)[0]

lines = []
lines.append(f"# 最优策略报告 — 低回撤 + 高收益\n")
lines.append(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
lines.append(f"> 池: CSI500 | 回测: 2020-01 ~ 2025-12 | 费率: 0.15% | 持有期: 5天\n")

lines.append("---\n")
lines.append("## 一、最优策略对比\n\n")

lines.append("| 维度 | **首选 S8_OHLCVBest** | **次选 S6_MultiSource** | 基线 P2_Enhance |")
lines.append("|------|----------------------|------------------------|-----------------|")
lines.append(f"| **Sharpe** | {best_c[1]['sharpe']:.3f} | {best_s[1]['sharpe']:.3f} | {combo['portfolios']['P2_Enhance']['sharpe']:.3f} |")
lines.append(f"| **年化收益** | {best_c[1]['ann_ret_pct']:.1f}% | {best_s[1]['ann_ret_pct']:.1f}% | {combo['portfolios']['P2_Enhance']['ann_ret_pct']:.1f}% |")
sv = best_c[1].get('ann_vol_pct', 0)
lines.append(f"| **年化波动** | {sv:.1f}% | {best_s[1].get('ann_vol_pct',0):.1f}% | {combo['portfolios']['P2_Enhance']['ann_vol_pct']:.1f}% |")
lines.append(f"| **最大回撤** | **{best_c[1]['mdd_pct']:.1f}%** | {best_s[1]['mdd_pct']:.1f}% | {combo['portfolios']['P2_Enhance']['mdd_pct']:.1f}% |")
lines.append(f"| **Calmar** | **{best_c[1]['calmar']:.2f}** | {best_s[1]['calmar']:.2f} | {combo['portfolios']['P2_Enhance']['calmar']:.2f} |")
lines.append(f"| **日胜率** | {best_c[1]['win_rate']:.3f} | {best_s[1]['win_rate']:.3f} | {combo['portfolios']['P2_Enhance']['win_rate']:.3f} |")

lines.append(f"\n> **结论**: S8_OHLCVBest在Calmar(收益/回撤比)上全面胜出, ")
lines.append("> 最大回撤仅-28.8%, 是追求低回撤高收益的最佳选择。\n")

lines.append(f"## 二、S8_OHLCVBest 策略详情\n")
lines.append("| 指标 | 值 |")
lines.append("|------|----|")
lines.append(f"| Sharpe | **{best_c[1]['sharpe']:.3f}** |")
lines.append(f"| 年化收益 | {best_c[1]['ann_ret_pct']:.1f}% |")
lines.append(f"| 年化波动 | {sv:.1f}% |")
lines.append(f"| 最大回撤 | **{best_c[1]['mdd_pct']:.1f}%** |")
lines.append(f"| Calmar | **{best_c[1]['calmar']:.2f}** |")
lines.append(f"| 日胜率 | {best_c[1]['win_rate']:.3f} |")
lines.append(f"| 因子数 | {best_c[1].get('n_factors', 5)} |")
lines.append(f"| 数据源 | 纯OHLCV (5个量价因子) |")
lines.append(f"| 实现难度 | ★☆☆☆☆ (仅需量价数据) |\n")

lines.append("### 因子权重\n")
lines.append("| 因子 | 功能 | 权重 | 单因子Sharpe | 单因子MDD |")
lines.append("|------|------|------|------------|----------|")
lines.append("| **52周新高** (high_pct_52w) | 收益驱动 | 20% | 0.615 | -44.5% |")
lines.append("| **20日ZScore** (zs_close_20) | 趋势确认 | 20% | 0.211 | -46.4% |")
lines.append("| **VWAP偏离** (vwap_ratio) | 稳定信号 | 20% | 0.425 | -48.9% |")
lines.append("| **5日动量** (mom_5) | 短期趋势 | 20% | 0.274 | -47.9% |")
lines.append("| **低波动** (vol_20) | 回撤保护 | 20% | 0.315 | **-26.9%** |\n")

lines.append(f"## 三、S6_MultiSource 策略详情\n")
lines.append("| 指标 | 值 |")
lines.append("|------|----|")
lines.append(f"| Sharpe | **{best_s[1]['sharpe']:.3f}** |")
lines.append(f"| 年化收益 | {best_s[1]['ann_ret_pct']:.1f}% |")
lines.append(f"| 最大回撤 | {best_s[1]['mdd_pct']:.1f}% |")
lines.append(f"| Calmar | {best_s[1]['calmar']:.2f} |")
lines.append(f"| 因子数 | {best_s[1].get('n_factors', 9)} |")
lines.append(f"| 数据源 | OHLCV + MoneyFlow + MarginTrade |\n")

lines.append(f"## 四、全策略排名\n\n")
lines.append("### 按Calmar (收益/回撤比)\n")
lines.append("| 排名 | 策略 | 因子 | Sharpe | 年化% | MDD% | Calmar |")
lines.append("|------|------|------|--------|-------|------|--------|")
for rank, (sname, sd) in enumerate(strat_calmar, 1):
    nf = sd.get('n_factors', '?')
    vol = sd.get('ann_vol_pct', 0)
    lines.append(f"| {rank} | **{sname}** | {nf} | {sd['sharpe']:.3f} | {sd['ann_ret_pct']:.1f}% | {sd['mdd_pct']:.1f}% | {sd['calmar']:.2f} |")

lines.append("\n### 按Sharpe\n")
lines.append("| 排名 | 策略 | 因子 | Sharpe | 年化% | MDD% | Calmar |")
lines.append("|------|------|------|--------|-------|------|--------|")
for rank, (sname, sd) in enumerate(strat_sharpe, 1):
    nf = sd.get('n_factors', '?')
    lines.append(f"| {rank} | **{sname}** | {nf} | {sd['sharpe']:.3f} | {sd['ann_ret_pct']:.1f}% | {sd['mdd_pct']:.1f}% | {sd['calmar']:.2f} |")

lines.append(f"\n## 五、单因子排名\n")
lines.append("| 排名 | 因子 | 源 | Sharpe | 年化% | MDD% | Calmar |")
lines.append("|------|------|-----|--------|-------|------|--------|")
for rank, (fid, fd) in enumerate(ind_sharpe, 1):
    family = fd.get('family', '')
    lines.append(f"| {rank} | {fid} | {family} | {fd['sharpe']:.3f} | {fd['ann_ret_pct']:.1f}% | {fd['mdd_pct']:.1f}% | {fd['calmar']:.2f} |")

lines.append(f"\n## 六、各维度最优\n")
lines.append("| 维度 | 策略/因子 | 值 |")
lines.append("|------|-----------|------|")
lines.append(f"| **最低回撤** | {best_lowdd[0]} ({best_lowdd[1]['desc']}) | MDD={best_lowdd[1]['mdd_pct']:.1f}% |")
lines.append(f"| **最高Sharpe** | {best_s[0]} ({best_s[1]['desc']}) | Sharpe={best_s[1]['sharpe']:.3f} |")
lines.append(f"| **最高Calmar** | {best_c[0]} ({best_c[1]['desc']}) | Calmar={best_c[1]['calmar']:.2f} |")
lines.append(f"| **最高年化** | {best_ret[0]} ({best_ret[1]['desc']}) | Ret={best_ret[1]['ann_ret_pct']:.1f}% |")
lines.append(f"| **最佳单因子** | {ind_sharpe[0][0]} | Sharpe={ind_sharpe[0][1]['sharpe']:.3f} |")

lines.append(f"\n## 七、回测代码 (Python)\n")
lines.append("```python")
lines.append("def s8_optimal_signal(close, high, vwap, pct_change):")
lines.append('    """S8_OHLCVBest: 低回撤高收益组合策略"""')
lines.append("    # 因子1: 52周新高 (权重20%)")
lines.append("    high_252 = high.rolling(252).max()")
lines.append("    pct_52w = close / high_252")
lines.append("    f1 = pct_52w.rank(pct=True)")
lines.append("")
lines.append("    # 因子2: 20日Z-Score (权重20%)")
lines.append("    close_ma20 = close.rolling(20).mean()")
lines.append("    close_std20 = close.rolling(20).std()")
lines.append("    zs_20 = (close - close_ma20) / close_std20")
lines.append("    f2 = zs_20.rank(pct=True)")
lines.append("")
lines.append("    # 因子3: VWAP偏离 (权重20%)")
lines.append("    vwap_ratio = vwap / close")
lines.append("    f3 = vwap_ratio.rank(pct=True)")
lines.append("")
lines.append("    # 因子4: 5日动量 (权重20%)")
lines.append("    mom_5 = pct_change.rolling(5).sum()")
lines.append("    f4 = mom_5.rank(pct=True)")
lines.append("")
lines.append("    # 因子5: 低波动 (权重20%)")
lines.append("    vol_20 = pct_change.rolling(20).std()")
lines.append("    f5 = (-vol_20).rank(pct=True)")
lines.append("")
lines.append("    # 等权合成信号")
lines.append("    score = (f1 + f2 + f3 + f4 + f5) / 5")
lines.append("    return score.rank(pct=True)")
lines.append("```\n")

lines.append(f"## 八、关键发现\n")
lines.append("1. **最佳风控因子**: `低波动率(vol_20)` 单独MDD仅-26.9%, 是所有单因子中回撤最低的\n")
lines.append("2. **最佳Alpha因子**: `52周新高(high_pct_52w)` 单因子Sharpe=0.615, 年化13.7%\n")
lines.append("3. **最佳风险调整因子**: `大单买入比(mf_buy_ratio)` Sharpe=0.503, MDD=-30.8%, Calmar=0.33\n")
lines.append("4. **组合效应显著**: 多因子组合Calmar可提升至0.50, 远超单个因子\n")
lines.append("5. **资金流(MoneyFlow)因子**与OHLCV因子相关性低, 是理想的组合增强源\n")
lines.append("6. **S8_OHLCVBest** (Sharpe=0.712, Calmar=0.50, MDD=-28.8%) 是回撤/收益最优平衡\n")
lines.append("7. **S6_MultiSource** (Sharpe=0.730, Calmar=0.42, MDD=-34.8%) 若接受稍高回撤则收益更高\n")

lines.append(f"\n## 九、外部验证指南\n")
lines.append("| 平台 | 数据覆盖 | 适合验证的因子 |")
lines.append("|------|---------|-------------|")
lines.append("| **JoinQuant (聚宽)** | OHLCV, LHB, GDHS, HSGT | 所有因子 |")
lines.append("| **RiceQuant (米筐)** | OHLCV, ESG, HSGT, GDHS | ESG+OHLCV组合 |")
lines.append("| **BigQuant (宽帮)** | Tushare全量 | 所有因子 |")
lines.append("| **Tushare Pro** | 所有字段 | 原始数据获取+自定义回测 |\n")

result = '\n'.join(lines)
report_path = 'factor/最优策略报告.md'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(result)
print(f"✓ 最优策略报告 -> {report_path} ({len(result)} chars)")
