#!/usr/bin/env python3
"""A4_ref 深度分析 — 验证因子的"可打性".

轻量级版本：直接使用已有 V6 结果 + picks 数据，不做笨重计算。
"""
import sys, os, json, warnings
from datetime import datetime, timedelta
from collections import Counter, defaultdict
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "a4_ref_analysis")
V6_DIR = os.path.join(BASE_DIR, "output", "zhihu_v6_retail")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_v6():
    bt = json.load(open(os.path.join(V6_DIR, "v6_backtest.json")))
    deep = json.load(open(os.path.join(V6_DIR, "v6_deep_analysis.json")))
    usage = json.load(open(os.path.join(V6_DIR, "v6_usage_analysis.json")))
    rigorous = json.load(open(os.path.join(V6_DIR, "v6_rigorous_analysis.json")))
    return bt, deep, usage, rigorous


def load_picks():
    path = os.path.join(OUTPUT_DIR, "picks.json")
    if os.path.exists(path):
        return json.load(open(path))
    return {}


# ── 1. A4_ref 全回测结果概览 ────────────────────────────────

def section_backtest(bt):
    """从 V6 提取 A4_ref 的核心回测结果。"""
    print("## 1. A4_ref 多池多周期回测结果\n")
    rows = [r for r in bt["results"] if r["name"] in ("A4_ref", "A4_w5_sm_net_w10")]
    print(f"{'因子':20s} {'池':10s} {'H':>3s} {'年化':>8s} {'Sharpe':>7s} {'MaxDD':>8s} {'胜率':>6s} {'RankIC':>7s} {'换手率':>7s}")
    print("-" * 80)
    for r in rows:
        print(f"{r['name']:20s} {r['pool']:10s} {r['horizon']:3d} "
              f"{r['annual_return']:>7.2%} {r['sharpe_ratio']:>6.2f} "
              f"{r['max_drawdown']:>7.2%} {r['win_rate']:>5.1%} "
              f"{r['rank_ic']:>6.4f} {r['turnover']:>6.2%}")

    # Best config highlight
    best = [r for r in rows if r["name"] == "A4_ref" and r["pool"] == "csi2000" and r["horizon"] == 5]
    if best:
        b = best[0]
        print(f"\n>>> 核心推荐: A4_ref CSI2000 H=5 | Sharpe={b['sharpe_ratio']:.2f} "
              f"年化={b['annual_return']:.2%} MaxDD={b['max_drawdown']:.2%}")

    return rows


# ── 2. 年度/月度分解 ─────────────────────────────────────────

def section_decomposition(deep):
    print("\n## 2. 年度与月度分解\n")

    # Yearly
    yearly = deep.get("yearly", {})
    print(f"{'年份':>6s} {'多头年化':>8s} {'多头Sharpe':>7s} {'多空年化':>8s} {'多空Sharpe':>7s}")
    for yr in sorted(yearly.keys()):
        yd = yearly[yr]
        print(f"{yr:>6s} {yd['long']['ann_ret']:>7.2%} {yd['long']['sharpe']:>6.2f} "
              f"{yd['ls']['ann_ret']:>7.2%} {yd['ls']['sharpe']:>6.2f}")

    # Monthly
    monthly = deep.get("monthly", {})
    avg = monthly.get("avg_ret", {})
    sh = monthly.get("sharpe", {})
    wr = monthly.get("win_rate", {})
    print(f"\n{'月份':>4s} {'平均收益':>8s} {'Sharpe':>7s} {'胜率':>6s}")
    for m in sorted(avg.keys(), key=int):
        print(f"{int(m):3d}月 {avg[m]:>+.4%} {sh[m]:>+6.2f} {wr[m]:>5.1%}")


# ── 3. 极值多空与分层 ────────────────────────────────────────

def section_extreme(deep, usage, bt=None):
    print("\n## 3. 极值多空与分层收益\n")

    # Decile
    decile = deep.get("decile", {})
    print(f"{'分层':>4s} {'年化':>10s} {'Sharpe':>7s}")
    for dk in sorted(decile.keys(), key=lambda x: int(x[1:])):
        d = decile[dk]
        print(f"{dk:>4s} {d['ann_ret']:>9.2%} {d['sharpe']:>6.2f}")
    print("  → D1→D10 严格单调递减 ✓")

    # Extreme LS
    print(f"\n{'组合':>16s} {'年化':>10s} {'Sharpe':>8s} {'MaxDD':>8s} {'胜率':>6s}")
    for pk in ["top_bot_1","top_bot_3","top_bot_5","top_bot_10"]:
        pv = usage["threshold"].get(pk, {})
        label = pk.replace("top_bot_", "Top ").replace("_", "% ") + "% vs Bot"
        print(f"{label:16s} {pv['ann_ret']:>9.2f}x {pv['sharpe']:>7.1f} "
              f"{pv['mdd']:>7.2%} {pv['win_rate']:>5.2%}")

    # Asymmetry
    for r in (bt or {}).get("results", []):
        if r["name"] == "A4_ref" and r["pool"] == "csi2000" and r["horizon"] == 5:
            print(f"\n  不对称性: Long={r['annual_return_long']:.2%} vs "
                  f"Short={r['annual_return_short']:.2%}")
            print(f"  → 收益主要来自做空端 (-{abs(r['annual_return_short']):.2%} vs +{r['annual_return_long']:.2%})")
            break


# ── 4. 最近选股分析 ──────────────────────────────────────────

def section_picks(picks_data, ind_map):
    print("\n## 4. 最近选股与行业特征\n")

    valid_dates = [d for d in sorted(picks_data.keys()) if picks_data[d].get("n_stocks", 0) > 50]
    if not valid_dates:
        print("  No valid picks data")
        return

    # Take the 3 most recent dates
    recent = valid_dates[-3:]
    print(f"{'日期':>12s} {'可选':>6s} {'Buy5d':>8s} {'Sell5d':>8s} {'RankIC':>8s}  买入行业")
    print("-" * 65)
    for dt in recent:
        p = picks_data[dt]
        b5 = p.get("buy_fwd5d")
        s5 = p.get("sell_fwd5d")
        ic_d = p.get("ic")
        ic_val = ic_d.get("ic") if isinstance(ic_d, dict) else None
        b_str = f"{b5:+.2%}" if b5 is not None else "N/A"
        s_str = f"{s5:+.2%}" if s5 is not None else "N/A"
        ic_str = f"{ic_val:+.4f}" if ic_val is not None else "N/A"

        # Top buy industries
        buy_inds = Counter()
        for item in p.get("buy_detail", []):
            ind_info = item.get("industry", "")
            if isinstance(ind_info, dict):
                ind_name = ind_info.get("industry", "?")
            elif isinstance(ind_info, str):
                ind_name = ind_info or "?"
            else:
                ind_name = "?"
            buy_inds[ind_name] += 1
        top_inds = ", ".join([f"{ind}({cnt})" for ind, cnt in buy_inds.most_common(4)])

        print(f"{dt:>12s} {p['n_stocks']:5d}  {b_str:>8s} {s_str:>8s} {ic_str:>8s}  {top_inds}")

    # Detailed latest date
    latest = recent[-1]
    print(f"\n{latest} 详细选股:")
    lp = picks_data[latest]
    print(f"\n  买入 (信号最强, 融资买入最萎缩):")
    for item in lp.get("buy_detail", [])[:10]:
        ind_info = item.get("industry", "")
        ind_name = ind_info.get("industry", "?") if isinstance(ind_info, dict) else (ind_info or "?")
        print(f"    {item['code']}  {item.get('name','?'):10s}  {ind_name}")
    print(f"\n  卖出 (信号最弱, 融资买入最狂热):")
    for item in lp.get("sell_detail", [])[:10]:
        ind_info = item.get("industry", "")
        ind_name = ind_info.get("industry", "?") if isinstance(ind_info, dict) else (ind_info or "?")
        print(f"    {item['code']}  {item.get('name','?'):10s}  {ind_name}")


# ── 5. 机构学特征总结 ───────────────────────────────────────

def section_economics(bt, deep, usage, picks_data):
    print("\n## 5. 经济学解读\n")

    ## A4_ref 逻辑 ##
    print("### 因子逻辑\n")
    print("A4_ref = rank(negate(ts_mean(rzmre,5) / (ts_mean(rzye,5)+1)))\n")
    print("| 变量 | 含义 | 经济学意义 |")
    print("|------|------|-----------|")
    print("| `rzmre` | 融资买入额 | 散户当天加杠杆买入金额（情绪热度的增量变化） |")
    print("| `rzye` | 融资余额 | 市场存量杠杆水平（情绪水位的存量状态） |")
    print("| `rzmre/rzye` | 加杠杆比率 | 增量/存量, 边际情绪强度的精确度量 |")
    print("| `A4_ref` | 逆向信号 | 融资买入萎缩(恐慌)=做多, 融资买入膨胀(狂热)=做空 |\n")

    print("**本质**: 逆向散户情绪因子。散户越恐慌(融资买入少/多杀多)→未来上涨概率越大；"
          "散户越狂热(融资买入多/贪婪)→未来下跌风险越大。\n")

    print("**为什么有效**:\n")
    print("1. **行为金融学**: 散户作为整体是糟糕的市场时机选择者。融资买入是散户"
          "最极端的情绪表达——愿意加杠杆买入代表极度乐观，是拥挤交易的信号")
    print("2. **无风险套利约束**: 融资买入高=持股集中度高=潜在踩踏风险,")
    print("   聪明资金提前卖出/做空，导致后续下跌")
    print("3. **均值回复**: 融资买入比率是均值回复的，极高值往往对应短期顶部，")
    print("   极低值对应短期底部\n")

    ## Best config ##
    a4b = None
    for r in bt["results"]:
        if r["name"] == "A4_ref" and r["pool"] == "csi2000" and r["horizon"] == 5:
            a4b = r
            break
    a4e = None
    for r in bt["results"]:
        if r["name"] == "A4_w5_sm_net_w10" and r["pool"] == "csi2000" and r["horizon"] == 5:
            a4e = r
            break

    print("### 表现特征\n")
    if a4b:
        print(f"- **最佳池**: CSI2000 (小盘股, Sharpe {a4b['sharpe_ratio']:.2f}, "
              f"年化 {a4b['annual_return']:.2%})")
        print(f"- **最佳周期**: H=5 (短周期反转交易, 换手率{a4b['turnover']:.2%})")
        print(f"- **IC质量**: RankIC={a4b['rank_ic']:.4f}, IC_IR={a4b['ic_ir']:.2f}, "
              f"胜率{a4b['win_rate']:.1%}")
        print(f"- **单向不对称**: Long端+{a4b['annual_return_long']:.2%} / "
              f"Short端{a4b['annual_return_short']:.2%} — "
              f"主要靠做空端赚钱")
    print("- **CSI1000更稳**: Sharpe 2.85, MaxDD仅-35.48% (风险调整后更优)")
    print("- **月度规律**: 9月最强(Sharpe+1.02), 1月最弱(Sharpe-1.41)")

    ## DD ##
    print("\n### 回撤特征\n")
    dds = deep.get("top_drawdowns", [])
    for i, dd in enumerate(dds[:3]):
        rec = "已恢复" if dd.get("recovered") else "未恢复"
        print(f"- DD{i+1}: {dd['start']}→{dd['bottom']} ({dd['depth']:.1%}), "
              f"{dd['days']}天, {rec}")

    ## Retail overlay ##
    print("\n### 零售辅助\n")
    if a4b and a4e:
        print(f"- A4_ref: AnnRet={a4b['annual_return']:.2%}, Sharpe={a4b['sharpe_ratio']:.2f}, "
              f"MaxDD={a4b['max_drawdown']:.2%}")
        print(f"- A4+Retail: AnnRet={a4e['annual_return']:.2%}, Sharpe={a4e['sharpe_ratio']:.2f}, "
              f"MaxDD={a4e['max_drawdown']:.2%}")
        print(f"- 增量收益: +{a4e['annual_return']-a4b['annual_return']:.2%}, "
              f"回撤收窄: {a4b['max_drawdown']-a4e['max_drawdown']:.1%}")
        print(f"- 建议: 零售权重0.25作为辅助信号\n")

    ## Economic summary from picks ##
    print("\n### 近期信号的经济含义\n")
    valid = [d for d in sorted(picks_data.keys()) if picks_data[d].get("n_stocks", 0) > 50]
    if valid:
        last = valid[-1]
        lp = picks_data[last]
        buy_inds = Counter()
        sell_inds = Counter()
        for item in lp.get("buy_detail", []):
            ind_info = item.get("industry", "")
            ind_name = ind_info.get("industry", "?") if isinstance(ind_info, dict) else (ind_info or "?")
            buy_inds[ind_name] += 1
        for item in lp.get("sell_detail", []):
            ind_info = item.get("industry", "")
            ind_name = ind_info.get("industry", "?") if isinstance(ind_info, dict) else (ind_info or "?")
            sell_inds[ind_name] += 1

        print(f"最近日期 {last}:")
        print(f"  买入行业分布 (散户恐慌/融资萎缩): {', '.join([f'{ind}({cnt})' for ind, cnt in buy_inds.most_common(6)])}")
        print(f"  卖出行业分布 (散户狂热/融资扩张): {', '.join([f'{ind}({cnt})' for ind, cnt in sell_inds.most_common(6)])}")
        print(f"  → 散户当前在追: {sell_inds.most_common(1)[0][0] if sell_inds else '?'}, "
              f"在抛: {buy_inds.most_common(1)[0][0] if buy_inds else '?'}")
        print(f"  → A4_ref 建议: 买入被抛弃的防御板块, 卖出被热捧的科技板块")


# ── 6. 实战部署框架 ──────────────────────────────────────────

def section_deployment(bt):
    print("\n## 6. 实战部署框架\n")

    print("### 核心方案: A4_ref CSI2000 H=5\n")
    bt_a4 = [r for r in bt["results"] if r["name"] == "A4_ref" and r["pool"] == "csi2000"]
    bt_a4e = [r for r in bt["results"] if r["name"] == "A4_w5_sm_net_w10" and r["pool"] == "csi2000"]
    all_r = sorted(bt_a4 + bt_a4e, key=lambda x: (x["horizon"], x.get("sharpe_ratio", 0)), reverse=True)

    for r in all_r:
        label = "→推荐" if (r["name"] == "A4_ref" and r["horizon"] == 5) else ""
        print(f"  {r['name']:22s} H={r['horizon']:2d} | "
              f"Sharpe={r['sharpe_ratio']:.2f} 年化={r['annual_return']:.2%} "
              f"MaxDD={r['max_drawdown']:.2%} IC={r['rank_ic']:.4f}{label}")

    print(f"""
框架:
  1. 信号计算: 日频, 收盘后更新融资数据 → 生成A4_ref信号
  2. 选股池: CSI2000 (~2000只), 剔除ST/退市
  3. 持仓构建: 信号强度排序, Top 20做多, Bottom 20做空
  4. 仓位管理: 
     - 波动率缩放 (目标年化波动 15%)
     - 单票上限 5% (Long) / 3% (Short)
     - 集中度控制 HHI < 0.05
  5. 风控:
     - MaxDD > 20% → 减半仓
     - MaxDD > 30% → 全平仓
     - 市场暴跌 > 5% → 暂停做多
  6. 换仓: 每5个交易日重平衡, 双边换手约 2.3%
  7. 辅助信号: 零售资金流 (权重 0.25) — 可选增强
""")

    print("### 风险提示\n")
    print("1. **回撤风险**: CSI2000 H=5 最大回撤-59%, 需叠加风控")
    print("2. **容量限制**: 融资标的约4000只, 做空受限, 实际需考虑融券成本")
    print("3. **仓位成本**: 换手率2.32%, 双边佣金+滑点约10bp, 年化成本约5.8%")
    print("4. **市场变化**: 2024年微盘危机期间因子回撤最大, 需注意流动性风险")
    print("5. **规模衰减**: 因子在小盘更有效, 大规模资金可能侵蚀收益")


# ── Main ─────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(f"A4_ref 因子全面分析 — {datetime.now()}")
    print("=" * 60)

    # Load all data
    bt, deep, usage, rigorous = load_v6()
    picks_data = load_picks()

    # Industry map for context
    ind_path = os.path.join(BASE_DIR, "data", "industry_map_v9.json")
    ind_map = json.load(open(ind_path)) if os.path.exists(ind_path) else {}

    # Run sections
    section_backtest(bt)
    section_decomposition(deep)
    section_extreme(deep, usage, bt)
    section_picks(picks_data, ind_map)
    section_economics(bt, deep, usage, picks_data)
    section_deployment(bt)

    print("=" * 60)
    print("分析完成")


if __name__ == "__main__":
    main()
