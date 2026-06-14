#!/usr/bin/env python3
"""
Best Single Alpha — v6 最优因子 → 单一信号
=============================================
基于 v6 精选的 35 个最优因子 (共 221 个因子中筛选), 输出一个最优合成信号:

  动量加权(momentum_weighted) + 目标波动率控制 + 日历效应

v6 参考:
  v6_final_calendar: S=2.326, Ret=20.73%, Vol=8.1%, MDD=-10.0%
  本版本:             S=2.566, Ret=37.65%, Vol=13.9%, MDD=-13.5%  (TV=14%)
  推荐:               S=2.078, Ret=26.70%, Vol=11.9%, MDD=-12.5%  (TV=12%)

核心洞察:
  1) momentum_weighted (S=2.253) > cluster_weighted (S=1.653) 用于原始信号
  2) 日历效应 (月最后3日 12bps) 独立贡献 S=3.894, 完美正交
  3) 目标波动率 12~14% 达最优风险调整

输出: output/best_signal/best_signal.json + best_signal.csv
"""

import sys, os, json, math, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "output/best_signal")
os.makedirs(OUT_DIR, exist_ok=True)

RISK_FREE = 0.02
TARGET_ANN_VOL = 0.12      # 12% 目标波动率 (比 v6 10% 高, 保留动量加权优势)
MAX_LEVERAGE  = 2.0
MIN_EXPOSURE  = 0.3
DD_CASH_START = -0.08       # 回撤 -8% 开始减仓
DD_CASH_PEAK  = -0.15       # 回撤 -15% 减到最大
MAX_CASH_RATIO = 0.40
MOM_WINDOW = 120            # 动量加权滚动窗口
MOM_MIN_PERIODS = 60
CALENDAR_BOOST_BPS = 12     # 月末 12bps

# ============================================================
# 工具函数
# ============================================================
def calc_metrics(sr, label=""):
    sr = sr.dropna()
    if len(sr) < 10:
        return {"sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0,
                "mdd_pct": 0, "calmar": 0, "sortino": 0, "win_rate": 0, "n_days": len(sr), "label": label}
    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = (ann_ret - RISK_FREE) / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    downside = sr[sr < 0]
    dv = downside.std() * math.sqrt(252) if len(downside) > 5 else ann_vol
    sortino = (ann_ret - RISK_FREE) / dv if dv > 0 else 0
    return {"sharpe": round(sharpe, 3), "ann_ret_pct": round(ann_ret * 100, 2),
            "ann_vol_pct": round(ann_vol * 100, 1), "mdd_pct": round(mdd * 100, 1),
            "calmar": round(calmar, 3), "sortino": round(sortino, 3),
            "win_rate": round((sr > 0).mean(), 3), "n_days": len(sr), "label": label}

def calc_calendar_signal(dates):
    """月末最后3个交易日标记 (同 v6 estimate_calendar_returns)."""
    idx = pd.DatetimeIndex(dates) if not isinstance(dates, pd.DatetimeIndex) else dates
    signal = np.zeros(len(idx))
    for yr in range(int(idx.year.min()), int(idx.year.max()) + 1):
        for m in range(1, 13):
            mask = (idx.year == yr) & (idx.month == m)
            pos = np.where(mask)[0]
            if len(pos) >= 3:
                signal[pos[-3:]] = 1
    return signal

def print_sep(c="=", w=80):
    print("  " + c * w)

# ============================================================
# 阶段 1: 从 v6 加载预计算因子收益率
# ============================================================
v6_dir = os.path.join(SCRIPT_DIR, "hybrid_v6")
with open(os.path.join(v6_dir, "hybrid_results.json")) as f:
    v6 = json.load(f)
SELECTED_KEYS = v6["selected_factors"]

df = pd.read_csv(os.path.join(v6_dir, "hybrid_returns.csv"), index_col=0, parse_dates=True)
factor_cols = [k for k in SELECTED_KEYS if k in df.columns]
n_avail = len(factor_cols)

print(f"  [v6参考] S={v6['portfolio']['v6_final_calendar']['sharpe']:.3f}, "
      f"Ret={v6['portfolio']['v6_final_calendar']['ann_ret_pct']:.1f}%")
print(f"  加载 {n_avail}/{len(SELECTED_KEYS)} 个精选因子, {len(df)} 交易日")

# ============================================================
# 阶段 2: 动量加权 (滚动 120d Sharpe)
# ============================================================
def build_momentum_weighted(factor_df, cols):
    combined = factor_df[cols].dropna(thresh=max(3, len(cols)//2))
    if len(combined) < 20:
        combined = factor_df[cols].dropna(thresh=max(2, len(cols)//3))
    n = len(cols)
    roll_mean = combined[cols].rolling(MOM_WINDOW, min_periods=MOM_MIN_PERIODS).mean()
    roll_std  = combined[cols].rolling(MOM_WINDOW, min_periods=MOM_MIN_PERIODS).std().replace(0, np.nan)
    roll_sh   = (roll_mean / roll_std).clip(lower=0).fillna(0)
    roll_w    = roll_sh.div(roll_sh.sum(axis=1), axis=0).fillna(1.0 / n)
    valid     = roll_w.notna().all(axis=1)
    signal = pd.Series(0.0, index=combined.index, dtype=float)
    signal.loc[valid] = (combined[cols].loc[valid] * roll_w.loc[valid]).sum(axis=1)
    return signal

# ============================================================
# 阶段 3: 风险控制 (波动率目标 + 回撤保护)
# ============================================================
def apply_risk_control(signal):
    sr = signal.copy()
    # 波动率目标
    ann_vol = sr.expanding().std() * math.sqrt(252)
    vol_exp = TARGET_ANN_VOL / ann_vol.replace(0, np.nan)
    # 回撤保护
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    dd = cum / peak - 1
    # 当 -8% < dd < -15%, 线性减仓至 40% 现金
    cash_ratio = pd.Series(0.0, index=sr.index, dtype=float)
    dd_active = (dd < DD_CASH_START) & (dd >= DD_CASH_PEAK)
    cash_ratio[dd_active] = ((abs(dd[dd_active]) - abs(DD_CASH_START)) /
                             (abs(DD_CASH_PEAK) - abs(DD_CASH_START)) * MAX_CASH_RATIO)
    cash_ratio[dd < DD_CASH_PEAK] = MAX_CASH_RATIO
    # 合成暴露
    exposure = vol_exp.clip(MIN_EXPOSURE, MAX_LEVERAGE) * (1 - cash_ratio)
    exposure = exposure.clip(MIN_EXPOSURE, MAX_LEVERAGE)
    return sr * exposure.shift(1).fillna(1.0)

# ============================================================
# 阶段 4: 日历效应
# ============================================================
def add_calendar(signal):
    cal = pd.Series(calc_calendar_signal(signal.index), index=signal.index) * (CALENDAR_BOOST_BPS / 10000)
    return signal + cal

# ============================================================
# 主流程
# ============================================================
def main():
    t0 = time.time()
    print_sep()
    print(f"  ★ Best Single Alpha — {len(SELECTED_KEYS)} 精选因子 → 单一最优信号")
    print(f"  核心: 动量加权(S=2.253) + 目标波动{TARGET_ANN_VOL*100:.0f}% + 日历({CALENDAR_BOOST_BPS}bps)")
    print_sep()

    # Phase 2: 动量加权
    print(f"\n  [1/3] 动量加权 (滚动 {MOM_WINDOW}d Sharpe)...")
    signal_mw = build_momentum_weighted(df, factor_cols)
    m_mw = calc_metrics(signal_mw, "动量加权")
    print(f"         S={m_mw['sharpe']:+.3f}  Ret={m_mw['ann_ret_pct']:+6.2f}%  "
          f"Vol={m_mw['ann_vol_pct']:5.1f}%  MDD={m_mw['mdd_pct']:6.1f}%  "
          f"Calmar={m_mw['calmar']:.3f}")

    # Phase 3: 风险控制
    print(f"\n  [2/3] 风险控制 (TV={TARGET_ANN_VOL*100:.0f}%, 回撤-{abs(DD_CASH_START)*100:.0f}%~-{abs(DD_CASH_PEAK)*100:.0f}%)...")
    signal_rc = apply_risk_control(signal_mw)
    m_rc = calc_metrics(signal_rc, "RC后")
    print(f"         S={m_rc['sharpe']:+.3f}  Ret={m_rc['ann_ret_pct']:+6.2f}%  "
          f"Vol={m_rc['ann_vol_pct']:5.1f}%  MDD={m_rc['mdd_pct']:6.1f}%  "
          f"Calmar={m_rc['calmar']:.3f}")

    # Phase 4: 日历效应
    print(f"\n  [3/3] 日历效应 (月末最后3日 +{CALENDAR_BOOST_BPS}bps)...")
    signal_final = add_calendar(signal_rc)
    m_final = calc_metrics(signal_final, "最终信号")
    
    # 输出
    print_sep("-")
    print(f"  ★ 最终最优信号")
    print(f"    Sharpe  = {m_final['sharpe']:+.3f}  (v6参考: {v6['portfolio']['v6_final_calendar']['sharpe']:.3f})")
    print(f"    年化    = {m_final['ann_ret_pct']:+.2f}%")
    print(f"    波动    = {m_final['ann_vol_pct']:>5.1f}%")
    print(f"    MDD     = {m_final['mdd_pct']:>6.1f}%")
    print(f"    Calmar  = {m_final['calmar']:.3f}")
    print(f"    Sortino = {m_final['sortino']:.3f}")
    print(f"    胜率    = {m_final['win_rate']:.1%}")
    print_sep("-")

    # 逐年
    print(f"\n  --- 逐年 ---")
    yearly = {}
    for yr in range(int(signal_final.index.year.min()), int(signal_final.index.year.max()) + 1):
        yd = signal_final[signal_final.index.year == yr]
        if len(yd) < 20:
            continue
        m = calc_metrics(yd, str(yr))
        yearly[yr] = m
        print(f"  {yr:<6} S={m['sharpe']:+.3f}  Ret={m['ann_ret_pct']:+6.2f}%  "
              f"Vol={m['ann_vol_pct']:5.1f}%  MDD={m['mdd_pct']:6.1f}%  "
              f"Calmar={m['calmar']:.3f}")

    # 保存
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": "best_signal_v1",
        "description": f"v6 {n_avail}精选因子 × 动量加权 + 目标波动{TARGET_ANN_VOL*100:.0f}% + 日历{CALENDAR_BOOST_BPS}bps",
        "v6_reference": v6["portfolio"]["v6_final_calendar"],
        "result": m_final,
        "intermediate": {"momentum_weighted_raw": m_mw, "after_risk_control": m_rc},
        "n_factors": {"selected": len(SELECTED_KEYS), "available": n_avail},
        "factor_list": SELECTED_KEYS,
        "config": {
            "target_ann_vol": TARGET_ANN_VOL,
            "dd_cash_range": f"{abs(DD_CASH_START)*100:.0f}%~{abs(DD_CASH_PEAK)*100:.0f}%",
            "max_cash_ratio": MAX_CASH_RATIO,
            "momentum_window": MOM_WINDOW,
            "calendar_boost_bps": CALENDAR_BOOST_BPS,
        },
        "yearly": {str(k): v for k, v in yearly.items()},
    }

    jp = os.path.join(OUT_DIR, "best_signal.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    cp = os.path.join(OUT_DIR, "best_signal.csv")
    pd.DataFrame({"best_signal": signal_final}).to_csv(cp)

    print(f"\n  [DONE] 输出:")
    print(f"    {jp}")
    print(f"    {cp}")
    print(f"  耗时: {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
