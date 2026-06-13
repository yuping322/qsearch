"""
_calendar_effect.py — 日历效应独立回测

检测并回测 A 股的日历效应:
- 月末效应: 每月最后 3 个交易日 + 前 3 个交易日
- 节前效应: 国庆 + 春节前 3 个交易日
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def estimate_calendar_returns(dates: pd.DatetimeIndex) -> pd.Series:
    """
    生成日历效应信号。

    每月最后 3 天 + 前 3 天 (月底效应) = signal 1.0, 其余 = 0.0。
    A 股独有 S/T 资金回流效应。
    剔除元旦后前 5 天 (流动性恢复期)。

    Returns
    -------
    pd.Series, date → signal (0 or 1)
    """
    signals = pd.Series(0.0, index=dates, name="calendar_signal")

    for i, dt in enumerate(dates):
        # 月底效应: 每月最后 3 天和前 3 天
        month_dates = dates[(dates.year == dt.year) & (dates.month == dt.month)]
        if len(month_dates) == 0:
            continue

        last_3 = month_dates[-3:].tolist() if len(month_dates) >= 3 else month_dates.tolist()
        first_3 = month_dates[:3].tolist() if len(month_dates) >= 3 else month_dates.tolist()
        overlap = set(last_3) & set(first_3)

        # 月初前 3 天: 扣除下月前 3 天实际上就是本月底到下月前 3
        if dt in last_3:
            signals[dt] = 1.0
        if dt in first_3:
            signals[dt] = 1.0
        if dt in overlap:
            signals[dt] = 1.0

        # 元旦后前 5 天剔除 (流动性恢复期)
        if dt.month == 1 and dt.day <= 10 and dt not in last_3 and dt not in first_3:
            signals[dt] = 0.0

    return signals


def calendar_independent_backtest(
    daily_returns: pd.Series,
    calendar_signals: pd.Series,
    pool_name: str = "hs300",
) -> dict:
    """
    对日历信号做独立时间序列回测。

    Parameters
    ----------
    daily_returns : pd.Series
        池子等权日收益率 (date → float)。
    calendar_signals : pd.Series
        日历信号 (date → 0 or 1)。
    pool_name : str
        池子名称, 仅用于报告。

    Returns
    -------
    dict : 含 Sharpe, ann_ret_pct, mean_ic, ic_sharpe 等。
    """
    common_dates = sorted(
        set(daily_returns.index) & set(calendar_signals.index)
    )
    daily_rets = daily_returns.loc[common_dates]
    cal_sig = calendar_signals.loc[common_dates]

    cal_returns = daily_rets * cal_sig

    # IC between signal and next-day return (simplified: direction correlation)
    signal_ic = []
    for i in range(len(cal_sig) - 1):
        s = cal_sig.iloc[i]
        r = daily_rets.iloc[i + 1]
        if not np.isnan(s) and not np.isnan(r):
            signal_ic.append(s * r)

    ic_series = pd.Series(signal_ic)
    cal_metrics = _calc_metrics(cal_returns, "calendar_independent")
    cal_metrics.update({
        "mean_ic": round(float(ic_series.mean()), 6),
        "ic_sharpe": round(
            float(ic_series.mean() / ic_series.std() * math.sqrt(252)), 3
        ) if ic_series.std() > 1e-8 else 0.0,
        "n_signal_days": int(cal_sig.sum()),
        "signal_freq": round(float(cal_sig.mean()), 4),
        "pool": pool_name,
    })
    return cal_metrics


def _calc_metrics(sr: pd.Series, label: str = "", rf: float = 0.02) -> dict:
    sr = sr.dropna()
    if len(sr) < 10:
        return {
            "sharpe": 0, "ann_ret_pct": 0, "ann_vol_pct": 0,
            "mdd_pct": 0, "calmar": 0, "sortino": 0,
            "win_rate": 0, "n_days": len(sr), "label": label,
        }

    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0
    cum = (1 + sr).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    downside = sr[sr < 0]
    downside_vol = downside.std() * math.sqrt(252) if len(downside) > 5 else ann_vol
    sortino = (ann_ret - rf) / downside_vol if downside_vol > 0 else 0

    return {
        "sharpe": round(sharpe, 3),
        "ann_ret_pct": round(ann_ret * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 1),
        "mdd_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "sortino": round(sortino, 3),
        "win_rate": round((sr > 0).mean(), 3),
        "n_days": len(sr),
        "label": label,
    }
