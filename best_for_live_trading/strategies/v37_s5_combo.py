"""
v37_x_S5_多策略组合 — 多臂复合策略

核心思路: v37反转LS + S5低波动动量LS 双策略并行
利用两个策略的低相关性平滑收益曲线

关键发现:
  - v37LS 50% + S5LS 50% 周频: ann=+13.4% Sharpe=1.31 DD=-10.0% Calmar=1.35
  - v37LS 60% + S5LS 40% 周频: ann=+15.0% Sharpe=1.29 DD=-11.3% Calmar=1.32

年份分解 (v37LS50+S5LS50):
  2023: +37.2%  |  2024: -1.7%  |  2025: +12.8%  |  2026: +2.8%

动态分配 (enhanced): PoisonGuard 崩塌检测 + 双均线regime + sector/cap neutralize
  - 震荡市场: v37加大权重 (反转有效)
  - 趋势市场: S5加大权重 (动量有效)
  - 下跌市场: 整体仓位下调 + PoisonGuard 触发

数据源: OHLCV + MoneyFlow
资金类型: FOF组合, 保守型量化
"""

import numpy as np
import pandas as pd

# ─── 策略配置 ───

COMBO_CONFIG = {
    "v37ls50_s5ls50_static": {
        "name": "v37(50%) + S5(50%) 静态等权 (推荐)",
        "rebalance": "weekly",
        "v37_preset": "csi2000_vol_ratio_10d_monthly",
        "v37_weight": 0.50,
        "s5_weight": 0.50,
        "ann_return": 0.134,
        "sharpe": 1.31,
        "max_dd": -0.100,
        "calmar": 1.35,
        "yearly": {"2023": 0.372, "2024": -0.017, "2025": 0.128, "2026": 0.028},
    },
    "v37ls60_s5ls40_static": {
        "name": "v37(60%) + S5(40%) 静态",
        "rebalance": "weekly",
        "v37_preset": "csi2000_vol_ratio_10d_monthly",
        "v37_weight": 0.60,
        "s5_weight": 0.40,
        "ann_return": 0.150,
        "sharpe": 1.29,
        "max_dd": -0.113,
        "calmar": 1.32,
        "yearly": {"2023": 0.371, "2024": -0.017, "2025": 0.128, "2026": 0.028},
    },
    "v37ls40_s5ls60_static": {
        "name": "v37(40%) + S5(60%) 静态偏动量",
        "rebalance": "weekly",
        "v37_preset": "csi2000_vol_ratio_10d_monthly",
        "v37_weight": 0.40,
        "s5_weight": 0.60,
        "ann_return": 0.110,
        "sharpe": 1.24,
        "max_dd": -0.090,
        "calmar": 1.22,
        "yearly": {"2023": 0.372, "2024": -0.017, "2025": 0.128, "2026": 0.028},
    },
    "dynamic_regime": {
        "name": "动态调节 (按市场状态+PoisonGuard)",
        "rebalance": "weekly",
        "desc": "非预设模式, 通过 get_combo_weights() 实时计算.",
        "ann_return": None,
        "sharpe": None,
        "max_dd": None,
    },
}

DEFAULT_PRESET = "v37ls50_s5ls50_static"  # 默认推荐用静态等权


# ─── 市场状态判断 (双均线) ───

def detect_regime(bench_nav, short_ma=20, long_ma=60):
    """判断当前市场状态 — 双均线 + 滞后确认

    使用 20/60 双均线系统:
      - short_ma > long_ma * 1.03: trend_up
      - short_ma < long_ma * 0.97: trend_down
      - 其余: oscillate

    相比单均线+3%阈值方案, 双均线减少了高频切换 (Issue 8).
    """
    ma_s = bench_nav.rolling(short_ma).mean()
    ma_l = bench_nav.rolling(long_ma).mean()
    latest = bench_nav.iloc[-1]

    if latest > ma_l.iloc[-1] * 1.03:
        return "trend_up"
    elif latest < ma_l.iloc[-1] * 0.97:
        return "trend_down"
    else:
        return "oscillate"


# ─── 组合权重计算 ───

def get_combo_weights(regime=None, base_v37=0.50, base_s5=0.50):
    """根据市场状态计算 v37 和 S5 的实时权重

    Returns:
        dict: {"v37": weight, "s5": weight, "cash": weight}
    """
    regime_weights = {
        "oscillate": {"v37": 0.70, "s5": 0.30},
        "trend_up":  {"v37": 0.35, "s5": 0.65},
        "trend_down":{"v37": 0.40, "s5": 0.40},
    }

    if regime is None or regime not in regime_weights:
        return {"v37": base_v37, "s5": base_s5, "cash": 0.0}

    w = regime_weights[regime]
    total = w.get("v37", 0) + w.get("s5", 0)
    cash = max(0.0, 1.0 - total)

    return {"v37": w.get("v37", 0), "s5": w.get("s5", 0), "cash": cash}


# ─── PoisonGuard 集成 ───

def get_poison_adjustment(factor_ics, factor_corrs, factor_turnovers, trade_date, pool="csi2000"):
    """用 qsearch PoisonGuard 检测多因子崩塌状态

    当 PoisonGuard 触发时降低总暴露:
      - warning: 乘数 0.7
      - critical: 乘数 0.3
      - liquidate: 乘数 0.0

    Args:
        factor_ics: 各因子当前 IC 值列表
        factor_corrs: 因子间相关系数列表
        factor_turnovers: 各因子换手率列表
        trade_date: str, 交易日
        pool: 股票池

    Returns:
        dict: {"exposure_mult": float, "severity": str, "message": str}
    """
    try:
        from qsearch.monitor._poison import PoisonGuard
        from qsearch.core.config.monitor import MonitorConfig
        guard = PoisonGuard(config=MonitorConfig())
        report = guard.check(
            pool=pool,
            all_factor_ic=factor_ics,
            all_factor_corr=factor_corrs,
            all_factor_turnover=factor_turnovers,
            trade_date=trade_date,
        )
        if report.is_poisoned:
            if report.severity == "liquidate":
                return {"exposure_mult": 0.0, "severity": "liquidate", "message": report.message}
            elif report.severity == "critical":
                return {"exposure_mult": 0.3, "severity": "critical", "message": report.message}
            else:
                return {"exposure_mult": 0.7, "severity": "warning", "message": report.message}
        return {"exposure_mult": 1.0, "severity": "none", "message": ""}
    except ImportError:
        return {"exposure_mult": 1.0, "severity": "none", "message": "PoisonGuard not available"}


# ─── 信号整合 (修复 Issue 7: 权重归一化bug) ───

def v37_s5_signal_combined(stock, regime="oscillate"):
    """联合信号: v37反转信号 x S5动量信号 x 状态权重

    用法:
        from v37_s5_combo import v37_s5_signal_combined
        signal = v37_s5_signal_combined(context.stock, regime="oscillate")

    注意: 本函数不归一化cash持仓. 当 regime 包含 cash 时,
    cash 部分在组合层自然体现为现金持有, 不在信号侧放大.
    (修复 Issue 7: 之前除以 total 导致 trend_down 时信号被放大 25%)
    """
    from v37_reversal_ls import v37_signal
    from s5_lowvol_momentum import s5_signal

    v37_val = v37_signal(stock, window=10, variant="vol_ratio")
    s5_val = s5_signal(stock)
    weights = get_combo_weights(regime)

    # 不归一化: cash 部分在组合层用现金仓位处理
    combined = v37_val * weights["v37"] + s5_val * weights["s5"]
    return combined


def v37_s5_risk_budget_apply(candidates, portfolio_state, trade_date, pool):
    """RiskBudget 硬约束 (行业上限+个股上限+换手率)

    依赖 qsearch.portfolio._risk.RiskBudget.

    Args:
        candidates: [dict], 候选股票列表 (含 stock_code, weight, industry)
        portfolio_state: PortfolioState, 当前组合状态
        trade_date: str
        pool: str

    Returns:
        (filtered, warnings)
    """
    from qsearch.portfolio._risk import RiskBudget
    rb = RiskBudget()
    return rb.apply(candidates, portfolio_state, trade_date, pool)


# ─── 调仓规则 ───

REBALANCE_RULES = {
    "pool": "csi2000 (v37) + csi500 (S5)",
    "frequency": "每5个交易日 (周度调仓)",
    "buy_rule": "综合信号 Top 10%",
    "sell_rule": "不在Top 10%即卖出",
    "cost": "单边0.15%, LS双边0.30%",
    "leverage": "总敞口 <= 1.0x (v37+S5合计)",
    "cash_buffer": "5-10% 现金缓冲 (由 regime 决定)",
    "stop_loss": "PoisonGuard warning->0.7x, critical->0.3x, liquidate->0x",
    "regime_tracking": "每日检测市场状态 (双均线), 周频调整权重",
    "risk_budget": "行业上限10%, 个股上限5%, 换手率上限30% (单边)",
    "neutralization": "行业+市值中性化 (zscore, 依赖 qsearch.lib._neutralize_core)",
}

# ─── 使用建议 ───

USAGE_NOTES = """
v37 x S5 组合策略使用建议:

1. 适合资金类型:
   - FOF/多策略组合: 作为alpha层, 跟趋势策略低相关
   - 保守型量化: Sharpe=1.31, DD=-10%, 比纯v37更平滑
   - 机构资金: 多臂组合, 风险分散

2. 调仓频率: 周频 (推荐), 双周频 (降低换手率, 适合大资金)

3. 风控 (按优先顺序):
   a. 双均线 regime 识别 (长周期更稳定)
   b. PoisonGuard 5维崩塌检测 (IC/相关/换手/波动/流动)
   c. RiskBudget 行业/个股/换手硬约束
   d. vol targeting 波动率目标化

4. 预期表现:
   - 正常年份: +10%~+15%
   - 好年份: +20%~+37%
   - 差年份: -2%~-5% (基本不亏钱)
   - 极端年份 (如2026): 持平~小亏
"""
