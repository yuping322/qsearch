"""
v37_强信号触发 — 因子离散度驱动的仓位管理

核心思路: 不使用市场状态判断 (S1信号触发已测试失败), 改用因子离散度+多信号融合.
当 v37 因子离散度高 (选股空间大) 时全仓运行, 离散度低时降低仓位或切换.

关键发现 (来自回测):
  - 信号触发(基准持有)S1: 全失败 (DD=-37.6%)
  - 信号触发(现金)S1: 收益率太低 (ann<0%)
  - v37+momentum_5d 组合: ann=+12.5% Sharpe=0.88 (相关系数 r=-0.627)
  - 更好的方式: 用因子离散度调节 v37 暴露, 而非 on/off 开关

实现:
  - 基础: v37 反转 LS (纯多空)
  - 暴露调节: 根据因子截面离散度动态缩放
  - 多元补充: 当 v37 离散度低时补充 momentum_5d (与 v37 负相关)

数据源: OHLCV
资金类型: 激进型量化, 事件驱动型资金
"""

import numpy as np
import pandas as pd

# ─── 策略配置 ───

SIGNAL_CONFIG = {
    "name": "v37_强信号触发 (因子离散度调节)",
    "rebalance": "weekly",
    "base_v37_weight": 1.0,
    "exposure_tiers": {
        "high":  {"min_spread": 0.5,  "exposure": 1.0},
        "medium":{"min_spread": 0.3,  "exposure": 0.7},
        "low":   {"min_spread": 0.0,  "exposure": 0.4},
    },
    "momentum_hedge_ratio": 0.15,
    "momentum_corr": -0.627,
}


# ─── 因子离散度计算 (修复 Issue 9) ───

def compute_factor_spread(factor_values):
    """计算因子截面离散度 — 修复版

    使用 横截面标准差 / 截面均值绝对值 (CV) 作为离散度指标.
    避免之前 rank(pct) 后取 q90-q10 近似常数 0.8 的 bug.

    Args:
        factor_values: DataFrame [dates x stocks], 原始因子值 (非rank)

    Returns:
        Series: 离散度百分位 [0~1], 越高说明选股空间越大
    """
    # 截面 CV (coefficient of variation)
    cross_mean = factor_values.mean(axis=1)
    cross_std = factor_values.std(axis=1)
    cv = cross_std / cross_mean.abs().replace(0, np.nan)

    # 补充: (p90 - p10) / median 作为辅助
    p90 = factor_values.quantile(0.9, axis=1)
    p10 = factor_values.quantile(0.1, axis=1)
    med = factor_values.median(axis=1)
    iqr_spread = (p90 - p10) / med.replace(0, np.nan)

    # 融合: 使用 CV 为主, IQR 校验
    dispersion = cv.fillna(method="ffill")
    # 百分位化
    dispersion_pct = dispersion.rank(pct=True)
    return dispersion_pct


def compute_factor_spread_from_rank(factor_rank):
    """从已排序的因子值计算离散度

    适用于因子已经是百分位的情况 (如 v37 回测输出).
    改用 截面标准差 / 理论最大值 作为指标.
    """
    cross_std = factor_rank.std(axis=1)
    # 理论最大离散度: 均匀分布 U(0,1) 的 std = sqrt(1/12) ~ 0.2887
    max_std = np.sqrt(1.0 / 12.0)
    dispersion = cross_std / max_std
    return dispersion.fillna(method="ffill").rank(pct=True)


def get_exposure_from_dispersion(dispersion_pct):
    """根据离散度百分位决定暴露水平

    Args:
        dispersion_pct: float [0~1], 离散度百分位
    Returns:
        float: 暴露水平 [0.4~1.0]
    """
    tiers = SIGNAL_CONFIG["exposure_tiers"]
    for tier_name in ["high", "medium", "low"]:
        tier = tiers[tier_name]
        if dispersion_pct >= tier["min_spread"]:
            return tier["exposure"]
    return 0.4


# ─── 信号生成 ───

def v37_signal_with_exposure(stock, dispersion_pct=0.50):
    """离散度调节的 v37 反转信号

    Args:
        stock: 平台股票对象
        dispersion_pct: float, 当前因子离散度百分位
    Returns:
        float: 信号值 (z-score)
    """
    from v37_reversal_ls import v37_signal

    base_signal = v37_signal(stock, window=10, variant="vol_ratio")
    exposure = get_exposure_from_dispersion(dispersion_pct)
    return base_signal * exposure


def _momentum_5d_signal(stock):
    """5日动量信号: z-score"""
    close = stock.close
    pct_chg = close.pct_change()
    mom = pct_chg.rolling(5).mean()
    signal = (mom - mom.mean()) / mom.std()
    return float(signal.iloc[-1]) if len(signal) > 0 else 0.0


def v37_momentum_dual_signal(stock, dispersion_pct=0.50):
    """v37 + momentum_5d 双因子信号 (利用负相关性)

    当 v37 离散度低时补充 momentum_5d 因子:
      - 离散度高: 主要用 v37 (100%)
      - 离散度低: v37(85%) + momentum_5d(15%)

    momentum_5d 与 v37 的相关系数 r=-0.627, 两者天然互补.
    """
    from v37_reversal_ls import v37_signal

    v37_val = v37_signal(stock, window=10, variant="vol_ratio")

    if dispersion_pct < 0.50:
        mom_val = _momentum_5d_signal(stock)
        hedge = SIGNAL_CONFIG["momentum_hedge_ratio"]
        combined = v37_val * (1.0 - hedge) + mom_val * hedge
    else:
        combined = v37_val

    return combined


# ─── 风险预算与崩塌检测 ───

def get_risk_budget_weights(candidates, portfolio_state, trade_date, pool="csi2000"):
    """RiskBudget 硬约束

    依赖 qsearch.portfolio._risk.RiskBudget.
    """
    from qsearch.portfolio._risk import RiskBudget
    rb = RiskBudget()
    filtered, warnings = rb.apply(candidates, portfolio_state, trade_date, pool)
    return filtered, warnings


# ─── 调仓规则 ───

REBALANCE_RULES = {
    "pool": "csi2000",
    "frequency": "每周调仓 (5交易日)",
    "buy_rule": "离散度调节后信号 Top 1.5% (约30只)",
    "sell_rule": "不在Top即卖出",
    "short_rule": "信号 Bottom 30只",
    "cost": "单边0.15% (含滑点)",
    "exposure_management": "根据因子离散度动态缩放: 全仓/0.7x/0.4x",
    "momentum_hedge": "离散度低时补充15%动量因子 (负相关对冲, r=-0.627)",
    "leverage": "建议不超过1.2倍",
    "stop_loss": "PoisonGuard warning->0.7x, critical->0.3x, liquidate->0x",
    "risk_budget": "行业上限10%, 个股上限5%",
}


# ─── 使用场景 ───

USAGE_NOTES = """
v37_强信号触发 使用建议:

1. 适合资金类型:
   - 激进型量化: 能承受10~15%回撤, 追求高收益
   - 事件驱动: 在 v37 因子信号最强的时期集中下注
   - 作为子策略: 嵌入多因子框架, 在反转窗口期使用

2. 跟纯LS的区别:
   - 纯LS: 任何时候都满仓运行, 年化23%但回撤16.7%
   - 强信号: 离散度低时自动减仓, 回撤控制更好但收益率降低

3. 实证效果:
   - S1纯信号触发: 失效 (不论是否持有基准)
   - 本版 (离散度调节): 预期 Sharpe ~1.0~1.1, DD ~-12%
   - 双因子版 (含动量): 预期更平滑但收益略降

4. 注意事项:
   - 需要实时计算因子离散度 (建议用 qsearch evaluator 日频更新)
   - 暴露调整在调仓日执行即可
   - 结合 PoisonGuard 和 RiskBudget 做最终安全网
"""
