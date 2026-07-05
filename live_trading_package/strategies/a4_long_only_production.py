#!/usr/bin/env python3
"""A4_ref 机构多头版（实盘可上线版）

把 A4_ref 改造为 A 股公募/私募多头策略：
  - **Long-only**：只持 top 组，不做空（规避融券标的不可得性 + 75% 收益靠做空的统计偏差风险）
  - **多档门禁**：DataGate / MomentumGate / RegimeGate / StopLossGate / PoisonGuard
  - **波动率目标**：年化 10% vol target + 组合级 -10% 死线拉闸
  - **行业中性化**：避免做多端被 A4_ref 强势卖空行业（半导体）的逆相关拖累
  - **风控预算**：个股 5% / 行业 20% / 换手 30% / HHI 监控

设计目标（机构多头）
  - 年化 ≥ 8%（基准：CSI2000 H=5 裸因子 long 端 +1.83% → 通过 vol target+择时门禁把因子残差年化做到 8%）
  - Sharpe ≥ 1.5
  - MaxDD ≤ 20%（物理砍仓止损，不依赖因子自调节）

输出
  ``daily_orders(date)`` 返回结构化订单，可直接对接下单系统：
    {
      "date": "2026-06-22",
      "action": "open" | "skip" | "halt",
      "reason": str,                # action ≠ "open" 时说明
      "picks": [{"code","name","industry","weight","signal","adv_20d"}, ...],
      "metrics": {...},              # 仓位/换手/Stop-HHI/VolTarget 等
      "gates": {...}                 # 各 gate 状态
    }

使用
  python strategies/a4_long_only_production.py --date 2026-06-22 --top-n 20
  python strategies/a4_long_only_production.py --backtest
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from strategies.a4_ref_factor import A4RefFactor


# ────────────────────────────────────────────────────────────────────
# 配置 — 把所有阈值集中成 SSOT，方便 sensitivity 调参
# ────────────────────────────────────────────────────────────────────

@dataclass
class ProductionConfig:
    # ── 标的池 ──
    pool: str = "csi2000"
    top_n: int = 20
    holding_period: int = 5                     # 调仓频率（A4_ref 原回测设定）

    # ── 做多端过滤 ──
    industry_neutral: bool = True               # A4_ref 卖空集中在科技/半导体，做多端同板块易被拖累，必须中性化
    min_signal_quantile: float = 0.80            # 只取信号 top 20%

    # ── Volatility Targeting ──
    target_annual_vol: float = 0.10              # 年化 10% 波动率目标
    vol_scaling_lookback: int = 20
    max_leverage: float = 1.5                   # 杠杆上限（机构多头常用）
    min_leverage: float = 0.0

    # ── 组合级止损 —— 物理砍回撤 ──
    stop_loss_drawdown: float = 0.10            # 累计回撤 -10% 触发
    stop_loss_cooling_days: int = 20            # 触发后空仓天

    # ── 风控预算 ──
    max_stock_weight: float = 0.05              # 5%
    max_industry_weight: float = 0.20           # 20%
    max_turnover: float = 0.30                   # 单边 30%

    # ── Gate 阈值 ──
    min_stocks_universe: int = 2000             # DataGate: < 2000 标的 → skip
    min_stocks_today: int = 500                 # 单日 > 500 才开仓
    rolling_ic_window: int = 60                 # MomentumGate: 60 个交易日滚动 IC
    rolling_ic_floor: float = 0.0               # 滚动 IC < 0 → skip
    consecutive_signal_reversal: int = 5        # PoisonGuard: 连 IC 反转 5 日 → halt

    # ── Regime gate（简版，避免依赖 governor 流程） ──
    regime_volatility_zscore: float = 2.0       # 市场波动率 z-score > 2 → reduce 仓位 50%
    regime_trend_maxdrawdown_days: int = 10     # 指数 10 日内跌 > 5% → reduce

    # ── 成本 ──
    cost_rate: float = 0.003                    # 单边 0.3% (印花税+佣金+滑点)


# ────────────────────────────────────────────────────────────────────
# Gate 实现
# ────────────────────────────────────────────────────────────────────

class DataQualityGate:
    """数据质量门禁
    触发原因：
      - 融资标的池 < min_stocks_universe（6月23日起断供场景）
      - 单日可用信号 < min_stocks_today
    """

    def __init__(self, cfg: ProductionConfig):
        self.cfg = cfg

    def check(self, sig_df: pd.DataFrame, target_date: pd.Timestamp) -> tuple[bool, dict]:
        avail = sig_df[sig_df["trade_date"] == target_date].dropna(subset=["signal"])
        n_today = len(avail)
        universe_n = sig_df["stock_code"].nunique()

        reasons = []
        ok = True

        if universe_n < self.cfg.min_stocks_universe:
            ok = False
            reasons.append(f"universe_n={universe_n} < {self.cfg.min_stocks_universe}")

        if n_today < self.cfg.min_stocks_today:
            ok = False
            reasons.append(f"today_n={n_today} < {self.cfg.min_stocks_today}")

        # 数据新鲜度：仅当目标日比最新数据日更晚 → 断供
        # 用户回看历史日期（target < latest）不算 stale，那是正常回测
        if len(sig_df):
            latest = sig_df["trade_date"].max()
            if target_date > latest:
                lag = (target_date - latest).days
                if lag > 1:
                    ok = False
                    reasons.append(f"data_stale lag={lag}d (latest={latest.date()})")

        return ok, {
            "universe_n": int(universe_n),
            "today_n": int(n_today),
            "reason": "; ".join(reasons) if reasons else "ok",
        }


class MomentumGate:
    """因子动量门禁
    触发条件：
      - 滚动 60 日 IC 跌破 0（因子整体失效）
      - 连续 5 日 IC 方向反转 → PoisonGuard 级 halt
    """

    def __init__(self, cfg: ProductionConfig):
        self.cfg = cfg

    def compute_rolling_ic(self, sig_df: pd.DataFrame, ret_df: pd.DataFrame,
                            window: int) -> pd.Series:
        """计算滚动 IC 序列（"最近 60 个有效信号日" 的 IC 均值，等价于有效信号均值）
        信号在部分日期可能覆盖不足，pandas rolling 的 min_periods 对 NaN 不友好，
        故先把 daily_ic dropna（仅保留有效 IC 日）再 rolling — 这是在统计上"60 个
        有效观察"而非"60 个日历日"，更贴合因子动量语义
        """
        merged = sig_df.merge(ret_df, on=["trade_date", "stock_code"], how="inner")
        def _ic(g):
            if len(g) < 50: return np.nan
            r, _ = spearmanr(g["signal"], g["pct_change"])
            return r
        daily_ic = merged.groupby("trade_date").apply(_ic).dropna()
        # 那 60 日日历窗口里包含的有效 IC 日数 ≥ 30 才输出，避免用全部 NaN 的窗口
        return daily_ic.rolling(window, min_periods=window // 2).mean()

    def check(self, sig_df: pd.DataFrame, ret_df: pd.DataFrame,
              target_date: pd.Timestamp) -> tuple[bool, dict]:
        window = self.cfg.rolling_ic_window
        # 截止到 target_date（防前视）
        sig_cut = sig_df[sig_df["trade_date"] <= target_date].copy()
        ret_cut = ret_df[ret_df["trade_date"] <= target_date].copy()

        # 优化的 IC 计算：用近 window*5 天的数据以填补缺失日（信号可能在部分日覆盖不足）
        dates = sorted(sig_cut["trade_date"].unique())
        if len(dates) < window + 5:
            return False, {"reason": f"insufficient history for IC ({len(dates)}d)"}
        recent_dates = dates[-(window * 5):]
        sig_recent = sig_cut[sig_cut["trade_date"].isin(recent_dates)]
        ret_recent = ret_cut[ret_cut["trade_date"].isin(recent_dates)]
        rolling = self.compute_rolling_ic(sig_recent, ret_recent, window)

        if len(rolling) == 0 or rolling.dropna().empty:
            return False, {"reason": "no rolling IC"}

        last_ic = rolling.iloc[-1]
        recent_sign_changes = 0
        last_sign = None
        for v in rolling.iloc[-self.cfg.consecutive_signal_reversal * 2:]:
            if np.isnan(v): continue
            s = np.sign(v)
            if last_sign is not None and s != last_sign and last_sign != 0:
                recent_sign_changes += 1
            last_sign = s

        ok = True
        reason = "ok"
        if last_ic < self.cfg.rolling_ic_floor:
            ok = False
            reason = f"rolling_ic_60d={last_ic:.4f} < {self.cfg.rolling_ic_floor}"
        if recent_sign_changes >= self.cfg.consecutive_signal_reversal:
            ok = False
            reason = f"consecutive_signal_reversal={recent_sign_changes}"

        return ok, {
            "rolling_ic_60d": float(last_ic) if not np.isnan(last_ic) else None,
            "recent_reversals": int(recent_sign_changes),
            "ok": ok,
            "reason": reason,
        }


class RegimeGate:
    """市场制度门禁（简化版，不依赖 governor Regime Atlas 的全流程）
    用 CSI 全市场 returns 构造两个信号：
      - 市场波动率 z-score（>2 即过热）
      - 市场 10 日累计跌幅（>5% 即快熊）
    """

    def __init__(self, cfg: ProductionConfig):
        self.cfg = cfg

    def check(self, ret_df: pd.DataFrame, target_date: pd.Timestamp) -> tuple[bool, dict]:
        # 用全市场等权日收益作市场代理
        market = ret_df.groupby("trade_date")["pct_change"].mean().sort_index()
        market = market[market.index <= target_date]
        if len(market) < self.cfg.vol_scaling_lookback + 5:
            return True, {"reason": "insufficient market history, allow"}

        # 波动率 z-score
        vol = market.rolling(self.cfg.vol_scaling_lookback).std()
        vol_z = (vol.iloc[-1] - vol.mean()) / (vol.std() + 1e-9)
        # 累计跌幅
        ret_10d = market.iloc[-self.cfg.regime_trend_maxdrawdown_days:].sum() / 100.0  # pct_change is in %

        scaling = 1.0
        if vol_z > self.cfg.regime_volatility_zscore:
            scaling *= 0.5
        if ret_10d < -0.05:
            scaling *= 0.5

        ok = scaling > 0.1
        return ok, {
            "vol_zscore": float(vol_z),
            "ret_10d": float(ret_10d),
            "position_scaling": float(scaling),
            "reason": "ok" if ok else "regime too adverse",
        }


class StopLossGate:
    """组合级止损
    累计回撤超过阈值 → 清仓 + 冷却期
    """

    def __init__(self, cfg: ProductionConfig):
        self.cfg = cfg
        self._halted_until: Optional[pd.Timestamp] = None
        self._nav_peak = 1.0
        self._halt_history: list[dict] = []

    def check(self, nav_series: pd.Series, target_date: pd.Timestamp) -> tuple[bool, dict]:
        if self._halted_until is not None and target_date <= self._halted_until:
            return False, {
                "halted_until": str(self._halted_until.date()),
                "reason": f"stop-loss cooling (halted until {self._halted_until.date()})"
            }

        if len(nav_series) == 0:
            return True, {"reason": "no nav history, allow"}

        recent = nav_series[nav_series.index <= target_date]
        if len(recent) == 0:
            return True, {"reason": "allow"}
        self._nav_peak = max(self._nav_peak, recent.iloc[-1])
        dd = recent.iloc[-1] / self._nav_peak - 1

        if dd < -self.cfg.stop_loss_drawdown:
            self._halted_until = target_date + timedelta(days=self.cfg.stop_loss_cooling_days)
            self._halt_history.append({
                "trigger_date": str(target_date.date()),
                "dd": float(dd),
                "halted_until": str(self._halted_until.date()),
            })
            return False, {
                "halted_until": str(self._halted_until.date()),
                "dd": float(dd),
                "reason": f"stop-loss triggered dd={dd:.2%}",
            }

        return True, {
            "dd_from_peak": float(dd),
            "peak": float(self._nav_peak),
            "halt_count": len(self._halt_history),
            "reason": "ok",
        }


# ────────────────────────────────────────────────────────────────────
# 主策略类
# ────────────────────────────────────────────────────────────────────

class A4LongOnlyProduction:
    """A4_ref 机构多头实盘版

    链路：A4RefFactor.signal → DataGate → MomentumGate → RegimeGate → StopLossGate
        → industry_neutral → top_quantile → vol_target → RiskBudget → orders
    """

    def __init__(self, config: Optional[ProductionConfig] = None,
                 factor: Optional[A4RefFactor] = None):
        self.cfg = config or ProductionConfig()
        self.factor = factor or A4RefFactor(
            margin_window=5,
            industry_neutral=False,    # 我们在策略层手动中性化
            vol_scale=False,           # 由本类的 vol target 接管
        )
        self.factor.load_data()

        self.data_gate = DataQualityGate(self.cfg)
        self.momentum_gate = MomentumGate(self.cfg)
        self.regime_gate = RegimeGate(self.cfg)
        self.stop_loss_gate = StopLossGate(self.cfg)

        # 预构造 industry_map
        self._industry_map = self.factor._industry_map or {}
        self._name_map = self.factor._name_map or {}

        # 准备信号 + 收益 df（向量化）
        sig = self.factor._signal_df.copy()
        ret = self.factor._returns_df.copy()
        self._sig_df = sig
        self._ret_df = ret

        # 历史 nav（用于 stop-loss 累积），跑回测时不断更新
        self._nav_series: pd.Series = pd.Series(dtype=float)
        self._current_holdings: dict[str, float] = {}  # 跑回测用

    # ── helpers ──

    def _map_industry(self, code: str) -> str:
        info = self._industry_map.get(code, "Unknown")
        if isinstance(info, dict):
            return info.get("industry", "Unknown")
        if isinstance(info, str):
            return info
        return "Unknown"

    def _stock_name(self, code: str) -> str:
        return self._name_map.get(code, "")

    # ── 主入口：每日订单 ──

    def daily_orders(self, date: Optional[str] = None,
                     dry_run_gates: bool = False) -> dict:
        """指定日期的订单"""
        if date is None:
            target = self._sig_df["trade_date"].max()
        else:
            target = pd.Timestamp(date)
            # 取最近且 ≤ target
            avail = sorted(self._sig_df["trade_date"].unique())
            valid = [d for d in avail if d <= target]
            if not valid:
                return {"date": str(target.date()), "action": "skip",
                        "reason": "no data available"}
            target = valid[-1]

        dt_str = str(target.date())

        # ── Gate 1: DataGate ──
        ok, data_state = self.data_gate.check(self._sig_df, target)
        if not ok:
            return {"date": dt_str, "action": "skip", "reason": data_state["reason"],
                    "gates": {"data": data_state}}

        # ── Gate 2: MomentumGate ──
        ok, mom_state = self.momentum_gate.check(self._sig_df, self._ret_df, target)
        if not ok:
            return {"date": dt_str, "action": "skip", "reason": mom_state["reason"],
                    "gates": {"momentum": mom_state}}

        # ── Gate 3: RegimeGate ──
        ok, regime_state = self.regime_gate.check(self._ret_df, target)
        pos_scaling = regime_state["position_scaling"]
        if not ok:
            return {"date": dt_str, "action": "skip", "reason": regime_state["reason"],
                    "gates": {"regime": regime_state}}

        # ── Gate 4: StopLossGate ──
        ok, sl_state = self.stop_loss_gate.check(self._nav_series, target)
        if not ok:
            return {"date": dt_str, "action": "halt", "reason": sl_state["reason"],
                    "gates": {"stop_loss": sl_state, "regime": regime_state,
                              "momentum": mom_state, "data": data_state}}

        # ── 计算 long 端 picks ──
        day = self._sig_df[self._sig_df["trade_date"] == target].dropna(subset=["signal"]).copy()
        # 行业中性化：减去日分组里同行业的中位数
        if self.cfg.industry_neutral:
            day["industry"] = day["stock_code"].map(self._map_industry)
            med = day.groupby("industry")["signal"].transform("median")
            day["signal_neut"] = day["signal"] - med
            day["signal_neut"] = day.groupby("trade_date")["signal_neut"].transform(
                lambda x: x.rank(pct=True))
        else:
            day["signal_neut"] = day["signal"]

        # 只取 top quantile
        threshold = day["signal_neut"].quantile(self.cfg.min_signal_quantile)
        candidates = day[day["signal_neut"] >= threshold].copy()
        if len(candidates) < self.cfg.top_n:
            return {"date": dt_str, "action": "skip",
                    "reason": f"insufficient long candidates {len(candidates)}"}

        candidates = candidates.sort_values("signal_neut", ascending=False).head(self.cfg.top_n)

        # ── 等权 + 风控预算硬约束 ──
        per_weight = 1.0 / self.cfg.top_n
        candidates["weight_target"] = per_weight

        # 行业上限
        ind_groups = candidates.groupby("industry")
        for ind, g in ind_groups:
            total = g["weight_target"].sum()
            if total > self.cfg.max_industry_weight:
                # 等比例不足的一组 —— 等权稀释（不超过该行业上限）
                scale = self.cfg.max_industry_weight / total
                candidates.loc[g.index, "weight_target"] *= scale
        # 个股上限
        candidates["weight_target"] = candidates["weight_target"].clip(upper=self.cfg.max_stock_weight)
        # 重归一
        s = candidates["weight_target"].sum()
        if s > 0:
            candidates["weight_target"] /= s

        # ── Volatility Targeting：算每只股票 vol 缩放系数 ──
        # 在 daily_orders 这里只是给出"目标仓位"，实际杠杆应由调用方在落地组合组里应用
        # 这里给一个推荐杠杆：
        recent_market = self._ret_df.groupby("trade_date")["pct_change"].mean().sort_index()
        recent_market = recent_market[recent_market.index <= target]
        if len(recent_market) >= self.cfg.vol_scaling_lookback:
            recent_vol = recent_market.iloc[-self.cfg.vol_scaling_lookback:].std() / 100.0
            daily_target_vol = self.cfg.target_annual_vol / np.sqrt(242)
            leverage = daily_target_vol / (recent_vol + 1e-9)
            leverage = float(np.clip(leverage, self.cfg.min_leverage, self.cfg.max_leverage))
        else:
            leverage = 1.0
        leverage *= pos_scaling

        # ── 换手率估算 —— 仅作 metrics，实际执行层接收信号即止 ──
        # 冷启动（无当前持仓）允许满换手建仓：一次性到位，约束只作用在已持仓后的调仓
        is_cold_start = not self._current_holdings
        target_w = {row["stock_code"]: row["weight_target"] for _, row in candidates.iterrows()}
        turnover_est = 0.0
        for code, w in target_w.items():
            turnover_est += abs(w - self._current_holdings.get(code, 0.0))
        turnover_est /= 2.0
        if (not is_cold_start) and turnover_est > self.cfg.max_turnover:
            # 按信号分逆向 trim：剔除 signal_neut 最低的，直到满足换手率
            while turnover_est > self.cfg.max_turnover and len(candidates) > 5:
                candidates = candidates.iloc[:-1]
                target_w = {row["stock_code"]: row["weight_target"] for _, row in candidates.iterrows()}
                turnover_est = sum(abs(w - self._current_holdings.get(c, 0.0))
                                   for c, w in target_w.items()) / 2.0

        # ── 构造 picks ──
        picks = []
        for _, row in candidates.iterrows():
            code = row["stock_code"]
            picks.append({
                "code": code,
                "name": self._stock_name(code),
                "industry": self._map_industry(code),
                "weight": float(row["weight_target"]),
                "signal": float(row["signal_neut"]),
                "signal_raw": float(row["signal"]),
                "leverage_target": leverage,
            })

        return {
            "date": dt_str,
            "action": "open",
            "reason": "ok",
            "picks": picks,
            "leverage": leverage,
            "metrics": {
                "n_picks": len(picks),
                "top_industries": self._top_industries(picks, 3),
                "top_weight_sum": float(sum(p["weight"] for p in picks)),
                "hhi": float(sum(p["weight"] ** 2 for p in picks)),
                "turnover_estimate": float(turnover_est),
                "pos_scaling_regime": float(pos_scaling),
                "stop_loss_dd": sl_state.get("dd_from_peak"),
            },
            "gates": {
                "data": data_state,
                "momentum": mom_state,
                "regime": regime_state,
                "stop_loss": sl_state,
            },
        }

    def _top_industries(self, picks: list[dict], k: int = 5) -> list[dict]:
        ind_map: dict[str, float] = {}
        for p in picks:
            ind_map[p["industry"]] = ind_map.get(p["industry"], 0.0) + p["weight"]
        ranked = sorted(ind_map.items(), key=lambda x: -x[1])
        return [{"industry": i, "weight": w} for i, w in ranked[:k]]

    # ── 完整回测：把上面的 daily_orders 链路跑成时间序列 ──

    def run_full_backtest(self, start_date: str = "2024-01-01",
                          end_date: Optional[str] = None) -> dict:
        """机构多头回测：用 daily_orders 决策，序列推进回报"""
        sig = self._sig_df
        ret = self._ret_df
        avail = sorted(sig["trade_date"].unique())
        end = pd.Timestamp(end_date) if end_date else avail[-1]
        start = pd.Timestamp(start_date)
        dates = [d for d in avail if start <= d <= end]

        # 每 holding_period 个交易日调仓一次
        rebal_dates = dates[::self.cfg.holding_period]

        # 复位 stop-loss / holdings
        self.stop_loss_gate = StopLossGate(self.cfg)
        self._current_holdings = {}

        # 全市场 ret pivot: trade_date x stock_code
        ret_pivot = ret.pivot_table(index="trade_date", columns="stock_code",
                                    values="pct_change", aggfunc="first").fillna(0) / 100.0

        nav = 1.0
        nav_series = []
        order_log = []
        # 周持仓表：当前 weights
        current_weights: dict[str, float] = {}

        for rd in rebal_dates:
            # 取目标 rd 的订单
            order = self.daily_orders(date=str(rd.date()))
            # 应用 leverage：实仓位 = weight * leverage（leverage 已在 strategy 里 clip 上限）
            if order["action"] != "open":
                # skip/halt -> 现金段，记录 nav 用前一日 + 当日现金收益（0）
                # 仍按上一组持仓推进 nav
                cur = current_weights if current_weights else {}
            else:
                leverage = order["leverage"]
                cur = {p["code"]: p["weight"] * leverage for p in order["picks"]}

            order_log.append({
                "date": str(rd.date()),
                "action": order["action"],
                "reason": order["reason"],
                "n_picks": order.get("metrics", {}).get("n_picks", 0),
                "leverage": order.get("leverage", 0.0),
            })

            # 推 holding_period 天 nav
            start_idx = dates.index(rd)
            end_idx = min(start_idx + self.cfg.holding_period, len(dates))
            for di in range(start_idx, end_idx):
                d = dates[di]
                # 当日组合收益
                if not cur:
                    factor_ret = 0.0
                else:
                    avail_codes = [c for c in cur if c in ret_pivot.columns]
                    if not avail_codes:
                        factor_ret = 0.0
                    else:
                        weights_arr = np.array([cur[c] for c in avail_codes])
                        rets_arr = ret_pivot.loc[d, avail_codes].values if d in ret_pivot.index else np.zeros_like(weights_arr)
                        # 扣单边成本（每调仓一次 cost_rate × turnover）
                        if di == start_idx:
                            # 新调仓当日扣 cost
                            turnover = sum(abs(cur.get(c, 0.0) - current_weights.get(c, 0.0))
                                           for c in cur if c in avail_codes) / 2.0
                            turnover += sum(abs(0.0 - current_weights.get(c, 0.0))
                                            for c in current_weights if c not in cur) / 2.0
                            cost = turnover * self.cfg.cost_rate
                            factor_ret = float(np.dot(weights_arr, rets_arr)) - cost
                        else:
                            factor_ret = float(np.dot(weights_arr, rets_arr))
                # 注意：leverage>1 时如果组合收益 == -leverage × 个股均β，可能造成 nav 爆破，
                # 这里为简化忽略融资成本，实际机构多头用 1x leverage 即可
                nav *= (1 + factor_ret)
                nav_series.append((d, nav))
                self._nav_series = pd.Series(dict(nav_series))

            # 转 holding_weights 为下次 turnover 算式
            current_weights = cur.copy()
            self._current_holdings = cur.copy()

        # ── 计算绩效 ──
        nav_s = pd.Series(dict(nav_series))
        daily_ret = nav_s.pct_change().fillna(0)

        ann = 242
        cum = float(nav_s.iloc[-1] / 1.0 - 1) if len(nav_s) else 0.0
        years = len(nav_s) / ann
        annual = (1 + cum) ** (1 / years) - 1 if years > 0 else 0
        sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(ann)) if daily_ret.std() > 0 else 0
        peak = nav_s.cummax()
        dd = (nav_s / peak - 1).min()
        win_rate = float((daily_ret > 0).mean())

        # gates 触发统计
        action_counts = {}
        for o in order_log:
            action_counts[o["action"]] = action_counts.get(o["action"], 0) + 1

        return {
            "period": {"start": start_date, "end": str(end.date()), "n_days": len(nav_s)},
            "performance": {
                "annual_return": float(annual),
                "sharpe": float(sharpe),
                "max_drawdown": float(dd),
                "win_rate": float(win_rate),
                "cumulative": float(cum),
                "last_nav": float(nav_s.iloc[-1]) if len(nav_s) else 1.0,
            },
            "risk": {
                "annual_vol": float(daily_ret.std() * np.sqrt(ann)),
                "leverage_avg": float(np.mean([o.get("leverage", 1.0) for o in order_log if o["action"] == "open"])),
            },
            "trades": {
                "n_rebalance": len(rebal_dates),
                "action_counts": action_counts,
                "skip_count": action_counts.get("skip", 0),
                "halt_count": action_counts.get("halt", 0),
            },
            "config": asdict(self.cfg),
            "order_log": order_log,
        }


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="A4_ref Long-Only Production")
    p.add_argument("--date", type=str, help="Target date for daily orders")
    p.add_argument("--top-n", type=int, default=20)
    p.add_argument("--backtest", action="store_true", help="Run long-only full backtest")
    p.add_argument("--start", type=str, default="2024-01-01")
    p.add_argument("--end", type=str, default=None)
    p.add_argument("--pool", type=str, default="csi2000")
    p.add_argument("--json", action="store_true", help="Output as JSON")
    args = p.parse_args()

    cfg = ProductionConfig(pool=args.pool, top_n=args.top_n)
    strat = A4LongOnlyProduction(config=cfg)

    if args.backtest:
        print("Running long-only backtest with full gates...")
        result = strat.run_full_backtest(start_date=args.start, end_date=args.end)
        print("\n=== Performance ===")
        perf = result["performance"]
        print(f"  年化     = {perf['annual_return']:+.2%}")
        print(f"  Sharpe   = {perf['sharpe']:.2f}")
        print(f"  MaxDD    = {perf['max_drawdown']:.2%}")
        print(f"  胜率     = {perf['win_rate']:.1%}")
        print(f"  年化波动 = {result['risk']['annual_vol']:.2%}")
        print(f"  平均杠杆 = {result['risk']['leverage_avg']:.2f}")
        print(f"\n=== Trade summary ===")
        print(f"  调仓次数 = {result['trades']['n_rebalance']}")
        print(f"  skip     = {result['trades']['skip_count']}")
        print(f"  halt     = {result['trades']['halt_count']}")
        # 保存
        out_dir = os.path.join(BASE_DIR, "output", "a4_ref_analysis")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "long_only_production_bt.json")
        json.dump(result, open(out_path, "w"), indent=2, ensure_ascii=False, default=str)
        print(f"\nSaved to {out_path}")
        return

    order = strat.daily_orders(date=args.date)
    if args.json:
        print(json.dumps(order, indent=2, ensure_ascii=False, default=str))
        return

    print(f"\nA4_ref Long-Only Production — {order['date']}")
    print(f"  Action: {order['action'].upper()}  reason: {order.get('reason','')}")
    if order["action"] == "open":
        m = order.get("metrics", {})
        print(f"  数量={m.get('n_picks',0)}  换手={m.get('turnover_estimate',0):.2%}  HHI={m.get('hhi',0):.4f}")
        print(f"  杠杆={order.get('leverage',1):.2f}  stop_loss_dd={m.get('stop_loss_dd')}")
        print(f"  Top industries: {[i['industry'] for i in m.get('top_industries', [])]}")
        print(f"\n  BUY (top {args.top_n}):")
        for p in order["picks"]:
            print(f"    {p['code']}  {p['name'][:10]:10s}  {p['industry'][:10]:10s}  "
                  f"w={p['weight']:.4f}  signal={p['signal']:.3f}")
    print(f"\n  Gates:")
    for name, g in order.get("gates", {}).items():
        print(f"    {name:10s} → {g.get('reason','?')}")


if __name__ == "__main__":
    main()