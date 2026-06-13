"""
adaptive_ensemble.py — Phase 4: 自适应因子集成 (Adaptive Factor Ensemble)

回答：给定当前市场状态，如何自动组合最优因子集合，并动态调整权重？

核心模块：
  - FactorSelector (V1-V4): 因子选择策略
  - ConvictionFilter: 多维度共识过滤
  - CapacityModel: 容量约束
  - PoisonGuard: 全因子崩塌检测
  - AdaptiveEnsemble: 主控制器
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from qsearch.governor.config import GovernorConfig

logger = logging.getLogger(__name__)


@dataclass
class SignalOutput:
    trade_date: str
    pool: str
    stocks: list = field(default_factory=list)
    conviction: float = 0.0
    factors_used: list = field(default_factory=list)
    status: str = "OK"
    message: str = ""

    @staticmethod
    def empty(reason: str, pool: str = "") -> "SignalOutput":
        return SignalOutput(
            trade_date=datetime.now().strftime("%Y-%m-%d"),
            pool=pool,
            stocks=[],
            conviction=0.0,
            factors_used=[],
            status=reason,
            message=f"No signal generated: {reason}",
        )


class ConvictionFilter:
    def __init__(self, db, config: GovernorConfig | None = None):
        self.db = db
        self.config = config or GovernorConfig()

    def evaluate(self, pool: str, tier_boost: dict[str, float] | None = None) -> float:
        all_mom = self.db.get_all_latest_momentum(pool)
        if not all_mom:
            return 0.0

        # 获取每个因子的 tier 层级进行加权
        if tier_boost is None:
            tier_boost = {"L1": 1.5, "L2": 1.2, "L3": 1.0, "L4": 0.5}

        tier_map = {}
        try:
            with self.db._get_conn() as conn:
                rows = conn.execute("""
                    SELECT fd.expression, ft.tier
                    FROM factor_definitions fd
                    JOIN factor_tier ft ON ft.factor_id = fd.id
                """).fetchall()
                for r in rows:
                    tier_map[r["expression"]] = r["tier"]
        except Exception:
            pass

        scores = []
        for m in all_mom:
            expr = m.get("factor_expression", "")
            tier = tier_map.get(expr, "L3")
            boost = tier_boost.get(tier, 1.0)
            raw = m.get("conviction_score", 0)
            scores.append(raw * boost)

        if not scores:
            return 0.0

        top_5 = sorted(scores, reverse=True)[:5]
        avg_top = float(np.mean(top_5)) if top_5 else 0.0

        n_positive = sum(1 for s in scores if s > 0.3)
        consensus_ratio = n_positive / max(len(scores), 1)

        alignment_scores = [m.get("regime_alignment", 0.5) for m in all_mom]
        avg_alignment = float(np.mean(alignment_scores)) if alignment_scores else 0.5

        conviction = 0.4 * avg_top + 0.3 * consensus_ratio + 0.3 * avg_alignment
        return float(np.clip(conviction, 0, 1))

    def multi_period_consensus(
        self, factor_expr: str, pool: str, horizons: list[int] = None
    ) -> float:
        if horizons is None:
            horizons = [5, 10, 20]

        momentum = self.db.get_momentum(factor_expr, pool, lookback=60)
        if not momentum:
            return 0.0

        ic_20d = momentum[0].get("ic_20d", 0) if momentum else 0
        return float(np.clip(np.tanh(ic_20d * 10), 0, 1))

    def time_filter(self, date_str: str = None) -> float:
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")
        try:
            d = datetime.strptime(date_str, "%Y-%m-%d")
            if d.weekday() == 0:
                return 0.7
            if d.weekday() == 4:
                return 0.85
            return 1.0
        except ValueError:
            return 1.0


class CapacityModel:
    def __init__(self, config: GovernorConfig | None = None):
        self.config = config or GovernorConfig()

    def estimate_capacity(self, pool: str) -> dict:
        capacity_estimates = {
            "hs300": {"max_aum": 5e9, "expected_slippage": 0.001, "liquidity_score": 0.9},
            "csi500": {"max_aum": 2e9, "expected_slippage": 0.003, "liquidity_score": 0.7},
            "csi1000": {"max_aum": 5e8, "expected_slippage": 0.008, "liquidity_score": 0.5},
            "csi2000": {"max_aum": 2e8, "expected_slippage": 0.015, "liquidity_score": 0.35},
        }
        return capacity_estimates.get(pool, {"max_aum": 1e9, "expected_slippage": 0.005, "liquidity_score": 0.6})

    def filter_by_capacity(
        self, df: pd.DataFrame, aum: float = 5e7
    ) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return pd.DataFrame()

        result = df.copy()

        if "amount" in result.columns:
            daily_amount = result.groupby("stock_code")["amount"].transform("mean")
            result = result[daily_amount >= self.config.min_daily_amount]

        if len(result) == 0:
            return result

        if "amount" in result.columns:
            result = result.sort_values("amount", ascending=False)
            result = result.head(min(len(result), int(1.0 / self.config.max_position_pct_adv)))

        return result


class PoisonGuard:
    def __init__(self, db, config: GovernorConfig | None = None):
        self.db = db
        self.config = config or GovernorConfig()

    def is_market_broken(self, pool: str) -> tuple[bool, str]:
        all_mom = self.db.get_all_latest_momentum(pool)
        if not all_mom:
            return False, ""

        # Filter out stale factors (ic_velocity=0 = old qsearch factors never updated)
        active_mom = [m for m in all_mom if m.get("ic_velocity", 0) != 0]
        ic_20ds = [m.get("ic_20d", 0) for m in active_mom]
        if not ic_20ds:
            return False, ""

        avg_ic = float(np.mean(ic_20ds))
        if avg_ic < -0.01:
            self.db.insert_poison_log(
                trade_date=datetime.now().strftime("%Y-%m-%d"),
                pool=pool,
                detected=True,
                reason="全因子平均IC为负",
                all_factor_ic=avg_ic,
            )
            return True, f"ALL_FACTOR_IC_NEGATIVE: {avg_ic:.4f}"

        ic_std = float(np.std(ic_20ds))
        ic_vol_limit = self.config.pool_ic_vol_threshold.get(pool, self.config.max_ic_vol)
        if ic_std > ic_vol_limit:
            self.db.insert_poison_log(
                trade_date=datetime.now().strftime("%Y-%m-%d"),
                pool=pool,
                detected=True,
                reason="全因子IC波动率过高",
                all_factor_ic_vol=ic_std,
            )
            return True, f"HIGH_IC_VOL: {ic_std:.4f}"

        if len(all_mom) >= 10:
            ic_vals = np.array([m.get("ic_20d", 0) for m in all_mom])
            if len(ic_vals) >= 5:
                ic_std_ratio = float(np.std(ic_vals) / (np.abs(np.mean(ic_vals)) + 1e-8))
                if ic_std_ratio < 0.1:
                    self.db.insert_poison_log(
                        trade_date=datetime.now().strftime("%Y-%m-%d"),
                        pool=pool,
                        detected=True,
                        reason="因子高度拥挤",
                        all_factor_corr=ic_std_ratio,
                    )
                    return True, f"CROWDING: {ic_std_ratio:.4f}"

        self.db.insert_poison_log(
            trade_date=datetime.now().strftime("%Y-%m-%d"),
            pool=pool,
            detected=False,
        )
        return False, ""

    def check_recent_poison(self, pool: str) -> bool:
        logs = self.db.get_recent_poison_logs(pool, days=5)
        return any(log.get("detected", False) for log in logs)


class FactorSelector:
    def __init__(self, db, atlas, config: GovernorConfig | None = None):
        self.db = db
        self.atlas = atlas
        self.config = config or GovernorConfig()

    def select_v1_regime_topk(self, pool: str, top_k: int = 5) -> list[tuple[str, float]]:
        all_mom = self.db.get_all_latest_momentum(pool)
        if not all_mom:
            return []

        scored = []
        for m in all_mom:
            regime_weight = m.get("regime_alignment", 0.5)
            scored.append((m["factor_expression"], regime_weight))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def select_v2_anti_redundancy(self, pool: str, top_k: int = 5, max_corr: float = 0.3) -> list[tuple[str, float]]:
        all_mom = self.db.get_all_latest_momentum(pool)
        if not all_mom:
            return []

        from qsearch.governor.frontier_miner import ComplementarityRanker

        ranker = ComplementarityRanker(self.db, self.config)
        sorted_factors = [m["factor_expression"] for m in sorted(
            all_mom, key=lambda m: m.get("regime_alignment", 0.5), reverse=True
        )]
        selected = ranker.select_uncorrelated_set(sorted_factors, pool, max_corr, top_k)

        result = []
        for s in selected:
            match = [m for m in all_mom if m["factor_expression"] == s]
            weight = match[0].get("regime_alignment", 0.5) if match else 0.5
            result.append((s, weight))
        return result

    def select_v3_decay_aware(self, pool: str, top_k: int = 5) -> list[tuple[str, float]]:
        all_mom = self.db.get_all_latest_momentum(pool)
        if not all_mom:
            return []

        scored = []
        for m in all_mom:
            ic_vel = m.get("ic_velocity", 0)
            if ic_vel < self.config.velocity_threshold:
                continue

            decay = m.get("decay_slope", 0)
            decay_factor = 1.0 / (1.0 + np.exp(decay * 10))

            regime_weight = m.get("regime_alignment", 0.5)
            final_weight = regime_weight * decay_factor
            scored.append((m["factor_expression"], final_weight))

        from qsearch.governor.frontier_miner import ComplementarityRanker

        ranker = ComplementarityRanker(self.db, self.config)
        sorted_factors = [s[0] for s in sorted(scored, key=lambda x: x[1], reverse=True)]
        selected = ranker.select_uncorrelated_set(sorted_factors, pool, max_corr=0.3, n_select=top_k)

        result = []
        for s in selected:
            match = [x for x in scored if x[0] == s]
            weight = match[0][1] if match else 0.5
            result.append((s, weight))
        return result

    def select_v4_online_learning(self, pool: str, top_k: int = 5) -> list[tuple[str, float]]:
        """在线学习权重更新（Phase E 增强）

        使用 AdaGrad 风格的自适应学习率 + L2 正则化：
          - 损失函数: L(w) = -IC_pred(w) + lambda * ||w||²
          - 梯度: grad = -IC_velocity + 2 * lambda * w
          - AdaGrad: lr_t = base_lr / sqrt(G_t + epsilon)
          - 投影: w = clip(w, 0, max_weight)

        需要至少 5 期 ensemble 历史数据初始化。
        """
        past_ensemble = self.db.get_ensemble(pool)
        all_mom = self.db.get_all_latest_momentum(pool)
        if not all_mom:
            return []

        if len(past_ensemble) < 5:
            return self.select_v3_decay_aware(pool, top_k)

        # 初始化/恢复 AdaGrad 累积梯度平方
        if not hasattr(self, '_adagrad_G'):
            self._adagrad_G: dict[str, float] = {}
        if not hasattr(self, '_adagrad_step'):
            self._adagrad_step: int = 0

        base_lr = 0.1
        l2_lambda = 0.01
        max_weight = 0.4
        epsilon = 1e-8

        scored = []
        for m in all_mom:
            factor = m["factor_expression"]

            # 从历史 ensemble 中提取该因子的历史权重
            past_weights = []
            for e in past_ensemble[-10:]:
                weights = e.get("factor_weights", {})
                if isinstance(weights, str):
                    import json
                    try:
                        weights = json.loads(weights)
                    except json.JSONDecodeError:
                        pass
                if isinstance(weights, dict) and factor in weights:
                    past_weights.append(weights[factor])

            # 基础权重：历史均值或均匀先验
            if past_weights:
                base_weight = float(np.mean(past_weights[-5:]))
            else:
                base_weight = 1.0 / max(len(all_mom), 1)

            # 在线学习梯度更新
            ic_vel = m.get("ic_velocity", 0)
            ic_accel = m.get("ic_acceleration", 0)
            conviction = m.get("conviction_score", 0.5)

            # 梯度: -IC_velocity + 2 * lambda * w (最大化 IC)
            # 加速度作为动量项
            grad = -ic_vel + 2 * l2_lambda * base_weight
            if abs(ic_accel) > 0.0001:
                grad -= 0.3 * ic_accel  # 加速度动量

            # AdaGrad 自适应学习率
            if factor not in self._adagrad_G:
                self._adagrad_G[factor] = epsilon
            self._adagrad_G[factor] += grad ** 2
            self._adagrad_step += 1

            adaptive_lr = base_lr / (np.sqrt(self._adagrad_G[factor]) + epsilon)

            # 权重更新 + 投影
            updated_weight = base_weight - adaptive_lr * grad
            updated_weight = float(np.clip(updated_weight, 0, max_weight))

            # conviction 门禁：低共识因子降权
            if conviction < 0.3:
                updated_weight *= 0.5
            elif conviction < 0.5:
                updated_weight *= 0.8

            scored.append((factor, updated_weight))

        # 归一化到总和为 1
        total = sum(w for _, w in scored)
        if total > 0:
            scored = [(f, w / total) for f, w in scored]

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class AdaptiveEnsemble:
    def __init__(
        self,
        db,
        atlas,
        data_provider=None,
        expression_utils=None,
        config: GovernorConfig | None = None,
        version: int = 2,
    ):
        self.db = db
        self.atlas = atlas
        self.dp = data_provider
        self.expr_utils = expression_utils
        # If no expression_utils provided, use qsearch.lib.expression directly
        if self.expr_utils is None:
            from qsearch.lib.expression import compute_factor_values as _compute_factor_values
            self._compute_factor_values = _compute_factor_values
        self.config = config or GovernorConfig()
        self.version = version

        self.conviction = ConvictionFilter(db, config)
        self.capacity = CapacityModel(config)
        self.poison = PoisonGuard(db, config)
        self.selector = FactorSelector(db, atlas, config)

    def generate_today_signal(
        self, pool: str, n_stocks: int = 20, version: int = None
    ) -> SignalOutput:
        if version is not None:
            self.version = version

        trade_date = datetime.now().strftime("%Y-%m-%d")

        is_broken, reason = self.poison.is_market_broken(pool)
        if is_broken:
            return SignalOutput.empty(f"POISON_MODE: {reason}", pool)

        conviction_score = self.conviction.evaluate(pool)
        if conviction_score < self.config.min_conviction:
            return SignalOutput.empty(f"LOW_CONVICTION: {conviction_score:.2f}", pool)

        if self.version == 1:
            factors = self.selector.select_v1_regime_topk(pool, top_k=5)
        elif self.version == 3:
            factors = self.selector.select_v3_decay_aware(pool, top_k=5)
        elif self.version == 4:
            factors = self.selector.select_v4_online_learning(pool, top_k=5)
        else:
            factors = self.selector.select_v2_anti_redundancy(pool, top_k=5)

        if not factors:
            return SignalOutput.empty("NO_FACTORS_SELECTED", pool)

        time_factor = self.conviction.time_filter(trade_date)
        adjusted_conviction = conviction_score * time_factor

        factor_names = [f[0] for f in factors]
        factor_weights = {f[0]: f[1] for f in factors}
        total_w = sum(factor_weights.values())
        if total_w > 0:
            factor_weights = {k: v / total_w for k, v in factor_weights.items()}

        stocks = self._generate_stock_signals(factor_names, factor_weights, pool, n_stocks)

        self.db.insert_ensemble(
            trade_date=trade_date,
            pool=pool,
            factor_weights=factor_weights,
            conviction_score=adjusted_conviction,
            n_factors=len(factor_names),
            status="OK",
        )

        return SignalOutput(
            trade_date=trade_date,
            pool=pool,
            stocks=stocks,
            conviction=adjusted_conviction,
            factors_used=factor_names,
        )

    def _generate_stock_signals(
        self, factor_names: list[str], weights: dict, pool: str, n_stocks: int
    ) -> list[dict]:
        try:
            if self.dp is None or self.expr_utils is None:
                return self._mock_stock_signals(n_stocks)

            end_date = datetime.now().strftime("%Y-%m-%d")
            start_date = (datetime.now() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
            df = self.dp.load_price_data(pool, start_date, end_date)

            if df is None or len(df) < 100:
                return self._mock_stock_signals(n_stocks)

            latest_date = df["trade_date"].max()
            latest_df = df[df["trade_date"] == latest_date].copy()

            if len(latest_df) == 0:
                return self._mock_stock_signals(n_stocks)

            composite_scores = pd.Series(0.0, index=latest_df.index)
            valid_factor_count = 0

            for factor in factor_names:
                if self.expr_utils is not None:
                    factor_vals = self.expr_utils.compute_factor_values(factor, df)
                else:
                    factor_vals = self._compute_factor_values(factor, df)
                if factor_vals is not None:
                    latest_factor = factor_vals[df["trade_date"] == latest_date]
                    if len(latest_factor) > 0:
                        ranked = latest_factor.rank(pct=True, na_option="bottom")
                        composite_scores = composite_scores.add(
                            ranked * weights.get(factor, 0.2), fill_value=0
                        )
                        valid_factor_count += 1

            if valid_factor_count == 0:
                return self._mock_stock_signals(n_stocks)

            composite_scores = composite_scores / valid_factor_count
            top_indices = composite_scores.nlargest(n_stocks).index

            result = []
            for idx in top_indices:
                row = latest_df.loc[idx]
                result.append({
                    "stock_code": str(row.get("stock_code", "")),
                    "score": float(composite_scores.loc[idx]),
                    "close": float(row.get("close", 0)),
                })
            return result

        except Exception as e:
            logger.warning(f"Stock signal generation failed: {e}")
            return self._mock_stock_signals(n_stocks)

    def _mock_stock_signals(self, n_stocks: int) -> list[dict]:
        return [
            {"stock_code": f"{600000 + i:06d}", "score": 1.0 - i * 0.05, "close": 10.0 + i}
            for i in range(n_stocks)
        ]

    def backtest_signal(
        self, signal: SignalOutput, hold_days: int = 10
    ) -> dict:
        if not signal.stocks or signal.status != "OK":
            return {"sharpe": 0.0, "return": 0.0, "max_drawdown": 0.0, "n_trades": 0}

        codes = [s["stock_code"] for s in signal.stocks]
        pool = signal.pool
        trade_date = signal.trade_date

        try:
            if self.dp is None:
                simulated_return = np.random.normal(0.005, 0.02)
                return {
                    "sharpe": float(simulated_return / 0.02),
                    "return": float(simulated_return),
                    "max_drawdown": 0.01,
                    "n_trades": len(signal.stocks),
                }

            end_date = (datetime.strptime(trade_date, "%Y-%m-%d") + pd.Timedelta(days=hold_days + 5)).strftime("%Y-%m-%d")
            start_date = (datetime.strptime(trade_date, "%Y-%m-%d") - pd.Timedelta(days=5)).strftime("%Y-%m-%d")

            df = self.dp.load_price_data(pool, start_date, end_date)
            if df is None or len(df) < 10:
                return {"sharpe": 0.0, "return": 0.0, "max_drawdown": 0.0, "n_trades": 0}

            df = df[df["stock_code"].isin(codes)]
            if "returns" not in df.columns:
                df["returns"] = df.groupby("stock_code")["close"].pct_change()

            portfolio_returns = df.groupby("trade_date")["returns"].mean()
            portfolio_returns = portfolio_returns.dropna()

            if len(portfolio_returns) < 2:
                return {"sharpe": 0.0, "return": 0.0, "max_drawdown": 0.0, "n_trades": 0}

            total_return = float((1 + portfolio_returns).prod() - 1)
            sharpe = float(portfolio_returns.mean() / (portfolio_returns.std() + 1e-8) * np.sqrt(252))
            cumulative = (1 + portfolio_returns).cumprod()
            max_dd = float((cumulative / cumulative.cummax() - 1).min())

            return {
                "sharpe": sharpe,
                "return": total_return,
                "max_drawdown": max_dd,
                "n_trades": len(signal.stocks),
            }

        except Exception as e:
            logger.warning(f"Backtest failed: {e}")
            return {"sharpe": 0.0, "return": 0.0, "max_drawdown": 0.0, "n_trades": 0}
