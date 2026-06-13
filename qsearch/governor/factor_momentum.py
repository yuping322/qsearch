"""
factor_momentum.py — Phase 2: 因子动量选优 (Factor Momentum Selector)

回答：在当前市场环境下，哪些因子表现在上升（IC momentum positive），哪些在衰减？

核心模块：
  - MomentumComputer: 计算全部动量指标
  - BreakDetector: CUSUM 结构断点检测
  - LifecycleClassifier: 因子生命周期状态机
  - DailyRanker: 每日因子排名
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import numpy as np
import pandas as pd
import hmmlearn.hmm as hmm

from qsearch.governor.config import GovernorConfig

logger = logging.getLogger(__name__)


class LifecycleStage(str, Enum):
    DISCOVERY = "discovery"
    GROWTH = "growth"
    PRIME = "prime"
    DECAYING = "decaying"
    RETIRED = "retired"
    RESURRECT = "resurrect"


@dataclass
class FactorMomentumSnapshot:
    factor_expression: str
    pool: str
    date: str
    ic_20d: float = 0.0
    ic_velocity: float = 0.0
    ic_acceleration: float = 0.0
    ic_sharpe_60d: float = 0.0
    ic_win_trend: float = 0.0
    regime_alignment: float = 0.0
    cusum_stat: float = 0.0
    decay_slope: float = 0.0
    half_life_recent: float = 0.0
    conviction_score: float = 0.0
    status: str = "FLAT"


@dataclass
class FactorRanking:
    rank: int
    factor_expression: str
    ic_20d: float
    ic_velocity: float
    regime_alignment: float
    conviction_score: float
    status: str


@dataclass
class DecayAlert:
    factor_expression: str
    pool: str
    ic_velocity: float
    decay_slope: float
    cusum_stat: float
    direction_flipped: bool = False
    severity: str = "warning"


@dataclass
class LifecycleReport:
    generated_at: str = ""
    total_factors: int = 0
    by_stage: dict = field(default_factory=dict)
    retired_count: int = 0
    resurrected_count: int = 0


class MomentumComputer:
    def __init__(self, db, atlas, config: GovernorConfig | None = None):
        self.db = db
        self.atlas = atlas
        self.config = config or GovernorConfig()

    def compute_momentum_indicators(
        self, factor_expr: str, pool: str
    ) -> FactorMomentumSnapshot | None:
        ic_series = self._get_ic_series(factor_expr, pool)
        if ic_series is None or len(ic_series) < self.config.rolling_window:
            return None

        latest_idx = len(ic_series) - 1
        latest_date = ic_series.index[latest_idx]

        ic_20d = float(ic_series.iloc[-20:].mean())
        ic_20d_prev = float(ic_series.iloc[-40:-20].mean()) if len(ic_series) >= 40 else ic_20d

        ic_velocity = (ic_20d - ic_20d_prev) / max(20, 1)
        ic_velocity_prev = 0.0
        if len(ic_series) >= 60:
            ic_20d_lag20 = float(ic_series.iloc[-40:-20].mean())
            ic_20d_lag40 = float(ic_series.iloc[-60:-40].mean())
            ic_velocity_prev = (ic_20d_lag20 - ic_20d_lag40) / max(20, 1)
        ic_acceleration = (ic_velocity - ic_velocity_prev) / max(20, 1)

        ic_60d = ic_series.iloc[-60:]
        ic_sharpe_60d = float(ic_60d.mean() / (ic_60d.std() + 1e-8))

        ic_win_20d = float(ic_series.iloc[-20:].gt(0).mean())

        regime_alignment = self._compute_regime_alignment(factor_expr, pool)

        cusum_stat = self._compute_cusum(ic_series)

        decay_slope = 0.0
        if len(ic_series) >= self.config.long_window:
            x = np.arange(min(self.config.long_window, len(ic_series)))
            y = ic_series.iloc[-len(x) :].values
            if len(y) > 1:
                decay_slope = float(np.polyfit(x, y, 1)[0])

        half_life_recent = self._estimate_half_life(ic_series)

        conviction_score = self._compute_conviction(
            ic_velocity, regime_alignment, ic_sharpe_60d, cusum_stat
        )

        status = self._compute_status(ic_velocity, cusum_stat)

        return FactorMomentumSnapshot(
            factor_expression=factor_expr,
            pool=pool,
            date=str(latest_date),
            ic_20d=ic_20d,
            ic_velocity=ic_velocity,
            ic_acceleration=ic_acceleration,
            ic_sharpe_60d=ic_sharpe_60d,
            ic_win_trend=ic_win_20d,
            regime_alignment=regime_alignment,
            cusum_stat=cusum_stat,
            decay_slope=decay_slope,
            half_life_recent=half_life_recent,
            conviction_score=conviction_score,
            status=status,
        )

    def _get_ic_series(self, factor_expr: str, pool: str) -> pd.Series | None:
        min_len = self.config.rolling_window

        # Priority 1: atlas entries (regime-specific IC means)
        rows = self.db.get_atlas_for_factor(factor_expr, pool)
        if rows:
            ic_vals = [r["ic_mean"] for r in rows]
            if len(ic_vals) >= min_len:
                return pd.Series(ic_vals)

        # Priority 2: past momentum entries
        past_mom = self.db.get_momentum(factor_expr, pool, lookback=252)
        if past_mom:
            dates = [m["trade_date"] for m in past_mom if m.get("ic_20d") is not None]
            ic_vals = [m["ic_20d"] for m in past_mom if m.get("ic_20d") is not None]
            if len(ic_vals) >= min_len:
                return pd.Series(ic_vals[::-1], index=dates[::-1])

        # Priority 3: real-time IC from DataProvider + ExpressionParser
        # (fallback when atlas/momentum tables have insufficient data)
        if self.atlas is not None and hasattr(self.atlas, '_compute_ic_series'):
            try:
                # Get dates from regime entries, or generate from data provider
                regimes = self.db.get_regimes(pool, start="2020-01-01")
                if regimes:
                    dates = [r["trade_date"] for r in regimes]
                else:
                    # No regime entries yet — load price data to get date range
                    if hasattr(self.atlas, 'dp') and self.atlas.dp is not None:
                        import datetime
                        end_dt = datetime.datetime.now().strftime("%Y-%m-%d")
                        start_dt = "2020-01-01"
                        df = self.atlas.dp.load_price_data(pool, start_dt, end_dt)
                        if df is not None and len(df) > 0:
                            dates = sorted(df["trade_date"].astype(str).unique().tolist())
                        else:
                            dates = []
                    else:
                        dates = []

                if dates:
                    ic_series = self.atlas._compute_ic_series(factor_expr, pool, dates)
                    if ic_series is not None and len(ic_series) >= min_len:
                        logger.info(
                            "[MomentumComputer] Real-time IC fallback for %s (%s): %d data points",
                            factor_expr[:60], pool, len(ic_series),
                        )
                        return ic_series
            except Exception as e:
                logger.debug(
                    "[MomentumComputer] Real-time IC fallback failed for %s: %s",
                    factor_expr[:60], e,
                )

        return None

    def _compute_regime_alignment(self, factor_expr: str, pool: str) -> float:
        rows = self.db.get_atlas_for_factor(factor_expr, pool)
        if not rows:
            return 0.5

        # BUG-AUDIT (2026-06-08, BUG-R20-NONE-COALESCE): ``r.get(k, d)``
        # does NOT coalesce a stored ``None`` to ``d``. A NULL ``ic_ir``
        # column (e.g. an unfinished IC run) would propagate as ``None``,
        # and ``max([None, 0.1, 0.2])`` raises ``TypeError``. Coalesce
        # to 0.0 in the comprehension so a missing value is treated as
        # "no signal" rather than crashing the whole frontier-miner call.
        best_ic = max(r.get("ic_ir", 0.0) or 0.0 for r in rows)
        current_regime_rows = self.db.get_atlas_for_regime(0, pool)
        current_ic = 0.0
        for r in current_regime_rows:
            if r["factor_expression"] == factor_expr:
                current_ic = r.get("ic_ir", 0.0) or 0.0
                break

        if best_ic > 0:
            return float(np.clip(current_ic / best_ic, 0, 1))
        return 0.5

    def _compute_cusum(self, ic_series: pd.Series, window: int = 60) -> float:
        if len(ic_series) < window:
            return 0.0

        recent = ic_series.iloc[-window:].values
        target_mean = np.mean(recent)
        target_std = np.std(recent) + 1e-8

        cusum_pos = 0.0
        cusum_neg = 0.0
        max_stat = 0.0
        k = 0.5

        for x in recent:
            cusum_pos = max(0, cusum_pos + (x - target_mean) / target_std - k)
            cusum_neg = min(0, cusum_neg + (x - target_mean) / target_std + k)
            max_stat = max(max_stat, abs(cusum_pos), abs(cusum_neg))

        return float(max_stat)

    def _estimate_half_life(self, ic_series: pd.Series) -> float:
        """Estimate half-life using lag-1 autocorrelation on smoothed IC.
        
        Computes autocorrelation on the 20-day rolling mean to suppress
        daily noise. Raw daily IC is typically mean-reverting (r1<0),
        which gives zero half-life but the smoothed signal has meaningful
        persistence. Clamped to [1, 365] range.
        """
        if len(ic_series) < 40:
            return 0.0
        # Use 20-day rolling mean to reveal signal persistence
        vals = ic_series.values if hasattr(ic_series, 'values') else np.array(ic_series)
        if len(vals) < 40:
            return 0.0
        recent = vals[-60:] if len(vals) >= 60 else vals
        # Compute 20-day rolling mean
        if len(recent) < 21:
            return 0.0
        smoothed = np.convolve(recent, np.ones(20)/20, mode='valid')
        if len(smoothed) < 10:
            return 0.0
        if np.std(smoothed) < 1e-10:
            return 0.0
        
        try:
            r1 = np.corrcoef(smoothed[:-1], smoothed[1:])[0, 1]
            if r1 is None or np.isnan(r1) or r1 <= 0 or r1 >= 1:
                return 0.0
            half_life = -np.log(2) / np.log(float(r1))
            return float(np.clip(half_life, 1, 365))
        except Exception:
            return 0.0

    def _compute_conviction(
        self, ic_velocity, regime_alignment, ic_sharpe_60d, cusum_stat
    ) -> float:
        config = self.config
        break_penalty = max(0, 1.0 - cusum_stat / 5.0) if cusum_stat > 2.0 else 1.0
        score = (
            config.ic_velocity_weight * np.tanh(ic_velocity * 500)
            + config.regime_alignment_weight * regime_alignment
            + config.ic_sharpe_weight * np.clip(ic_sharpe_60d / 2.0, 0, 1)
            + config.break_penalty_weight * break_penalty
        )
        return float(np.clip(score, 0, 1))

    def _compute_status(self, ic_velocity, cusum_stat) -> str:
        if cusum_stat > 4.0:
            return "BREAK"
        if ic_velocity > 0.001:
            return "UP"
        if ic_velocity < -0.001:
            return "DOWN"
        return "FLAT"


class BreakDetector:
    def __init__(self, config: GovernorConfig | None = None):
        self.config = config or GovernorConfig()

    def detect_structural_break(
        self, ic_series: np.ndarray, window: int = 60, alpha: float = 0.01
    ) -> tuple[bool, float, int | None]:
        if len(ic_series) < window:
            return False, 0.0, None

        cusum_stat = self._cusum_test(ic_series[-window:])
        critical_value = 1.358 / np.sqrt(window) * 3.0

        if cusum_stat > critical_value:
            break_point = self._find_break_point(ic_series[-window:])
            return True, cusum_stat, break_point

        return False, cusum_stat, None

    def _cusum_test(self, x: np.ndarray) -> float:
        n = len(x)
        mean = np.mean(x)
        std = np.std(x)
        if std < 1e-10:
            return 0.0
        std = std + 1e-8

        cusum = np.cumsum(x - mean) / std
        return float(np.max(np.abs(cusum))) / np.sqrt(n)

    def _find_break_point(self, x: np.ndarray) -> int:
        mean = np.mean(x)
        cusum = np.cumsum(x - mean)
        return int(np.argmax(np.abs(cusum)))


class LifecycleClassifier:
    def __init__(self, db, config: GovernorConfig | None = None):
        self.db = db
        self.config = config or GovernorConfig()

    def classify(self, factor_expr: str, pool: str) -> LifecycleStage:
        past_stage = LifecycleStage(self.db.get_current_lifecycle(factor_expr, pool))

        momentum = self.db.get_momentum(factor_expr, pool, lookback=60)
        if not momentum or len(momentum) < self.config.min_observation_days:
            return past_stage if past_stage != LifecycleStage.DISCOVERY else LifecycleStage.DISCOVERY

        recent = momentum[:20]
        ic_velocities = [m.get("ic_velocity", 0) for m in recent]
        cusum_stats = [m.get("cusum_stat", 0) for m in recent]
        conv_scores = [m.get("conviction_score", 0) for m in recent]

        avg_velocity = np.mean(ic_velocities) if ic_velocities else 0
        avg_cusum = np.mean(cusum_stats) if cusum_stats else 0
        avg_conv = np.mean(conv_scores) if conv_scores else 0

        if past_stage == LifecycleStage.DISCOVERY:
            if len(momentum) >= self.config.min_observation_days and avg_velocity > 0:
                return LifecycleStage.GROWTH
            return LifecycleStage.DISCOVERY

        if past_stage == LifecycleStage.RETIRED:
            if avg_conv > 0.5 and avg_velocity > 0.001:
                self.db.insert_lifecycle(
                    factor_expr, pool, "resurrect",
                    started_at=datetime.now().isoformat(),
                    ended_at=None,
                )
                return LifecycleStage.RESURRECT
            return LifecycleStage.RETIRED

        if past_stage == LifecycleStage.RESURRECT:
            if avg_conv < 0.3:
                return LifecycleStage.RETIRED
            if avg_conv > 0.5 and avg_velocity > 0:
                return LifecycleStage.GROWTH
            return LifecycleStage.RESURRECT

        if avg_cusum > 4.0:
            if avg_velocity < -0.002:
                self.db.insert_lifecycle(
                    factor_expr, pool, "retired",
                    started_at=datetime.now().isoformat(),
                    ended_at=None,
                )
                return LifecycleStage.RETIRED
            return LifecycleStage.DECAYING

        if avg_velocity > 0.001:
            return LifecycleStage.GROWTH
        if avg_velocity < -0.001:
            return LifecycleStage.DECAYING
        if avg_conv > 0.5:
            return LifecycleStage.PRIME
        if avg_conv < 0.3:
            return LifecycleStage.DECAYING
        return LifecycleStage.PRIME

    def get_lifecycle_report(self) -> LifecycleReport:

        config = self.config
        pools = config.pools
        report = LifecycleReport(
            generated_at=datetime.now().isoformat(),
        )
        stage_counts = {s.value: 0 for s in LifecycleStage}

        for pool in pools:
            for entry in self.db.get_all_latest_momentum(pool):
                factor = entry["factor_expression"]
                stage = self.db.get_current_lifecycle(factor, pool)
                if stage:
                    stage_counts[stage] = stage_counts.get(stage, 0) + 1

        report.by_stage = stage_counts
        report.total_factors = sum(stage_counts.values())
        report.retired_count = stage_counts.get("retired", 0)
        report.resurrected_count = stage_counts.get("resurrect", 0)
        return report



class HMMLifecycleClassifier:
    """HMM 因子生命周期检测（Phase E 增强）

    使用 Hidden Markov Model 替代规则判断：
      - 状态空间: {DISCOVERY, GROWTH, PRIME, DECAYING, RETIRED, RESURRECT}
      - 观测变量: ic_20d, ic_velocity, ic_acceleration, ic_sharpe_60d,
                  regime_alignment, cusum_stat, conviction_score
      - Baum-Welch 训练转移/发射概率
      - Viterbi 解码当前状态

    需要 2-3 年因子历史数据训练。数据不足时 fallback 到规则分类器。
    """

    # 状态编码
    STATE_MAP = {
        0: LifecycleStage.DISCOVERY,
        1: LifecycleStage.GROWTH,
        2: LifecycleStage.PRIME,
        3: LifecycleStage.DECAYING,
        4: LifecycleStage.RETIRED,
        5: LifecycleStage.RESURRECT,
    }
    N_STATES = len(STATE_MAP)

    # 观测特征列名
    FEATURE_COLS = [
        "ic_20d", "ic_velocity", "ic_acceleration", "ic_sharpe_60d",
        "regime_alignment", "cusum_stat", "conviction_score",
    ]
    N_FEATURES = len(FEATURE_COLS)

    def __init__(
        self,
        db,
        config: GovernorConfig | None = None,
        min_train_samples: int = 500,
    ):
        self.db = db
        self.config = config or GovernorConfig()
        self.min_train_samples = min_train_samples
        self._model: hmm.GaussianHMM | None = None
        self._trained = False
        self._fallback = LifecycleClassifier(db, config)

    def _extract_features(self, momentum_records: list[dict]) -> np.ndarray:
        """从动量记录中提取观测特征矩阵"""
        rows = []
        for rec in momentum_records:
            row = [rec.get(col, 0.0) for col in self.FEATURE_COLS]
            rows.append(row)
        return np.array(rows, dtype=np.float64)

    def _encode_states(self, stages: list[str]) -> np.ndarray:
        """将生命周期阶段编码为 HMM 状态索引"""
        rev_map = {s.value: i for i, s in self.STATE_MAP.items()}
        return np.array([rev_map.get(s, 0) for s in stages], dtype=np.int32)

    def _decode_states(self, state_indices: np.ndarray) -> list[LifecycleStage]:
        """将 HMM 状态索引解码为生命周期阶段"""
        return [self.STATE_MAP.get(int(s), LifecycleStage.DISCOVERY) for s in state_indices]

    def train(self, pool: str | None = None) -> bool:
        """在历史动量数据上训练 HMM

        Args:
            pool: 股票池，None 表示使用所有池的数据

        Returns:
            是否训练成功
        """
        # 收集训练数据
        all_records: list[dict] = []
        all_stages: list[str] = []
        pools = [pool] if pool else self.config.pools

        for p in pools:
            factors = self.db.get_all_latest_momentum(p)
            for f in factors:
                expr = f["factor_expression"]
                records = self.db.get_momentum(expr, p, lookback=240)
                if len(records) < self.config.min_observation_days:
                    continue
                # 获取该因子的生命周期记录
                lifecycle = self.db.get_lifecycle(expr, p)
                if not lifecycle:
                    continue
                # 对齐：对每个 momentum 记录找到对应日期的生命周期阶段
                stage_by_date = {}
                for lc in lifecycle:
                    stage_by_date[lc.get("trade_date", "")] = lc.get("stage", "discovery")
                    # 也覆盖区间
                    started = lc.get("started_at", "")
                    ended = lc.get("ended_at", "")
                    if started and ended:
                        stage_by_date.setdefault(started[:10], lc.get("stage", "discovery"))

                for rec in records:
                    date = rec.get("trade_date", "")
                    stage = stage_by_date.get(date, "discovery")
                    all_records.append(rec)
                    all_stages.append(stage)

        if len(all_records) < self.min_train_samples:
            logger.warning(
                "HMMLifecycleClassifier: insufficient training data (%d < %d), using fallback",
                len(all_records), self.min_train_samples,
            )
            self._trained = False
            return False

        # 提取特征和状态
        X = self._extract_features(all_records)
        y = self._encode_states(all_stages)

        # 处理 NaN
        X = np.nan_to_num(X, nan=0.0)

        # 初始化 HMM
        model = hmm.GaussianHMM(
            n_components=self.N_STATES,
            covariance_type="diag",
            n_iter=100,
            tol=1e-4,
            random_state=42,
        )

        # 使用先验知识初始化转移矩阵
        # 合理转移：DISCOVERY→GROWTH→PRIME→DECAYING→RETIRED↔RESURRECT
        transmat_prior = np.zeros((self.N_STATES, self.N_STATES))
        for i in range(self.N_STATES):
            # 自环概率高（状态持久）
            transmat_prior[i, i] = 0.8
            # 前向转移
            if i < self.N_STATES - 2:  # 不包含 RETIRED→RESURRECT 的特殊转移
                transmat_prior[i, i + 1] = 0.15
            # 后向退化
            if i > 0 and i < self.N_STATES - 1:
                transmat_prior[i, i - 1] = 0.05
        # RETIRED ↔ RESURRECT 双向
        transmat_prior[4, 5] = 0.15  # RETIRED → RESURRECT
        transmat_prior[5, 4] = 0.15  # RESURRECT → RETIRED
        transmat_prior[5, 1] = 0.05  # RESURRECT → GROWTH
        # 归一化
        transmat_prior = transmat_prior / transmat_prior.sum(axis=1, keepdims=True)
        model.transmat_ = transmat_prior

        # 初始化发射概率均值（基于数据分位数）
        means = np.zeros((self.N_STATES, self.N_FEATURES))
        for i in range(self.N_STATES):
            mask = y == i
            if mask.sum() > 0:
                means[i] = X[mask].mean(axis=0)
            else:
                # 无样本的状态使用全局均值
                means[i] = X.mean(axis=0)
        model.means_ = means

        # 初始化协方差
        model.covars_ = np.tile(np.var(X, axis=0) + 1e-6, (self.N_STATES, 1))

        # 训练
        try:
            model.fit(X)
            self._model = model
            self._trained = True
            logger.info(
                "HMMLifecycleClassifier trained on %d samples, log-likelihood=%.2f",
                len(X), model.score(X),
            )
            return True
        except Exception as e:
            logger.error("HMMLifecycleClassifier training failed: %s", e)
            self._trained = False
            return False

    def classify(self, factor_expr: str, pool: str) -> LifecycleStage:
        """使用 HMM 分类因子生命周期阶段

        如果 HMM 未训练或数据不足，fallback 到规则分类器。
        """
        if not self._trained or self._model is None:
            return self._fallback.classify(factor_expr, pool)

        momentum = self.db.get_momentum(factor_expr, pool, lookback=120)
        if not momentum or len(momentum) < self.config.min_observation_days:
            return self._fallback.classify(factor_expr, pool)

        # 提取特征
        X = self._extract_features(momentum)
        X = np.nan_to_num(X, nan=0.0)

        try:
            # Viterbi 解码
            states = self._model.predict(X)
            # 返回最近的状态
            current_state = states[-1]
            return self.STATE_MAP.get(int(current_state), LifecycleStage.DISCOVERY)
        except Exception as e:
            logger.warning("HMM predict failed for %s: %s, using fallback", factor_expr, e)
            return self._fallback.classify(factor_expr, pool)

    def get_transition_matrix(self) -> np.ndarray | None:
        """返回训练后的转移概率矩阵"""
        if self._model is not None:
            return self._model.transmat_
        return None

    def is_trained(self) -> bool:
        return self._trained

class DailyRanker:
    def __init__(self, db, atlas, config: GovernorConfig | None = None):
        self.db = db
        self.atlas = atlas
        self.config = config or GovernorConfig()
        self.momentum_computer = MomentumComputer(db, atlas, config)
        self.lifecycle_classifier = LifecycleClassifier(db, config)

    def rank_factors_for_today(self, pool: str, top_k: int = 20) -> list[FactorRanking]:
        all_mom = self.db.get_all_latest_momentum(pool)
        if not all_mom:
            return []

        scored = []
        for entry in all_mom:
            factor = entry["factor_expression"]
            ic_vel = entry.get("ic_velocity", 0)
            cusum = entry.get("cusum_stat", 0)

            if cusum > 4.0 and ic_vel < -0.002:
                continue

            scored.append({
                "factor": factor,
                "ic_20d": entry.get("ic_20d", 0),
                "ic_velocity": ic_vel,
                "regime_alignment": entry.get("regime_alignment", 0.5),
                "conviction_score": entry.get("conviction_score", 0),
                "status": entry.get("status", "FLAT"),
            })

        scored.sort(key=lambda x: x["conviction_score"], reverse=True)
        scored = scored[:top_k]

        rankings = []
        for i, s in enumerate(scored):
            rankings.append(FactorRanking(
                rank=i + 1,
                factor_expression=s["factor"],
                ic_20d=s["ic_20d"],
                ic_velocity=s["ic_velocity"],
                regime_alignment=s["regime_alignment"],
                conviction_score=s["conviction_score"],
                status=s["status"],
            ))
        return rankings

    def detect_decay_warning(self, pool: str) -> list[DecayAlert]:
        all_mom = self.db.get_all_latest_momentum(pool)
        alerts = []
        for entry in all_mom:
            ic_vel = entry.get("ic_velocity", 0)
            cusum = entry.get("cusum_stat", 0)
            decay = entry.get("decay_slope", 0)

            if ic_vel < self.config.decay_threshold or cusum > 3.0:
                severity = "critical" if cusum > 4.0 else "warning"
                alerts.append(DecayAlert(
                    factor_expression=entry["factor_expression"],
                    pool=pool,
                    ic_velocity=ic_vel,
                    decay_slope=decay,
                    cusum_stat=cusum,
                    severity=severity,
                ))
        return alerts

    def compute_and_store(
        self, factor_expr: str, pool: str
    ) -> FactorMomentumSnapshot | None:
        snapshot = self.momentum_computer.compute_momentum_indicators(factor_expr, pool)
        if snapshot is None:
            return None

        self.db.insert_momentum(
            factor_expr=factor_expr,
            pool=pool,
            trade_date=snapshot.date,
            ic_20d=snapshot.ic_20d,
            ic_velocity=snapshot.ic_velocity,
            ic_acceleration=snapshot.ic_acceleration,
            ic_sharpe_60d=snapshot.ic_sharpe_60d,
            ic_win_trend=snapshot.ic_win_trend,
            regime_alignment=snapshot.regime_alignment,
            cusum_stat=snapshot.cusum_stat,
            decay_slope=snapshot.decay_slope,
            half_life_recent=snapshot.half_life_recent,
            conviction_score=snapshot.conviction_score,
        )

        stage = self.lifecycle_classifier.classify(factor_expr, pool)
        self.db.insert_lifecycle(factor_expr, pool, stage.value)

        return snapshot
