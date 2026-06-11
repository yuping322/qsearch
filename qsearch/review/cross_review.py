"""
双 LLM 交叉审查模块。

提供 CrossReviewResult 和 CrossReviewer，用于：
1. 两个 LLM 独立评估因子的过拟合风险、可解释性和推荐意见
2. 对比两个 LLM 的输出，计算共识和分歧
3. 按指定策略（conservative/average/primary_wins/flag_only）合并结果
"""

import logging
import re as _re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ── 推荐等级保守程度排序（越靠前越保守） ──
_CONSERVATISM_RANK = {"reject": 0, "review": 1, "adopt": 2}

# ── 分歧标记阈值 ──
_ORS_DIVERGENCE_THRESHOLD = 25
_INTERP_DIVERGENCE_THRESHOLD = 25


@dataclass
class CrossReviewResult:
    """单个因子经双 LLM 交叉审查后的完整结果。"""

    expression: str
    metrics: dict = field(default_factory=dict)

    # 主 LLM 评分
    primary_overfitting: float = 0.0
    primary_interpretability: float = 0.0
    primary_recommendation: str = ""

    # 副 LLM 评分
    secondary_overfitting: float = 0.0
    secondary_interpretability: float = 0.0
    secondary_recommendation: str = ""

    # 共识
    agreement: bool = False
    consensus_overfitting: float = 0.0
    consensus_interpretability: float = 0.0
    consensus_recommendation: str = ""
    disagreement_score: float = 0.0          # 0 = 完全一致, 1 = 完全分歧
    divergence_flags: list[str] = field(default_factory=list)


class CrossReviewer:
    """双 LLM 交叉审查器。

    Parameters
    ----------
    primary : LLM client
        主 LLM（如 Claude/OpenAI）。
    secondary : LLM client
        副 LLM（如 DeepSeek Reasoner）。
    strategy : str
        分歧合并策略：
        - "conservative" : 分歧时取更保守的值
        - "average"       : 分歧时取平均
        - "primary_wins"  : 分歧时直接用 primary 的结果
        - "flag_only"     : 分歧时只标记，不改值
    """

    _VALID_STRATEGIES = {"conservative", "average", "primary_wins", "flag_only"}

    def __init__(self, primary, secondary, strategy: str = "conservative"):
        if strategy not in self._VALID_STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Valid: {self._VALID_STRATEGIES}")
        self.primary = primary
        self.secondary = secondary
        self.strategy = strategy

    # ── 公共接口 ──────────────────────────────────────────

    def review_single(self, expression: str, metrics: dict = None) -> CrossReviewResult:
        """对单个因子执行双 LLM 交叉审查。"""
        metrics = metrics or {}
        primary_score = self._eval_one_llm(self.primary, expression, metrics)
        secondary_score = self._eval_one_llm(self.secondary, expression, metrics)
        return self._merge(expression, metrics, primary_score, secondary_score)

    def review_batch(self, factors: list) -> list[CrossReviewResult]:
        """批量交叉审查。"""
        results = []
        for entry in factors:
            if isinstance(entry, dict):
                expr = entry.get("expression", "")
                m = entry.get("metrics", {})
            else:
                expr = getattr(entry, "expression", "")
                m = getattr(entry, "metrics", {})
            if not isinstance(expr, str) or len(expr) < 3:
                logger.warning("CrossReview: skipping invalid entry: %s", str(entry)[:80])
                continue
            results.append(self.review_single(expr, m))
        return results

    # ── LLM 调用 ──────────────────────────────────────────

    def _eval_one_llm(self, llm, expression: str, metrics: dict) -> dict:
        """调用单个 LLM，返回 {ors, interp, recommendation}。"""
        prompt = self._build_cross_review_prompt(expression, metrics)
        sys_prompt = (
            "你是一个量化因子交叉评审专家。"
            "请严格按格式输出 OVERFITTING / INTERPRETABILITY / RECOMMENDATION 三项。"
        )
        try:
            raw = llm.generate(prompt, system=sys_prompt)
        except Exception:
            logger.warning("LLM generate failed for expression: %s", expression[:60])
            raw = ""

        ors, interp = self._parse_scores(raw)
        rec = self._parse_recommendation(raw)
        return {"ors": ors, "interp": interp, "recommendation": rec}

    def _build_cross_review_prompt(self, expression: str, metrics: dict) -> str:
        import json as _json
        m = {k: v for k, v in metrics.items() if k in (
            "rank_ic", "ic_ir", "sharpe", "turnover", "max_drawdown", "annual_return",
            "ic_mean", "rank_ir", "ic_win_rate", "ic_half_life",
        )}
        metrics_str = _json.dumps(m) if m else "无"

        return (
            f"评估以下量化因子，同时输出三项评分：\n\n"
            f"公式: {expression}\n"
            f"回测指标: {metrics_str}\n\n"
            f"输出格式（每行一项）：\n"
            f"OVERFITTING=<0-100>\n"
            f"INTERPRETABILITY=<0-100>\n"
            f"RECOMMENDATION=<adopt|review|reject>\n\n"
            f"评分标准：\n"
            f"- OVERFITTING: 0=高风险（过度复杂/数据泄露），100=低风险。\n"
            f"  考量：公式复杂度、嵌套深度、常量使用、IC/IR 是否异常高。\n"
            f"- INTERPRETABILITY: 0=难理解，100=简单直观。\n"
            f"  考量：公式长度、算子数量、逻辑清晰度、是否有经济含义。\n"
            f"- RECOMMENDATION: adopt=强信号低风险可采纳, "
            f"review=需要进一步研究（中性评分或不确定）, "
            f"reject=明显过拟合或无意义。\n\n"
            f"请严格只输出三行："
        )

    # ── 解析 ──────────────────────────────────────────────

    @staticmethod
    def _parse_scores(raw: str) -> tuple[float, float]:
        ors, interp = 50.0, 50.0
        m = _re.search(r'OVERFITTING\s*[=＝:：]\s*(-?\d+\.?\d*)', raw, _re.IGNORECASE)
        if m:
            ors = max(0.0, min(100.0, float(m.group(1))))
        m = _re.search(r'INTERPRETABILITY\s*[=＝:：]\s*(-?\d+\.?\d*)', raw, _re.IGNORECASE)
        if m:
            interp = max(0.0, min(100.0, float(m.group(1))))
        return ors, interp

    @staticmethod
    def _parse_recommendation(raw: str) -> str:
        low = raw.lower()
        m = _re.search(
            r'(?:recommendation|推荐|建議|建议)\s*[=＝:：]\s*(adopt|review|reject)',
            low
        )
        if m:
            return m.group(1)
        for line in reversed(low.splitlines()):
            s = line.strip().strip("'\"`*+- ").lower()
            if s in ("adopt", "review", "reject"):
                return s
        return "review"

    # ── 合并共识 ──────────────────────────────────────────

    def _merge(
        self,
        expression: str,
        metrics: dict,
        primary: dict,
        secondary: dict,
    ) -> CrossReviewResult:
        p_ors = primary["ors"]
        p_interp = primary["interp"]
        p_rec = primary["recommendation"]
        s_ors = secondary["ors"]
        s_interp = secondary["interp"]
        s_rec = secondary["recommendation"]

        agreement = (p_rec == s_rec)

        # 计算分歧程度
        ors_diff_norm = abs(p_ors - s_ors) / 100.0
        interp_diff_norm = abs(p_interp - s_interp) / 100.0
        rec_diff_norm = 0.0
        if p_rec != s_rec:
            pr = _CONSERVATISM_RANK.get(p_rec, 1)
            sr = _CONSERVATISM_RANK.get(s_rec, 1)
            rec_diff_norm = min(1.0, abs(pr - sr) / 2.0)
        disagreement_score = round(
            0.35 * ors_diff_norm + 0.35 * interp_diff_norm + 0.30 * rec_diff_norm, 3
        )

        # 分歧标记
        flags = []
        if abs(p_ors - s_ors) > _ORS_DIVERGENCE_THRESHOLD:
            flags.append("ors_divergence")
        if abs(p_interp - s_interp) > _INTERP_DIVERGENCE_THRESHOLD:
            flags.append("interp_divergence")
        if p_rec != s_rec:
            flags.append("rec_conflict")

        # 按策略合并
        if self.strategy == "conservative":
            c_ors, c_interp, c_rec = self._merge_conservative(
                p_ors, p_interp, p_rec, s_ors, s_interp, s_rec
            )
        elif self.strategy == "average":
            c_ors, c_interp, c_rec = self._merge_average(
                p_ors, p_interp, p_rec, s_ors, s_interp, s_rec
            )
        elif self.strategy == "primary_wins":
            c_ors, c_interp, c_rec = p_ors, p_interp, p_rec
        else:  # "flag_only"
            c_ors, c_interp, c_rec = p_ors, p_interp, p_rec

        return CrossReviewResult(
            expression=expression,
            metrics=metrics,
            primary_overfitting=p_ors,
            primary_interpretability=p_interp,
            primary_recommendation=p_rec,
            secondary_overfitting=s_ors,
            secondary_interpretability=s_interp,
            secondary_recommendation=s_rec,
            agreement=agreement,
            consensus_overfitting=c_ors,
            consensus_interpretability=c_interp,
            consensus_recommendation=c_rec,
            disagreement_score=disagreement_score,
            divergence_flags=flags,
        )

    @staticmethod
    def _merge_conservative(
        p_ors, p_interp, p_rec, s_ors, s_interp, s_rec,
    ) -> tuple[float, float, str]:
        """取更保守（更悲观）的值。"""
        c_ors = min(p_ors, s_ors)
        c_interp = min(p_interp, s_interp)
        pr = _CONSERVATISM_RANK.get(p_rec, 1)
        sr = _CONSERVATISM_RANK.get(s_rec, 1)
        c_rec = p_rec if pr <= sr else s_rec
        return c_ors, c_interp, c_rec

    @staticmethod
    def _merge_average(
        p_ors, p_interp, p_rec, s_ors, s_interp, s_rec,
    ) -> tuple[float, float, str]:
        """取平均（推荐取 primary）。"""
        c_ors = round((p_ors + s_ors) / 2, 1)
        c_interp = round((p_interp + s_interp) / 2, 1)
        c_rec = p_rec
        return c_ors, c_interp, c_rec
