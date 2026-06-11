"""ExplorationFrontier — 系统性前端探索种子生成器

不依赖 LLM，基于算子组合枚举产生"探索种子"，
确保搜索空间被均匀覆盖后再集中挖掘。
"""

import random
from typing import TYPE_CHECKING, Optional
from alpha_engine.engine._expression_tools import ExpressionTools

if TYPE_CHECKING:
    from .alpha_zoo import AlphaZoo

CORE_VARS = ["close", "open", "high", "low", "vwap", "volume", "amount", "returns"]
FUND_VARS = ["roe", "roe_waa", "eps_ttm", "dt_eps", "eps", "bps", "revenue",
             "pe", "pb", "ps", "pe_static", "netprofit_yoy",
             "current_ratio", "debt_ratio", "roa", "ocfps",
             "netprofit_margin", "grossprofit_margin",
             "roe", "yoy_ni", "equity_yoy", "assets_yoy"]
WINDOWS = [5, 10, 15, 20, 30, 40, 60, 80, 120, 250]

DEPTH1_TEMPLATES = [
    "rank({var})",
    "zscore({var})",
    "ts_delta({var}, {W})",
    "ts_mean({var}, {W})",
    "ts_std({var}, {W})",
    "ts_rank({var}, {W})",
    "decay_linear({var}, {W})",
    "ts_zscore({var}, {W})",
    "ema({var}, {W})",
    "ts_av_diff({var}, {W})",
    "sign({var})",
]

CROSS_FAMILY_TEMPLATES = [
    ("indneutralize(rank({var1}), industry)", "cross_sectional"),
    ("rank(ts_corr({var1}, {var2}, {W}))", "ts_corr"),
    ("rank(ts_delta({var1}, {W}) / ts_std({var1}, {W}))", "ts_delta"),
    ("zscore(ts_mean({var1}, {W1}) / ts_mean({var1}, {W2}))", "ts_decay_linear"),
    ("rank(ts_std({var1}, {W1})) * sign(ts_delta({var2}, {W2}))", "ts_volatility"),
    ("rank({var1}) * ts_mean({var2}, {W})", "arithmetic"),
    ("rank(ts_corr(ts_mean({var1}, {W1}), {var2}, {W2}))", "ts_corr"),
    ("rank(ts_delta({var1}, {W})) * rank(ts_mean({var2}, {W2}))", "ts_delta"),
    ("sign(ts_delta({var1}, {W})) * rank({var2})", "arithmetic"),
    ("zscore(tanh({var1})) * zscore({var2})", "cross_sectional"),
]

FUNDAMENTAL_TEMPLATES = [
    ("rank({fund} / ts_mean({fund}, {W}))", "ts_decay_linear"),
    ("indneutralize(rank({fund}) * rank(ts_delta(close, {W})), industry)", "cross_sectional"),
    ("rank(ts_corr({fund}, volume, {W}))", "ts_corr"),
    ("zscore(rank({fund}) - rank({price_var}))", "cross_sectional"),
    ("rank(ts_delta({fund}, {W})) * rank(volume / ts_mean(volume, {W2}))", "ts_delta"),
    ("indneutralize(rank(-1 * {fund} / ts_mean({fund}, {W})), industry)", "cross_sectional"),
    ("rank(ts_delta({fund}, {W}) / ts_std(close, {W}))", "ts_delta"),
]


class ExplorationFrontier:
    __slots__ = ("zoo", "_generated")

    def __init__(self, zoo: Optional['AlphaZoo'] = None):
        self.zoo = zoo
        self._generated: set[str] = set()

    def generate_seeds(self, n: int = 20) -> list[tuple[str, str]]:
        seeds: list[tuple[str, str]] = []

        gaps = self._compute_family_gaps()

        for fam, gap in sorted(gaps.items(), key=lambda x: -x[1]):
            if len(seeds) >= n:
                break
            seeds.extend(self._generate_for_family(fam, max(1, gap), max_needed=n - len(seeds)))

        if len(seeds) < n:
            fund_seeds = self._generate_fundamental_cross(n // 3)
            seeds.extend(fund_seeds)

        seeds = [(f, l) for f, l in seeds
                 if ExpressionTools.normalize_expression(f) not in self._generated]

        for f, _ in seeds:
            self._generated.add(ExpressionTools.normalize_expression(f))

        return seeds[:n]

    def _compute_family_gaps(self) -> dict:
        from alpha_engine.engine._family_balancer import FamilyBalancer
        balancer = FamilyBalancer()
        gaps = {}
        for fam in balancer.FAMILIES:
            current = self.zoo.get_family_active_count(fam) if self.zoo else 0
            limit = balancer._get_limit(fam)
            gaps[fam] = max(0, limit - current)
        return gaps

    def _generate_for_family(self, family: str, count: int, max_needed: int) -> list[tuple[str, str]]:
        if count <= 0 or max_needed <= 0:
            return []
        seeds = []
        random.shuffle(CORE_VARS)

        if family == "ts_decay_linear":
            for var in CORE_VARS:
                if len(seeds) >= max_needed:
                    break
                for W in WINDOWS:
                    seeds.append((f"ts_mean({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
                    seeds.append((f"decay_linear({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
                    seeds.append((f"ema({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
        elif family == "ts_corr":
            for i, v1 in enumerate(CORE_VARS):
                for v2 in CORE_VARS[i + 1:]:
                    if len(seeds) >= max_needed:
                        break
                    for W in [10, 20, 40, 60]:
                        seeds.append((f"ts_corr({v1}, {v2}, {W})", family))
                        if len(seeds) >= max_needed:
                            break
        elif family == "cross_sectional":
            for var in CORE_VARS:
                if len(seeds) >= max_needed:
                    break
                seeds.append((f"rank({var})", family))
                if len(seeds) >= max_needed:
                    break
                seeds.append((f"indneutralize(rank({var}), industry)", family))
                if len(seeds) >= max_needed:
                    break
                seeds.append((f"zscore({var})", family))
                if len(seeds) >= max_needed:
                    break
                seeds.append((f"group_rank({var}, industry)", family))
                if len(seeds) >= max_needed:
                    break
        elif family == "ts_delta":
            for var in CORE_VARS:
                if len(seeds) >= max_needed:
                    break
                for W in [5, 10, 20]:
                    seeds.append((f"ts_delta({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
        elif family == "ts_volatility":
            for var in CORE_VARS:
                if len(seeds) >= max_needed:
                    break
                for W in [5, 10, 20, 60]:
                    seeds.append((f"ts_std({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
        elif family == "ts_av_diff":
            for var in CORE_VARS:
                if len(seeds) >= max_needed:
                    break
                for W in [5, 10, 20]:
                    seeds.append((f"ts_av_diff({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
        elif family == "ts_rank":
            for var in CORE_VARS:
                if len(seeds) >= max_needed:
                    break
                for W in [10, 20, 60]:
                    seeds.append((f"ts_rank({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
        elif family == "technical":
            for var in CORE_VARS[:3]:
                if len(seeds) >= max_needed:
                    break
                seeds.append((f"macd({var})", family))
                if len(seeds) >= max_needed:
                    break
                seeds.append((f"rsi({var})", family))
                if len(seeds) >= max_needed:
                    break
                seeds.append((f"atr({var})", family))
                if len(seeds) >= max_needed:
                    break
                for W in [10, 20, 40]:
                    seeds.append((f"boll_mid({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
                    seeds.append((f"boll_upper({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
                    seeds.append((f"boll_lower({var}, {W})", family))
                    if len(seeds) >= max_needed:
                        break
        elif family == "arithmetic":
            for v1 in CORE_VARS[:4]:
                for v2 in CORE_VARS[:4]:
                    if v1 == v2:
                        continue
                    if len(seeds) >= max_needed:
                        break
                    seeds.append((f"sign({v1}) * {v2}", family))
                    if len(seeds) >= max_needed:
                        break
                    seeds.append((f"power({v1}, 2)", family))
                    if len(seeds) >= max_needed:
                        break

        return seeds

    def _generate_fundamental_cross(self, n: int) -> list[tuple[str, str]]:
        if n <= 0:
            return []
        seeds: list[tuple[str, str]] = []
        random.shuffle(FUND_VARS)

        template_vars = [("fund", FUND_VARS), ("price_var", CORE_VARS)]
        for fund in FUND_VARS:
            if len(seeds) >= n:
                break
            for price_var in CORE_VARS[:3]:
                if len(seeds) >= n:
                    break
                for template, family in FUNDAMENTAL_TEMPLATES:
                    if len(seeds) >= n:
                        break
                    formula = template.format(fund=fund, price_var=price_var,
                                              W=random.choice(WINDOWS),
                                              W2=random.choice(WINDOWS))
                    seeds.append((formula, family))
        return seeds
