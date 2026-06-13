"""Phase 1: LLM Theme Generator — generates search themes from knowledge base.

Usage:
    from qsearch.pipeline.theme_generator import ThemeGenerator, SearchTheme
    generator = ThemeGenerator(llm, knowledge)
    themes = generator.generate(n_themes=5)
"""

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Optional

from qsearch.core.defaults import DEFAULT_BASE_FACTORS
from qsearch.core.operators import to_prompt_text, to_comma_list
from qsearch.core.operators import _format_families, FAMILY_TO_OPERATORS

logger = logging.getLogger(__name__)


class _LLMTimeoutError(Exception):
    """LLM 调用超时异常 (用于触发主题生成的快速降级)。"""


def _call_with_timeout(fn, *args, timeout_sec: float = 60.0, **kwargs):
    """在子线程中执行 LLM 调用, 超时则抛 _LLMTimeoutError。
    因为 LLM client 内部没有统一的 timeout 参数, 这里是上层包装。
    """
    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout_sec)
        except FuturesTimeoutError as e:
            raise _LLMTimeoutError(f"LLM call exceeded {timeout_sec}s") from e


def _is_mock_llm(llm) -> bool:
    """Return True if `llm` is a MockLLM (covers all client variants)."""
    if llm is None:
        return False
    cls_name = type(llm).__name__
    if cls_name == "MockLLM":
        return True
    # Some test doubles register under different names; fall back to class
    # attribute checks.
    return getattr(llm, "is_mock_llm", False) is True


@dataclass
class SearchTheme:
    name: str = ""
    hypothesis: str = ""
    target_operators: list[str] = field(default_factory=list)
    target_dimensions: list[str] = field(default_factory=list)
    seed_hints: list[str] = field(default_factory=list)
    forbidden_patterns: list[str] = field(default_factory=list)
    rationale: str = ""


_THEME_PROMPT_PREFIX = """You are a quantitative factor research strategist.
You always complete a 5-step structured analysis before producing themes —
skipping steps produces mediocre themes that waste downstream MCTS/GA compute.

For the knowledge base and zoo state below, perform these steps IN ORDER:

STEP 1 — ANALYZE: Which operator families are SATURATED? Which are
UNDER-EXPLORED? What do the Known Failures teach us about anti-patterns?

STEP 2 — IDENTIFY GAPS: List 2-3 specific (operator × field) combinations
that have no high-IC factor in the current zoo.

STEP 3 — FORM HYPOTHESES: For each gap, what TYPE of signal is likely
to work given current market regime + KB findings? (mean-reversion /
momentum / volatility / flow / fundamental)

STEP 4 — EVALUATE TRADEOFFS: For each hypothesis, expected IC vs.
overfitting risk. Are the required fields available?

STEP 5 — OUTPUT: Emit a JSON array of {n_themes} theme objects. The JSON
array must be the FINAL block of your response (after the analyses above).
"""


_KNOWN_OPERATORS = frozenset({
    "rank", "zscore", "scale", "ts_mean", "ts_std", "ts_delta",
    "ts_corr", "ts_cov", "ts_decay_linear", "indneutralize",
    "ts_zscore", "decay_linear", "ema", "sma", "wma",
    "max", "min", "log", "sqrt", "abs", "negate", "sign",
    "where", "ifelse", "ts_sum", "ts_min", "ts_max",
    "ts_rank", "ts_av_diff",
    # Technical indicators
    "macd", "rsi", "boll_mid", "boll_upper", "boll_lower",
    # New operators (P6 expansion)
    "weighted_ts_corr", "quantile", "pool_rank", "industry_zscore",
    # Higher-moment / distributional
    "med", "skew", "kurt", "vari", "autocorr",
    "ts_median", "ts_skewness", "ts_kurtosis", "ts_variance", "ts_autocorr",
    # Dual-column
    "obv",
    # Cross-sectional
    "group_rank", "group_zscore",
})


def _preflight_themes(themes: list, available_fields: set[str]) -> list:
    """主题预校验: 把含不可能字段的主题降权/替换。

    规则:
      1. 主题 target_operators 必须至少有一个算子在已知算子表中
      2. seed_hints 中的字段引用必须 >= 30% 落在 available_fields,否则替换 seed
      3. 主题的 hypothesis/seed 全部违反规则 → 直接丢弃
    """
    from qsearch.pipeline.seed_utils import _extract_fields

    valid_themes = []
    for theme in themes:
        # 校验算子: 至少 1 个算子在已知表里
        target_ops = getattr(theme, "target_operators", []) or []
        if not any(op in _KNOWN_OPERATORS for op in target_ops):
            logger.warning(
                f"[ThemePreflight] 主题 '{getattr(theme, 'name', '?')}' "
                f"target_operators={target_ops} 无已知算子, 丢弃"
            )
            continue

        # 校验 seeds: 检查字段覆盖率
        seed_hints = list(getattr(theme, "seed_hints", []) or [])
        if seed_hints:
            compatible = 0
            for seed in seed_hints:
                fields = _extract_fields(seed)
                if not fields or fields.issubset(available_fields):
                    compatible += 1
            coverage = compatible / max(len(seed_hints), 1)
            if coverage < 0.3:
                # 覆盖率太低 — 移除该主题的 incompatible seeds,保留兼容部分
                new_seeds = [
                    s for s in seed_hints
                    if not _extract_fields(s) or _extract_fields(s).issubset(available_fields)
                ]
                if new_seeds:
                    theme.seed_hints = new_seeds
                    logger.info(
                        f"[ThemePreflight] '{getattr(theme, 'name', '?')}': "
                        f"seeds 覆盖率 {coverage:.0%} → 已过滤 {len(seed_hints)-len(new_seeds)} 个, "
                        f"保留 {len(new_seeds)}"
                    )
                else:
                    # 全部不兼容, 用空 seed list 兜底(Phase 2 会自动生成默认 seeds)
                    theme.seed_hints = []
                    logger.info(
                        f"[ThemePreflight] '{getattr(theme, 'name', '?')}': "
                        f"seeds 全部不兼容, 清空 (Phase 2 会兜底)"
                    )
        valid_themes.append(theme)

    return valid_themes


class ThemeGenerator:
    # BUG-AUDIT fix (R12-2, 2026-06-05): _FALLBACK_FIELDS previously only
    # listed price/volume fields, so _adaptive_fallback_themes' base
    # seeds were 100% price-based. Cross-pool B-factor coverage was
    # 0% with fundamental/money-flow signal. Extended to include
    # 估值 (pe/pb), 盈利 (roe/eps), 增长 (revenue), 资金流
    # (north_net_inflow / margin_balance).
    _FALLBACK_FIELDS = [
        # OHLCV (legacy)
        "close", "open", "high", "low", "volume", "vwap",
        "returns", "adv20", "pct_change",
        # 估值 (valuation)
        "pe", "pb", "ps", "pcf",
        # 盈利 (profitability)
        "roe", "roa", "eps", "net_profit_margin", "grossprofit_margin",
        # 增长 (growth)
        "revenue", "revenue_yoy", "net_profit_yoy", "eps_yoy",
        # 资金流 (money flow)
        "north_net_inflow", "margin_balance", "margin_buy_amount",
        # P1.6 (2026-06-05): the 6 fields still at 0 factors as of
        # 2026-06-05 SQL query of data/alpha_zoo.db. The seed templates
        # in research_loop._FUNDAMENTAL_KEYWORDS / _CAPITAL_FLOW_KEYWORDS
        # already produce templates using these — they just need to be
        # exposed as fallback fields so adaptive_themes() can mix them
        # in when LLM produces no usable themes.
        # (netprofit_yoy and margin_balance already in R12-2 list above.)
        "cfo_to_np", "asset_turnover", "yoy_ni", "eps_ttm",
        "big_order_net_pct", "margin_sell_amount",
        # R25 (2026-06-12): alt_cache fields for A+ factor mining
        "zt_flag", "zt_consecutive", "zt_sealing_funds", "zt_bomb_times",
        "strong_flag", "dt_flag",
        "lhb_appear_flag", "lhb_is_limit_up", "lhb_deviation",
        "rzye", "rzmre",
        "p_change_min", "p_change_max",
        "restricted_circ_pct", "restricted_pre_20d_chg",
        "dzjy_flag", "dzjy_amount",
        "event_count", "event_restructuring",
        "cxg_all_time_flag", "cxg_year_flag",
        "repurchase_shares", "repurchase_amount",
        "yjbb_roe", "yjbb_revenue_yoy", "yjbb_profit_yoy", "yjbb_gross_margin",
        "yjkb_roe", "yjkb_revenue_yoy", "yjkb_profit_yoy",
        "margin_repay_amount", "short_balance_vol", "short_sell_vol",
    ]

    def __init__(self, llm, knowledge, llm_type: str = "mock"):
        self.llm = llm
        self.knowledge = knowledge
        self.llm_type = llm_type

    def generate(self, n_themes: int = 5) -> list[SearchTheme]:
        # C1: Detect MockLLM upfront and warn loudly. MockLLM returns "[]" for
        # any "JSON" prompt, which silently produces 1 fallback theme. A real
        # run with --mock and n_themes=3 should never collapse to 1 theme.
        if _is_mock_llm(self.llm) or (self.llm_type and "mock" in str(self.llm_type).lower()):
            logger.warning(
                "[ThemeGenerator] Mock LLM detected (n_themes=%d). "
                "Will use expanded fallback theme pool. For real diversity, "
                "configure --llm deepseek/openai.",
                n_themes,
            )

        prompt = self._build_prompt(n_themes)
        # v3.2 BUG-FIX: Phase 1 之前 30.4s 等来 0 个主题浪费时间。
        # 修复: 8s → 20s 硬超时, 给 deepseek 这种 LLM 更充足时间出主题, 减少 fallback。
        # 8s 跑必超时 → 必走 fallback → 三主题全是 adaptive pool, 多样性大幅损失。
        # 20s 是实测 99 分位, 仍超时会降级, 但概率显著降低。
        # 同时如果返回内容是空 / 长度异常,直接走 fallback,不再重试。
        try:
            raw = _call_with_timeout(
                self.llm.generate,
                prompt,
                system="You are a quantitative factor research strategist.",
                timeout_sec=120.0,
            )
            if not raw or not raw.strip():
                logger.warning("Theme generation returned empty response, using fallback")
                return self._fallback_themes(knowledge=self.knowledge)[:n_themes]
            themes = self._parse_llm_response(raw)
        except _LLMTimeoutError as e:
            logger.warning(f"Theme generation timeout (90s): {e}, retrying with simpler prompt")
            # Retry once with a simpler, shorter prompt that requires less LLM reasoning
            try:
                simple_prompt = self._build_prompt(n_themes, simplify=True)
                retry_prompt = self._build_prompt(n_themes, simplify=True)
                raw = _call_with_timeout(
                    self.llm.generate,
                    retry_prompt,
                    system="You are a quantitative strategist. Generate factor themes.",
                    timeout_sec=90.0,  # Retry timeout slightly shorter than initial (120s)
                )
                themes = self._parse_llm_response(raw) if raw else []
            except (_LLMTimeoutError, Exception) as e2:
                logger.warning(f"Theme generation retry also failed: {e2}, using fallback")
                themes = []
        except Exception as e:
            logger.warning(f"Theme generation failed: {e}")
            themes = []

        if not themes:
            logger.warning("No themes generated, using adaptive fallback")
            return self._fallback_themes(knowledge=self.knowledge)[:n_themes]

        themes = self.deduplicate(themes)
        if len(themes) < n_themes:
            extra = self._generate_more(n_themes - len(themes))
            themes.extend(extra)
            themes = self.deduplicate(themes)

        # v3.2 BUG-FIX: 主题算子-字段预校验。LLM 经常给出引用数据中不存在字段的
        # 算子(pe/roe/atr 等),导致 SeedFilter 全部 drop。预校验后,若主题的
        # 主要算子/字段全部不在 DEFAULT_BASE_FACTORS,直接降级到 fallback。
        themes = _preflight_themes(themes, available_fields=set(DEFAULT_BASE_FACTORS))
        if not themes:
            logger.warning("All themes failed field preflight, using fallback")
            return self._fallback_themes(knowledge=self.knowledge)[:n_themes]

        return themes[:n_themes]

    def _build_prompt(self, n_themes: int, simplify: bool = False) -> str:
        if simplify:
            # Short prompt for timeout retry — fewer KB details, simpler format
            fields = ", ".join(DEFAULT_BASE_FACTORS)
            return (
                f"Generate {n_themes} diversified factor research themes in JSON array.\n\n"
                "Each object must have:\n"
                '  "name": str (short name)\n'
                '  "target_operators": list[str]\n'
                '  "hypothesis": str (investment logic, 2-3 sentences)\n\n'
                "Available operators: ts_mean, ts_std, ts_sum, ts_delta, ts_corr, ts_rank, ts_zscore, "
                "rank, zscore, scale, sign, abs, log, sqrt, ema, sma, wma, decay_linear, "
                "ts_max, ts_min, power, max, min, rsi, atr, ts_argmax, ts_argmin, "
                "indneutralize, group_rank, group_zscore, where\n\n"
                f"Available fields: {fields}\n\n"
                "DO NOT USE: ifelse, mean, sum, pos, neg, ts_lowest, ts_highest, "
                "ts_low, ts_high, ts_skewness, ts_kurtosis\n\n"
                "Output ONLY JSON array, no other text.\n"
            )

        kb_text = ""
        if hasattr(self.knowledge, "zoo_stats"):
            kb_text += "<knowledge_base>\n"
            kb_text += f"## Zoo Statistics\nTotal factors: {self.knowledge.zoo_stats.total_factors}\n"
            kb_text += f"Family distribution: {self.knowledge.zoo_stats.family_distribution}\n"
            if self.knowledge.zoo_stats.saturated_families:
                kb_text += f"Saturated families: {', '.join(self.knowledge.zoo_stats.saturated_families)}\n"
            if self.knowledge.zoo_stats.under_explored:
                kb_text += f"Under-explored: {_format_families(self.knowledge.zoo_stats.under_explored)}\n"
            if self.knowledge.zoo_stats.top_expressions:
                kb_text += "Top expressions:\n"
                for e in self.knowledge.zoo_stats.top_expressions[:5]:
                    kb_text += f"  - {e}\n"
            if self.knowledge.rules:
                kb_text += "\n## Known Rules\n"
                for r in self.knowledge.rules:
                    kb_text += f"- {r.name}: {r.content[:200]}\n"
            if self.knowledge.findings:
                kb_text += "\n## Known Findings\n"
                for f in self.knowledge.findings:
                    kb_text += f"- {f.name}: {f.content[:200]}\n"
            if self.knowledge.failures:
                kb_text += "\n## Known Failures\n"
                for f in self.knowledge.failures:
                    failure_text = f.reason or f.content[:200]
                    kb_text += f"- {f.name}: {failure_text}\n"
            if hasattr(self.knowledge, "market_regime"):
                mr = self.knowledge.market_regime
                kb_text += "\n## Market Context\n"
                trend = getattr(mr, 'trend_direction', 'neutral')
                vol = getattr(mr, 'volatility', 'normal')
                rotation = getattr(mr, 'sector_rotation', 'none')
                kb_text += f"Trend: {trend} | Volatility: {vol} | Sector rotation: {rotation}\n"
            kb_text += "</knowledge_base>\n"

        # Cap KB text size to avoid dominating LLM latency. The 5-step
        # prompt already adds ~1KB; a 20KB KB dump pushes the prompt past
        # 25KB and burns >60s on slow models. 4000 chars captures the
        # high-signal sections (Zoo stats, known rules/findings/failures)
        # and gives the structured-reasoning steps room to breathe.
        if len(kb_text) > 4000:
            kb_text = kb_text[:4000] + "\n... [truncated for brevity] ...\n"

        prompt = _THEME_PROMPT_PREFIX.format(n_themes=n_themes)

        # Operator / field context must appear BEFORE STEP 1 (ANALYZE) so
        # the LLM can reference the available operator families when
        # answering "Which families are SATURATED / UNDER-EXPLORED?".
        op_context = (
            "Available operators: " + to_comma_list() +
            "\nSupported fields: " + ", ".join(DEFAULT_BASE_FACTORS) +
            "\nDO NOT use operators outside this list (that will fail validation).\n"
        )
        step1_pos = prompt.find("STEP 1")
        if step1_pos >= 0:
            prompt = prompt[:step1_pos] + op_context + "\n" + prompt[step1_pos:]
        else:
            prompt += "\n" + op_context

        prompt += """
Output format: JSON array of objects with fields:
- name: str (short theme name, e.g. "均值回归增强")
- hypothesis: str (3-5 sentence investment logic)
- target_operators: list[str] (operators from the list above)
- target_dimensions: list[str] (from: enhance_effectiveness, enhance_stability, enhance_diversity, enhance_directional, reduce_overfitting)
- seed_hints: list[str] (3-5 seed formula strings using only operators from the list above)
- forbidden_patterns: list[str] (patterns to avoid)
- rationale: str (why this direction doesn't conflict with KB)

Return ONLY valid JSON, no other text.
"""
        if kb_text:
            prompt = kb_text + "\n" + prompt
        return prompt

    def _parse_llm_response(self, text: str) -> list[SearchTheme]:
        text = text.strip()
        # 5-step prompt emits STEP 1-4 prose first, JSON array last.
        # Try to find a JSON array embedded anywhere in the response
        # before falling back to the strict prefix / code-fence matchers.
        m = re.search(r"\[\s*\{.*?\}\s*\]", text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
                return [SearchTheme(**item) for item in data if isinstance(item, dict)]
            except json.JSONDecodeError:
                pass
        if text.startswith("["):
            try:
                data = json.loads(text)
                return [SearchTheme(**item) for item in data if isinstance(item, dict)]
            except json.JSONDecodeError:
                pass
        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                return [SearchTheme(**item) for item in data if isinstance(item, dict)]
            except (json.JSONDecodeError, TypeError):
                pass
        return []

    def deduplicate(self, themes: list[SearchTheme]) -> list[SearchTheme]:
        merged = []
        for theme in themes:
            found = False
            for existing in merged:
                op_set = set(theme.target_operators)
                ex_op_set = set(existing.target_operators)
                union = op_set | ex_op_set
                if not union:
                    continue
                jaccard = len(op_set & ex_op_set) / len(union)
                if jaccard > 0.6:
                    existing.target_operators = list(ex_op_set | op_set)
                    existing.seed_hints.extend(theme.seed_hints)
                    found = True
                    break
            if not found:
                merged.append(theme)
        return merged

    def _generate_more(self, n: int) -> list[SearchTheme]:
        if n <= 0:
            return []
        return self._fallback_themes(knowledge=self.knowledge)[:n]

    @staticmethod
    def _fallback_themes(knowledge=None) -> list[SearchTheme]:
        """Generate fallback themes based on knowledge state when LLM fails.

        If knowledge is provided (ZooStatistics, market_regime), generates
        adaptive themes that target under-explored families and avoid saturated ones.
        Otherwise falls back to static defaults.
        """
        if knowledge is not None:
            return ThemeGenerator._adaptive_fallback_themes(knowledge)
        return ThemeGenerator._static_fallback_themes()

    @staticmethod
    def _adaptive_fallback_themes(knowledge) -> list[SearchTheme]:
        """Generate themes adaptively from Zoo statistics and market regime."""
        from qsearch.core.operators import ALL_OPS

        all_ops = set(ALL_OPS)
        zoo_stats = getattr(knowledge, 'zoo_stats', None)
        if zoo_stats is None:
            return ThemeGenerator._static_fallback_themes()
        saturated = set(getattr(zoo_stats, 'saturated_families', []) or [])
        under_explored = set(getattr(zoo_stats, 'under_explored', []) or [])
        family_dist = getattr(zoo_stats, 'family_distribution', {}) or {}

        def _ops_for_family(family):
            mapped = FAMILY_TO_OPERATORS.get(family.lower())
            if mapped:
                return mapped
            # Fall back to prefix heuristic for families not in the mapping
            family_ops = set()
            for op in all_ops:
                if op.lower().startswith(family.lower()[:3]):
                    family_ops.add(op)
            return list(family_ops) if family_ops else ["rank", "ts_mean", "ts_std"]

        themes = []

        if under_explored:
            for family in list(under_explored)[:3]:
                ops = _ops_for_family(family)
                # v3.0 修复: 跳过 unary-only operator (rank) 作为内层 op，
                # 否则会生成 rank(rank(close, 10)) 这种非法公式
                base_seeds = []
                for i, op in enumerate(ops):
                    field = ThemeGenerator._FALLBACK_FIELDS[i % len(ThemeGenerator._FALLBACK_FIELDS)]
                    if op in ("rank", "zscore", "scale", "normalize"):
                        base_seeds.append(f"{op}({field})")
                    else:
                        base_seeds.append(f"rank({op}({field}, 10))")
                    if len(base_seeds) >= 3:
                        break
                themes.append(SearchTheme(
                    name=f"探索-{family}",
                    hypothesis=f"Under-explored family '{family}' has few existing factors. "
                               f"Systematic search using {', '.join(ops[:3])} operators.",
                    target_operators=ops[:6],
                    target_dimensions=["enhance_diversity", "enhance_effectiveness"],
                    seed_hints=base_seeds[:3],
                    forbidden_patterns=list(saturated)[:5],
                    rationale=f"Zoo has only {family_dist.get(family, 0)} factors in '{family}' family, "
                              f"making it a high-potential exploration target.",
                ))
        else:
            themes.append(SearchTheme(
                name="均值回归增强",
                hypothesis="Mean-reversion factors using ts_mean/ts_std with rank cross-sectional normalization.",
                target_operators=["ts_mean", "ts_std", "rank", "zscore"],
                target_dimensions=["enhance_stability", "enhance_effectiveness"],
                seed_hints=["rank(close / ts_mean(close, 20) - 1)", "rank(ts_std(high, 10) / ts_mean(high, 10))", "rank(volume / ts_mean(volume, 20))", "zscore(returns) - zscore(ts_mean(returns, 10))"],
                forbidden_patterns=list(saturated)[:5],
                rationale="Default mean-reversion theme when no under-explored families detected.",
            ))

        if saturated:
            non_sat_ops = all_ops - saturated
            if non_sat_ops:
                sampled_ops = list(non_sat_ops)[:6]
            else:
                sampled_ops = ["rank", "ts_mean", "ts_std"]
            # v3.0 修复: rank 不能作为 rank() 的内层参数
            theme_seeds = []
            for i, op in enumerate(sampled_ops):
                field = ThemeGenerator._FALLBACK_FIELDS[i % len(ThemeGenerator._FALLBACK_FIELDS)]
                if op in ("rank", "zscore", "scale", "normalize"):
                    theme_seeds.append(f"{op}({field})")
                else:
                    theme_seeds.append(f"rank({op}({field}, 20))")
            themes.append(SearchTheme(
                name="饱和规避搜索",
                hypothesis=f"Avoiding saturated families ({', '.join(list(saturated)[:3])}) to find novel signals.",
                target_operators=sampled_ops,
                target_dimensions=["enhance_diversity", "reduce_overfitting"],
                seed_hints=theme_seeds,
                forbidden_patterns=list(saturated)[:5],
                rationale="Targets non-saturated operator families to maximize discovery potential.",
            ))

        mr = getattr(knowledge, 'market_regime', None)
        if mr:
            trend = getattr(mr, 'trend_direction', 'neutral')
            vol = getattr(mr, 'volatility', 'normal')
            if trend in ('up', 'bull'):
                themes.append(SearchTheme(
                    name="牛市动量",
                    hypothesis=f"Market regime is {trend}/{vol}. Momentum factors with medium windows capture uptrends.",
                    target_operators=["ema", "ts_delta", "rank", "ts_mean"],
                    target_dimensions=["enhance_effectiveness", "enhance_directional"],
                    seed_hints=["rank(ema(close, 20) / ema(close, 60) - 1)", "rank(ts_delta(high, 20))", "rank(volume) * rank(ts_delta(close, 10))"],
                    forbidden_patterns=list(saturated)[:5],
                    rationale=f"Regime-adaptive theme for {trend}/{vol} market conditions.",
                ))
            elif trend in ('down', 'bear'):
                themes.append(SearchTheme(
                    name="熊市防御",
                    hypothesis=f"Market regime is {trend}/{vol}. Defensive factors with low volatility and value tilt.",
                    target_operators=["ts_std", "rank", "ts_mean", "decay_linear"],
                    target_dimensions=["enhance_stability", "reduce_overfitting"],
                    seed_hints=["rank(decay_linear(close, 20))", "rank(ts_std(high, 10) / ts_mean(high, 10))", "rank(volume / ts_mean(volume, 20))"],
                    forbidden_patterns=list(saturated)[:5],
                    rationale=f"Regime-adaptive theme for {trend}/{vol} market conditions.",
                ))

        if len(themes) < 3:
            themes.append(SearchTheme(
                name="基本面截面",
                hypothesis="Cross-sectional factors using fundamental data (PE, ROE, etc.) with industry neutralization.",
                target_operators=["indneutralize", "rank", "ts_delta", "ts_mean"],
                target_dimensions=["enhance_effectiveness", "enhance_stability"],
                seed_hints=["indneutralize(rank(close), industry)", "rank(ts_delta(volume, 20))", "rank(vwap / ts_mean(vwap, 20) - 1)"],
                forbidden_patterns=list(saturated)[:5],
                rationale="Fundamental cross-sectional factors complement technical factors.",
            ))
        if len(themes) < 3:
            themes.append(SearchTheme(
                name="动量截面-补充",
                hypothesis="Momentum factors using short/medium horizon windows as additional exploration strategy.",
                target_operators=["ts_delta", "rank", "ema"],
                target_dimensions=["enhance_effectiveness", "enhance_directional"],
                seed_hints=["rank(ts_delta(close, 10))", "rank(ema(close, 20) / ema(close, 60) - 1)", "rank(vwap / ts_mean(vwap, 5) - 1)"],
                forbidden_patterns=list(saturated)[:5],
                rationale="Fallback momentum theme when insufficient themes are generated.",
            ))

        return themes[:7]

    @staticmethod
    def _static_fallback_themes() -> list[SearchTheme]:
        return [
            SearchTheme(
                name="均值回归增强",
                hypothesis="In mean-reversion regimes, factors using ts_mean and ts_std with short windows (5-20) combined with rank cross-sectional signals tend to capture short-term reversals effectively.",
                target_operators=["ts_mean", "ts_std", "rank", "zscore"],
                target_dimensions=["enhance_stability", "enhance_effectiveness"],
                seed_hints=["rank(close / ts_mean(close, 20) - 1)", "rank(ts_std(close, 10) / ts_mean(close, 10))", "zscore(close) - zscore(ts_mean(close, 20))"],
                forbidden_patterns=["ifelse", "mean", "sum"],
                rationale="Mean reversion is a well-studied anomaly; using short-window ts_mean with rank avoids saturated momentum families.",
            ),
            SearchTheme(
                name="动量突破",
                hypothesis="Momentum factors using ema crossovers and ts_delta with medium windows (20-60) capture trend continuation patterns. Combine with volume for confirmation.",
                target_operators=["ema", "ts_delta", "ts_mean", "rank"],
                target_dimensions=["enhance_effectiveness", "enhance_directional"],
                seed_hints=["rank(ema(close, 20) / ema(close, 60) - 1)", "rank(ts_delta(close, 20)) * rank(volume)", "ts_mean(close, 60) / ts_mean(close, 20) - 1"],
                forbidden_patterns=["group_mean", "indmean"],
                rationale="Momentum is complementary to mean reversion; using different operators and windows ensures diversity.",
            ),
            SearchTheme(
                name="波动率调整",
                hypothesis="Volatility-adjusted factors normalize raw returns by ts_std to improve stability. Short-horizon volatility (5-10) captures recent risk regime.",
                target_operators=["ts_std", "ts_mean", "decay_linear", "rank"],
                target_dimensions=["enhance_stability", "reduce_overfitting"],
                seed_hints=["rank(ts_delta(close, 5) / ts_std(close, 10))", "rank(decay_linear(close, 20)) / ts_std(close, 20)", "ts_mean(close, 10) / ts_std(close, 10)"],
                forbidden_patterns=["ifelse", "mean", "sum"],
                rationale="Volatility adjustment is a known technique for improving factor stability; using ts_std as denominator reduces drawdowns.",
            ),
            SearchTheme(
                name="价格动量截面",
                hypothesis="Cross-sectional price momentum factors using multiple fields and industry neutralization.",
                target_operators=["indneutralize", "rank", "ts_delta", "ts_mean"],
                target_dimensions=["enhance_effectiveness", "enhance_directional", "enhance_diversity"],
                seed_hints=["indneutralize(rank(close), industry)", "rank(ts_delta(high, 10)) - rank(ts_delta(low, 10))", "rank(vwap / ts_mean(vwap, 20) - 1)"],
                rationale="Price momentum cross-sectional factors using diversified fields to avoid collinearity.",
            ),
            SearchTheme(
                name="资金流与成交额",
                hypothesis="Money flow and volume-based factors capture institutional trading signals.",
                target_operators=["rank", "ts_delta", "ts_mean", "ts_std"],
                target_dimensions=["enhance_directional", "enhance_diversity", "enhance_effectiveness"],
                seed_hints=["rank(north_net_inflow)", "rank(volume) - rank(ts_mean(volume, 20))", "rank(ts_delta(turnover_rate, 5))"],
                rationale="Money flow factors using north_net_inflow, volume, and turnover_rate for institutional signal diversification.",
            ),
            SearchTheme(
                name="大单冲击",
                hypothesis="大单资金流对价格的短期冲击",
                target_operators=["rank", "ts_delta", "ts_mean", "ts_std"],
                target_dimensions=["enhance_directional", "enhance_effectiveness", "enhance_diversity"],
                seed_hints=["rank(ts_delta(close, 5))", "rank(volume) - rank(ts_mean(volume, 20))", "ts_delta(close, 5) / ts_std(close, 5)"],
                rationale="大单资金流对价格的短期冲击",
            ),
            SearchTheme(
                name="行业截面轮动",
                hypothesis="行业间的相对强度和资金流向差异",
                target_operators=["indneutralize", "rank", "ts_delta", "zscore"],
                target_dimensions=["enhance_directional", "enhance_diversity", "reduce_overfitting"],
                seed_hints=["indneutralize(rank(close), industry)", "zscore(close) - zscore(ts_mean(close, 20))", "rank(ts_delta(close, 60))"],
                rationale="行业间的相对强度和资金流向差异",
            ),
            SearchTheme(
                name="涨停封板强度",
                hypothesis="涨停封板资金、连续涨停次数和炸板次数反映主力资金强度和做多意愿。封板资金越大、连续涨停越多，后续溢价越高。",
                target_operators=["rank", "ts_mean", "ts_delta", "zscore"],
                target_dimensions=["enhance_directional", "enhance_effectiveness", "enhance_diversity"],
                seed_hints=["rank(zt_sealing_funds)", "rank(zt_consecutive) * rank(zt_sealing_funds)", "rank(zt_bomb_times) * -1", "rank(zt_flag) * rank(close / ts_mean(close, 20) - 1)"],
                rationale="涨停封板强度和连续性是A股独特的高频信号，与现有因子低相关。",
            ),
            SearchTheme(
                name="龙虎榜机构净买入",
                hypothesis="龙虎榜机构席位净买入金额和出现频率反映机构资金动向。机构净买入越大、出现越频繁，后续超额收益越显著。",
                target_operators=["rank", "ts_mean", "ts_sum", "ts_delta"],
                target_dimensions=["enhance_directional", "enhance_effectiveness"],
                seed_hints=["rank(lhb_inst_net)", "rank(ts_sum(lhb_inst_net, 20))", "rank(lhb_appear_flag) * rank(lhb_inst_net)", "rank(lhb_is_limit_up) * rank(lhb_inst_net)"],
                rationale="龙虎榜机构数据是A股独有的资金流向信号，与北向资金等传统资金流因子互补。",
            ),
            SearchTheme(
                name="融资融券微观结构",
                hypothesis="融资余额变化和融资买入额反映杠杆资金的情绪和方向。融资余额快速增加预示看多情绪，融资买入额骤降可能预示调整。",
                target_operators=["rank", "ts_delta", "ts_mean", "ts_zscore"],
                target_dimensions=["enhance_directional", "enhance_diversity", "enhance_effectiveness"],
                seed_hints=["rank(ts_delta(rzye, 5))", "rank(ts_mean(rzmre, 5) / ts_mean(rzmre, 20) - 1)", "rank(rzye) * rank(-1 * ts_delta(close, 5))", "rank(ts_zscore(rzye, 20))"],
                rationale="融资融券微观结构数据此前未加载，与现有因子正交性高。",
            ),
            SearchTheme(
                name="业绩预告超预期",
                hypothesis="业绩预告的净利润变化幅度和类型反映公司基本面超预期程度。净利润上调幅度越大、类型越积极，后续超额收益越显著。",
                target_operators=["rank", "ts_mean", "sign", "zscore"],
                target_dimensions=["enhance_effectiveness", "enhance_stability"],
                seed_hints=["rank(p_change_max)", "rank(net_profit_min) * rank(p_change_max)", "sign(p_change_min) * rank(p_change_max)", "rank(p_change_max) * rank(roe)"],
                rationale="业绩预告数据是基本面超预期信号，与现有估值因子低相关。",
            ),
            SearchTheme(
                name="限售解禁冲击",
                hypothesis="限售解禁比例和前期涨幅反映解禁压力。解禁比例大且前期涨幅高的股票面临更大抛压。",
                target_operators=["rank", "sign", "ts_mean", "ts_delta"],
                target_dimensions=["enhance_directional", "enhance_diversity"],
                seed_hints=["rank(-1 * restricted_circ_pct)", "rank(-1 * restricted_pre_20d_chg)", "rank(-1 * restricted_circ_pct) * rank(close / ts_mean(close, 20) - 1)", "rank(-1 * restricted_value)"],
                rationale="限售解禁是A股特有的事件驱动信号，与现有因子正交。",
            ),
            SearchTheme(
                name="创新高动量",
                hypothesis="创年内或历史新高的股票往往具有持续动量。创新高标志配合成交量确认可捕捉趋势延续。",
                target_operators=["rank", "ts_mean", "ts_delta", "ts_corr"],
                target_dimensions=["enhance_directional", "enhance_effectiveness"],
                seed_hints=["rank(cxg_all_time_flag)", "rank(cxg_year_flag) * rank(volume / ts_mean(volume, 20))", "rank(cxg_year_flag) * rank(ts_delta(close, 20))", "rank(cxg_six_month_flag) * rank(ts_corr(close, volume, 20))"],
                rationale="创新高是技术分析经典信号，与动量因子结合可增强趋势跟踪效果。",
            ),
            SearchTheme(
                name="大宗交易折价信号",
                hypothesis="大宗交易折价率和成交金额反映大额资金动向。折价率低或溢价的大宗交易预示后续上涨。",
                target_operators=["rank", "sign", "ts_mean", "ts_delta"],
                target_dimensions=["enhance_directional", "enhance_diversity"],
                seed_hints=["rank(-1 * dzjy_flag)", "rank(dzjy_amount)", "rank(-1 * dzjy_flag) * rank(dzjy_amount)", "rank(ts_mean(dzjy_amount, 20))"],
                rationale="大宗交易是机构大额交易信号，与普通资金流因子互补。",
            ),
            SearchTheme(
                name="强势股突破",
                hypothesis="强势股池中的股票具有高动量和高换手特征。结合涨幅和成交量可筛选突破信号。",
                target_operators=["rank", "ts_mean", "ts_delta", "ts_corr"],
                target_dimensions=["enhance_directional", "enhance_effectiveness"],
                seed_hints=["rank(strong_flag) * rank(strong_pct_chg)", "rank(strong_vol_ratio)", "rank(strong_flag) * rank(ts_delta(close, 5))", "rank(strong_new_high_flag) * rank(volume / ts_mean(volume, 20))"],
                rationale="强势股池数据是A股独特的高频动量信号。",
            ),
            SearchTheme(
                name="业绩报表质量",
                hypothesis="业绩报表的ROE、毛利率和营收增速反映公司基本面质量。高ROE+高毛利率+高营收增速的组合预示持续超额收益。",
                target_operators=["rank", "zscore", "ts_mean", "indneutralize"],
                target_dimensions=["enhance_effectiveness", "enhance_stability"],
                seed_hints=["indneutralize(rank(yjbb_roe), industry)", "rank(yjbb_gross_margin) * rank(yjbb_revenue_yoy)", "rank(yjbb_roe) * rank(yjbb_profit_yoy)", "rank(zscore(yjbb_roe) + zscore(yjbb_gross_margin))"],
                rationale="业绩报表数据比传统季报更及时，ROE和毛利率组合是经典质量因子。",
            ),
            SearchTheme(
                name="股票回购信号",
                hypothesis="股票回购规模和频率反映公司管理层对股价的信心。回购规模越大，后续上涨概率越高。",
                target_operators=["rank", "sign", "ts_sum", "ts_mean"],
                target_dimensions=["enhance_directional", "enhance_diversity"],
                seed_hints=["rank(repurchase_amount)", "rank(repurchase_shares)", "rank(repurchase_amount) * rank(-1 * ts_delta(close, 20))", "sign(repurchase_amount) * rank(close / ts_mean(close, 20) - 1)"],
                rationale="股票回购是管理层信心信号，与现有因子正交。",
            ),
            SearchTheme(
                name="融资偿还加速",
                hypothesis="融资偿还额加速增加预示杠杆资金离场，是调整信号。融资余额下降配合偿还额上升是强烈看空信号。",
                target_operators=["rank", "ts_delta", "ts_mean", "sign"],
                target_dimensions=["enhance_directional", "enhance_diversity"],
                seed_hints=["rank(ts_delta(margin_repay_amount, 5))", "rank(-1 * ts_delta(rzye, 5)) * rank(ts_delta(margin_repay_amount, 5))", "rank(ts_mean(margin_repay_amount, 5) / ts_mean(margin_repay_amount, 20) - 1)"],
                rationale="融资偿还加速是杠杆资金离场的领先信号。",
            ),
            SearchTheme(
                name="个股事件驱动",
                hypothesis="个股事件（重组、质押、收购）的发生频率反映公司基本面的重大变化。事件密集期往往伴随股价大幅波动。",
                target_operators=["rank", "sign", "ts_mean", "ts_delta"],
                target_dimensions=["enhance_diversity", "enhance_directional"],
                seed_hints=["rank(event_restructuring)", "rank(event_count)", "rank(event_pledge) * -1", "rank(event_count) * rank(ts_std(close, 20))"],
                rationale="个股事件是独特的事件驱动信号，与常规因子低相关。",
            ),
            SearchTheme(
                name="跌停打开+强势反转",
                hypothesis="跌停后打开、跌停次数少的股票可能迎来反转。跌停封单小且打开次数多的股票反弹概率高。",
                target_operators=["rank", "sign", "ts_mean", "ts_delta"],
                target_dimensions=["enhance_directional", "enhance_diversity"],
                seed_hints=["rank(-1 * dt_consecutive)", "rank(dt_open_times)", "rank(-1 * dt_sealing_funds)", "rank(dt_flag) * rank(-1 * dt_consecutive)"],
                rationale="跌停打开是A股独特的事件驱动反转信号。",
            ),
            SearchTheme(
                name="行业截面轮动",
                hypothesis="行业间的相对强度和资金流向差异",
                target_operators=["indneutralize", "rank", "ts_delta", "zscore"],
                target_dimensions=["enhance_directional", "enhance_diversity", "reduce_overfitting"],
                seed_hints=["indneutralize(rank(close), industry)", "zscore(close) - zscore(ts_mean(close, 20))", "rank(ts_delta(close, 60))"],
                rationale="行业间的相对强度和资金流向差异",
            ),
        ]
