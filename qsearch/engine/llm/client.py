"""
LLMClient — LLM 抽象层

提供两种实现:
  - MockLLM:  模板驱动，无需 API 调用，适合测试和演示
  - RealLLM:  封装 OpenAI / Anthropic API，适合生产使用

完整的 Alpha Portrait 流程:
  1. generate_portrait()  →  Name + Logic + PseudoCode
  2. propose_parameters()  →  3 组候选参数值 (保守/中性/激进)
  3. correct_formula()     →  语法纠错循环
  4. evaluate_overfitting() →  ORS 评估
"""

import json
import logging
import random
import re
import threading
import time
import httpx
from dataclasses import dataclass, field
from typing import Optional, Any

from qsearch.core.operators import to_prompt_text as _ops_prompt, ALL_OPS


def _fields_prompt(max_fields: int = 80) -> str:
    """Dynamically build canonical allowed-fields prompt from field_registry SSOT.

    Prioritizes core OHLCV / price-action fields first, followed by high-frequency
    alternative / flow fields, so truncation never drops essential columns.
    """
    try:
        from qsearch.core.field_registry import LLM_AGENT_ALLOW_FIELDS, PRICE_FIELDS
        core = sorted(PRICE_FIELDS & LLM_AGENT_ALLOW_FIELDS)
        rest = sorted(LLM_AGENT_ALLOW_FIELDS - set(core))
        fields = core + rest
        if len(fields) > max_fields:
            fields = fields[:max_fields]
        return ", ".join(fields)
    except Exception:
        return "close, open, high, low, volume, amount, vwap, returns, turnover_rate, adv20"
from qsearch.engine._expression_tools import ExpressionTools, SYMBOLIC_PARAM
from qsearch.engine._time_tracker import get_tracker as _tt
from qsearch.engine.llm._prompt_helpers import (
    PORTRAIT_SYSTEM_PROMPT,
    _fmt_ger,
    _fmt_constraints,
    _format_portrait_fields,
    format_portrait_prompt,
)



# ── 数据类型 ──

@dataclass
class AlphaPortrait:
    """Alpha Portrait: LLM 生成的两阶段产物的第一阶段"""
    name: str = ""
    logic: str = ""
    pseudo_code: str = ""
    param_sets: list[dict] = field(default_factory=list)


# ── Prompt 模板 ──

PORTRAIT_SYSTEM_PROMPT = """你是一个量化因子研究员。你的任务是为给定的优化方向生成一个 Alpha Portrait。

当前因子: {current_formula}
优化维度: {refinement_dimension}
已有有效因子 (供灵感参考，不要直接复制): {few_shot_examples}
禁止使用的结构 (命中则拒绝): {forbidden_structures}
{theme_section}

请以 JSON 格式输出:
{{
  "name": "Alpha 名称 (一句话)",
  "logic": "投资逻辑 (3-5 句话)",
  "pseudo_code": "伪代码 (使用符号参数 W1, W2, ... 代替具体数值)",
  "param_sets": [
    {{"W1": ..., "W2": ...}},
    {{"W1": ..., "W2": ...}},
    {{"W1": ..., "W2": ...}}
  ]
}}

要求:
- 只返回 JSON，不要其他文字
- pseudo_code 必须是单行可执行公式，不是多行伪代码
- 伪代码必须使用符号参数 W1, W2... 代替具体数值
- 窗口参数只允许正整数(1~500)或符号参数，不能是表达式或列名
- 提供 3 组参数值 (保守/中性/激进)，每组参数的值范围 1~500

【严格禁止的不存在算子】(使用这些会报语法错误)
✗ ifelse → 用 where(cond, true_val, false_val)
✗ mean / sum → 用 ts_mean(x, N) / ts_sum(x, N)
✗ pos / neg → 用 max(x, 0) / -x
✗ ts_low / ts_lowest / ts_high / ts_highest → 用 ts_min / ts_max
✗ ts_skewness / ts_kurtosis / ts_regression / ts_wmean / ts_median / indmean / group_mean / vector_neut → 不支持
✗ if(a, b, c) → 用 where(a, b, c)
✗ atan → 不支持

【可用算子的完整列表】（记录在 qsearch/core/operators.py）
{operator_list}
"""


# ── Fallback 黄金模板池 ──
# 当 LLM 输出异常时随机选取，避免所有 fallback 都是同一公式
_FALLBACK_TEMPLATES = [
    ("rank(close / open - 1)", [{"W1": 5}, {"W1": 10}, {"W1": 20}]),
    ("rank(ts_delta(close, 5) / ts_mean(close, 20))", [{"W1": 5}, {"W1": 10}, {"W1": 20}]),
    ("rank(ts_corr(returns, volume, 10))", [{"W1": 5}, {"W1": 10}, {"W1": 20}]),
    ("rank(ts_std(returns, 20))", [{"W1": 5}, {"W1": 10}, {"W1": 20}]),
    ("rank(close / ts_mean(close, 20))", [{"W1": 5}, {"W1": 10}, {"W1": 20}]),
    ("rank(ts_corr(close, volume, 5))", [{"W1": 5}, {"W1": 10}, {"W1": 20}]),
    ("rank(ts_delta(volume, 5) * sign(ts_delta(close, 1)))", [{"W1": 5}, {"W1": 10}, {"W1": 20}]),
]


def _random_fallback() -> tuple:
    """从黄金模板池随机选取一个 fallback。"""
    return random.choice(_FALLBACK_TEMPLATES)


# ── Mock LLM ──

class MockLLM:
    """
    模板驱动的 Mock LLM。
    无需 API 调用，但模拟了完整的 Alpha Portrait 流程。
    适合测试、演示、快速原型。
    """

    def __init__(self):
        self.used_portraits = set()
        self._used_portraits_lock = threading.Lock()
        self._rng = random.Random()  # per-instance RNG, thread-safe

        # Alpha Portrait 模板库
        self.portrait_templates = [
            {
                # M1: was misleadingly named "量价背离反转" while the formula
                # is just a VWAP deviation z-score. Renamed to reflect what
                # the formula actually computes. For true volume-price
                # divergence detection, use the vpd(price, volume, N) operator
                # (see services/expression.py) or the "量价方向背离" template
                # below.
                "name": "VWAP偏离反转",
                "logic": "当价格显著偏离成交量加权均价(VWAP)时，表明市场情绪可能"
                         "过度反应，预期价格将回归 VWAP。这本质是 VWAP 偏离度"
                         "的 z-score，与『量价方向背离』(price vs volume direction)"
                         "是不同的概念。",
                "pseudo_code": "ts_zscore(ts_mean(close - vwap, W1), W2)",
                "param_sets": [{"W1": 5, "W2": 10}, {"W1": 10, "W2": 20}, {"W1": 20, "W2": 40}],
                "family": "ts_decay_linear",
            },
            {
                # M1 follow-up: a real volume-price divergence template using
                # the vpd operator. Sits next to the VWAP template so users
                # searching for 量价 see both and pick the right one.
                "name": "量价方向背离",
                "logic": "价与量同向表示趋势确认（量价齐升/齐跌），反向则预示"
                         "趋势可能反转。用 sign(Δprice) - sign(Δvolume) 的 N 日"
                         "均值衡量：当价格上而量缩（或反之）时信号最强。"
                         "公式直接捕捉 direction disagreement，与 VWAP 偏离不同。",
                "pseudo_code": "vpd(close, volume, W1)",
                "param_sets": [{"W1": 5}, {"W1": 10}, {"W1": 20}],
                "family": "ts_corr",
            },
            {
                "name": "动量加速度",
                "logic": "传统的动量因子 (过去 N 日收益率) 已经被广泛使用。"
                         "动量加速度 (收益率的二阶差分) 提供了增量信息——"
                         "它捕捉了趋势的强度变化，在趋势加速阶段具有预测力。",
                "pseudo_code": "ts_delta(ts_mean(close, W1), W2) / ts_std(close, W1)",
                "param_sets": [{"W1": 5, "W2": 3}, {"W1": 10, "W2": 5}, {"W1": 20, "W2": 10}],
                "family": "ts_delta",
            },
            {
                "name": "成交量结构突变",
                "logic": "成交量在趋势转折点往往出现结构性变化。"
                         "当成交量在短期内异常放大或萎缩 (超过 N 日均值 ±M 倍标准差) 时，"
                         "往往预示着价格趋势的转变。",
                "pseudo_code": "rank(ts_std(volume, W1)) * rank(abs(close / ts_mean(close, W1) - 1))",
                "param_sets": [{"W1": 5}, {"W1": 10}, {"W1": 20}],
                "family": "ts_std",
            },
            {
                "name": "波动率调整的反转",
                "logic": "在低波动率环境中，反转效应更强。"
                         "通过波动率调整反转信号，可提高夏普比率。",
                "pseudo_code": "-1 * rank(ts_delta(close, W1)) / ts_std(close, W1)",
                "param_sets": [{"W1": 5}, {"W1": 10}, {"W1": 20}],
                "family": "ts_delta",
            },
            {
                "name": "量价相关性动量",
                "logic": "量价正相关时趋势持续，负相关时趋势反转。捕捉信息流。",
                "pseudo_code": "rank(ts_corr(close, volume, W1)) * rank(ts_mean(volume, W2))",
                "param_sets": [{"W1": 5, "W2": 5}, {"W1": 10, "W2": 10}, {"W1": 20, "W2": 20}],
                "family": "ts_corr",
            },
            {
                "name": "多周期趋势确认",
                "logic": "短周期和长周期趋势方向一致时信号最强，可过滤短期噪声。",
                "pseudo_code": "rank(ts_mean(close, W1) / ts_mean(close, W2)) * rank(ts_mean(volume, W3))",
                "param_sets": [
                    {"W1": 5, "W2": 20, "W3": 5},
                    {"W1": 10, "W2": 40, "W3": 10},
                    {"W1": 20, "W2": 60, "W3": 20},
                ],
                "family": "ts_decay_linear",
            },
            {
                "name": "日内价格区间扩展",
                "logic": "价格区间扩展预示新趋势或趋势加速，基于波动率聚集效应。",
                "pseudo_code": "rank(high - low) * rank(ts_std(close, W1))",
                "param_sets": [{"W1": 5}, {"W1": 10}, {"W1": 20}],
                "family": "ts_volatility",
            },
            {
                "name": "成交量衰减反转",
                "logic": "价格大幅波动后成交量衰减说明趋势力量减弱，可能反转。",
                "pseudo_code": "ts_mean(volume, W1) / decay_linear(volume, W2) * rank(ts_delta(close, W3))",
                "param_sets": [
                    {"W1": 5, "W2": 5, "W3": 1},
                    {"W1": 10, "W2": 10, "W3": 3},
                    {"W1": 20, "W2": 20, "W3": 5},
                ],
                "family": "ts_decay_linear",
            },
            {
                "name": "横截面相对强弱",
                "logic": "相对于市场整体的个股强弱是预测未来收益的有效信号。"
                         "个股表现与大盘趋势背离时往往蕴含超额收益机会。",
                "pseudo_code": "rank(close / ts_mean(close, W1)) * zscore(volume)",
                "param_sets": [{"W1": 5}, {"W1": 10}, {"W1": 20}],
                "family": "cross_sectional",
            },
            {
                "name": "波动率择时反转",
                "logic": "波动率飙升后市场往往回归平静，反转概率上升。"
                         "高波动+高成交量的组合在极端行情后具有预测力。",
                "pseudo_code": "rank(ts_std(close, W1)) * rank(ts_delta(volume, W2))",
                "param_sets": [
                    {"W1": 5, "W2": 1},
                    {"W1": 10, "W2": 3},
                    {"W1": 20, "W2": 5},
                ],
                "family": "ts_volatility",
            },
            {
                "name": "趋势强度加速度",
                "logic": "趋势的加速度 (二阶导数) 比速度 (一阶导数) 更早发出衰退信号。"
                         "收益率二阶差分为正时趋势加速，为负时趋势衰减。",
                "pseudo_code": "rank(ts_delta(ts_delta(close, W1), W2)) / ts_std(close, W1)",
                "param_sets": [
                    {"W1": 5, "W2": 3},
                    {"W1": 10, "W2": 5},
                    {"W1": 20, "W2": 10},
                ],
                "family": "ts_delta",
            },
            {
                "name": "量价同步性趋势",
                "logic": "量价同步变化 (同涨同跌) 表明趋势共识强。"
                         "量价背离表明趋势分歧大，可能即将反转。",
                "pseudo_code": "rank(ts_corr(close, volume, W1)) * rank(ts_delta(close, W2))",
                "param_sets": [
                    {"W1": 5, "W2": 1},
                    {"W1": 10, "W2": 3},
                    {"W1": 20, "W2": 5},
                ],
                "family": "ts_corr",
            },
        ]

        # ── 新增portrait模板: 行业中性化 + 基本面 + 长周期 ──
        self.portrait_templates.extend([
            {
                "name": "行业中性化量价动量",
                "family": "cross_sectional",
                "logic": "行业内相对强弱×异常量信号, 消除行业系统性因素",
                "pseudo_code": "indneutralize(rank(ts_mean(close/open-1, W1) * rank(volume/ts_mean(volume, W2))), industry)",
                "param_sets": [
                    {"W1": 5, "W2": 20},
                    {"W1": 10, "W2": 40},
                    {"W1": 20, "W2": 60},
                ],
            },
            {
                "name": "行业中性化波动率反转",
                "family": "ts_delta",
                "logic": "低波动率放大的日内反转信号, 行业内排名消除行业beta",
                "pseudo_code": "indneutralize(-1 * rank(ts_delta(close, W1)) / ts_std(close, W1), industry)",
                "param_sets": [
                    {"W1": 5},
                    {"W1": 10},
                    {"W1": 20},
                ],
            },
            {
                "name": "行业中性化价值动量",
                "family": "cross_sectional",
                "logic": "行业内PE排名反转×短期动量, 经典价值+动量复合",
                "pseudo_code": "indneutralize(rank(-1 * pe) * rank(ts_delta(close, W1) / ts_std(close, W2)), industry)",
                "param_sets": [
                    {"W1": 5, "W2": 20},
                    {"W1": 10, "W2": 60},
                    {"W1": 20, "W2": 60},
                ],
            },
            {
                "name": "ROE趋势因子",
                "family": "ts_decay_linear",
                "logic": "ROE变化率×成交量确认, 基本面趋势+资金面验证",
                "pseudo_code": "rank(ts_delta(roe, W1)) * rank(volume / ts_mean(volume, W2))",
                "param_sets": [
                    {"W1": 60, "W2": 20},
                    {"W1": 120, "W2": 40},
                ],
            },
            {
                "name": "PB行业中性反转",
                "family": "cross_sectional",
                "logic": "PB行业内排名×反转信号, 深度价值策略",
                "pseudo_code": "indneutralize(rank(-1 * pb / ts_mean(pb, W1)) * rank(-ts_delta(close, W2)), industry)",
                "param_sets": [
                    {"W1": 60, "W2": 10},
                    {"W1": 120, "W2": 20},
                ],
            },
            {
                "name": "长周期动量",
                "family": "ts_decay_linear",
                "logic": "60/120日动量×均值回归确认, 中长期趋势",
                "pseudo_code": "rank(ts_mean(close, W1) / ts_mean(close, W2)) * rank(volume / ts_mean(volume, W2))",
                "param_sets": [
                    {"W1": 60, "W2": 120},
                    {"W1": 40, "W2": 90},
                ],
            },
        ])
        self.syntax_errors = [
            "函数名拼写错误: 'meean' → 'ts_mean'",
            "缺少参数: ts_std(x, W1) 需要 2 个参数",
            "括号不匹配: 检查开闭括号数量",
            "未知算子: 'zscor' → 'zscore'",
        ]

        # 后续优化用的模板 (输入维度 → 修改策略)
        self.refinement_templates = {
            "effectiveness": [
                # 添加排名
                "rank({})",
                # 添加与动量因子的交互
                "rank({}) * rank(ts_delta(close, 5))",
                # 标准化
                "zscore({})",
            ],
            "stability": [
                # 滚动平均平滑
                "ts_mean({}, 10)",
                # 加波动率调整
                "rank({}) / ts_std(close, 20)",
                # 更长的窗口
                "ts_mean({}, 20)",
            ],
            "turnover": [
                # 延长窗口
                "ts_mean({}, 5)",
                # 减去横截面排名
                "{} - rank({})",
            ],
            "diversity": [
                # 添加相关性项
                "rank(ts_corr(close, volume, 10)) * rank({})",
                # 换基
                "{} * (close / vwap)",
            ],
        }

    def generate_portrait(self, context: dict) -> AlphaPortrait:
        """
        生成 Alpha Portrait。

        Args:
            context: {
                'current_formula': str,
                'refinement_dimension': str,
                'few_shot_examples': list[str],
                'forbidden_structures': list[str],
                'theme_hypothesis': str,          # Smart Pipeline
                'theme_target_operators': list,    # Smart Pipeline
                'theme_forbidden_patterns': list,  # Smart Pipeline
            }
        """
        dim = context.get('refinement_dimension', 'effectiveness')
        current = context.get('current_formula', '')
        theme_hypothesis = context.get('theme_hypothesis', '')
        theme_ops = context.get('theme_target_operators', [])

        # 选择与维度相关的 portrait，避免重复
        with self._used_portraits_lock:
            _used = set(self.used_portraits)
        candidates = [t for t in self.portrait_templates
                      if t['pseudo_code'] not in _used]
        if not candidates:
            candidates = self.portrait_templates

        # 根据维度偏好筛选
        dim_family_map = {
            'effectiveness': ['ts_corr', 'ts_delta', 'ts_decay_linear'],
            'stability': ['ts_std', 'cross_sectional'],
            'turnover': ['arithmetic', 'cross_sectional'],
            'diversity': ['ts_corr', 'ts_std'],
        }
        preferred = dim_family_map.get(dim, [])
        if preferred:
            preferred_candidates = [t for t in candidates
                                    if t['family'] in preferred]
            if preferred_candidates:
                candidates = preferred_candidates

        # Smart Pipeline: 优先选取与 theme target_operators 匹配的模板
        if theme_ops:
            theme_candidates = []
            for t in candidates:
                pseudo = t.get('pseudo_code', '')
                if any(op in pseudo for op in theme_ops):
                    theme_candidates.append(t)
            if theme_candidates:
                candidates = theme_candidates

        # Data pool constraint: exclude templates with unavailable fundamental fields
        data_pool_constraint = context.get('data_pool_constraint', '')
        if '仅包含 OHLCV' in data_pool_constraint:
            forbidden_fields = {'pe', 'pb', 'roe', 'eps', 'bps', 'industry',
                                'revenue', 'netprofit_margin', 'roe_ttm'}
            _ohclv_ok = [
                t for t in candidates
                if not any(f in t.get('pseudo_code', '') for f in forbidden_fields)
                and 'indneutralize' not in t.get('pseudo_code', '')
            ]
            if _ohclv_ok:
                candidates = _ohclv_ok
            # else: keep original candidates rather than crash on empty list
            # (LLM prior knowledge may still produce forbidden fields, but FieldGuard catches them)

        selected = self._rng.choice(candidates)
        with self._used_portraits_lock:
            self.used_portraits.add(selected['pseudo_code'])

        return AlphaPortrait(
            name=selected['name'],
            logic=selected['logic'],
            pseudo_code=selected['pseudo_code'],
            param_sets=selected['param_sets'],
        )

    def generate_formula(self, portrait: AlphaPortrait) -> str:
        """从 Portrait 生成公式"""
        return portrait.pseudo_code

    def batch_generate_formulas(self, portrait: AlphaPortrait, n: int = 3) -> list[str]:
        """从同一个 Portrait 批量生成 n 个公式 (Mock: 参数微调生成变体)"""
        import copy
        base = portrait.pseudo_code
        results = [base]
        params = ExpressionTools.extract_symbolic_params(base)
        if params:
            import re
            for i in range(1, n):
                variant = base
                for p in params:
                    idx = ord(p[-1]) - ord('0') if p[-1].isdigit() else 1
                    new_val = 5 * (idx + i)
                    variant = re.sub(r'\b' + p + r'\b', str(new_val), variant)
                results.append(variant)
        while len(results) < n:
            results.append(base)
        return results[:n]

    def propose_parameters(self, formula: str) -> list[dict]:
        """
        提出 3 组候选参数值。
        如果公式已经包含符号参数但没有参数集，生成默认值。
        """
        params = ExpressionTools.extract_symbolic_params(formula)
        if not params:
            return [{}]

        # 生成 3 组默认值
        param_sets = []
        base_values = {}
        for p in params:
            # 从参数名推断默认值：W1=5, W2=10, W3=15 ...
            default = 5 * (ord(p[-1]) - ord('0') + 1) if p[-1].isdigit() else 10
            base_values[p] = default

        multipliers = [1, 2, 4]
        for m in multipliers:
            param_sets.append({k: v * m for k, v in base_values.items()})

        return param_sets

    def correct_formula(self, formula: str, error_message: str) -> str:
        """
        根据错误信息修正公式。
        """
        # 尝试修复常见的语法问题
        fixed = formula.strip()

        # 修复括号匹配
        opens = fixed.count('(')
        closes = fixed.count(')')
        if opens > closes:
            fixed += ')' * (opens - closes)
        elif closes > opens:
            fixed = '(' * (closes - opens) + fixed

        # 检查是否有未知算子，用已知算子替换
        for match in re.finditer(r'(\w[\w.]*)\s*\(', fixed):
            name = match.group(1).lower()
            if name not in ALL_OPS:
                # 尝试模糊匹配
                candidates = [op for op in ALL_OPS if name in op or op in name]
                if candidates:
                    fixed = fixed.replace(match.group(1), candidates[0], 1)

        return fixed

    def refine_formula(self, formula: str, dimension: str) -> str:
        """
        基于优化维度对公式进行变异 (用于 MCTS Expansion)。
        """
        templates = self.refinement_templates.get(dimension, [
            "rank({})",
            "zscore({})",
        ])

        template = random.choice(templates)
        new_formula = template.format(formula)

        # 检查是否有效
        valid, _ = ExpressionTools.validate_expression(new_formula)
        if valid:
            return new_formula
        return formula  # 降级返回原始公式

    def evaluate_overfitting(self, formula: str, metrics: dict = None) -> float:
        """
        评估公式的过拟合风险 (0=高风险, 100=低风险)。

        模拟评估：基于公式的复杂度、嵌套深度、算子数量。
        """
        score = 100.0

        # 嵌套深度每层 -5
        depth = ExpressionTools.count_nesting_depth(formula)
        score -= max(0, depth - 3) * 8

        # 长度惩罚：超过 100 字符每 20 个 -2
        if len(formula) > 100:
            score -= (len(formula) - 100) / 20 * 2

        # 算子数量惩罚：超过 5 个算子每多一个 -3
        ops = ExpressionTools.extract_operators(formula)
        if len(ops) > 5:
            score -= (len(ops) - 5) * 3

        # 如果有 ts_corr + ts_delta 的组合 +2 (常见有效结构)
        if 'ts_corr' in ops and 'ts_delta' in ops:
            score += 5

        # 如果包含过多的 '1' 常量，可能过拟合 (只计独立的 1，排除 W1、10 等)
        ones = len(re.findall(r'\b1\b', formula))
        if ones >= 3:
            score -= ones * 3

        return max(0, min(100, score))

    def evaluate_interpretability(self, formula: str) -> float:
        """评估公式的可解释性 (0=差, 100=好)"""
        score = 50.0

        depth = ExpressionTools.count_nesting_depth(formula)
        ops = ExpressionTools.extract_operators(formula)

        # 嵌套深度适中 +10
        if 2 <= depth <= 5:
            score += 15
        elif depth > 7:
            score -= 20

        # 算子数量适中 +10
        if 1 <= len(ops) <= 4:
            score += 15
        elif len(ops) > 7:
            score -= 15

        # 有 rank/zscore +5 (常见标准化)
        for op in ops:
            if op in ('rank', 'zscore'):
                score += 5

        # 有已知有效算子组合 +5
        if 'ts_corr' in ops or 'ts_delta' in ops:
            score += 5

        return max(0, min(100, score))

    def evaluate_overfitting_and_interpretability(self, formula: str, metrics: dict = None) -> tuple[float, float]:
        """组合评估：一次调用返回 (overfitting_score, interpretability_score)。"""
        return self.evaluate_overfitting(formula, metrics), self.evaluate_interpretability(formula)


# ── Real LLM (OpenAI) ──

    def generate(self, prompt: str, system: str = "",
                  temperature: float = 1.0, max_tokens: int = 1024) -> str:
        """通用文本生成 (Mock: 返回空 JSON 数组, 用于 ThemeGenerator)"""
        if "JSON" in prompt or "json" in prompt:
            return "[]"
        if "Evaluate" in prompt or "evaluate" in prompt:
            return '{"logical_coherence": 50, "overfitting_risk": 50, "uniqueness": 50, "recommendation": "review", "reason": "Mock evaluation."}'
        return ""


class OpenAIClient:
    """
    真实 OpenAI API 封装。
    仅用于生产环境，需要设置 OPENAI_API_KEY 环境变量。
    """

    def __init__(self, model: str = "gpt-4o", api_key: str = None,
                 max_retries: int = 10):
        self.model = model
        self.api_key = api_key
        self.max_retries = max_retries
        self._client = None




    def generate(self, prompt: str, system: str = "",
                  temperature: float = 1.0, max_tokens: int = 1024) -> str:
        """通用文本生成 (ThemeGenerator 等使用)"""
        return self._call(system, prompt, temperature=temperature, max_tokens=max_tokens)

    def _get_client(self):
        if self._client is None:
            import openai
            from openai import OpenAI
            api_key = self.api_key
            if not api_key:
                import os
                api_key = os.environ.get("OPENAI_API_KEY")
            self._client = OpenAI(api_key=api_key)
        return self._client

    def _call(self, system_prompt: str, user_prompt: str,
              temperature: float = 1.0, max_tokens: int = 1024) -> str:
        client = self._get_client()
        logger = logging.getLogger(__name__)
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.warning(f"[OpenAIClient] 尝试 {attempt}/{self.max_retries} 失败: {e}")
                if attempt == self.max_retries:
                    raise
                time.sleep(min(2 ** attempt, 30))

    def generate_portrait(self, context: dict) -> AlphaPortrait:
        theme_hypothesis = context.get('theme_hypothesis', '')
        theme_ops = context.get('theme_target_operators', [])
        theme_forbidden = context.get('theme_forbidden_patterns', [])
        theme_section = ""
        if theme_hypothesis:
            theme_section = (
                f"\n<investment_theme>\n{theme_hypothesis}"
                f"\nTarget operators: {', '.join(theme_ops)}"
                f"\nAvoid these patterns: {', '.join(theme_forbidden)}"
                f"\n</investment_theme>\n"
                f"\nGenerate Alpha Portraits that align with this investment theme."
            )
        ctx = dict(context)
        ctx['theme_section'] = theme_section
        sys_prompt = format_portrait_prompt(ctx, _ops_prompt())
        user_prompt = "请生成 Alpha Portrait:"
        response = self._call(sys_prompt, user_prompt, temperature=1.1, max_tokens=1024)

        # 解析 JSON 响应
        try:
            data = json.loads(response)
            return AlphaPortrait(
                name=data.get("name", ""),
                logic=data.get("logic", ""),
                pseudo_code=data.get("pseudo_code", ""),
                param_sets=data.get("param_sets", []),
            )
        except (json.JSONDecodeError, KeyError) as e:
            fb_expr, fb_params = _random_fallback()
            return AlphaPortrait(
                name="Fallback",
                logic=response[:200],
                pseudo_code=fb_expr,
                param_sets=fb_params,
            )

    def generate_formula(self, portrait: AlphaPortrait) -> str:
        sys_prompt = "你是一个量化因子研究员。请从 Alpha Portrait 生成公式，使用符号参数。"
        user_prompt = f"Alpha Portrait: {portrait.name}\n逻辑: {portrait.logic}\n伪代码: {portrait.pseudo_code}\n\n请生成公式 (只返回公式，不要其他文字):"
        return self._call(sys_prompt, user_prompt, temperature=0.8, max_tokens=500)

    def propose_parameters(self, formula: str) -> list[dict]:
        params = ExpressionTools.extract_symbolic_params(formula)
        if not params:
            return [{}]

        sys_prompt = "你是一个量化因子研究员。请提供 3 组候选参数值 (保守/中性/激进)。"
        user_prompt = f"公式: {formula}\n符号参数: {params}\n\n请以 JSON 格式返回 3 组参数值:\n[{{...}}, {{...}}, {{...}}]"
        response = self._call(sys_prompt, user_prompt, temperature=0.5, max_tokens=300)

        try:
            data = json.loads(response)
            if isinstance(data, list) and len(data) > 0:
                return data[:3]
        except json.JSONDecodeError:
            pass
        return [{p: 5 for p in params}, {p: 10 for p in params}, {p: 20 for p in params}]

    def correct_formula(self, formula: str, error_message: str) -> str:
        # 先清理：去代码块、去多行、取最后一行
        cleaned = formula.strip()
        if '```' in cleaned:
            parts = cleaned.split('```')
            cleaned = parts[-2] if len(parts) >= 2 else parts[-1]
            cleaned = cleaned.strip()
        lines = [l.strip() for l in cleaned.split('\n') if l.strip() and not l.startswith('#')]
        if lines:
            cleaned = lines[-1]
        cleaned = cleaned.strip().strip('`').strip()

        sys_prompt = (
            "你是量化公式语法纠错助手。请修正公式中的语法错误。\n\n"
            "可用算子: rank, zscore, scale, sign, abs, log, sqrt, tanh, sigmoid, exp, negate,\n"
            "  ts_mean, ts_std, ts_sum, ts_max, ts_min, ts_shift, ts_delta, ts_rank,\n"
            "  ts_argmax, ts_argmin, ts_zscore, ts_av_diff, decay_linear, product,\n"
            "  ts_corr, ts_cov, power, sign_power, max, min,\n"
            "  where, clip, trade_when, indneutralize, group_rank, group_zscore,\n"
            "  ema, sma, wma, rsi, atr, boll_upper, boll_lower, boll_mid\n\n"
            f"可用字段: {_fields_prompt()}\n\n"
            "规则:\n"
            "- 窗口参数必须是1~500的整数或符号参数(W1,W2等)，不能是列名或表达式\n"
            "- 不要使用: ifelse, mean, sum, pos, neg, ts_low, ts_high, ts_skewness, group_mean\n"
            "- ts_min(x, N)/ts_max(x, N) 的第二个参数是窗口整数；二元 min(a,b)/max(a,b) 才接受两个列\n"
            "- indneutralize(x, industry) 第二个参数是industry/sector，不是整数\n"
        )
        user_prompt = f"公式: {cleaned}\n错误: {error_message}\n\n请输出修正后的公式 (只输出公式):"
        result = self._call(sys_prompt, user_prompt, temperature=0.3, max_tokens=500)
        if result:
            result = result.strip().split('\n')[-1].strip('`').strip()
        return result

    def evaluate_overfitting(self, formula: str, metrics: dict = None) -> float:
        sys_prompt = "你是量化因子过拟合评估专家。请评估以下因子的过拟合风险，输出 0-100 的分数。"
        metrics_str = json.dumps(metrics) if metrics else "无"
        user_prompt = f"公式: {formula}\n回测指标: {metrics_str}\n\n请输出过拟合风险评分 (0=高风险, 100=低风险)，只输出数字:"
        response = self._call(sys_prompt, user_prompt, temperature=0.1, max_tokens=50)
        try:
            return max(0, min(100, float(response.strip())))
        except ValueError:
            return 50.0

    def evaluate_interpretability(self, formula: str) -> float:
        """评估公式的可解释性 (0=差, 100=好)，优先使用 LLM 评估，失败时降级为启发式"""
        sys_prompt = (
            "你是一个量化因子可解释性评估专家。\n"
            "请评估以下因子的可解释性，输出 0-100 的分数。\n"
            "评分标准:\n"
            "  - 90-100: 简单直观，如 rank(close/open - 1)\n"
            "  - 70-89: 清晰但需要一定理解\n"
            "  - 50-69: 中等复杂度，有明确逻辑\n"
            "  - 30-49: 复杂，需要仔细分析\n"
            "  - 0-29: 极其复杂，难以理解\n"
            "只输出数字分数，不要其他文字。"
        )
        user_prompt = f"公式: {formula}\n\n请输出可解释性评分 (0-100):"
        try:
            response = self._call(sys_prompt, user_prompt, temperature=0.1, max_tokens=50)
            return max(0, min(100, float(response.strip())))
        except (ValueError, AttributeError, Exception):
            pass
        # 降级: 启发式评估
        from qsearch.engine._expression_tools import ExpressionTools
        score = 50.0
        depth = ExpressionTools.count_nesting_depth(formula)
        ops = ExpressionTools.extract_operators(formula)
        if 2 <= depth <= 5:
            score += 15
        elif depth > 7:
            score -= 20
        if 1 <= len(ops) <= 4:
            score += 15
        elif len(ops) > 7:
            score -= 15
        for op in ops:
            if op in ('rank', 'zscore'):
                score += 5
        if 'ts_corr' in ops or 'ts_delta' in ops:
            score += 5
        return max(0, min(100, score))

    def evaluate_overfitting_and_interpretability(self, formula: str, metrics: dict = None) -> tuple[float, float]:
        """组合评估：一次 LLM 调用返回 (overfitting_score, interpretability_score)。

        将两次独立调用合并为一次，减少 API 延迟。
        失败时降级为分步调用。
        """
        import json as _json, re as _re
        metrics_str = _json.dumps(metrics) if metrics else "无"
        sys_prompt = (
            "你是量化因子评估专家。请同时评估以下因子的过拟合风险和可解释性。\n"
            "输出格式: OVERFITTING=<0-100整数> INTERPRETABILITY=<0-100整数>\n"
            "过拟合评分 (0=高风险, 100=低风险): 考虑公式复杂度、嵌套深度、常量使用。\n"
            "可解释性评分 (0=难理解, 100=简单直观): 考虑公式长度、算子数量、逻辑清晰度。"
        )
        user_prompt = (
            f"公式: {formula}\n回测指标: {metrics_str}\n\n"
            f"请输出: OVERFITTING=<数字> INTERPRETABILITY=<数字>"
        )
        try:
            response = self._call(sys_prompt, user_prompt, temperature=0.1, max_tokens=50)
            ors = interp = None
            m = _re.search(r'OVERFITTING\s*=\s*(-?\d+)', response, _re.IGNORECASE)
            if m:
                ors = max(0, min(100, float(m.group(1))))
            m = _re.search(r'INTERPRETABILITY\s*=\s*(-?\d+)', response, _re.IGNORECASE)
            if m:
                interp = max(0, min(100, float(m.group(1))))
            if ors is not None and interp is not None:
                return ors, interp
        except Exception:
            pass
        return self.evaluate_overfitting(formula, metrics), self.evaluate_interpretability(formula)


class DeepSeekClient:
    """
    DeepSeek API 封装。

    DeepSeek 使用 OpenAI 兼容 API，格式与 OpenAIClient 一致。
    自动从 .env 文件或环境变量读取 DEEPSEEK_API_KEY。

    默认模型: deepseek-chat (也可用 deepseek-reasoner)
    """

    # DeepSeek 定价 (每 1M tokens)
    INPUT_COST_PER_M = 0.27
    OUTPUT_COST_PER_M = 1.10

    def __init__(self, model: str = None, api_key: str = None,
                 base_url: str = None, max_retries: int = 10,
                 max_concurrent: int = 3,
                 default_headers: dict = None,
                 fallbacks: list[dict] = None,
                 circuit_breaker_threshold: int = 5,
                 circuit_breaker_cooldown: float = 60.0,
                 max_calls: int | None = None):
        # 自动从 .env 加载 (如果环境变量尚未设置)
        self._load_dotenv()

        import os as _os
        self.model = model or _os.environ.get("DEEPSEEK_MODEL") or _os.environ.get(
            "MINIMAX_MODEL", "deepseek-chat")
        self.api_key = api_key or _os.environ.get("DEEPSEEK_API_KEY") or _os.environ.get(
            "MINIMAX_API_KEY", "")
        self.base_url = base_url or _os.environ.get("DEEPSEEK_BASE_URL") or _os.environ.get(
            "MINIMAX_BASE_URL", "https://api.deepseek.com/v1")
        self.max_retries = max_retries
        self.default_headers = default_headers or {}
        self._client = None
        self._client_fallbacks = []
        self._semaphore = threading.Semaphore(max_concurrent)

        # 成本追踪与调用预算硬上限
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.estimated_cost = 0.0
        self.total_calls = 0
        self.max_calls = max_calls

        # 备用供应商
        self._fallbacks = fallbacks if fallbacks is not None else []

        # Circuit breaker: track consecutive failures so we don't burn
        # 10 retries × 60s timeout per call when the API is fully down.
        # After `threshold` consecutive failures, fast-fail subsequent calls
        # for `cooldown` seconds. Reset on first success.
        self._circuit_breaker_threshold = circuit_breaker_threshold
        self._circuit_breaker_cooldown = circuit_breaker_cooldown
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._cb_lock = threading.Lock()

    @staticmethod
    def _load_dotenv():
        """从项目根目录的 .env 文件加载环境变量 (不覆盖已有)"""
        import os as _os
        from pathlib import Path as _Path
        env_path = _Path(__file__).resolve().parent.parent.parent.parent / ".env"
        if not env_path.exists():
            return
        try:
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    _os.environ.setdefault(k.strip(), v.strip())
        except Exception:
            pass

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY not set. "
                    "Check .env or set environment variable."
                )
            from openai import OpenAI
            kwargs = dict(api_key=self.api_key, base_url=self.base_url, max_retries=0)
            if self.default_headers:
                kwargs["default_headers"] = self.default_headers
            # 使用显式 httpx 传输层超时，防止 TCP 半开连接挂死
            http_client = httpx.Client(
                timeout=httpx.Timeout(120.0, connect=20.0, read=120.0)
            )
            self._client = OpenAI(http_client=http_client, **kwargs)
        return self._client

    def _call(self, system_prompt: str, user_prompt: str,
              temperature: float = 1.0, max_tokens: int = 4096) -> str:
        _t0 = time.time()
        logger = logging.getLogger(__name__)

        # Budget cap: prevent runaway API spend in unattended CI/routine runs.
        if self.max_calls is not None and self.total_calls >= self.max_calls:
            raise RuntimeError(
                f"[DeepSeekClient] Call budget exhausted ({self.total_calls}/{self.max_calls})"
            )

        # Circuit breaker: fast-fail if the breaker is open.
        with self._cb_lock:
            now = time.time()
            if self._circuit_open_until > now:
                remaining = self._circuit_open_until - now
                msg = (
                    f"[DeepSeekClient] Circuit breaker OPEN, "
                    f"fast-failing for {remaining:.0f}s "
                    f"({self._consecutive_failures} consecutive failures)"
                )
                logger.warning(msg)
                raise RuntimeError(msg)

        with self._semaphore:
            try:
                client = self._get_client()
                for attempt in range(1, self.max_retries + 1):
                    try:
                        response = client.chat.completions.create(
                            model=self.model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            temperature=temperature,
                            max_tokens=max_tokens,
                            timeout=120,
                        )
                        content = response.choices[0].message.content
                        if not content and hasattr(response.choices[0].message, 'reasoning_content'):
                            content = response.choices[0].message.reasoning_content

                        if content:
                            content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()

                        self.total_calls += 1
                        if hasattr(response, 'usage') and response.usage:
                            self.total_input_tokens += response.usage.prompt_tokens or 0
                            self.total_output_tokens += response.usage.completion_tokens or 0
                            self.estimated_cost = (
                                self.total_input_tokens * self.INPUT_COST_PER_M
                                + self.total_output_tokens * self.OUTPUT_COST_PER_M
                            ) / 1_000_000

                        # Reset circuit breaker on first success.
                        with self._cb_lock:
                            if self._consecutive_failures > 0:
                                logger.info(
                                    f"[DeepSeekClient] Circuit breaker reset "
                                    f"after {self._consecutive_failures} failures"
                                )
                            self._consecutive_failures = 0
                            self._circuit_open_until = 0.0

                        return content or ""
                    except Exception as e:
                        logger.warning(f"[DeepSeekClient] 尝试 {attempt}/{self.max_retries} 失败: "
                                       f"type={type(e).__name__} model={self.model} url={self.base_url} err={e}",
                                       exc_info=(attempt == 1))
                        if attempt == self.max_retries:
                            # Trip the breaker only on full retry exhaustion.
                            with self._cb_lock:
                                self._consecutive_failures += 1
                                if self._consecutive_failures >= self._circuit_breaker_threshold:
                                    self._circuit_open_until = (
                                        time.time() + self._circuit_breaker_cooldown
                                    )
                                    logger.error(
                                        f"[DeepSeekClient] Circuit breaker TRIPPED "
                                        f"after {self._consecutive_failures} consecutive failures, "
                                        f"cooldown {self._circuit_breaker_cooldown:.0f}s"
                                    )
                            logger.error(f"[DeepSeekClient] 全部 {self.max_retries} 次重试耗尽, "
                                          f"model={self.model} url={self.base_url}", exc_info=True)
                            raise
                        time.sleep(min(2 ** attempt, 30))
                return ""
            finally:
                _tt().record("llm:api_call", time.time() - _t0)

    def generate(self, prompt: str, system: str = "",
                  temperature: float = 1.0, max_tokens: int = 4096) -> str:
        """通用文本生成 (ThemeGenerator 等使用)"""
        return self._call(system, prompt, temperature=temperature, max_tokens=max_tokens)

    def cost_report(self) -> dict:
        """返回成本报告"""
        return {
            "total_calls": self.total_calls,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "estimated_cost_usd": round(self.estimated_cost, 4),
        }

    def generate_portrait(self, context: dict) -> AlphaPortrait:
        _logger = logging.getLogger(__name__)
        _logger.info(f"[DeepSeekClient] >>> generate_portrait 调用, 当前公式={context.get('current_formula', 'N/A')[:80]}")
        theme_hypothesis = context.get('theme_hypothesis', '')
        theme_ops = context.get('theme_target_operators', [])
        theme_forbidden = context.get('theme_forbidden_patterns', [])
        theme_section = ""
        if theme_hypothesis:
            theme_section = (
                f"\n<investment_theme>\n{theme_hypothesis}"
                f"\nTarget operators: {', '.join(theme_ops)}"
                f"\nAvoid these patterns: {', '.join(theme_forbidden)}"
                f"\n</investment_theme>\n"
                f"\nGenerate Alpha Portraits that align with this investment theme."
            )
        extra_emphasis = (
            "\n\n【重复强调】\n"
            "- pseudo_code 必须是单行可执行公式，不是多行伪代码\n"
            "- 窗口参数只能是正整数(1~500)或符号参数 W1,W2...，绝对不能写列名或表达式\n"
            "- 绝对不要使用以下不存在函数: ifelse, mean, sum, pos, neg, ts_low, ts_high, ts_skewness, group_mean, indmean, atan, ts_wmean, ts_median, ts_lowest, ts_highest\n"
            "- 示例正确格式: \"ts_zscore(ts_mean(close - vwap, W1), W2)\"\n"
            "- 示例错误格式: \"x = ts_mean(close, W1)\\ny = x - close\" (多行)\n"
            "- 示例错误格式: \"ts_mean(indneutralize(close, industry), industry)\" (industry 不是窗口整数)\n"
        )
        ctx = dict(context)
        ctx['theme_section'] = theme_section
        sys_prompt = format_portrait_prompt(ctx, _ops_prompt()) + extra_emphasis
        user_prompt = "请生成 Alpha Portrait:"
        response = self._call(sys_prompt, user_prompt, temperature=1.1)
        try:
            import json, re
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', response.strip(), flags=re.DOTALL)
            data = json.loads(cleaned)
            return AlphaPortrait(
                name=data.get("name", ""),
                logic=data.get("logic", ""),
                pseudo_code=data.get("pseudo_code", ""),
                param_sets=data.get("param_sets", []),
            )
        except (json.JSONDecodeError, KeyError) as e:
            return AlphaPortrait(
                name="Fallback",
                logic=response[:200],
                pseudo_code="rank(close / open - 1)",
                param_sets=[{"W1": 5}, {"W1": 10}, {"W1": 20}],
            )

    def batch_generate_portraits(self, context: dict, n: int = 10) -> list:
        """批量生成 N 个 Alpha Portrait，一次 LLM 调用。推理模型友好：思考一次产出多个。"""
        import json, re
        theme_hypothesis = context.get('theme_hypothesis', '')
        theme_ops = context.get('theme_target_operators', [])
        theme_forbidden = context.get('theme_forbidden_patterns', [])
        theme_section = ""
        if theme_hypothesis:
            theme_section = (
                f"\n<investment_theme>\n{theme_hypothesis}"
                f"\nTarget operators: {', '.join(theme_ops)}"
                f"\nAvoid these patterns: {', '.join(theme_forbidden)}"
                f"\n</investment_theme>\n"
                f"\nGenerate Alpha Portraits that align with this investment theme."
            )
        extra = (
            "\n\n【严格格式约束】\n"
            "- pseudo_code 必须是单行可执行公式，不是多行伪代码\n"
            "- 窗口参数只允许正整数(1~500)或符号参数W1,W2等，不能写列名或表达式\n"
            "- 不要使用不存在的函数: ifelse, mean, sum, pos, neg, ts_low, ts_high, ts_lowest, ts_highest, ts_skewness, group_mean, indmean, atan, ts_wmean, ts_median\n"
            "- 可用算子列表参见上方系统提示中的【可用算子的完整列表】\n"
            f"- 固定返回纯JSON数组 (长度恰好{n}), 不要 markdown 代码块包裹\n"
            f"- JSON数组中每个元素需包含字段: name, logic, pseudo_code, param_sets\n"
        )
        ctx = dict(context)
        ctx['theme_section'] = theme_section
        sys_prompt = format_portrait_prompt(ctx, _ops_prompt()) + extra
        user_prompt = f"请一次性生成{n}个不同的 Alpha Portrait:"
        _logger = logging.getLogger(__name__)
        _logger.info(f"[DeepSeekClient] >>> batch_generate_portraits n={n}, 当前公式={context.get('current_formula', 'N/A')[:80]}")
        # 推理模型需要更多 token 配额完成思考后才输出 content
        response = self._call(sys_prompt, user_prompt, temperature=1.1, max_tokens=8192)
        cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', response.strip(), flags=re.DOTALL)
        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                portraits = []
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    portraits.append(AlphaPortrait(
                        name=item.get("name", ""),
                        logic=item.get("logic", ""),
                        pseudo_code=item.get("pseudo_code", ""),
                        param_sets=item.get("param_sets", []),
                    ))
                return portraits
        except (json.JSONDecodeError, KeyError, AttributeError):
            logging.getLogger(__name__).debug(
                f"[batch_generate_portraits] JSON parse failed, raw={cleaned[:200]}")
        return []

    def generate_formula(self, portrait: AlphaPortrait) -> str:
        import re
        sys_prompt = (
            "你是一个量化因子研究员。\n"
            "请从 Alpha Portrait 生成一个单行因子表达式。\n"
            "要求:\n"
            "- 只生成一行表达式，不要代码块，不要换行\n"
            "- 使用符号参数 W1, W2 等，不要写死数值\n"
            "- 窗口参数只能是正整数(1~500)或符号参数，不能写列名或表达式\n"
            "- 可用算子: ts_mean, ts_std, ts_sum, ts_delta, ts_shift, ts_corr, ts_rank, ts_zscore,\n"
            "  decay_linear, ts_av_diff, product, ts_max, ts_min, ts_argmax, ts_argmin,\n"
            "  ts_cov, rank, zscore, scale, sign, abs, log, sqrt, power, sign_power,\n"
            "  max, min, where, clip, indneutralize, group_rank, group_zscore\n"
            "- 不存在的函数(禁止使用): ifelse, mean, sum, pos, neg, ts_low, ts_high,\n"
            "  ts_lowest, ts_highest, ts_skewness, ts_kurtosis, group_mean, indmean, atan,\n"
            "  ts_wmean, ts_median, ts_regression\n"
            f"- 支持的字段: {_fields_prompt()}\n"
            "- 不要使用赋值语句 (=)，直接输出表达式\n"
        )
        user_prompt = (
            f"Alpha Portrait: {portrait.name}\n"
            f"逻辑: {portrait.logic}\n"
            f"伪代码: {portrait.pseudo_code}\n\n"
            f"请生成单行因子表达式:"
        )
        return self._call(sys_prompt, user_prompt, temperature=0.8, max_tokens=500)

    def batch_generate_formulas(self, portrait: AlphaPortrait, n: int = 3) -> list[str]:
        """从同一个 Alpha Portrait 批量生成 n 个因子表达式 (一次大模型调用)"""
        sys_prompt = (
            "你是一个量化因子研究员。\n"
            f"请从 Alpha Portrait 生成{n}个不同的单行因子表达式，每行一个。\n"
            "要求:\n"
            "- 每行一个表达式，不要额外文字\n"
            "- 使用符号参数 W1, W2 等，不要写死数值\n"
            "- 窗口参数只能是正整数(1~500)或符号参数，不能写列名或表达式\n"
            "- 可用算子: ts_mean, ts_std, ts_sum, ts_delta, ts_shift, ts_corr, ts_rank, ts_zscore,\n"
            "  decay_linear, ts_av_diff, product, ts_max, ts_min, ts_argmax, ts_argmin,\n"
            "  ts_cov, rank, zscore, scale, sign, abs, log, sqrt, sign_power, max, min, where, indneutralize\n"
            "- 不存在的函数(禁止使用): ifelse, mean, sum, pos, neg, ts_low, ts_high, ts_lowest, ts_highest,\n"
            "  ts_skewness, ts_kurtosis, group_mean, indmean, atan, ts_wmean, ts_median, ts_regression\n"
            f"- 支持的字段: {_fields_prompt()}\n"
        )
        user_prompt = (
            f"Alpha Portrait: {portrait.name}\n"
            f"逻辑: {portrait.logic}\n"
            f"伪代码: {portrait.pseudo_code}\n\n"
            f"请一次性输出{n}个不同的因子表达式，每行一个:\n"
            f"1.\n2.\n3.\n"
        )
        raw = self._call(sys_prompt, user_prompt, temperature=0.9, max_tokens=1500)
        # 解析多行响应
        formulas = []
        for line in raw.strip().split("\n"):
            line = line.strip()
            if line.startswith("```"):
                continue
            line = line.strip("`").strip()
            line = re.sub(r"^\s*(?:\d+[\.\)、]\s*|[-*]\s*|表达式[:：]\s*|Expression[:：]\s*)", "", line)
            line = line.strip()
            # 提取有算子的行
            if line and any(op in line for op in ("ts_", "rank(", "zscore(", "log(", "abs(", "sign(", "decay_linear(", "close", "volume", "vwap", "returns", "adv20")):
                formulas.append(line)
        return formulas[:n]

    def propose_parameters(self, formula: str) -> list[dict]:
        import json, re
        _logger = logging.getLogger(__name__)
        _logger.info(f"[DeepSeekClient] >>> propose_parameters formula={formula[:80]}")
        params = ExpressionTools.extract_symbolic_params(formula)
        if not params:
            return [{}]

        sys_prompt = "你是一个量化因子研究员。请提供 3 组候选参数值 (保守/中性/激进)。"
        user_prompt = (
            f"公式: {formula}\n符号参数: {params}\n\n"
            f"请以 JSON 格式返回 3 组参数值:\n[{{...}}, {{...}}, {{...}}]"
        )
        response = self._call(sys_prompt, user_prompt, temperature=0.5, max_tokens=300)

        try:
            data = json.loads(response)
            if isinstance(data, list) and len(data) > 0:
                return data[:3]
        except (json.JSONDecodeError, Exception):
            pass
        return [{p: 5 for p in params}, {p: 10 for p in params}, {p: 20 for p in params}]

    def correct_formula(self, formula: str, error_message: str) -> str:
        _logger = logging.getLogger(__name__)
        _logger.info(f"[DeepSeekClient] >>> correct_formula formula={formula[:80]} err={error_message[:80]}")
        # 先清理：去代码块、去多行、取最后一行
        cleaned = formula.strip()
        if '```' in cleaned:
            parts = cleaned.split('```')
            cleaned = parts[-2] if len(parts) >= 2 else parts[-1]
            cleaned = cleaned.strip()
        lines = [l.strip() for l in cleaned.split('\n') if l.strip() and not l.startswith('#')]
        if lines:
            cleaned = lines[-1]
        cleaned = cleaned.strip().strip('`').strip()

        sys_prompt = (
            "你是量化公式语法纠错助手。请修正公式中的语法错误。\n\n"
            "可用算子: rank, zscore, scale, sign, abs, log, sqrt, tanh, sigmoid, exp, negate,\n"
            "  ts_mean, ts_std, ts_sum, ts_max, ts_min, ts_shift, ts_delta, ts_rank,\n"
            "  ts_argmax, ts_argmin, ts_zscore, ts_av_diff, decay_linear, product,\n"
            "  ts_corr, ts_cov, power, sign_power, max, min,\n"
            "  where, clip, trade_when, indneutralize, group_rank, group_zscore,\n"
            "  ema, sma, wma, rsi, atr, boll_upper, boll_lower, boll_mid\n\n"
            f"可用字段: {_fields_prompt()}\n\n"
            "规则:\n"
            "- 窗口参数必须是1~500的整数或符号参数(W1,W2等)，不能是列名或表达式\n"
            "- 不要使用: ifelse, mean, sum, pos, neg, ts_low, ts_high, ts_skewness, group_mean\n"
            "- ts_min(x, N)/ts_max(x, N) 的第二个参数是窗口整数；二元 min(a,b)/max(a,b) 才接受两个列\n"
            "- indneutralize(x, industry) 第二个参数是industry/sector，不是整数\n"
            "- ⚠️ boll_upper/boll_lower/boll_mid 只接受 2 个参数 (列, 窗口)，不要传入标准差倍数\n"
        )
        user_prompt = f"公式: {cleaned}\n错误: {error_message}\n\n请输出修正后的公式 (只输出公式):"
        result = self._call(sys_prompt, user_prompt, temperature=0.3, max_tokens=500)
        if result:
            result = result.strip().split('\n')[-1].strip('`').strip()
        return result

    def evaluate_overfitting(self, formula: str, metrics: dict = None) -> float:
        import json as _json
        sys_prompt = "你是量化因子过拟合评估专家。请评估以下因子的过拟合风险，输出 0-100 的分数。"
        metrics_str = _json.dumps(metrics) if metrics else "无"
        user_prompt = (
            f"公式: {formula}\n回测指标: {metrics_str}\n\n"
            f"请输出过拟合风险评分 (0=高风险, 100=低风险)，只输出数字:"
        )
        response = self._call(sys_prompt, user_prompt, temperature=0.1, max_tokens=50)
        try:
            return max(0, min(100, float(response.strip())))
        except (ValueError, AttributeError):
            return 50.0

    def evaluate_interpretability(self, formula: str) -> float:
        """评估公式的可解释性 (0=差, 100=好)，优先使用 LLM 评估，失败时降级为启发式"""
        import json as _json
        sys_prompt = (
            "你是一个量化因子可解释性评估专家。\n"
            "请评估以下因子的可解释性，输出 0-100 的分数。\n"
            "评分标准:\n"
            "  - 90-100: 简单直观，如 rank(close/open - 1)\n"
            "  - 70-89: 清晰但需要一定理解\n"
            "  - 50-69: 中等复杂度，有明确逻辑\n"
            "  - 30-49: 复杂，需要仔细分析\n"
            "  - 0-29: 极其复杂，难以理解\n"
            "只输出数字分数，不要其他文字。"
        )
        user_prompt = f"公式: {formula}\n\n请输出可解释性评分 (0-100):"
        try:
            response = self._call(sys_prompt, user_prompt, temperature=0.1, max_tokens=50)
            return max(0, min(100, float(response.strip())))
        except (ValueError, AttributeError, Exception):
            pass
        # 降级: 启发式评估
        from qsearch.engine._expression_tools import ExpressionTools as _ET
        score = 50.0
        depth = _ET.count_nesting_depth(formula)
        ops = _ET.extract_operators(formula)
        if 2 <= depth <= 5: score += 15
        elif depth > 7: score -= 20
        if 1 <= len(ops) <= 4: score += 15
        elif len(ops) > 7: score -= 15
        for op in ops:
            if op in ('rank', 'zscore'): score += 5
        if 'ts_corr' in ops or 'ts_delta' in ops: score += 5
        return max(0, min(100, score))

    def evaluate_overfitting_and_interpretability(self, formula: str, metrics: dict = None) -> tuple[float, float]:
        """组合评估：一次 LLM 调用返回 (overfitting_score, interpretability_score)。

        将两次独立调用合并为一次，减少 API 延迟。
        失败时降级为分步调用。
        """
        import json as _json, re as _re
        metrics_str = _json.dumps(metrics) if metrics else "无"
        sys_prompt = (
            "你是量化因子评估专家。请同时评估以下因子的过拟合风险和可解释性。\n"
            "输出格式: OVERFITTING=<0-100整数> INTERPRETABILITY=<0-100整数>\n"
            "过拟合评分 (0=高风险, 100=低风险): 考虑公式复杂度、嵌套深度、常量使用。\n"
            "可解释性评分 (0=难理解, 100=简单直观): 考虑公式长度、算子数量、逻辑清晰度。"
        )
        user_prompt = (
            f"公式: {formula}\n回测指标: {metrics_str}\n\n"
            f"请输出: OVERFITTING=<数字> INTERPRETABILITY=<数字>"
        )
        try:
            response = self._call(sys_prompt, user_prompt, temperature=0.1, max_tokens=50)
            ors = interp = None
            m = _re.search(r'OVERFITTING\s*=\s*(-?\d+)', response, _re.IGNORECASE)
            if m:
                ors = max(0, min(100, float(m.group(1))))
            m = _re.search(r'INTERPRETABILITY\s*=\s*(-?\d+)', response, _re.IGNORECASE)
            if m:
                interp = max(0, min(100, float(m.group(1))))
            if ors is not None and interp is not None:
                return ors, interp
        except Exception:
            pass
        return self.evaluate_overfitting(formula, metrics), self.evaluate_interpretability(formula)

    def generate_candidates_for_profile(
        self,
        profile: Any,
        *,
        allowed_fields: list[str] | tuple[str, ...] | None = None,
        existing_summary: str = "",
        focus_direction: str = "",
        avoid_summary: str = "",
        n: int = 8,
        temperature: float = 0.8,
    ) -> list[dict[str, Any]]:
        """Generate structured factor candidates tailored to a ``MiningProfile``.

        Returns a list of dicts with keys:
        ``name``, ``expression``, ``hypothesis``, ``direction``, ``target_regimes``, ``family``.
        """
        fields = list(allowed_fields) if allowed_fields is not None else [
            f.strip() for f in _fields_prompt(max_fields=120).split(",") if f.strip()
        ]
        sys_prompt, user_prompt = build_mining_prompt(
            profile,
            allowed_fields=fields,
            existing_summary=existing_summary,
            focus_direction=focus_direction,
            avoid_summary=avoid_summary,
            n=n,
        )
        raw = self._call(sys_prompt, user_prompt, temperature=temperature, max_tokens=4096)
        cleaned = (raw or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except Exception:
            return []
        if not isinstance(data, list):
            return []

        default_regimes = list(getattr(profile, "target_regimes", ()) or ())
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            expr = str(item.get("expression", "")).strip()
            if not expr:
                continue
            raw_dir = item.get("direction", 1)
            eff_dir = -1 if str(raw_dir).strip() == "-1" else 1
            raw_regs = item.get("target_regimes")
            t_regs = (
                [str(r).strip().upper() for r in raw_regs if str(r).strip()]
                if isinstance(raw_regs, list) and raw_regs
                else default_regimes
            )
            out.append(
                {
                    "name": str(item.get("name") or f"llm_cand_{idx + 1}").strip(),
                    "expression": expr,
                    "hypothesis": str(item.get("hypothesis") or "").strip(),
                    "direction": eff_dir,
                    "target_regimes": t_regs,
                    "family": str(item.get("family") or "llm").strip(),
                }
            )
        return out[:n]

    def propose_new_directions(
        self,
        memory_summary: str,
        *,
        allowed_fields: list[str] | tuple[str, ...] | None = None,
        mode: str = "unconditional",
        target_regimes: list[str] | tuple[str, ...] = (),
        n: int = 3,
        temperature: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Propose fresh, economically orthogonal A-share research directions."""
        fields = list(allowed_fields) if allowed_fields is not None else [
            f.strip() for f in _fields_prompt(max_fields=120).split(",") if f.strip()
        ]
        fields_str = ", ".join(str(f) for f in fields)
        ops_str = _ops_prompt()
        t_regs = [str(r).strip().upper() for r in target_regimes if str(r).strip()]

        sys_prompt = (
            "你是 A 股量化研究总监，负责持续开拓新的因子研究方向并避开已证伪的死胡同。\n"
            f"目标模式: {mode} | 目标市场状态: {t_regs}\n"
            f"可用字段: {fields_str}\n"
            f"可用算子:\n{ops_str}\n"
            "硬约束:\n"
            "- 每个方向必须在经济机制上与已有准入因子、待深挖方向及已淘汰死胡同正交。\n"
            "- 严格禁止使用未来数据或未列出的字段。\n"
            "- 只输出 JSON 数组，每项包含: "
            "direction_id (snake_case 英文短名), title (中文标题), thesis (经济假设与差异化逻辑), "
            "seed_operators (字符串列表), seed_fields (字符串列表), mode, target_regimes (字符串列表)。\n"
        )
        user_prompt = (
            f"请基于以下累计研究记忆，提出 {n} 个全新的、值得探索的研究方向（JSON 数组）:\n"
            f"{memory_summary}\n"
        )
        raw = self._call(sys_prompt, user_prompt, temperature=temperature, max_tokens=2048)
        cleaned = (raw or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except Exception:
            return []
        if not isinstance(data, list):
            return []

        out: list[dict[str, Any]] = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            did = str(item.get("direction_id") or f"proposed_dir_{idx + 1}").strip()
            title = str(item.get("title") or did).strip()
            thesis = str(item.get("thesis") or "").strip()
            if not did or not thesis:
                continue
            raw_regs = item.get("target_regimes")
            item_regs = (
                [str(r).strip().upper() for r in raw_regs if str(r).strip()]
                if isinstance(raw_regs, list) and raw_regs
                else t_regs
            )
            out.append(
                {
                    "direction_id": did,
                    "title": title,
                    "thesis": thesis,
                    "seed_operators": [str(o).strip() for o in (item.get("seed_operators") or []) if str(o).strip()],
                    "seed_fields": [str(f).strip() for f in (item.get("seed_fields") or []) if str(f).strip()],
                    "mode": str(item.get("mode") or mode).strip(),
                    "target_regimes": item_regs,
                }
            )
        return out[:n]


def build_mining_prompt(
    profile: Any,
    *,
    allowed_fields: list[str] | tuple[str, ...],
    existing_summary: str = "",
    focus_direction: str = "",
    avoid_summary: str = "",
    n: int = 8,
) -> tuple[str, str]:
    """Build mode-aware ``(system_prompt, user_prompt)`` for factor discovery.

    Separates unconditional ``MAIN_POOL`` mining from regime-specialist
    ``CONDITIONAL_REGIME`` mining aligned with ``factor-evaluation`` and ``alpha-governor``.
    """
    fields_str = ", ".join(str(f) for f in allowed_fields)
    ops_str = _ops_prompt()
    mode = str(getattr(profile, "mode", "unconditional"))
    target_route = str(getattr(profile, "target_route", "MAIN_POOL"))
    target_regimes = list(getattr(profile, "target_regimes", ()) or ())
    horizons = list(getattr(profile, "horizons", (5, 10, 20)))

    if mode == "conditional_regime":
        mode_guidance = (
            f"目标路由: {target_route} (目标市场状态: {target_regimes})\n"
            "要求:\n"
            "- 本批因子专门在目标市场状态中发挥显著 Alpha，通过 alpha-governor C1-C6 门禁。\n"
            "- 外部状态门控由 alpha-governor 统一执行，禁止在表达式内部写未来函数或硬编码日期。\n"
            "- 在非目标市场状态下应避免严重反向毒性 (off_regime_floor_ic >= -0.04)。\n"
        )
    elif mode == "event_gate":
        mode_guidance = (
            f"目标路由: {target_route}\n"
            "要求:\n"
            "- 挖掘稀疏事件或尾部风险排雷过滤信号，重点避免最差分组回撤。\n"
        )
    elif mode == "high_attack":
        mode_guidance = (
            f"目标路由: {target_route} (High-Attack Right-Tail)\n"
            "要求:\n"
            "- 挖掘右偏进攻型高盈亏比因子，关注 Top-10/Top-20 净值弹性与 T+2 滞后存活。\n"
        )
    else:
        mode_guidance = (
            f"目标路由: {target_route} (全周期无条件因子)\n"
            "要求:\n"
            "- 挖掘全市场、跨周期稳定的截面 Alpha，高覆盖率、低换手、强经济直觉。\n"
            "- 需通过 factor-evaluation 6/7-Gate 硬准入并与既有 MAIN_POOL 低相关。\n"
        )

    sys_prompt = (
        "你是 A 股量化因子研究专家，只输出严格因果、单行可执行的因子表达式。\n"
        f"{mode_guidance}"
        f"可用算子:\n{ops_str}\n"
        f"可用字段: {fields_str}\n"
        f"目标持仓周期: {horizons}\n"
        "硬约束:\n"
        "- 严禁使用负 shift (如 ts_shift(x, -1) / delay(x, -1)) 或未来数据。\n"
        "- 严禁使用未列出的字段或赋值语句 (=)。\n"
        "- direction 语义: 若 expression 本身已经以 negate(...) 或前置负号 '-' 开头（已将低值映射为高分），则 direction 必须填 1，严禁双重取负。\n"
        "- 严格只输出 JSON 数组，每项包含: "
        "name, expression, hypothesis, direction (1 或 -1), target_regimes (字符串列表), family。\n"
    )
    user_prompt = f"请生成 {n} 个结构多样、机制清晰的候选因子 JSON 数组。"
    if focus_direction:
        user_prompt += f"\n\n【本轮重点探索方向】\n{focus_direction}\n"
    if existing_summary:
        user_prompt += f"\n\n已有因子/覆盖盲区参考:\n{existing_summary}\n"
    if avoid_summary:
        user_prompt += f"\n\n【已尝试/已淘汰死胡同（严禁重复浪费算力）】\n{avoid_summary}\n"
    return sys_prompt, user_prompt

