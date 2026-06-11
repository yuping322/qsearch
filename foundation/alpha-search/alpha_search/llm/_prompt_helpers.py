"""
Prompt Helpers — Alpha Portrait Prompt 视觉分层 (DualPrompt v3.0)

将所有 prompt 格式化逻辑集中到本模块，**Pure functions** 风格：
  - 接受 context dict，返回 str
  - 无副作用、无 LLM 调用、无 IO

设计要点:
  - **DualPrompt 视觉分层**: 通用知识层 (跨算子族稳定经验) vs 任务特定层 (当前算子族)
  - **硬禁止 / 软风险 分层呈现**: 🚫 vs ⚠️ 视觉区分，LLM 注意力集中
  - **fallback safe**: 空 context 不会 KeyError，返回空字符串或空字段

调用方:
  - `quantgpt.engine.llm.client` (DeepSeekClient.generate_portrait / batch_generate_portraits)
  - `quantgpt.engine.llm.async_client` (AsyncDeepSeekClient.generate_portrait / batch_generate_portraits)
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 1. 视觉分层的 GER (Global Experience Replay) 段
# ════════════════════════════════════════════════════════════════════════════

_GER_SECTION = """
════════════════════════════════════════
=== 通用知识层（跨算子族、跨市场的稳定经验）===
════════════════════════════════════════

【经验规则】（基于 LLM 反思 + 硬验证 + 双 LLM 共识，按验证等级排序，最多 5 条）
{experience_rules}

【跨种子成功案例】（Replay Buffer，跨种子搜索历史中的高质量案例要点，最多 3 条）
{replay_exemplars}

【跨种子集体经验】（所有搜索种子汇总的统计经验）
{cross_seed_knowledge}

════════════════════════════════════════
=== 任务特定层（针对当前算子族和区域）===
════════════════════════════════════════

【对比案例】（基于历史探索，分析成功与失败的差异，最多 2 组）
{contrastive_pairs}

【当前区域状态】
{region_context}
"""


# ════════════════════════════════════════════════════════════════════════════
# 2. 经验约束分层（硬禁止 / 软风险）
# ════════════════════════════════════════════════════════════════════════════

_CONSTRAINT_SECTION = """
════════════════════════════════════════
=== 经验约束（分层呈现）===
════════════════════════════════════════

🚫【硬禁止】（命中则拒绝 — 已确认死路）
{hard_forbidden}

⚠️【软风险】（成功率 < 15% — 仅作为警告）
{soft_risk}
"""


# ════════════════════════════════════════════════════════════════════════════
# 3. Alpha Portrait System Prompt 模板（含 9 占位符）
# ════════════════════════════════════════════════════════════════════════════

PORTRAIT_SYSTEM_PROMPT = """你是一个量化因子研究员。你的任务是为给定的优化方向生成一个 Alpha Portrait。

当前因子: {current_formula}
优化维度: {refinement_dimension}
已有有效因子 (供灵感参考，不要直接复制): {few_shot_examples}
{theme_section}
{ger_section}
{constraint_section}
{data_pool_constraint}
{family_guidance}

请以 JSON 格式输出:
{{
  "name": "Alpha 名称 (一句话)",
  "logic": "投资逻辑 (3-5 句话)",
  "pseudo_code": "伪代码 (使用符号参数 W1, W2, ... 代替具体数值)",
  "param_sets": [
    {{"W1": ..., "W2": ...}},
    ...
  ]
}}

要求:
- 只返回 JSON，不要其他文字
- pseudo_code 必须是单行可执行公式
- 窗口参数只允许正整数(1~500)或符号参数
- 提供 3 组参数值 (保守/中性/激进)

【严格禁止的不存在算子】
✗ ifelse → where(cond, true_val, false_val)
✗ mean / sum → ts_mean(x, N) / ts_sum(x, N)
✗ pos / neg → max(x, 0) / -x
✗ ts_low / ts_lowest / ts_high / ts_highest → ts_min / ts_max
✗ ts_skewness / ts_kurtosis / ts_regression / ts_wmean / ts_median / indmean / group_mean / vector_neut → 不支持
✗ ts_wma / ts_ema / ts_sma / ts_vari / ts_div → 去掉前缀 (wma / ema / sma / vari / div)
✗ ts_indneutralize / ts_argindneutralize → indneutralize
✗ 双重前缀如 ts_ts_*, ts_argts_*, ts_arg*+rank/div (例 ts_ts_av_diff, ts_argts_mean, ts_ts_mean, ts_argts_std, ts_argrank, ts_argdiv) → 不存在,请直接用 ts_* 或不加前缀
✗ if(a, b, c) → where(a, b, c)
✗ atan → 不支持

【可用算子的完整列表】（记录在 quantgpt/core/operators.py）
{operator_list}
"""


# ════════════════════════════════════════════════════════════════════════════
# 4. 默认算子列表（避免硬依赖 quantgpt.core.operators）
# ════════════════════════════════════════════════════════════════════════════

_DEFAULT_OPERATOR_LIST = (
    "ts_corr, ts_mean, ts_std, ts_sum, ts_max, ts_min, ts_rank, ts_zscore, "
    "ts_delta, ts_shift, ts_argmax, ts_argmin, ts_av_diff, ts_cov, "
    "decay_linear, product, rank, zscore, scale, sign, abs, log, sqrt, "
    "power, sign_power, max, min, where, clip, indneutralize, "
    "group_rank, group_zscore, ema, sma, wma, rsi, atr"
)


# ════════════════════════════════════════════════════════════════════════════
# 5. Helper functions
# ════════════════════════════════════════════════════════════════════════════

_GER_KEYS = (
    "experience_rules",
    "replay_exemplars",
    "cross_seed_knowledge",
    "contrastive_pairs",
    "region_context",
)


def _fmt_ger(context: dict) -> str:
    """Format DualPrompt GER section.

    Returns '' if no GER keys present in context (backward compat).

    Args:
        context: LLM 调用上下文，可能包含 5 个 GER 相关键
                 (experience_rules / replay_exemplars / cross_seed_knowledge /
                  contrastive_pairs / region_context)

    Returns:
        格式化后的 GER section (含 DualPrompt 视觉分层) 或空字符串
    """
    has_any = any(k in context for k in _GER_KEYS)
    if not has_any:
        return ""

    experience_rules = context.get("experience_rules", "")
    replay_exemplars = context.get("replay_exemplars", "")
    cross_seed_knowledge = context.get("cross_seed_knowledge", "")
    # cross_seed_knowledge 可能是 dict (来自 CrossSeedPrior.to_context_dict())
    if isinstance(cross_seed_knowledge, dict):
        cross_seed_knowledge = cross_seed_knowledge.get(
            "cross_seed_family_stats", ""
        )
    contrastive_pairs = context.get("contrastive_pairs", "")
    region_context = context.get("region_context", "")

    return _GER_SECTION.format(
        experience_rules=experience_rules if experience_rules else "（暂无）",
        replay_exemplars=replay_exemplars if replay_exemplars else "（暂无）",
        cross_seed_knowledge=(
            cross_seed_knowledge if cross_seed_knowledge else "（暂无）"
        ),
        contrastive_pairs=contrastive_pairs if contrastive_pairs else "（暂无）",
        region_context=region_context if region_context else "（暂无）",
    )


def _fmt_constraints(context: dict) -> str:
    """Format 经验约束 section (硬禁止 / 软风险 分层).

    Returns '' if both hard_forbidden and soft_risk are empty.

    Args:
        context: 可能包含 'hard_forbidden' / 'soft_risk' / 'forbidden_structures'

    Returns:
        格式化后的约束 section 或空字符串
    """
    # 兼容两种 key: hard_forbidden (新) / forbidden_structures (旧)
    hard_forbidden = context.get(
        "hard_forbidden",
        context.get("forbidden_structures", []),
    )
    soft_risk = context.get("soft_risk", [])

    # 序列化为可读字符串
    if isinstance(hard_forbidden, (list, tuple)):
        hard_str = "\n".join(f"  - {x}" for x in hard_forbidden) if hard_forbidden else ""
    else:
        hard_str = str(hard_forbidden) if hard_forbidden else ""

    if isinstance(soft_risk, (list, tuple)):
        soft_str = "\n".join(f"  - {x}" for x in soft_risk) if soft_risk else ""
    else:
        soft_str = str(soft_risk) if soft_risk else ""

    if not hard_str and not soft_str:
        return ""

    return _CONSTRAINT_SECTION.format(
        hard_forbidden=hard_str if hard_str else "（无）",
        soft_risk=soft_str if soft_str else "（无）",
    )


def _format_portrait_fields(context: dict) -> dict:
    """Return dict of all 9 placeholders ready to `.format()` the prompt.

    占位符 keys:
        current_formula, refinement_dimension, few_shot_examples,
        theme_section, ger_section, constraint_section,
        hard_forbidden, soft_risk, operator_list

    Args:
        context: LLM 调用上下文

    Returns:
        dict[str, str] — 9 个占位符值
    """
    # few_shot_examples: 接受 list[str] 或 str
    few_shot = context.get("few_shot_examples", [])
    if isinstance(few_shot, (list, tuple)):
        few_shot_str = "\n".join(str(x) for x in few_shot)
    else:
        few_shot_str = str(few_shot) if few_shot else ""

    # theme_section: 调用方已经构造好 (Smart Pipeline)
    theme_section = context.get("theme_section", "")

    # ger_section: 用 _fmt_ger 生成
    ger_section = _fmt_ger(context)

    # constraint_section: 用 _fmt_constraints 生成
    constraint_section = _fmt_constraints(context)

    # hard_forbidden / soft_risk: 单独提供给 prompt 中可能引用的占位符
    hard_forbidden = context.get(
        "hard_forbidden",
        context.get("forbidden_structures", []),
    )
    if isinstance(hard_forbidden, (list, tuple)):
        hard_forbidden_str = "\n".join(str(x) for x in hard_forbidden)
    else:
        hard_forbidden_str = str(hard_forbidden) if hard_forbidden else ""

    soft_risk = context.get("soft_risk", [])
    if isinstance(soft_risk, (list, tuple)):
        soft_risk_str = "\n".join(str(x) for x in soft_risk)
    else:
        soft_risk_str = str(soft_risk) if soft_risk else ""

    # operator_list: 调用方传入或回退到默认
    operator_list = context.get("operator_list", "") or _DEFAULT_OPERATOR_LIST

    return {
        "current_formula": context.get("current_formula", ""),
        "refinement_dimension": context.get("refinement_dimension", "effectiveness"),
        "few_shot_examples": few_shot_str,
        "theme_section": theme_section,
        "ger_section": ger_section,
        "constraint_section": constraint_section,
        "hard_forbidden": hard_forbidden_str,
        "soft_risk": soft_risk_str,
        "operator_list": operator_list,
        "data_pool_constraint": context.get("data_pool_constraint", ""),
        "family_guidance": context.get("family_guidance", ""),
    }


def format_portrait_prompt(
    context: dict,
    operator_list: str = "",
) -> str:
    """One-stop function: build all placeholders and return the full sys_prompt.

    接受 context dict 和可选 operator_list 字符串，返回完整可用的 system prompt。
    任何 placeholder 缺失都不会抛 KeyError (空 context 安全降级)。

    Args:
        context: LLM 调用上下文
        operator_list: 可用算子的完整列表 (默认从 context 取或用内置 fallback)

    Returns:
        完整格式化后的 system prompt 字符串
    """
    # 合并 operator_list 优先使用显式参数
    if operator_list:
        ctx = dict(context)
        ctx["operator_list"] = operator_list
    else:
        ctx = context

    fields = _format_portrait_fields(ctx)
    return PORTRAIT_SYSTEM_PROMPT.format(**fields)


__all__ = [
    "_GER_SECTION",
    "_CONSTRAINT_SECTION",
    "PORTRAIT_SYSTEM_PROMPT",
    "_fmt_ger",
    "_fmt_constraints",
    "_format_portrait_fields",
    "format_portrait_prompt",
]
