"""Hypothesis-to-spec translation — keyword + LLM-based spec generation.

This module provides spec-translation functions that convert free-text
hypotheses into structured search specs (operators, seed_templates,
required_fields). It is the only surviving part of the original ResearchLoop
ecosystem after the 6-step cycle was superseded by the Smart Pipeline
(P2.5 -> P3-P6 -> P7).

Public API:
    _hypothesis_to_spec(statement) -> dict
    _keyword_hypothesis_to_spec(statement) -> dict
    _hypothesis_to_spec_llm(statement, llm_client, available_operators) -> dict
    _derive_default_operators() -> list[str]
"""
import logging
import json
import re

from typing import Any

logger = logging.getLogger(__name__)

_VOLUME_KEYWORDS = ("volume", "obv", "成交", "成交量", "量价", "量能")
_PRICE_KEYWORDS = ("price", "close", "价", "收盘")
_DIVERGENCE_KEYWORDS = ("divergence", "diverge", "背离", "分歧")
_REVERSAL_KEYWORDS = ("reversal", "revert", "反转", "回归", "回撤")
_MOMENTUM_KEYWORDS = ("momentum", "trend", "动量", "趋势")
_CORRELATION_KEYWORDS = ("correlation", "corr", "相关", "协整")
_VOLATILITY_KEYWORDS = ("volatility", "vol", "波动")
_LIQUIDITY_KEYWORDS = ("liquidity", "turnover", "流动性", "换手")
_VWAP_KEYWORDS = ("vwap", "vwap偏离", "均价")
# P1.6 (2026-06-05): add fundamental + capital-flow categories.
# alpha_zoo.db (2026-06-05 query) shows 8 fields with 0 factors: cfo_to_np,
# asset_turnover, yoy_ni, big_order_net_pct, margin_sell_amount,
# margin_balance, netprofit_yoy, eps_ttm. These keywords route hypothesis
# text into the previously-untouched fundamental/capital-flow templates.
# All keywords are lowercase — `has()` does a substring match on
# lowercased statement, so case must match.
_FUNDAMENTAL_KEYWORDS = (
    "fundamental", "财务", "盈利", "现金流", "roe", "roa", "周转",
    "cfo_to_np", "asset_turnover", "yoy_ni", "netprofit_yoy",
    "grossprofit_margin", "current_ratio", "debt_ratio", "pe", "pb",
    "eps_ttm", "bps",
)
_CAPITAL_FLOW_KEYWORDS = (
    "大单", "资金流", "融资", "margin", "big_order", "north",
    "big_order_net_pct", "margin_sell_amount", "margin_balance",
    "north_net_inflow",
)
# ── LLM-based hypothesis translation ────────────────────────────

_HYPOTHESIS_SYSTEM_PROMPT = """你是一个量化因子研究员。你的任务是将用户的投资假设(hypothesis)转换为因子搜索的结构化规范。

【示例映射】
假设: "动量反转" → concept_tags: ["reversal", "momentum"], operators: ["ts_delta", "ts_rank", "negate"], seed_templates: ["rank(-ts_delta(close, N))", "rank(-ts_delta(close, N) / ts_std(close, N))"], required_fields: ["close"]
假设: "量价背离" → concept_tags: ["divergence", "volume", "price"], operators: ["ts_corr", "vpd"], seed_templates: ["rank(vpd(close, volume, N))", "rank(ts_corr(close, volume, N))"], required_fields: ["close", "volume"], requires_dual_col: true
假设: "低波动率选股" → concept_tags: ["volatility"], operators: ["ts_std", "atr"], seed_templates: ["rank(-ts_std(close, N))", "rank(-ts_delta(close, N) / ts_std(close, N))"], required_fields: ["close"]
假设: "均线趋势跟踪" → concept_tags: ["momentum"], operators: ["ts_mean", "ts_delta"], seed_templates: ["rank(ts_mean(close, N) / ts_mean(close, 2*N) - 1)"], required_fields: ["close"]
假设: "量价相关性" → concept_tags: ["correlation", "volume"], operators: ["ts_corr"], seed_templates: ["rank(ts_corr(close, volume, N))"], required_fields: ["close", "volume"], requires_dual_col: true
假设: "均值回归" → concept_tags: ["reversal"], operators: ["ts_delta", "negate", "ts_std"], seed_templates: ["rank(-ts_delta(close, N))", "rank(-ts_delta(close, N) / ts_std(close, N))"], required_fields: ["close"]
假设: "流动性筛选" → concept_tags: ["liquidity"], operators: ["ts_mean", "ts_std"], seed_templates: ["rank(-ts_mean(turnover_rate, N))"], required_fields: ["volume", "turnover_rate"]
假设: "VWAP偏离回归" → concept_tags: ["vwap"], operators: ["ts_zscore", "ts_mean"], seed_templates: ["ts_zscore(ts_mean(close - vwap, N), 2*N)"], required_fields: ["close", "vwap"]
假设: "ROE选股" → concept_tags: ["fundamental"], operators: ["rank", "ts_delta"], seed_templates: ["rank(roe)", "rank(-ts_delta(roe, 60))"], required_fields: ["roe"]
假设: "大单资金流" → concept_tags: ["capital_flow"], operators: ["rank", "ts_mean"], seed_templates: ["rank(big_order_net_pct)", "rank(ts_mean(big_order_net_pct, 5))"], required_fields: ["big_order_net_pct"]
假设: "融资余额变化" → concept_tags: ["capital_flow"], operators: ["rank", "ts_delta"], seed_templates: ["rank(-ts_delta(margin_balance, 20))"], required_fields: ["margin_balance"]
假设: "价+ROE复合" → concept_tags: ["fundamental", "momentum"], operators: ["ts_corr", "rank"], seed_templates: ["rank(ts_corr(close, roe, 60))"], required_fields: ["close", "roe"], requires_dual_col: true

【要求】
- operators 必须从下面提供的可用算子列表中选取
- seed_templates 中的窗口参数用 N 代替（如 ts_mean(close, N)），系统会自动替换为 5/10/20
- seed_templates 必须是语法正确的表达式，使用英文函数名和字段名
- concept_tags 使用英文标签: volume, price, divergence, reversal, momentum, correlation, volatility, liquidity, vwap, fundamental, capital_flow
- required_fields 列出表达式用到的所有数据字段
- requires_dual_col 设为 true 如果表达式需要两个不同字段（如 close + volume）
- 如果假设无法理解，返回基础模板 rank(ts_delta(close, N))
- 只返回 JSON，不要其他文字

可用算子: {operators}

可用数据字段: {fields}

请以 JSON 格式输出:
{{
  "operators": ["算子1", "算子2"],
  "seed_templates": ["模板1", "模板2"],
  "required_fields": ["字段1", "字段2"],
  "requires_dual_col": true,
  "concept_tags": ["标签1", "标签2"],
  "rationale": "选择理由"
}}
"""

_FIELDS_DESCRIPTION = (
    "close, volume, vwap, returns, amount (资金流), "
    "open, high, low, adv20 (20日均成交额), "
    "pe, pb, roe, eps_ttm, bps (每股净资产), "
    "turnover_rate, big_order_net_pct, north_net_inflow, margin_balance, "
    "industry, "
    # P1.6 (2026-06-05): 8 zero-use fields. Routed via _FUNDAMENTAL_KEYWORDS /
    # _CAPITAL_FLOW_KEYWORDS, and exposed here so the LLM picks them up.
    "yoy_ni, netprofit_yoy, cfo_to_np, asset_turnover, "
    "grossprofit_margin, current_ratio, debt_ratio, "
    "margin_sell_amount"
)

def _extract_json(text: str) -> str:
    """Extract JSON from LLM response, handling markdown code blocks."""
    m = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if m:
        return m.group(1).strip()
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        return m.group(0).strip()
    return text.strip()


def _hypothesis_to_spec_llm(statement: str, llm_client, available_operators: list[str]) -> dict | None:
    """Use LLM to translate a free-text hypothesis into a search spec.

    Returns None on any failure so the caller can fall back to keyword matching.
    """
    _W = (5, 10, 20)

    def _fan_ts(template: str) -> list[str]:
        return [template.replace("N", str(w)) for w in _W]

    ops_str = ", ".join(sorted(available_operators))
    prompt = _HYPOTHESIS_SYSTEM_PROMPT.format(operators=ops_str, fields=_FIELDS_DESCRIPTION)
    user_msg = f"假设: {statement}"

    try:
        response = llm_client.generate(prompt, system="", temperature=0.3, max_tokens=2048)
        if not response:
            return None
        data = json.loads(_extract_json(response))
    except Exception as exc:
        logger.debug("[_hypothesis_to_spec_llm] LLM call/parse failed for %r: %s", statement, exc)
        return None

    # Validate and normalize
    if not isinstance(data, dict):
        return None

    spec: dict[str, Any] = {
        "operators": list(dict.fromkeys(data.get("operators", []))),
        "seed_templates": [],
        "required_fields": list(dict.fromkeys(data.get("required_fields", []))),
        "requires_dual_col": bool(data.get("requires_dual_col", False)),
        "concept_tags": [t.lower() for t in data.get("concept_tags", [])],
    }

    raw_templates = data.get("seed_templates", [])
    for tmpl in raw_templates:
        if not isinstance(tmpl, str) or not tmpl.strip():
            continue
        if "N" in tmpl:
            spec["seed_templates"].extend(_fan_ts(tmpl))
        else:
            spec["seed_templates"].append(tmpl)

    if not spec["seed_templates"]:
        spec["seed_templates"] = _fan_ts("rank(ts_delta(close, N))")

    logger.info("[_hypothesis_to_spec_llm] %r → tags=%s ops=%s templates=%d",
                statement, spec["concept_tags"], spec["operators"], len(spec["seed_templates"]))
    return spec



def _hypothesis_to_spec(statement: str, llm_client=None, available_operators=None) -> dict:
    """Translate a free-text hypothesis into a search spec.

    Hybrid approach:
    1. Always runs keyword-based matching for reliable baseline coverage
    2. When LLM client is available, enhances with LLM-generated templates

    Returns a dict with keys:
        operators, seed_templates, required_fields, requires_dual_col, concept_tags
    """
    spec = _keyword_hypothesis_to_spec(statement)

    # Enhance with LLM if available
    if llm_client is not None and hasattr(llm_client, 'generate') and callable(llm_client.generate):
        ops = available_operators or _derive_default_operators()
        llm_spec = _hypothesis_to_spec_llm(statement, llm_client, ops)
        if llm_spec is not None:
            for k in ("operators", "seed_templates", "required_fields", "concept_tags"):
                spec[k] = list(dict.fromkeys(spec.get(k, []) + llm_spec.get(k, [])))
            if llm_spec.get("requires_dual_col"):
                spec["requires_dual_col"] = True
            logger.info("[_hypothesis_to_spec] LLM enhanced: "
                        "operators=%d templates=%d tags=%s",
                        len(spec.get("operators", [])),
                        len(spec.get("seed_templates", [])),
                        spec.get("concept_tags", []))

    return spec


def _keyword_hypothesis_to_spec(statement: str) -> dict:
    """Translate a free-text hypothesis into a search spec.

    Returns a dict with keys:
        operators: list of operator names that align with the hypothesis
        seed_templates: list of formula templates to seed MCTS with
        required_fields: list of column/var names that should appear in the
            candidate expression (used by consistency check)
        requires_dual_col: bool — whether the expression needs two columns
            (e.g. obv(price, volume), vpd(price, volume, N))
        concept_tags: list of detected concept tags (for audit/logging)
    """
    s = (statement or "").lower()
    spec: dict[str, Any] = {
        "operators": [],
        "seed_templates": [],
        "required_fields": [],
        "requires_dual_col": False,
        "concept_tags": [],
    }

    def has(*kws) -> bool:
        return any(k in s for k in kws)

    # Window fan-out for ts_*(col, N) seeds. MCTS seeds are parsed
    # verbatim — ``N`` is a placeholder that must be replaced with real
    # integers (5/10/20) so ExpressionParser doesn't reject them.
    _W = (5, 10, 20)

    def _fan_ts(template: str) -> list[str]:
        return [template.replace("N", str(w)) for w in _W]

    if has(*_VOLUME_KEYWORDS):
        spec["operators"].extend(["ts_corr", "vpd"])
        spec["required_fields"].append("volume")
        spec["concept_tags"].append("volume")
        spec["seed_templates"].extend(_fan_ts("rank(ts_corr(close, volume, N))"))
        spec["seed_templates"].extend(_fan_ts("vpd(close, volume, N)"))

    if has(*_DIVERGENCE_KEYWORDS):
        spec["operators"].append("vpd")
        spec["requires_dual_col"] = True
        spec["required_fields"].extend(["close", "volume"])
        spec["concept_tags"].append("divergence")
        spec["seed_templates"].extend(_fan_ts("rank(vpd(close, volume, N))"))

    if has(*_REVERSAL_KEYWORDS):
        spec["operators"].extend(["ts_delta", "ts_rank", "negate"])
        spec["required_fields"].append("close")
        spec["concept_tags"].append("reversal")
        spec["seed_templates"].extend(_fan_ts("rank(-ts_delta(close, N))"))
        spec["seed_templates"].extend(_fan_ts("rank(-ts_delta(close, N) / ts_std(close, N))"))

    if has(*_MOMENTUM_KEYWORDS):
        spec["operators"].extend(["ts_delta", "ts_rank"])
        spec["required_fields"].append("close")
        spec["concept_tags"].append("momentum")
        spec["seed_templates"].extend(_fan_ts("rank(ts_delta(close, N))"))

    if has(*_CORRELATION_KEYWORDS):
        spec["operators"].append("ts_corr")
        spec["requires_dual_col"] = True
        spec["concept_tags"].append("correlation")
        if "volume" not in spec["required_fields"]:
            spec["seed_templates"].extend(_fan_ts("rank(ts_corr(close, volume, N))"))

    if has(*_VOLATILITY_KEYWORDS):
        spec["operators"].extend(["ts_std", "atr"])
        spec["concept_tags"].append("volatility")
        spec["seed_templates"].extend(_fan_ts("rank(-ts_delta(close, N) / ts_std(close, N))"))

    if has(*_LIQUIDITY_KEYWORDS):
        spec["operators"].extend(["ts_mean", "ts_std"])
        spec["required_fields"].append("volume")
        spec["concept_tags"].append("liquidity")

    if has(*_VWAP_KEYWORDS):
        spec["operators"].extend(["ts_zscore", "ts_mean"])
        spec["required_fields"].extend(["vwap", "close"])
        spec["concept_tags"].append("vwap")
        # vwap template uses W1/W2 (LLM template path), but for MCTS we
        # emit concrete integers.
        spec["seed_templates"].extend([
            "ts_zscore(ts_mean(close - vwap, 5), 10)",
            "ts_zscore(ts_mean(close - vwap, 10), 20)",
            "ts_zscore(ts_mean(close - vwap, 20), 40)",
        ])

    # P1.6: fundamental keyword → basic + ROE-momentum templates.
    # All templates use N (fan-out 5/10/20) so MCTS/GA can re-derive them.
    if has(*_FUNDAMENTAL_KEYWORDS):
        spec["operators"].extend(["rank", "ts_delta", "ts_mean", "ts_corr"])
        for f in ("roe", "yoy_ni", "netprofit_yoy", "cfo_to_np",
                  "asset_turnover", "pe", "pb", "eps_ttm", "bps"):
            if f not in spec["required_fields"]:
                spec["required_fields"].append(f)
        spec["concept_tags"].append("fundamental")
        spec["seed_templates"].extend(_fan_ts("rank(roe)"))
        spec["seed_templates"].extend(_fan_ts("rank(-ts_delta(roe, N))"))
        spec["seed_templates"].extend(_fan_ts("rank(yoy_ni)"))
        spec["seed_templates"].extend(_fan_ts("rank(netprofit_yoy)"))
        spec["seed_templates"].extend(_fan_ts("rank(cfo_to_np)"))
        spec["seed_templates"].extend(_fan_ts("rank(asset_turnover)"))
        # Cross: close vs fundamental
        spec["seed_templates"].extend(_fan_ts("rank(ts_corr(close, roe, N))"))

    # P1.6: capital-flow keyword → big-order/margin templates.
    if has(*_CAPITAL_FLOW_KEYWORDS):
        spec["operators"].extend(["rank", "ts_delta", "ts_mean", "ts_corr"])
        for f in ("big_order_net_pct", "margin_balance", "margin_sell_amount",
                  "north_net_inflow"):
            if f not in spec["required_fields"]:
                spec["required_fields"].append(f)
        spec["concept_tags"].append("capital_flow")
        spec["seed_templates"].extend(_fan_ts("rank(big_order_net_pct)"))
        spec["seed_templates"].extend(_fan_ts("rank(ts_mean(big_order_net_pct, N))"))
        spec["seed_templates"].extend(_fan_ts("rank(-ts_delta(margin_balance, N))"))
        spec["seed_templates"].extend(_fan_ts("rank(margin_sell_amount)"))
        # Cross: returns vs margin (flow→price)
        spec["seed_templates"].extend(_fan_ts("rank(ts_corr(returns, margin_balance, N))"))

    # de-duplicate, preserve order
    spec["operators"] = list(dict.fromkeys(spec["operators"]))
    spec["required_fields"] = list(dict.fromkeys(spec["required_fields"]))
    spec["seed_templates"] = list(dict.fromkeys(spec["seed_templates"]))
    return spec


# ── ExperimentPlanner ──────────────────────────────────────────



# ── Default operators (promoted from ExperimentPlanner) ──

DEFAULT_OPERATORS = ["rank", "ts_mean", "ts_std", "ts_delta", "ts_corr", "ts_rank"]


def _derive_default_operators() -> list[str]:
    """Return the list of operators for spec translation.

    Tries to import the real expression parser; falls back to the
    hard-coded list if the parser cannot be loaded.
    """
    try:
        from alpha_engine.services.expression import _WQ_OPERATORS
    except Exception:
        return list(DEFAULT_OPERATORS)
    candidates = [
        "rank", "zscore", "scale",
        "ts_mean", "ts_std", "ts_delta", "ts_rank", "ts_sum", "ts_shift",
        "ts_corr", "ts_cov",
        "decay_linear",
    ]
    return [op for op in candidates if op in _WQ_OPERATORS]

