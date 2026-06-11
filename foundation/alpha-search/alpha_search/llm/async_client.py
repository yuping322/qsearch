"""
AsyncDeepSeekClient — 异步并发 LLM 客户端

基于 openai.AsyncOpenAI，通过 asyncio.Semaphore 控制并发度，
适用于并行种子搜索、批量公式生成等高吞吐场景。

与 DeepSeekClient 保持相同接口 (方法名 / 返回值)，
但所有网络调用均为 async，可并发执行。
"""

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from alpha_engine.engine._expression_tools import ExpressionTools
from alpha_search.llm.client import AlphaPortrait, PORTRAIT_SYSTEM_PROMPT
from alpha_search.llm._prompt_helpers import format_portrait_prompt

logger = logging.getLogger(__name__)


class AsyncDeepSeekClient:
    """
    DeepSeek API 异步版 — 支持高并发 LLM 调用。

    核心特性:
      - asyncio.Semaphore 限流 (默认 20 并发)
      - AsyncOpenAI SDK，底层 httpx 连接池复用
      - 自动 .env 加载 (复用 DeepSeekClient._load_dotenv 逻辑)
      - 与 DeepSeekClient 相同的 prompt 逻辑 / 成本追踪
    """

    INPUT_COST_PER_M = 0.27
    OUTPUT_COST_PER_M = 1.10

    def __init__(self, model: str = None, api_key: str = None,
                 base_url: str = None, max_retries: int = 3,
                 max_concurrent: int = 20, default_headers: dict = None):
        self._load_dotenv()

        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL",
                                                    "https://api.deepseek.com/v1")
        self.max_retries = max_retries
        self.default_headers = default_headers or {}
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._client = None

        # 成本追踪 (线程安全 via asyncio.Lock)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.estimated_cost = 0.0
        self.total_calls = 0
        self._lock = asyncio.Lock()

    @staticmethod
    def _load_dotenv():
        """从项目根 .env 加载环境变量 (不覆盖已有)。"""
        env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
        if not env_path.exists():
            return
        try:
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
        except Exception:
            pass

    def _get_client(self):
        """延迟初始化 AsyncOpenAI 客户端 (连接池复用)。"""
        if self._client is None:
            from openai import AsyncOpenAI
            kwargs = dict(api_key=self.api_key, base_url=self.base_url,
                          max_retries=0)  # 由 _call 的重试逻辑接管
            if self.default_headers:
                kwargs["default_headers"] = self.default_headers
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def _call(self, system_prompt: str, user_prompt: str,
                    temperature: float = 1.0, max_tokens: int = 4096) -> str:
        """核心异步调用 — 由 Semaphore 控制并发数。"""
        async with self._semaphore:
            client = self._get_client()
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = await client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    content = response.choices[0].message.content
                    # 部分 DeepSeek 模型把推理内容放在 reasoning_content
                    if not content and hasattr(response.choices[0].message,
                                               'reasoning_content'):
                        content = response.choices[0].message.reasoning_content
                    if content:
                        content = re.sub(r'<think>.*?</think>', '', content,
                                         flags=re.DOTALL).strip()

                    # 成本追踪
                    async with self._lock:
                        self.total_calls += 1
                        if hasattr(response, 'usage') and response.usage:
                            self.total_input_tokens += response.usage.prompt_tokens or 0
                            self.total_output_tokens += response.usage.completion_tokens or 0
                            self.estimated_cost = (
                                self.total_input_tokens * self.INPUT_COST_PER_M
                                + self.total_output_tokens * self.OUTPUT_COST_PER_M
                            ) / 1_000_000

                    return content or ""
                except Exception as e:
                    logger.warning(
                        f"[AsyncDeepSeekClient] attempt {attempt}/{self.max_retries} "
                        f"failed: {e}")
                    if attempt == self.max_retries:
                        raise
                    await asyncio.sleep(min(2 ** attempt, 30))
            return ""

    # ── 通用生成 ──

    async def generate(self, prompt: str, system: str = "",
                       temperature: float = 1.0,
                       max_tokens: int = 4096) -> str:
        """通用文本生成。"""
        return await self._call(system, prompt, temperature=temperature,
                                max_tokens=max_tokens)

    # ── Alpha Portrait 相关 ──

    async def generate_portrait(self, context: dict) -> AlphaPortrait:
        """异步生成单个 Alpha Portrait。"""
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
        prompt_template = PORTRAIT_SYSTEM_PROMPT + (
            "\n\n【重复强调】\n"
            "- pseudo_code 必须是单行可执行公式，不是多行伪代码\n"
            "- 窗口参数只能是正整数(1~500)或符号参数 W1,W2...，绝对不能写列名或表达式\n"
            "- 绝对不要使用以下不存在函数: ifelse, mean, sum, pos, neg, ts_low, ts_high, "
            "ts_skewness, group_mean, indmean, atan, ts_wmean, ts_median, ts_lowest, ts_highest\n"
            "- 示例正确格式: \"ts_zscore(ts_mean(close - vwap, W1), W2)\"\n"
            "- 示例错误格式: \"x = ts_mean(close, W1)\\ny = x - close\" (多行)\n"
            "- 示例错误格式: \"ts_mean(indneutralize(close, industry), industry)\" "
            "(industry 不是窗口整数)\n"
        )
        # v3.0 fix: previous code was missing {ger_section}/{hard_forbidden}/
        # {soft_risk}/{operator_list} placeholders (KeyError risk). Use one-stop
        # helper which fills all 9 placeholders and applies DualPrompt visual layers.
        ctx = dict(context)
        ctx['theme_section'] = theme_section
        sys_prompt = format_portrait_prompt(ctx, "") + (
            "\n\n【重复强调】\n"
            "- pseudo_code 必须是单行可执行公式，不是多行伪代码\n"
            "- 窗口参数只能是正整数(1~500)或符号参数 W1,W2...，绝对不能写列名或表达式\n"
            "- 绝对不要使用以下不存在函数: ifelse, mean, sum, pos, neg, ts_low, ts_high, "
            "ts_skewness, group_mean, indmean, atan, ts_wmean, ts_median, ts_lowest, ts_highest\n"
            "- 示例正确格式: \"ts_zscore(ts_mean(close - vwap, W1), W2)\"\n"
            "- 示例错误格式: \"x = ts_mean(close, W1)\\ny = x - close\" (多行)\n"
            "- 示例错误格式: \"ts_mean(indneutralize(close, industry), industry)\" "
            "(industry 不是窗口整数)\n"
        )
        user_prompt = "请生成 Alpha Portrait:"
        response = await self._call(sys_prompt, user_prompt, temperature=1.0)
        try:
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', response.strip(),
                             flags=re.DOTALL)
            data = json.loads(cleaned)
            return AlphaPortrait(
                name=data.get("name", ""),
                logic=data.get("logic", ""),
                pseudo_code=data.get("pseudo_code", ""),
                param_sets=data.get("param_sets", []),
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.debug(f"[AsyncDeepSeekClient] generate_portrait JSON parse failed: {e}")
            return AlphaPortrait(
                name="Fallback",
                logic=response[:200],
                pseudo_code="rank(close / open - 1)",
                param_sets=[{"W1": 5}, {"W1": 10}, {"W1": 20}],
            )

    async def batch_generate_portraits(self, context: dict,
                                       n: int = 10) -> list:
        """异步批量生成 N 个 Alpha Portrait (一次 LLM 调用)。"""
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
            "- 不要使用不存在的函数: ifelse, mean, sum, pos, neg, ts_low, ts_high, "
            "ts_lowest, ts_highest, ts_skewness, group_mean, indmean, atan, "
            "ts_wmean, ts_median\n"
            "- 可用算子列表参见上方系统提示中的【可用算子的完整列表】\n"
            f"- 固定返回纯JSON数组 (长度恰好{n}), 不要 markdown 代码块包裹\n"
            f"- JSON数组中每个元素需包含字段: name, logic, pseudo_code, param_sets\n"
        )
        # v3.0 fix: was missing {operator_list} placeholder (KeyError risk).
        # Use one-stop helper for consistency with generate_portrait.
        ctx = dict(context)
        ctx['theme_section'] = theme_section
        sys_prompt = format_portrait_prompt(ctx, "") + extra
        user_prompt = f"请一次性生成{n}个不同的 Alpha Portrait:"
        response = await self._call(sys_prompt, user_prompt, temperature=1.0,
                                    max_tokens=8192)
        cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', response.strip(),
                         flags=re.DOTALL)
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
            logger.debug(
                f"[AsyncDeepSeekClient] batch_generate_portraits JSON parse failed, "
                f"raw={cleaned[:200]}")
        return []

    # ── 公式生成 ──

    async def generate_formula(self, portrait: AlphaPortrait) -> str:
        """从 Alpha Portrait 生成单行因子表达式。"""
        sys_prompt = (
            "你是一个量化因子研究员。\n"
            "请从 Alpha Portrait 生成一个单行因子表达式。\n"
            "要求:\n"
            "- 只生成一行表达式，不要代码块，不要换行\n"
            "- 使用符号参数 W1, W2 等，不要写死数值\n"
            "- 窗口参数只能是正整数(1~500)或符号参数，不能写列名或表达式\n"
            "- 可用算子: ts_mean, ts_std, ts_sum, ts_delta, ts_shift, ts_corr, ts_rank, "
            "ts_zscore, decay_linear, ts_av_diff, product, ts_max, ts_min, ts_argmax, "
            "ts_argmin, ts_cov, rank, zscore, scale, sign, abs, log, sqrt, power, "
            "sign_power, max, min, where, clip, indneutralize, group_rank, group_zscore\n"
            "- 不存在的函数(禁止使用): ifelse, mean, sum, pos, neg, ts_low, ts_high, "
            "ts_lowest, ts_highest, ts_skewness, ts_kurtosis, group_mean, indmean, atan, "
            "ts_wmean, ts_median, ts_regression\n"
            "- 支持的字段: close, open, high, low, volume, amount, vwap, returns, cap, "
            "adv20, pe, pb, ps, roe, eps_ttm, revenue, net_profit\n"
            "- 不要使用赋值语句 (=)，直接输出表达式\n"
        )
        user_prompt = (
            f"Alpha Portrait: {portrait.name}\n"
            f"逻辑: {portrait.logic}\n"
            f"伪代码: {portrait.pseudo_code}\n\n"
            f"请生成单行因子表达式:"
        )
        return await self._call(sys_prompt, user_prompt, temperature=0.8,
                                max_tokens=500)

    async def batch_generate_formulas(self, portrait: AlphaPortrait,
                                      n: int = 3) -> list[str]:
        """从同一个 Alpha Portrait 批量生成 n 个因子表达式。"""
        sys_prompt = (
            "你是一个量化因子研究员。\n"
            f"请从 Alpha Portrait 生成{n}个不同的单行因子表达式，每行一个。\n"
            "要求:\n"
            "- 每行一个表达式，不要额外文字\n"
            "- 使用符号参数 W1, W2 等，不要写死数值\n"
            "- 窗口参数只能是正整数(1~500)或符号参数，不能写列名或表达式\n"
            "- 可用算子: ts_mean, ts_std, ts_sum, ts_delta, ts_shift, ts_corr, ts_rank, "
            "ts_zscore, decay_linear, ts_av_diff, product, ts_max, ts_min, ts_argmax, "
            "ts_argmin, ts_cov, rank, zscore, scale, sign, abs, log, sqrt, sign_power, "
            "max, min, where, indneutralize\n"
            "- 不存在的函数(禁止使用): ifelse, mean, sum, pos, neg, ts_low, ts_high, "
            "ts_lowest, ts_highest, ts_skewness, ts_kurtosis, group_mean, indmean, atan, "
            "ts_wmean, ts_median, ts_regression\n"
            "- 支持的字段: close, open, high, low, volume, amount, vwap, returns, cap, "
            "pe, pb, ps, roe\n"
        )
        user_prompt = (
            f"Alpha Portrait: {portrait.name}\n"
            f"逻辑: {portrait.logic}\n"
            f"伪代码: {portrait.pseudo_code}\n\n"
            f"请一次性输出{n}个不同的因子表达式，每行一个:\n"
            f"1.\n2.\n3.\n"
        )
        raw = await self._call(sys_prompt, user_prompt, temperature=0.9,
                               max_tokens=1500)
        formulas = []
        for line in raw.strip().split("\n"):
            line = line.strip()
            for tok in ("```", "`", "1.", "2.", "3.", "4.", "5.",
                        "表达式:", "Expression:"):
                line = line.replace(tok, "")
            line = line.strip()
            if line and any(op in line for op in (
                    "ts_", "rank(", "zscore(", "log(", "abs(", "sign(",
                    "decay_linear(", "close", "volume", "vwap", "returns", "adv20")):
                formulas.append(line)
        return formulas[:n]

    # ── 参数建议 ──

    async def propose_parameters(self, formula: str) -> list[dict]:
        """提出 3 组候选参数值 (保守/中性/激进)。"""
        params = ExpressionTools.extract_symbolic_params(formula)
        if not params:
            return [{}]

        sys_prompt = "你是一个量化因子研究员。请提供 3 组候选参数值 (保守/中性/激进)。"
        user_prompt = (
            f"公式: {formula}\n符号参数: {params}\n\n"
            f"请以 JSON 格式返回 3 组参数值:\n[{{...}}, {{...}}, {{...}}]"
        )
        response = await self._call(sys_prompt, user_prompt, temperature=0.5,
                                    max_tokens=300)
        try:
            data = json.loads(response)
            if isinstance(data, list) and len(data) > 0:
                return data[:3]
        except (json.JSONDecodeError, Exception):
            pass
        return [{p: 5 for p in params},
                {p: 10 for p in params},
                {p: 20 for p in params}]

    # ── 公式纠错 ──

    async def correct_formula(self, formula: str,
                              error_message: str) -> str:
        """根据错误信息修正公式。"""
        cleaned = formula.strip()
        if '```' in cleaned:
            parts = cleaned.split('```')
            cleaned = parts[-2] if len(parts) >= 2 else parts[-1]
            cleaned = cleaned.strip()
        lines = [l.strip() for l in cleaned.split('\n')
                 if l.strip() and not l.startswith('#')]
        if lines:
            cleaned = lines[-1]
        cleaned = cleaned.strip().strip('`').strip()

        sys_prompt = (
            "你是量化公式语法纠错助手。请修正公式中的语法错误。\n\n"
            "可用算子: rank, zscore, scale, sign, abs, log, sqrt, tanh, sigmoid, "
            "exp, negate, ts_mean, ts_std, ts_sum, ts_max, ts_min, ts_shift, "
            "ts_delta, ts_rank, ts_argmax, ts_argmin, ts_zscore, ts_av_diff, "
            "decay_linear, product, ts_corr, ts_cov, power, sign_power, max, min, "
            "where, clip, trade_when, indneutralize, group_rank, group_zscore, "
            "ema, sma, wma, rsi, atr, boll_upper, boll_lower, boll_mid\n\n"
            "可用字段: close, open, high, low, volume, amount, vwap, returns, cap, "
            "market_cap, pe, pb, ps, roe, eps_ttm, revenue, net_profit, adv20\n\n"
            "规则:\n"
            "- 窗口参数必须是1~500的整数或符号参数(W1,W2等)，不能是列名或表达式\n"
            "- 不要使用: ifelse, mean, sum, pos, neg, ts_low, ts_high, ts_skewness, "
            "group_mean\n"
            "- ts_min(x, N)/ts_max(x, N) 的第二个参数是窗口整数；二元 min(a,b)/max(a,b) "
            "才接受两个列\n"
            "- indneutralize(x, industry) 第二个参数是industry/sector，不是整数\n"
            "- ⚠️ boll_upper/boll_lower/boll_mid 只接受 2 个参数 (列, 窗口)，不要传入标准差倍数\n"
        )
        user_prompt = f"公式: {cleaned}\n错误: {error_message}\n\n请输出修正后的公式 (只输出公式):"
        result = await self._call(sys_prompt, user_prompt, temperature=0.3,
                                  max_tokens=500)
        if result:
            result = result.strip().split('\n')[-1].strip('`').strip()
        return result

    # ── 过拟合 / 可解释性评估 ──

    async def evaluate_overfitting(self, formula: str,
                                   metrics: dict = None) -> float:
        """评估公式的过拟合风险 (0=高风险, 100=低风险)。"""
        metrics_str = json.dumps(metrics) if metrics else "无"
        sys_prompt = "你是量化因子过拟合评估专家。请评估以下因子的过拟合风险，输出 0-100 的分数。"
        user_prompt = (
            f"公式: {formula}\n回测指标: {metrics_str}\n\n"
            f"请输出过拟合风险评分 (0=高风险, 100=低风险)，只输出数字:"
        )
        try:
            response = await self._call(sys_prompt, user_prompt,
                                        temperature=0.1, max_tokens=50)
            return max(0, min(100, float(response.strip())))
        except (ValueError, AttributeError):
            return 50.0

    async def evaluate_interpretability(self, formula: str) -> float:
        """评估公式的可解释性 (0=差, 100=好)。"""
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
            response = await self._call(sys_prompt, user_prompt,
                                        temperature=0.1, max_tokens=50)
            return max(0, min(100, float(response.strip())))
        except (ValueError, AttributeError, Exception):
            pass
        # 降级: 启发式评估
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

    async def evaluate_overfitting_and_interpretability(
            self, formula: str, metrics: dict = None) -> tuple[float, float]:
        """一次调用同时评估过拟合 + 可解释性。失败降级为分步调用。"""
        metrics_str = json.dumps(metrics) if metrics else "无"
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
            response = await self._call(sys_prompt, user_prompt,
                                        temperature=0.1, max_tokens=50)
            ors = interp = None
            m = re.search(r'OVERFITTING\s*=\s*(-?\d+)', response, re.IGNORECASE)
            if m:
                ors = max(0, min(100, float(m.group(1))))
            m = re.search(r'INTERPRETABILITY\s*=\s*(-?\d+)', response, re.IGNORECASE)
            if m:
                interp = max(0, min(100, float(m.group(1))))
            if ors is not None and interp is not None:
                return ors, interp
        except Exception:
            pass
        of = await self.evaluate_overfitting(formula, metrics)
        interp = await self.evaluate_interpretability(formula)
        return of, interp

    # ── 成本报告 (同步) ──

    def cost_report(self) -> dict:
        """返回成本报告 (同步调用，返回当前累计值)。"""
        return {
            "total_calls": self.total_calls,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "estimated_cost_usd": round(self.estimated_cost, 4),
        }
