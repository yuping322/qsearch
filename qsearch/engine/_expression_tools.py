"""
ExpressionTools — 公式校验 / AST 提取 / 归一化 / 参数实例化

不依赖 QuantGPT 的 ExpressionParser，纯正则 + 轻量 AST 解析。
适用于 Scheme B 的 FSA 指纹计算和公式校验。
"""

import hashlib
import logging
import re
import math
from difflib import get_close_matches
from typing import Optional

logger = logging.getLogger(__name__)

from qsearch.core.operators import (
    ALL_OPS, UNARY_OPS, TS_OPS, TS_DUAL_OPS, BINARY_OPS, SPECIAL_OPS, TECH_OPS,
    OPERATOR_ALIASES as _CORE_ALIASES,
)

# 公式中的列名 / 特殊变量
BASE_COLUMNS = {"open", "high", "low", "close", "volume", "amount", "vwap", "returns", "cap"}
ADV_PATTERN = re.compile(r'^adv\d+$')

# v3.3 P0: 扩到 42 字段, 覆盖 parquet 暴露的所有 22 字段 (tushare + user-facing 双命名)
FUNDAMENTAL_FIELDS = {
    "roe", "roe_waa", "np_margin", "gp_margin", "net_profit", "eps_ttm",
    "dt_eps", "eps", "bps", "nav", "revenue", "pe", "pb", "ps", "pe_static",
    "ps_static", "pe_ttm", "pb_lf", "roic",
    "yoy_ni", "netprofit_yoy", "equity_yoy", "assets_yoy",
    "dt_netprofit_yoy", "yoy_equity", "yoy_asset", "yoy_pni",
    "current_ratio", "debt_ratio", "debt_to_assets",
    "equity_multiplier", "assets_to_eqt",
    "asset_turnover", "assets_turn", "inv_turnover", "inv_turn",
    "roa", "ocfps", "ocf_to_profit", "cfo_to_np",
    "netprofit_margin", "grossprofit_margin",
    "revenue_yoy",
}

# 符号参数模式 (大写字母开头, 如 W1, N, WINDOW)
SYMBOLIC_PARAM = re.compile(r'\b([A-Z][A-Za-z0-9]*)\b')

# 分组/中性化字段 (用于 indneutralize, group_rank 等)
DEFAULT_INDUSTRY_COL = "industry"
GROUP_KEYS = {"industry", "sector", "sub_industry"}

# ── LLM 幻觉算子别名映射 (auto-correct) ──
# Aliases defined in core.operators.OPERATOR_ALIASES; extend here if needed.
OPERATOR_ALIASES = dict(_CORE_ALIASES)

# 不可自动修正的幻觉 → 明确报错提示
UNSUPPORTED_OPS = {
    "pos": "用 max(x, 0) 或 clip(x, 0, inf) 替代",
    "neg": "用 -x 替代",
    "atan": "无替代函数",
    "ts_wmean": "无替代函数",
    "ts_median": "无替代函数",
    "indmean": "无替代函数",
    "ts_skewness": "仅在 WQ 模式下可用",
    "ts_kurtosis": "仅在 WQ 模式下可用",
    "ts_regression": "仅在 WQ 模式下可用",
    "ts_ir": "仅在 WQ 模式下可用",
    "ts_decay_exp_window": "仅在 WQ 模式下可用",
    "ts_backfill": "仅在 WQ 模式下可用",
}

# WQ-only 算子 (本地 local 模式下不可用)
WQ_ONLY_OPS = {
    "vector_neut", "humpdecay", "days_from_last_change", "last_diff_value",
    "group_neutralize", "group_mean", "group_vector_neut",
    "ts_regression", "ts_decay_exp_window", "ts_ir",
    "ts_skewness", "ts_kurtosis", "ts_backfill",
    "pasteurize", "bucket",
    "vec_avg", "vec_sum", "vec_max", "vec_min", "vec_count",
    "vec_range", "vec_stddev", "vec_skewness", "vec_kurtosis",
    "vec_ir", "vec_norm", "vec_percentage", "vec_choose",
}

# DEPRECATED (2026-06-08, R15): re-export from qsearch.core.field_registry
# so the FieldGuard / engine allowlist stays in lockstep with the SSOT.
# Historically this was a 70-entry hand-curated literal that silently
# drifted from the evaluator's 27-field load list. New code should import
# ``ALL_FIELDS`` (or the tier-specific set) from
# ``qsearch.core.field_registry`` directly.
from qsearch.core.field_registry import ALL_FIELDS as ALL_COLUMNS  # noqa: F401  (deprecated)


class ExpressionValidationError(ValueError):
    pass


class ExpressionTools:
    """静态工具类，不保留状态"""

    # ── 验证 ──

    @classmethod
    def validate_expression(cls, expression: str) -> tuple[bool, str]:
        """
        验证公式表达式是否合法。
        Returns: (is_valid, error_message)
        """
        valid, msg, _ = cls.validate_and_correct(expression)
        return valid, msg

    @classmethod
    def validate_and_correct(cls, expression: str) -> tuple[bool, str, str]:
        """
        验证并自动修正表达式。
        Returns: (is_valid, error_message, corrected_expression)
        """
        expr = expression.strip()
        if not expr:
            return False, "空表达式", expr
        if len(expr) > 1000:
            return False, "表达式过长", expr
        if not cls._balanced_parentheses(expr):
            return False, "括号不匹配", expr

        # 禁止模式
        forbidden = [r'__', r'import\s', r'eval\s*\(', r'exec\s*\(']
        for pattern in forbidden:
            if re.search(pattern, expr):
                return False, f"包含非法内容: {pattern}", expr

        # 自动修正
        corrected, corrections = cls.auto_correct_expression(expr)
        if corrections:
            import logging
            logging.getLogger(__name__).info(
                f"[AutoCorrect] {expression[:80]} → {corrections}")

        try:
            cls._validate_parse(corrected)
            return True, "", corrected
        except ExpressionValidationError as e:
            return False, str(e), corrected

    @classmethod
    def _balanced_parentheses(cls, expr: str) -> bool:
        depth = 0
        for ch in expr:
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            if depth < 0:
                return False
        return depth == 0

    @classmethod
    def auto_correct_expression(cls, expression: str) -> tuple[str, list[str]]:
        """自动修正 LLM 常见的算子名和表达式模式错误。
        Returns: (corrected_expression, list_of_corrections_made)
        """
        corrections = []
        expr = expression

        # 1. 替换已知别名 (函数调用形式)
        # 对每个别名匹配，检查匹配文本是否已经是合法算子名（精确匹配 canonical 大小写）
        # 如果是则跳过，避免将 rank(...) 误改为 ts_rank(...)
        for alias, canonical in sorted(OPERATOR_ALIASES.items(), key=lambda x: -len(x[0])):
            pattern = rf'\b{re.escape(alias)}\b\('
            if not re.search(pattern, expr, flags=re.IGNORECASE):
                continue

            def _replacer(m, canon=canonical, alias_cs=alias):
                matched = m.group(0).rstrip("(")
                if matched in ALL_OPS:
                    return m.group(0)
                return canon + "("

            new_expr, n = re.subn(pattern, _replacer, expr, flags=re.IGNORECASE)
            if n > 0 and new_expr != expr:
                corrections.append(f"{alias}(x) → {canonical}(x)")
                expr = new_expr

        # 2. 修复 ts_min(0, sub_expr) / ts_max(0, sub_expr) 误用 → min(0, sub_expr) / max(0, sub_expr)
        #    ts_min 和 ts_max 的第二个参数应为整数窗口，min/max 的二元形式接受两个列
        #    使用嵌套括号感知的遍历方式，不能用简单正则（正则无法处理嵌套括号）
        for func_name, canonical in [('ts_min', 'min'), ('ts_max', 'max')]:
            pos = 0
            while True:
                m = re.search(rf'\b{re.escape(func_name)}\s*\(', expr[pos:], flags=re.IGNORECASE)
                if not m:
                    break
                call_start = pos + m.start()
                paren_start = pos + m.end() - 1  # position of '('
                # Find balanced closing paren
                depth = 0
                call_end = -1
                for i in range(paren_start, len(expr)):
                    if expr[i] == '(':
                        depth += 1
                    elif expr[i] == ')':
                        depth -= 1
                        if depth == 0:
                            call_end = i
                            break
                if call_end == -1:
                    pos = paren_start + 1
                    continue
                # Extract and check args
                call_inner = expr[paren_start:call_end + 1]
                args = cls._extract_args(call_inner)
                if len(args) >= 2:
                    a2 = args[1].strip()
                    a2_is_window = a2.lstrip('-').isdigit() or bool(re.match(r'^[A-Z]\w*$', a2))
                    if not a2_is_window:
                        corrections.append(f"{func_name}({args[0]}, {a2}) → {canonical}({args[0]}, {a2})")
                        new_call = f"{canonical}({', '.join(args)})"
                        expr = expr[:call_start] + new_call + expr[call_end + 1:]
                        pos = call_start + len(new_call)
                        continue
                pos = call_end + 1

        # 3. 修复 Greater(a, b) / Less(a, b) → max(a, b) / min(a, b)
        for alias, canonical in [('Greater', 'max'), ('Less', 'min')]:
            if re.search(rf'\b{alias}\s*\(', expr):
                corrections.append(f"{alias}(...) → {canonical}(...)")
                expr = re.sub(rf'\b{re.escape(alias)}\b\(', canonical + '(', expr)

        # 4. 修复 boll_upper/boll_lower/boll_mid(col, N, S) → boll_upper/boll_lower/boll_mid(col, N)
        #    LLM 常将布林带标准差参数（第三个参数）传入，但系统只支持 (col, N)
        for func_name in ("boll_upper", "boll_lower", "boll_mid"):
            pos = 0
            while True:
                m = re.search(rf'\b{re.escape(func_name)}\s*\(', expr[pos:], flags=re.IGNORECASE)
                if not m:
                    break
                call_start = pos + m.start()
                paren_start = pos + m.end() - 1
                depth = 0
                call_end = -1
                for i in range(paren_start, len(expr)):
                    if expr[i] == '(':
                        depth += 1
                    elif expr[i] == ')':
                        depth -= 1
                        if depth == 0:
                            call_end = i
                            break
                if call_end == -1:
                    pos = paren_start + 1
                    continue
                call_inner = expr[paren_start:call_end + 1]
                args = cls._extract_args(call_inner)
                if len(args) >= 3:
                    new_call = f"{func_name}({args[0]}, {args[1]})"
                    expr = expr[:call_start] + new_call + expr[call_end + 1:]
                    corrections.append(f"{func_name} 参数修复: 移除多余的第三个参数")
                    pos = call_start + len(new_call)
                else:
                    pos = call_end + 1

        # 5. 修复中缀关键词运算符: div, add, sub, mul -> /, +, -, *
        for kw, op in [('div', '/'), ('add', '+'), ('sub', '-'), ('mul', '*')]:
            pattern = rf'(?<=[\w)])\s+{re.escape(kw)}\s+(?=[\w(])'
            new_expr, n = re.subn(pattern, f' {op} ', expr, flags=re.IGNORECASE)
            if n > 0:
                corrections.append(f"中缀 {kw} → {op}")
                expr = new_expr

        # 6. 修复末尾 * -1 导致解析出空列名:
        #    比如 rank(xxx) * -1 → -(rank(xxx))
        #    匹配整个表达式以 ") * -1" 或 ") *-1" 结尾
        m = re.search(r'^(.+?)\s*\*\s*-1(?:\.0)?\s*$', expr.strip())
        if m and not expr.strip().startswith('-'):
            inner = m.group(1)
            # 确保不破坏已有的一元负号
            corrections.append(f"尾部 * -1 已转换为 -(expr)")
            expr = f"-({inner})"

        return expr, corrections

    @classmethod
    def _validate_parse(cls, expr: str):
        """递归验证表达式结构"""
        expr = expr.strip()

        if not expr:
            raise ExpressionValidationError("空子表达式")

        # 去除外部括号
        while expr.startswith('(') and expr.endswith(')'):
            inner = expr[1:-1].strip()
            if cls._balanced_parentheses(inner):
                expr = inner
            else:
                break

        # 尝试匹配最外层的二元运算符 (从最低优先级开始)
        # 比较运算符 (if/where 中常见: close > open)
        for op_str in ['>=', '<=', '==', '!=', '>', '<', ':', '+', '-', '*', '/', '^']:
            idx = cls._find_top_level_op(expr, op_str)
            if idx is not None:
                left = expr[:idx].strip()
                right = expr[idx + len(op_str):].strip()
                # 跳过一元负号 (减号后跟表达式需要检查左操作数)
                if op_str == '-' and not left:
                    continue
                cls._validate_parse(left)
                cls._validate_parse(right)
                return

        # 处理一元负号: -expr
        if expr.startswith('-') and len(expr) > 1:
            rest = expr[1:].strip()
            if rest:
                cls._validate_parse(rest)
                return

        # 匹配函数调用
        func_match = re.match(r'^(\w[\w.]*)\(', expr)
        if func_match:
            func_name = func_match.group(1).lower()
            # 提取参数
            start = func_match.end() - 1
            args = cls._extract_args(expr[start:]) if start < len(expr) else []
            # 验证参数个数
            cls._validate_func_args(func_name, args)
            for arg in args:
                cls._validate_parse(arg)
            return

        # 数值字面量
        try:
            float(expr)
            return
        except ValueError:
            pass

        # 列名 / 特殊变量 / 符号参数
        expr_lower = expr.lower()
        if expr_lower in ALL_COLUMNS or ADV_PATTERN.match(expr_lower):
            return
        if SYMBOLIC_PARAM.match(expr):
            return
        if expr_lower in GROUP_KEYS:
            return

        raise ExpressionValidationError(f"未知字段或无效表达式: {expr[:50]}")

    @classmethod
    def _find_top_level_op(cls, expr: str, op_char: str) -> Optional[int]:
        """找到最外层（不在括号内）的运算符位置"""
        op_len = len(op_char)
        depth = 0
        for i, ch in enumerate(expr):
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif depth == 0 and i > 0 and expr[i:i + op_len] == op_char:
                # 对于减号：需要左边有内容（避免把 -expr 认成二元运算）
                if op_char == '-':
                    prev = expr[i - 1]
                    if prev in '+-*/(,' or prev in ':^':
                        continue
                return i
        return None

    @classmethod
    def _extract_args(cls, expr_with_paren: str) -> list[str]:
        """提取括号内的参数列表"""
        args = []
        depth = 0
        current = []
        started = False
        for ch in expr_with_paren:
            if ch == '(':
                depth += 1
                started = True
                if depth > 1:
                    current.append(ch)
            elif ch == ')':
                depth -= 1
                if depth == 0:
                    if current:
                        args.append(''.join(current).strip())
                    break
                current.append(ch)
            elif ch == ',' and depth == 1:
                args.append(''.join(current).strip())
                current = []
            elif started and depth >= 1:
                current.append(ch)
        return [a for a in args if a]

    @classmethod
    def _validate_func_args(cls, func_name: str, args: list):
        """验证参数个数 + 算子名存在性 + 窗口参数类型"""
        n = len(args)
        lower = func_name.lower()

        # 0. 别名归一化 (用于检查算子名合法性)
        effective = OPERATOR_ALIASES.get(lower, lower)

        # 1. 检查算子名是否合法 (在 ALL_OPS 中, 或是已知别名)
        if effective not in ALL_OPS and lower not in ALL_OPS:
            # 检查是否为不可自动修正的幻觉算子
            if lower in UNSUPPORTED_OPS:
                hint = UNSUPPORTED_OPS[lower]
                raise ExpressionValidationError(
                    f"不支持的算子 '{func_name}': {hint}。"
                    f"可用算子见: rank, zscore, ts_mean, ts_std, ts_sum, ts_delta, ts_shift, ts_corr, where 等")
            # 检查是否为 WQ-only 算子
            if lower in WQ_ONLY_OPS:
                raise ExpressionValidationError(
                    f"算子 '{func_name}' 仅在 WQ BRAIN 模式下可用，不支持本地计算。"
                    f"本地模式请使用: ts_mean, ts_std, ts_sum, ts_delta, ts_corr, rank, zscore 等")
            # 否则给出相近建议
            suggestions = cls._suggest_operator(lower)
            msg = f"未知算子: '{func_name}'"
            if suggestions:
                msg += f"，是否为: {suggestions}?"
            raise ExpressionValidationError(msg)

        # 2. 参数个数 + 类型验证
        if effective in UNARY_OPS:
            if n != 1:
                raise ExpressionValidationError(f"{func_name} 需要 1 个参数，收到 {n}")

        elif effective in TS_OPS:
            # Special case: quantile has 3 args (col, window, q)
            if effective == 'quantile':
                if n != 3:
                    raise ExpressionValidationError(
                        f"quantile 需要 3 个参数 (column, window, q)，收到 {n}")
                second = args[1].strip()
                if not (second.isdigit() or bool(SYMBOLIC_PARAM.match(second))):
                    raise ExpressionValidationError(
                        f"quantile 的窗口参数必须是整数。收到: {second!r}")
                if second.isdigit():
                    w = int(second)
                    if w < 1:
                        raise ExpressionValidationError(
                            f"quantile: 窗口必须 >= 1，收到 {w}")
                    if w > 500:
                        raise ExpressionValidationError(
                            f"quantile: |窗口| 不能超过 500，收到 {w}")
                third = args[2].strip()
                try:
                    q_val = float(third)
                    if not (0.0 <= q_val <= 1.0):
                        raise ExpressionValidationError(
                            f"quantile: 分位数必须在 0~1 之间，收到 {q_val}")
                except ValueError:
                    raise ExpressionValidationError(
                        f"quantile 的分位数参数必须是一个0~1的浮点数。收到: {third!r}")
            else:
                if n != 2:
                    raise ExpressionValidationError(
                        f"{func_name} 需要 2 个参数 (column, window)，收到 {n}")
                # 窗口参数必须是整数、带符号整数(仅ts_shift允许)、或符号参数(W1等)
                second = args[1].strip()
                if not (second.lstrip('-').isdigit() or bool(SYMBOLIC_PARAM.match(second))):
                    raise ExpressionValidationError(
                        f"{func_name} 的窗口参数必须是整数，不能是表达式。收到: {second!r}")
                # 整数范围验证 (符号参数跳过，实例化时再验证)
                if second.lstrip('-').isdigit():
                    w = int(second)
                    if effective != 'ts_shift' and w < 1:
                        raise ExpressionValidationError(
                            f"{func_name}: 窗口必须 >= 1，收到 {w}")
                    if abs(w) > 500:
                        raise ExpressionValidationError(
                            f"{func_name}: |窗口| 不能超过 500，收到 {w}")

        elif effective in TS_DUAL_OPS:
            if effective == 'obv':
                # obv only takes 2 arguments (column1, column2), no window parameter
                if n != 2:
                    raise ExpressionValidationError(
                        f"{func_name} 需要 2 个参数 (column1, column2)，收到 {n}")
            else:
                # ts_corr, ts_cov, weighted_ts_corr: 3 args (col1, col2, window)
                if n != 3:
                    raise ExpressionValidationError(
                        f"{func_name} 需要 3 个参数 (col1, col2, window)，收到 {n}")
                third = args[2].strip()
                if not (third.isdigit() or bool(SYMBOLIC_PARAM.match(third))):
                    raise ExpressionValidationError(
                        f"{func_name} 的窗口参数必须是整数，不能是表达式。收到: {third!r}")
                if third.isdigit():
                    w = int(third)
                    if w < 1 or w > 500:
                        raise ExpressionValidationError(
                            f"{func_name}: 窗口必须在 1-500 之间，收到 {w}")

        elif effective in BINARY_OPS:
            if n != 2:
                raise ExpressionValidationError(
                    f"{func_name} 需要 2 个参数，收到 {n}")

        elif effective in SPECIAL_OPS:
            if effective == "where" and n != 3:
                raise ExpressionValidationError(
                    f"where 需要 3 个参数 (cond, t, f)，收到 {n}")
            if effective == "clip" and n != 3:
                raise ExpressionValidationError(
                    f"clip 需要 3 个参数 (x, lo, hi)，收到 {n}")
            if effective == "trade_when" and n != 3:
                raise ExpressionValidationError(
                    f"trade_when 需要 3 个参数 (cond, alpha, hold_val)，收到 {n}")
            if effective == "indneutralize" and n != 2:
                raise ExpressionValidationError(
                    f"indneutralize 需要 2 个参数 (x, group)，收到 {n}")
            if effective == "group_rank" and n != 2:
                raise ExpressionValidationError(
                    f"group_rank 需要 2 个参数 (x, group)，收到 {n}")
            if effective == "group_zscore" and n != 2:
                raise ExpressionValidationError(
                    f"group_zscore 需要 2 个参数 (x, group)，收到 {n}")
            # BUG-AUDIT (2026-06-08, BUG-FAM-MISSING-ARITY): industry_zscore
            # and pool_rank were added to core/operators.py (P1.8) and to
            # OPERATOR_CATEGORY so the family classifier sees them, but
            # this special-case block never grew a check for their
            # arity. Without these checks, an LLM-generated formula
            # like ``pool_rank(close)`` (1 arg, parser requires 2) or
            # ``industry_zscore(close, industry)`` (2 args, parser
            # requires 1) would pass the static validator and only fail
            # at parse time, leaving the operator/zoo entry in an
            # inconsistent state. Mirror the existing indneutralize /
            # group_rank / group_zscore style and enforce the SSOT arity
            # from core/operators.py. Both operators live in
            # SPECIAL_OPS — adding the checks here keeps the rule next
            # to the other 2/3-arg special-case rules instead of
            # inventing a new branch.
            if effective == "industry_zscore" and n != 1:
                raise ExpressionValidationError(
                    f"industry_zscore 需要 1 个参数 (column)，收到 {n}")
            if effective == "pool_rank" and n != 2:
                raise ExpressionValidationError(
                    f"pool_rank 需要 2 个参数 (x, pool)，收到 {n}")

        elif effective in TECH_OPS:
            if effective == "atr" and n != 1:
                raise ExpressionValidationError(
                    f"atr 需要 1 个参数 (window)，收到 {n}")
            if effective in ("boll_upper", "boll_lower", "boll_mid") and n != 2:
                raise ExpressionValidationError(
                    f"{func_name} 需要 2 个参数 (column, window)，收到 {n}。"
                    f"不要传入标准差倍数参数")

    @classmethod
    def _suggest_operator(cls, name: str) -> str:
        """给未知算子名提供最接近的合法算子建议"""
        candidates = get_close_matches(name, ALL_OPS, n=3, cutoff=0.5)
        # BUG-AUDIT (2026-06-05, BUG-40): the previous form filtered
        # alias candidates with ``v not in ALL_OPS``. But all
        # OPERATOR_ALIASES *values* are canonical operator names (e.g.
        # ``"ts_mean"``), which are by definition in ``ALL_OPS``. The
        # filter therefore evaluated False for every entry, so
        # ``alias_candidates`` was always an empty list and the alias
        # suggestion feature was silently disabled. Drop the
        # impossible filter — the ``set(...)`` dedup with
        # ``candidates`` handles overlap correctly.
        alias_candidates = [v for k, v in OPERATOR_ALIASES.items()
                          if get_close_matches(name, [k], n=1, cutoff=0.5)]
        all_candidates = list(set(candidates + alias_candidates))
        return ', '.join(sorted(all_candidates)) if all_candidates else ""

    # ── 归一化 ──

    @classmethod
    def normalize_expression(cls, expression: str) -> str:
        """归一化公式：去空格、数值不变、算子别名统一、全小写"""
        expr = re.sub(r'\s+', '', expression)

        # 统一算子别名 (大小写不敏感)
        # BUG-AUDIT (2026-06-10, BUG-NORMALIZE-MAX-MIN-ALIAS): ``max``
        # and ``min`` were mapped to ``ts_max`` / ``ts_min`` respectively.
        # This conflates the binary operators ``max(a,b)`` / ``min(a,b)``
        # with the time-series operators ``ts_max(col, window)`` /
        # ``ts_min(col, window)`` — two semantically different operator
        # families. ``max(close, volume)`` would be normalised to
        # ``ts_max(close, volume)``, producing a different expression
        # that parses differently and has a different operator family.
        # Only alias ``max`` / ``min`` to ``ts_max`` / ``ts_min`` when
        # they appear with a single argument (the LLM alias for ts_max).
        # The pattern ``max(`` alone is ambiguous — skip it and let the
        # parser disambiguate by arity.
        aliases = {
            "ma": "ts_mean", "std": "ts_std",
            "sum": "ts_sum", "delay": "ts_shift", "diff": "ts_delta",
            "corr": "ts_corr", "cov": "ts_cov",
            # BUG-AUDIT (2026-06-10, BUG-NORMALIZE-ALIASES): the uppercase
            # canonical operators Med/Skew/Kurt/Vari/Autocorr have lowercase
            # aliases (med, ts_median, median, skew, ts_skewness, etc.) that
            # are not in ALL_OPS. Normalize them to their uppercase canonical
            # form so the subsequent ``expr.lower()`` produces a consistent
            # lowercase string regardless of which alias the caller used.
            # Without these entries ``med(close, 20)`` and
            # ``ts_median(close, 20)`` would produce different normalized
            # expressions, defeating dedup.
            "med": "Med", "ts_median": "Med", "median": "Med",
            "skew": "Skew", "ts_skewness": "Skew",
            "kurt": "Kurt", "ts_kurtosis": "Kurt",
            "vari": "Vari", "ts_variance": "Vari",
            "autocorr": "Autocorr", "ts_autocorr": "Autocorr",
        }
        for alias, canonical in aliases.items():
            expr = re.sub(rf'\b{re.escape(alias)}\b\(', canonical + '(', expr, flags=re.IGNORECASE)

        # 替换所有数值为 0 (大小写敏感，0 是 safe char)
        expr = re.sub(r'\b\d+\b', '0', expr)

        return expr.lower()

    # ── 算子 / 字段提取 ──

    @classmethod
    def extract_operators(cls, expression: str) -> list[str]:
        """提取表达式中使用的所有算子名

        R5 BUG-AUDIT: 之前只看 ``name in ALL_OPS``, 会把 OPERATOR_ALIASES
        里的别名 (e.g. ``Ma`` → ``ts_mean``) 直接丢掉, 导致 entries 的
        ``operators`` 字段对 LLM 生成的 alias 用法不完整, 污染
        operator_family 与 sub_tree hash.

        R6 BUG-AUDIT: OPERATOR_ALIASES keys are mixed-case (e.g. ``Ma``,
        ``Max``, ``Std``) but the regex above yields a lowercase token.
        A naive ``OPERATOR_ALIASES.get(name)`` therefore misses every
        alias. Build a case-insensitive alias map once.

        R7 BUG-AUDIT: ``Rank`` → ``ts_rank`` is an alias, but ``rank``
        (lowercase, cross-sectional) is itself a valid operator in
        ``ALL_OPS``. Applying the alias blindly turns ``rank(close)``
        into ``ts_rank`` in the operator list, polluting
        ``operator_family`` and FSA subtree hashes. Prefer the
        lowercased token if it is itself in ``ALL_OPS``.
        """
        ops = set()
        alias_lookup = {k.lower(): v for k, v in OPERATOR_ALIASES.items()}
        for match in re.finditer(r'(\w[\w.]*)\s*\(', expression):
            name = match.group(1).lower()
            # R7: if the lowercased token is itself a real operator,
            # do NOT apply the alias map (e.g. `rank` must stay `rank`,
            # not become `ts_rank`).
            if name in ALL_OPS:
                ops.add(name)
                continue
            canonical = alias_lookup.get(name, name)
            if canonical in ALL_OPS:
                ops.add(canonical)
        return sorted(ops)

    @classmethod
    def extract_fields(cls, expression: str) -> list[str]:
        """提取表达式中使用的所有数据字段"""
        expr_lower = expression.lower()
        fields = set()

        # 匹配所有可能的字段名（函数调用不是字段）
        func_names = set(m.group(1).lower() for m in re.finditer(r'(\w[\w.]*)\s*\(', expression))

        for word in re.findall(r'\b[a-z_][a-z0-9_]*\b', expr_lower):
            if word in ALL_OPS or word in func_names:
                continue
            if word.isdigit():
                continue
            if word in ALL_COLUMNS:
                fields.add(word)
            if ADV_PATTERN.match(word):
                fields.add(word)

        return sorted(fields)

    # ── 算子→分类映射（写死，永不新增）
    # 共 10 个语义大类，覆盖 ALL_OPS 全部 ~60 个算子
    OPERATOR_CATEGORY = {
        # field: 裸字段根 (e.g. "volume", "close", "adv20", "roe")
        "field": "field",
        # arithmetic: 中缀二元算术运算
        "add": "arithmetic",
        "sub": "arithmetic",
        "mul": "arithmetic",
        "div": "arithmetic",
        "power": "arithmetic",
        # cross_sectional: 横截面排名/标准化/中性化
        "rank": "cross_sectional",
        "zscore": "cross_sectional",
        "scale": "cross_sectional",
        "ts_zscore": "cross_sectional",
        "indneutralize": "cross_sectional",
        "group_rank": "cross_sectional",
        "group_zscore": "cross_sectional",
        "ts_sign": "cross_sectional",
        # BUG-AUDIT (2026-06-08, BUG-FAM-MISSING-CS): industry_zscore and
        # pool_rank were added to core/operators.py (P1.8) but never to
        # OPERATOR_CATEGORY, so ``detect_operator_family`` returned
        # ``"unknown"`` for any seed using them. The FamilyBalancer
        # / dedup logic treats ``"unknown"`` as a separate family, so
        # 2 factors differing only in industry_zscore vs indneutralize
        # would NOT collide on family-similarity — silently bypassing
        # the saturation check. Add both to the cross_sectional family.
        "industry_zscore": "cross_sectional",
        "pool_rank": "cross_sectional",
        # momentum: 价格动量/变化
        "ts_delta": "momentum",
        "diff": "momentum",
        # correlation: 量价相关性
        "ts_corr": "correlation",
        "corr": "correlation",
        "ts_cov": "correlation",
        "cov": "correlation",
        # smoothing: 时序滑动窗口平滑
        "ts_mean": "smoothing",
        "ma": "smoothing",
        "decay_linear": "smoothing",
        "ts_decay_linear": "smoothing",  # alias (Bug-AUDIT R12-1: was missing)
        "ema": "smoothing",
        "sma": "smoothing",
        "wma": "smoothing",
        "ts_av_diff": "smoothing",
        # volatility: 波动率/高阶矩 (Bug-AUDIT R12-1: ts_std aliases added)
        "ts_std": "volatility",
        "std": "volatility",
        "ts_volatility": "volatility",  # alias of ts_std (LLM hallucination defence)
        "vari": "volatility",
        "med": "volatility",
        "skew": "volatility",
        "kurt": "volatility",
        "autocorr": "volatility",
        # window_agg: 滚动窗口聚合
        "ts_shift": "window_agg",
        "delay": "window_agg",
        "ts_max": "window_agg",
        "ts_min": "window_agg",
        "ts_sum": "window_agg",
        "ts_rank": "window_agg",
        "ts_argmax": "window_agg",
        "ts_argmin": "window_agg",
        "product": "window_agg",
        # technical: 传统技术指标
        "rsi": "technical",
        "macd": "technical",
        "atr": "technical",
        "boll_upper": "technical",
        "boll_lower": "technical",
        "boll_mid": "technical",
        # conditional: 条件过滤
        "where": "conditional",
        "trade_when": "conditional",
        "clip": "conditional",
        # transform: 数学变换/比较
        "max": "transform",
        "min": "transform",
        "greater": "transform",
        "less": "transform",
        # Bug-AUDIT R12-1: 透明变换 (LLM 防御性条目)
        # These ops are TRANSPARENT in _find_root_operator (the root_op
        # is recursed into), but adding the entries here means a stray
        # path that uses OPERATOR_CATEGORY.get(root_op) without
        # recursing still returns a valid family instead of "unknown".
        "abs": "transform",
        "log": "transform",
        "sqrt": "transform",
        "tanh": "transform",
        "sigmoid": "transform",
        "exp": "transform",
        "sign": "transform",
        "sign_power": "transform",
        "negate": "transform",
        # BUG-AUDIT (2026-06-10, BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM):
        # ``obv``, ``weighted_ts_corr``, ``quantile``, and ``normalize``
        # are valid operators in ``ALL_OPS`` but had no entry in
        # ``OPERATOR_CATEGORY``. ``detect_operator_family`` returned
        # ``"unknown"`` for any expression whose root was one of these,
        # causing the family balancer / dedup to treat them as a
        # separate unknown family — bypassing the saturation check.
        "obv": "technical",
        "vpd": "technical",
        "weighted_ts_corr": "correlation",
        "quantile": "transform",
        "normalize": "transform",
    }

    # 透明变换算子：根是这些时穿透到第一参数
    # 中缀二元算子符号 → 运算符名映射
    BINARY_OP_MAP = {
        '+': 'add',
        '-': 'sub',
        '*': 'mul',
        '/': 'div',
        '^': 'power',
    }
    _BINARY_OP_VALUES = frozenset(BINARY_OP_MAP.values())

    TRANSPARENT_TRANSFORMS = frozenset({
        "abs", "log", "sqrt", "tanh", "sigmoid", "exp",
        "sign", "power", "sign_power",
    })

    @classmethod
    def _find_root_operator(cls, expression: str) -> Optional[str]:
        """AST 树根节点最外层的有意义算子"""
        expr = expression.strip()

        # 剥离前导一元符号: -rank(close) → rank(close)
        # 也包含括号剥离后可能露出的前导符号: (-volume) → -volume → volume
        while expr and expr[0] in '+-':
            expr = expr[1:].strip()

        # 剥离外层括号: ((rank(close))) → rank(close)
        while expr.startswith('(') and expr.endswith(')'):
            inner = expr[1:-1].strip()
            if cls._balanced_parentheses(inner):
                expr = inner
            else:
                break
            # 括号剥后可能再出现前导符号: (-volume) → -volume, 再剥一次
            while expr and expr[0] in '+-':
                expr = expr[1:].strip()

        # 根是函数调用: rank(close) → "rank"
        func_match = re.match(r'^(\w[\w.]*)\s*\(', expr)
        if func_match:
            name = func_match.group(1).lower()
            # BUG-AUDIT (2026-06-10, BUG-ROOT-OP-ALIAS): resolve operator
            # aliases before the ALL_OPS check. Operators like Med, Skew,
            # Kurt, Vari, Autocorr are registered in ALL_OPS with their
            # uppercase canonical names (e.g. "Med") while their lowercase
            # aliases (e.g. "med") are only in OPERATOR_ALIASES but NOT in
            # ALL_OPS. The previous code checked ``name not in ALL_OPS``
            # directly — so ``med(close, 20)`` would fail the check and
            # recurse into the first argument, returning "field" as the
            # root operator instead of "med" / "volatility".
            _resolved = name
            if name not in ALL_OPS:
                _alias_lookup = {k.lower(): v for k, v in OPERATOR_ALIASES.items()}
                _canonical = _alias_lookup.get(name)
                if _canonical is not None:
                    _resolved = _canonical  # keep original case (e.g. "Med")
            if _resolved in cls.TRANSPARENT_TRANSFORMS or _resolved not in ALL_OPS:
                start_paren = func_match.end() - 1
                rest = expr[start_paren:]
                args = cls._extract_args(rest) if start_paren < len(expr) else []
                if args:
                    return cls._find_root_operator(args[0])
                return None
            return _resolved

        # 根是二元运算（取左侧优先）
        for op_char in ['+', '-', '*', '/', '^']:
            idx = cls._find_top_level_op(expr, op_char)
            if idx is not None:
                left = expr[:idx].strip()
                right = expr[idx + len(op_char):].strip()
                if left:
                    root = cls._find_root_operator(left)
                    # BUG-FamilyDetect-bare-op: 'field'/'unknown' are NOT
                    # meaningful operator roots — they just mean the side
                    # has no function call. When the left subtree is one
                    # of these we should fall through to the binary op
                    # itself so 'close - open' classifies as 'arithmetic'
                    # (sub) rather than 'field'.
                    if root is not None and root not in ('field', 'unknown') and root not in cls._BINARY_OP_VALUES:
                        return root
                    if right:
                        root = cls._find_root_operator(right)
                        if root is not None and root not in ('field', 'unknown') and root not in cls._BINARY_OP_VALUES:
                            return root
                    # 两侧都不是算子调用 → 中缀二元式，如 "close - open"
                    # 返回二元算子名以便归类（e.g. "close - open" → "sub"）
                    return cls.BINARY_OP_MAP.get(op_char, op_char)
                return None

        # BUG-FamilyDetect-bare: 裸字段 (e.g. "volume", "amount") 走不到上面的
        # 任何分支, 之前返回 None 导致 detect_operator_family 标 "unknown" 并警告.
        # 改为: 归到 "field" 伪算子, 让 OPERATOR_CATEGORY 把它映射到 field 家族.
        m = re.match(r'^[A-Za-z_]\w*$', expr)
        if m:
            return "field"

        return None

    @classmethod
    def detect_operator_family(cls, expression: str) -> str:
        """检测算子家族（树根主导 + 写死分类映射）"""
        root_op = cls._find_root_operator(expression)
        if root_op is None:
            # BUG-07: 之前静默 fallback "arithmetic", 掩盖分类错误.
            # 改为显式 "unknown" 让上游识别异常.
            logger.warning(
                f"[FamilyDetect] No root op found for expression: {expression[:60]}"
            )
            return "unknown"
        if root_op not in cls.OPERATOR_CATEGORY:
            # Case-insensitive fallback: _find_root_operator may return
            # uppercase canonical names (e.g. "Med", "Skew") while
            # OPERATOR_CATEGORY keys are all lowercase.
            root_op_lower = root_op.lower()
            if root_op_lower in cls.OPERATOR_CATEGORY:
                return cls.OPERATOR_CATEGORY[root_op_lower]
            # v3.2 BUG-FIX: 之前对纯字段表达式 (e.g. "volume", "amount") 报警。
            # _find_root_operator 已将裸字段归为 "field", 仍进这里说明是
            # "field" 之外的未知根(例如新增算子忘记注册)。改为 debug 级别
            # 避免污染日志, 但仍返回 "unknown" 让上游识别。
            logger.debug(
                f"[FamilyDetect] Root op '{root_op}' not in OPERATOR_CATEGORY "
                f"(expression: {expression[:60]})"
            )
            return "unknown"
        return cls.OPERATOR_CATEGORY[root_op]

    # ── FSA 子树指纹 ──

    @classmethod
    def extract_subtree_hashes(cls, expression: str) -> list[str]:
        """
        提取表达式中所有深度 >= 2 的子树的归一化哈希。
        用于 FSA 去重和子树相似度计算。

        BUG-AUDIT fix (R7): return a SORTED list of unique hashes, not
        ``list(set(hashes))``. The previous non-deterministic ordering
        caused intermittent test failures and made logs / caches
        position-dependent: e.g. ``hash1, hash2`` and ``hash2, hash1``
        are the same dedup key but produced different
        ``subtree_hashes`` fields on the same AlphaEntry across
        processes, breaking snapshot equality in tests and the FSA
        dedup cache key.

        BUG-AUDIT (2026-06-10): canonicalize commutative operators
        (``+`` and ``*``) by sorting the two operands of any top-level
        commutative binary op lexicographically BEFORE hashing. The
        previous code hashed the raw subtree string, so ``a + b`` and
        ``b + a`` produced different MD5 hashes — bypassing FSA dedup
        for commutatively-equivalent subtrees. ``_canonicalize_commutative``
        walks the subtree (depth-first) and at every node whose top-level
        operator is ``+`` or ``*`` it sorts the operands.
        """
        subtrees = cls._extract_subtrees(expression)
        hashes = set()
        for subtree in subtrees:
            normalized = cls.normalize_expression(subtree)
            canonical = cls._canonicalize_commutative(normalized)
            h = hashlib.md5(canonical.encode()).hexdigest()[:12]
            hashes.add(h)
        return sorted(hashes)

    @classmethod
    def _canonicalize_commutative(cls, expr: str) -> str:
        """Sort operands of top-level ``+`` / ``*`` lexicographically.

        Handles arbitrary nesting: ``a+(b+c)`` and ``b+(a+c)`` both
        canonicalise to the same string because the recursion normalises
        each operand before the outer sort. ``-`` and ``/`` are NOT
        commutative so they are left alone (this avoids masking
        order-dependent bugs such as ``a - b`` vs ``b - a``).

        BUG-AUDIT (2026-06-10): the previous binary-split approach
        (``_find_top_level_op`` → split into left/right → recursive sort)
        produced inconsistent results for 3+ operands:
        ``high+close+open`` → ``close+open+high`` (correct),
        ``close+open+high`` → ``close+high+open`` (incorrect — not fully sorted).
        The fix uses a multi-way split to collect ALL top-level operands,
        canonicalize each, then sort them all at once.
        """
        expr = expr.strip()
        # strip one layer of balanced outer parens so the recursion
        # operates on the actual root, not a parenthesised wrapper.
        if expr.startswith("(") and expr.endswith(")"):
            inner = expr[1:-1].strip()
            if cls._balanced_parentheses(inner):
                canonical_inner = cls._canonicalize_commutative(inner)
                if canonical_inner == inner:
                    return expr
                return "(" + canonical_inner + ")"

        for op in ("+", "*"):
            idx = cls._find_top_level_op(expr, op)
            if idx is None:
                continue
            # Multi-way split: collect ALL top-level operands, canonicalize
            # each, then sort. This handles 3+ operand chains correctly.
            operands = cls._split_top_level(expr, op)
            operands = [cls._canonicalize_commutative(o.strip()) for o in operands]
            operands.sort()
            return op.join(operands)
        return expr

    @classmethod
    def _split_top_level(cls, expr: str, sep: str) -> list[str]:
        """Split *expr* by top-level occurrences of *sep* (outside parens)."""
        parts: list[str] = []
        depth = 0
        start = 0
        for i, ch in enumerate(expr):
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif depth == 0 and ch == sep:
                parts.append(expr[start:i].strip())
                start = i + 1
        parts.append(expr[start:].strip())
        return parts

    @classmethod
    def _extract_subtrees(cls, expression: str) -> list[str]:
        """递归提取所有子树 (深度 >= 2 的子表达式)"""
        subtrees = []

        def _walk(expr: str, depth: int = 0):
            if depth >= 2:
                subtrees.append(expr)
            expr = expr.strip()
            # R5 BUG-AUDIT: strip a single layer of outer parens BEFORE
            # recursing, so ``(ts_mean(close, 5))`` and ``ts_mean(close, 5)``
            # produce the same subtree set. The previous code walked
            # the parenthesised form at depth+1 which inflated every
            # arg by one level, so parens-only differences changed the
            # subtree fingerprints and made the FSA dedup miss equivalent
            # expressions.
            if expr.startswith('(') and expr.endswith(')'):
                inner = expr[1:-1].strip()
                if cls._balanced_parentheses(inner):
                    _walk(inner, depth)
                    return
            func_match = re.match(r'^(\w[\w.]*)\(', expr)
            if func_match:
                start = func_match.end() - 1
                rest = expr[start:]
                args = cls._extract_args(rest) if start < len(expr) else []
                for arg in args:
                    _walk(arg, depth + 1)
                return
            # 二元运算
            for op_char in ['+', '-', '*', '/', '^']:
                idx = cls._find_top_level_op(expr, op_char)
                if idx is not None:
                    left = expr[:idx].strip()
                    right = expr[idx + 1:].strip()
                    if left:
                        _walk(left, depth + 1)
                    if right:
                        _walk(right, depth + 1)
                    return

        _walk(expression, 0)
        return subtrees

    @classmethod
    def compute_ast_similarity(cls, expr_a: str, expr_b: str) -> float:
        """计算两个表达式的 AST 相似度 (基于子树哈希的 Jaccard 系数)"""
        hashes_a = set(cls.extract_subtree_hashes(expr_a))
        hashes_b = set(cls.extract_subtree_hashes(expr_b))
        if not hashes_a or not hashes_b:
            return 0.0
        intersection = hashes_a & hashes_b
        union = hashes_a | hashes_b
        return len(intersection) / len(union)

    # ── 参数实例化 ──

    @classmethod
    def instantiate_params(cls, expression: str, params: dict) -> str:
        """将公式中的符号参数替换为具体数值"""
        result = expression
        for key, value in params.items():
            # 只替换独立单词，不替换嵌入在其他词中的
            result = re.sub(rf'\b{re.escape(key)}\b', str(value), result)
        return result

    @classmethod
    def count_nesting_depth(cls, expression: str) -> int:
        """计算 AST 嵌套深度"""
        max_depth = depth = 0
        for ch in expression:
            if ch == '(':
                depth += 1
                max_depth = max(max_depth, depth)
            elif ch == ')':
                depth -= 1
        return max_depth

    @classmethod
    def extract_symbolic_params(cls, expression: str) -> list[str]:
        """提取公式中的符号参数名"""
        params = set()
        for match in SYMBOLIC_PARAM.finditer(expression):
            name = match.group(1)
            lower = name.lower()
            if lower not in ALL_OPS and lower not in ALL_COLUMNS:
                if lower not in OPERATOR_ALIASES and lower not in UNSUPPORTED_OPS:
                    params.add(name)
        return sorted(params)
