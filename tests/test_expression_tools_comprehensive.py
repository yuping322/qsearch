"""
Comprehensive tests for expression_tools.py — covering all 6 error classes (C1-C6)
from the bug-fix design doc.

Run:
  python3 -m pytest tests/test_expression_tools_comprehensive.py -v
"""

import re
import sys

from qsearch.engine._expression_tools import (
    ExpressionTools, ExpressionValidationError,
    ALL_OPS, OPERATOR_ALIASES, UNSUPPORTED_OPS, WQ_ONLY_OPS, ALL_COLUMNS,
    SYMBOLIC_PARAM,
)


PASS = 0
FAIL = 0

def check(label, condition):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✓ {label}")
    else:
        FAIL += 1
        print(f"  ✗ {label}")


# ════════════════════════════════════════════
# C1: 幻觉算子 — auto_correct + validate
# ════════════════════════════════════════════
def test_c1_hallucinated_operators():
    print("\n" + "="*60)
    print("  C1: 幻觉算子 — auto_correct + validate")
    print("="*60)

    # C1a: ifelse → where
    corrected, corrections = ExpressionTools.auto_correct_expression("ifelse(close > open, close, open)")
    check("ifelse → where 修正", "ifelse" not in corrected and "where" in corrected)

    # C1b: mean → ts_mean
    corrected, _ = ExpressionTools.auto_correct_expression("mean(close, 5)")
    # NOTE: "mean(" is a substring of "ts_mean(", so check with word boundary
    check("mean → ts_mean 修正", "ts_mean(" in corrected and not re.search(r'\bmean\s*\(', corrected))

    # C1c: sum → ts_sum
    corrected, _ = ExpressionTools.auto_correct_expression("sum(close, 10)")
    check("sum → ts_sum 修正", "ts_sum(" in corrected and not re.search(r'\bsum\s*\(', corrected))

    # C1d: std → ts_std
    corrected, _ = ExpressionTools.auto_correct_expression("std(close, 5)")
    check("std → ts_std 修正", "ts_std(" in corrected and not re.search(r'\bstd\s*\(', corrected))

    # C1e: pos → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("pos(close)")
    check("pos 报错", not valid and "不支持的算子" in msg)

    # C1f: atan → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("atan(close)")
    check("atan 报错", not valid and "不支持的算子" in msg)

    # C1g: ts_low → ts_min (auto_correct 修正)
    valid, msg, corrected = ExpressionTools.validate_and_correct("ts_low(close, 5)")
    check("ts_low → ts_min: 验证通过", valid)
    check("ts_low → ts_min: 自动修正", "ts_low" not in corrected and "ts_min" in corrected)

    # C1h: ts_highest → ts_max
    valid, _, corrected = ExpressionTools.validate_and_correct("ts_highest(close, 5)")
    check("ts_highest → ts_max", valid and "ts_max" in corrected)

    # C1i: 未知算子 → 报错含suggestion
    valid, msg, _ = ExpressionTools.validate_and_correct("zscor(close)")
    check("zscor → suggestion", not valid and "未知算子" in msg)

    # C1j: if(a,b,c) → 未知算子报错（应该建议 where）
    valid, msg, _ = ExpressionTools.validate_and_correct("if(close > open, close, open)")
    check("if(a,b,c) 报错并建议 where", not valid and "未知算子" in msg)


# ════════════════════════════════════════════
# C2: 空列名 — * -1 模式
# ════════════════════════════════════════════
def test_c2_empty_column():
    print("\n" + "="*60)
    print("  C2: 空列名 — * -1 尾部模式")
    print("="*60)

    # C2a: rank(xxx) * -1 → -(rank(xxx))
    valid, _, corrected = ExpressionTools.validate_and_correct("rank(close / open - 1) * -1")
    check("rank(x) * -1 自动修正为 -(rank(x))", valid and corrected.startswith("-(rank("))

    # C2b: 不带 * -1 的正常表达式
    valid, _, _ = ExpressionTools.validate_and_correct("rank(close / open - 1)")
    check("正常表达式通过", valid)

    # C2c: * -1 在中间（不是末尾）应保留
    corrected, c = ExpressionTools.auto_correct_expression("rank(close * -1 / open)")
    check("中间 * -1 不触发尾部修正", "(close * -1 / open)" in corrected or "close * -1" in corrected)


# ════════════════════════════════════════════
# C3: 窗口非整数
# ════════════════════════════════════════════
def test_c3_non_integer_window():
    print("\n" + "="*60)
    print("  C3: 窗口非整数")
    print("="*60)

    # C3a: ts_mean(x, industry) → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_mean(close, industry)")
    check("ts_mean 窗口参数为列名 → 报错", not valid and "窗口参数必须是整数" in msg)

    # C3b: ts_std(x, sector) → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_std(close, sector)")
    check("ts_std 窗口为行业名 → 报错", not valid and "窗口参数必须是整数" in msg)

    # C3c: ts_delta(x, sub_industry) → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_delta(close, sub_industry)")
    check("ts_delta 窗口为列名 → 报错", not valid and "窗口参数必须是整数" in msg)

    # C3d: ts_mean(x, '5') → 报错（字符串不是数字）
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_mean(close, '5')")
    check("ts_mean 窗口为字符串 → 报错", not valid and "窗口参数必须是整数" in msg)

    # C3e: ts_corr(x, y, industry) → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_corr(close, volume, industry)")
    check("ts_corr 窗口为列名 → 报错", not valid and "窗口参数必须是整数" in msg)

    # C3f: 符号参数通过
    valid, _, _ = ExpressionTools.validate_and_correct("ts_mean(close, W1)")
    check("符号参数 W1 通过", valid)

    # C3g: 正常整数窗口通过
    valid, _, _ = ExpressionTools.validate_and_correct("ts_mean(close, 5)")
    check("整数 5 通过", valid)


# ════════════════════════════════════════════
# C4: 窗口越界
# ════════════════════════════════════════════
def test_c4_window_out_of_range():
    print("\n" + "="*60)
    print("  C4: 窗口越界")
    print("="*60)

    # C4a: window < 1
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_mean(close, 0)")
    check("ts_mean 窗口=0 → 报错", not valid and "必须 >= 1" in msg)

    # C4b: window = 0 for ts_sum
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_sum(close, 0)")
    check("ts_sum 窗口=0 → 报错", not valid and "必须 >= 1" in msg)

    # C4c: window too large (> 500)
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_sum(close, 3000)")
    check("ts_sum 窗口=3000 → 报错", not valid and "不能超过 500" in msg)

    # C4d: window = 1 (minimum valid)
    valid, _, _ = ExpressionTools.validate_and_correct("ts_delta(close, 1)")
    check("ts_delta 窗口=1 → 通过", valid)

    # C4e: negative window for ts_shift
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_shift(close, -5)")
    check("ts_shift 窗口=-5 → 通过", valid)  # ts_shift 允许负数

    # C4f: ts_corr window too large
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_corr(close, volume, 999)")
    check("ts_corr 窗口=999 → 报错", not valid and "1-500" in msg or "不能超过" in msg)

    # C4g: window exactly 500
    valid, _, _ = ExpressionTools.validate_and_correct("ts_mean(close, 500)")
    check("ts_mean 窗口=500 → 通过", valid)


# ════════════════════════════════════════════
# C5: WQ-only 算子
# ════════════════════════════════════════════
def test_c5_wq_only_operators():
    print("\n" + "="*60)
    print("  C5: WQ-only 算子")
    print("="*60)

    # C5a: ts_skewness → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_skewness(close, 5)")
    check("ts_skewness → 报错", not valid and "WQ" in msg)

    # C5b: ts_kurtosis → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_kurtosis(close, 5)")
    check("ts_kurtosis → 报错", not valid and "WQ" in msg)

    # C5c: ts_regression → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_regression(close, volume, 20, 1)")
    check("ts_regression → 报错", not valid and "WQ" in msg)

    # C5d: group_mean → 报错
    valid, msg, _ = ExpressionTools.validate_and_correct("group_mean(close, industry)")
    check("group_mean → 报错", not valid and "WQ" in msg)

    # C5e: 正常算子仍通过
    valid, _, _ = ExpressionTools.validate_and_correct("ts_mean(close, 5)")
    check("正常 ts_mean 通过", valid)


# ════════════════════════════════════════════
# C6: ts_min/max 把表达式当第二个参数
# ════════════════════════════════════════════
def test_c6_ts_minmax_misuse():
    print("\n" + "="*60)
    print("  C6: ts_min/max 误用")
    print("="*60)

    # C6a: ts_min(0, sub_expr) → min(0, sub_expr)
    valid, _, corrected = ExpressionTools.validate_and_correct("ts_min(0, ts_delta(close, 1))")
    check("ts_min(0, expr) → min(0, expr)", valid and "min(" in corrected and "ts_min(" not in corrected)

    # C6b: ts_max(0, sub_expr) → max(0, sub_expr)
    valid, _, corrected = ExpressionTools.validate_and_correct("ts_max(0, ts_delta(close, 1))")
    check("ts_max(0, expr) → max(0, expr)", valid and "max(" in corrected and "ts_max(" not in corrected)

    # C6c: ts_min(col, N) 正确用法 (N 是整数)
    valid, _, _ = ExpressionTools.validate_and_correct("ts_min(close, 5)")
    check("ts_min(col, 5) 正确用法 → 通过", valid)

    # C6d: ts_min(col, W1) 正确用法 (符号参数)
    valid, _, _ = ExpressionTools.validate_and_correct("ts_min(close, W1)")
    check("ts_min(col, W1) 符号参数 → 通过", valid)


# ════════════════════════════════════════════
# 额外: 列名校验
# ════════════════════════════════════════════
def test_column_whitelist():
    print("\n" + "="*60)
    print("  列名校验")
    print("="*60)

    # 已知列名全部通过
    known_cols = ["close", "open", "high", "low", "volume", "amount",
                  "vwap", "returns", "cap", "market_cap", "shares",
                  "pe", "pb", "ps", "roe", "eps_ttm", "revenue",
                  "day", "weekday", "month", "industry", "sector",
                  "bps", "nav", "total_share", "float_share",
                  "dupont_roe", "equity_multiplier", "cfo_to_np",
                  "dividend_yield", "turnover_rate", "pct_change",
                  "inv_turnover", "yoy_pni"]
    passed = 0
    for col in known_cols:
        valid, _, _ = ExpressionTools.validate_and_correct(col)
        if valid:
            passed += 1
        else:
            print(f"    ✗ 列名 '{col}' 未通过")
    check(f"所有 {len(known_cols)} 个已知列名通过", passed == len(known_cols))

    # 未知列名应报错
    valid, msg, _ = ExpressionTools.validate_and_correct("nonexistent_field")
    check("未知列名报错", not valid and "未知字段" in msg)

    # adv 模式通过
    valid, _, _ = ExpressionTools.validate_and_correct("adv20")
    check("adv20 通过", valid)


# ════════════════════════════════════════════
# 额外: validate_expression 边界情况
# ════════════════════════════════════════════
def test_edge_cases():
    print("\n" + "="*60)
    print("  边界情况")
    print("="*60)

    # 空表达式
    valid, msg, _ = ExpressionTools.validate_and_correct("")
    check("空表达式 → 报错", not valid and "空表达式" in msg)

    # 括号不匹配
    valid, msg, _ = ExpressionTools.validate_and_correct("ts_mean(close, 5")
    check("括号不匹配 → 报错", not valid and "括号不匹配" in msg)

    # 数值字面量
    valid, _, _ = ExpressionTools.validate_and_correct("42")
    check("数值 42 通过", valid)

    # 浮点数
    valid, _, _ = ExpressionTools.validate_and_correct("3.14")
    check("浮点 3.14 通过", valid)

    # 复杂嵌套公式
    complex_f = "rank(ts_corr(ts_mean(close, 5), ts_mean(volume, 5), 10)) * zscore(ts_delta(close, 1))"
    valid, _, _ = ExpressionTools.validate_and_correct(complex_f)
    check("复杂嵌套公式通过", valid)

    # 太长表达式
    long_expr = "close + " * 200 + "close"
    valid, msg, _ = ExpressionTools.validate_and_correct(long_expr)
    check("太长表达式 → 报错", not valid and "表达式过长" in msg)

    # indneutralize 正确用法
    valid, _, _ = ExpressionTools.validate_and_correct("indneutralize(rank(close), industry)")
    check("indneutralize 正确用法 → 通过", valid)

    # 禁止模式
    valid, msg, _ = ExpressionTools.validate_and_correct("close __ import")
    check("禁止模式 __ → 报错", not valid and "非法内容" in msg)

    # Greater(a,b) → max(a,b)
    valid, _, corrected = ExpressionTools.validate_and_correct("Greater(close, open)")
    check("Greater(a,b) → max(a,b)", valid and "max(" in corrected)

    # Less(a,b) → min(a,b)
    valid, _, corrected = ExpressionTools.validate_and_correct("Less(close, open)")
    check("Less(a,b) → min(a,b)", valid and "min(" in corrected)

    # -1 * 在开头不算尾部模式
    valid, _, _ = ExpressionTools.validate_and_correct("-rank(close)")
    check("开头 -rank(close) 通过", valid)

    # 尾部 * -1 只在整个表达式末尾触发
    valid, _, _ = ExpressionTools.validate_and_correct("high - low * -1")
    check("中间 * -1 通过", valid)


# ════════════════════════════════════════════
# 额外: normalize_expression + extract
# ════════════════════════════════════════════
def test_utility_methods():
    print("\n" + "="*60)
    print("  工具方法")
    print("="*60)

    # normalize
    normalized = ExpressionTools.normalize_expression("Rank(Close / Open - 1)")
    check("normalize 全小写", normalized.islower())

    # extract_operators
    ops = ExpressionTools.extract_operators("rank(ts_mean(close, 5))")
    check("提取算子: rank", "rank" in ops)
    check("提取算子: ts_mean", "ts_mean" in ops)

    # extract_fields
    fields = ExpressionTools.extract_fields("rank(close / open - 1)")
    check("提取字段: close", "close" in fields)
    check("提取字段: open", "open" in fields)

    # nesting_depth
    depth = ExpressionTools.count_nesting_depth("rank(ts_mean(close, 5))")
    check("嵌套深度 2", depth == 2)

    # extract_symbolic_params
    params = ExpressionTools.extract_symbolic_params("ts_mean(close, W1) * ts_std(close, W2)")
    check("提取符号参数 W1", "W1" in params)
    check("提取符号参数 W2", "W2" in params)

    # AST similarity
    sim = ExpressionTools.compute_ast_similarity(
        "rank(ts_mean(close, 5))",
        "rank(ts_mean(close, 10))")
    check("相似度 > 0", sim > 0)

    # 不相关的表达式应低相似度
    sim2 = ExpressionTools.compute_ast_similarity(
        "close - open",
        "ts_corr(volume, vwap, 20)")
    check("不相关表达式低相似度", sim2 < 0.5)


# ════════════════════════════════════════════
# 额外: OPERATOR_ALIASES 完整性检查
# ════════════════════════════════════════════
def test_operator_aliases_completeness():
    print("\n" + "="*60)
    print("  OPERATOR_ALIASES 完整性")
    print("="*60)

    # 所有别名映射的目标必须在 ALL_OPS 或为 None
    for alias, target in OPERATOR_ALIASES.items():
        if target is not None:
            check(f"别名 {alias} → {target} 在 ALL_OPS 中", target in ALL_OPS)

    # ALL_OPS 中不应有 UNSUPPORTED_OPS 中的算子
    for op in UNSUPPORTED_OPS:
        check(f"UNSUPPORTED_OPS {op} 不在 ALL_OPS 中", op not in ALL_OPS)

    # ALL_OPS 中不应有 WQ_ONLY_OPS 中的算子
    for op in WQ_ONLY_OPS:
        check(f"WQ_ONLY_OPS {op} 不在 ALL_OPS 中", op not in ALL_OPS)

    # 验证关键映射关系
    check("ifelse 映射到 where", OPERATOR_ALIASES.get("ifelse") == "where")
    check("mean 映射到 ts_mean", OPERATOR_ALIASES.get("mean") == "ts_mean")
    check("sum 映射到 ts_sum", OPERATOR_ALIASES.get("sum") == "ts_sum")
    check("pos 映射为 None", OPERATOR_ALIASES.get("pos") is None)


# ════════════════════════════════════════════
# 额外: MockLLM correct_formula
# ════════════════════════════════════════════
def test_mock_llm_formula():
    print("\n" + "="*60)
    print("  MockLLM correct_formula")
    print("="*60)
    from qsearch.engine.llm.client import MockLLM
    llm = MockLLM()

    # 括号不匹配
    fixed = llm.correct_formula("ts_mean(close, 5", "括号不匹配")
    check("括号不匹配修复", fixed == "ts_mean(close, 5)")

    # 未知算子接近已知
    fixed = llm.correct_formula("zscor(close)", "未知算子")
    check("未知算子近似替换", "rank" in fixed or "zscore" in fixed)

    # MockLLM 不做模糊拼写校正（仅做算子替换+括号修复），
    # 算子拼写修正由 expression_tools.auto_correct_expression 覆盖


# ════════════════════════════════════════════
# 额外: 回归测试 — 不应误杀的有效公式
# ════════════════════════════════════════════
def test_regression_valid_formulas():
    print("\n" + "="*60)
    print("  回归测试 — 有效公式不误杀")
    print("="*60)

    valid_formulas = [
        "rank(close / open - 1)",
        "ts_mean(close, 5) - ts_mean(close, 20)",
        "rank(ts_delta(close, 5) / ts_std(close, 20))",
        "ts_corr(close, volume, 10)",
        "indneutralize(rank(ts_delta(close, 5)), industry)",
        "where(close > open, close, open)",
        "clip(rank(close), 0.1, 0.9)",
        "zscore(ts_mean(close, 20)) * rank(ts_delta(volume, 5))",
        "rank(ts_corr(close, volume, 10)) * rank(ts_mean(volume, 5))",
        "-(rank(close))",
        "rank(close) * rank(open)",
        "log(close) - log(open)",
        "sign(ts_delta(close, 5)) * abs(ts_delta(volume, 5))",
        "tanh(zscore(close))",
        "sigmoid(ts_zscore(close, 10))",
        "power(rank(close), 2)",
        "sign_power(rank(close), 2)",
        "ema(close, 10)",
        "sma(close, 10)",
        "wma(close, 10)",
        "rsi(close, 14)",
        "atr(14)",
        "boll_upper(close, 20)",
        "boll_lower(close, 20)",
        "boll_mid(close, 20)",
        "group_rank(close, industry)",
        "group_zscore(close, industry)",
        "trade_when(close > open, close, open)",
        "ts_argmax(close, 10)",
        "ts_argmin(close, 10)",
        "ts_av_diff(close, 5)",
        "product(close, 5)",
        "ts_zscore(close, 10)",
        "adv20",
        "adv60",
        "market_cap",
        "pct_change",
        "turnover_rate",
        "eps_ttm",
        "roe",
        "bps",
        "dupont_roe",
        "equity_multiplier",
        "inv_turnover",
        "cfo_to_np",
        "nav",
        "dividend_yield",
        "total_share",
        "float_share",
        "yoy_pni",
        "pe_static",
        "ps_static",
    ]

    passed = 0
    failed_formulas = []
    for f in valid_formulas:
        valid, msg, _ = ExpressionTools.validate_and_correct(f)
        if valid:
            passed += 1
        else:
            failed_formulas.append((f, msg))
    check(f"有效公式通过率: {passed}/{len(valid_formulas)}", passed == len(valid_formulas))
    if failed_formulas:
        for f, msg in failed_formulas:
            print(f"    ✗ {f[:60]} → {msg}")


# ════════════════════════════════════════════
if __name__ == "__main__":
    PASS = 0
    FAIL = 0

    test_c1_hallucinated_operators()
    test_c2_empty_column()
    test_c3_non_integer_window()
    test_c4_window_out_of_range()
    test_c5_wq_only_operators()
    test_c6_ts_minmax_misuse()
    test_column_whitelist()
    test_edge_cases()
    test_utility_methods()
    test_operator_aliases_completeness()
    test_mock_llm_formula()
    test_regression_valid_formulas()

    print(f"\n{'='*60}")
    print(f"  ExpressionTools 测试: {PASS} 通过 | {FAIL} 失败 | {PASS+FAIL} 总计")
    print(f"{'='*60}")

    sys.exit(0 if FAIL == 0 else 1)
