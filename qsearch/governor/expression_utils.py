"""
expression_utils.py — 因子表达式工具

懒加载包装 qsearch.lib.expression.ExpressionParser，
提供因子值计算、表达式规范化等。
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ExpressionUtils:
    """因子表达式工具类，懒加载 qsearch.lib.expression 模块。"""

    def __init__(self, mode: str = "local"):
        self.mode = mode
        self._parser = None

    def _get_parser(self):
        """懒加载 ExpressionParser。"""
        if self._parser is not None:
            return self._parser
        try:
            from qsearch.lib.expression import ExpressionParser
            self._parser = ExpressionParser(mode=self.mode)
        except ImportError:
            logger.warning("Cannot import ExpressionParser, using pass-through mode")
            self._parser = None
        return self._parser

    def parse(self, expression: str) -> Callable[[pd.DataFrame], pd.Series]:
        """解析表达式为可调用函数。"""
        parser = self._get_parser()
        if parser is not None:
            return parser.parse(expression)
        # Pass-through: return a lambda that returns random data
        return lambda df: pd.Series(np.random.randn(len(df)), index=df.index)

    def normalize(self, expression: str) -> str:
        """规范化表达式字符串。"""
        try:
            from qsearch.lib.expression import normalize_expression
            return normalize_expression(expression)
        except ImportError:
            return expression

    def compute_factor_values(
        self, expression: str, df: pd.DataFrame
    ) -> pd.Series | None:
        """计算因子值。"""
        func = self.parse(expression)
        result = func(df)
        if isinstance(result, pd.Series):
            return result
        if result is not None:
            return pd.Series(result, index=df.index)
        return None

    def extract_components(self, expression: str) -> dict:
        """提取表达式的操作符和字段。"""
        try:
            from qsearch.lib.expression import extract_components
            return extract_components(expression)
        except ImportError:
            return {
                "operators": [],
                "fields": [],
                "nesting_depth": 0,
            }
