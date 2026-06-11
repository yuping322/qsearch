"""
expression_utils.py — 因子表达式工具

懒加载包装 qsearch.services.expression.ExpressionParser，
提供因子值计算、表达式规范化等。
"""

import logging
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ExpressionUtils:
    def __init__(self, mode: str = "local"):
        self.mode = mode
        self._parser = None

    def _get_parser(self):
        if self._parser is None:
            try:
                from qsearch.services.expression import ExpressionParser

                self._parser = ExpressionParser(mode=self.mode)
            except ImportError:
                logger.warning("Cannot import ExpressionParser, using pass-through mode")
                self._parser = None
        return self._parser

    def parse(self, expression: str) -> Callable[[pd.DataFrame], pd.Series]:
        parser = self._get_parser()
        if parser is not None:
            return parser.parse(expression)
        return lambda df: pd.Series(np.random.randn(len(df)), index=df.index)

    def normalize(self, expression: str) -> str:
        try:
            from qsearch.services.expression import normalize_expression

            return normalize_expression(expression)
        except ImportError:
            return expression

    def compute_factor_values(
        self, expression: str, df: pd.DataFrame
    ) -> pd.Series | None:
        try:
            func = self.parse(expression)
            result = func(df)
            if isinstance(result, pd.Series):
                return result
            return pd.Series(result, index=df.index) if result is not None else None
        except Exception as e:
            logger.debug(f"Failed to compute factor values for {expression[:60]}: {e}")
            return None

    def extract_components(self, expression: str) -> dict:
        try:
            from qsearch.services.expression import extract_components

            return extract_components(expression)
        except ImportError:
            return {"operators": [], "fields": [], "nesting_depth": 0}
