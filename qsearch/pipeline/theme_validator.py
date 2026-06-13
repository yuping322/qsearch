"""Phase 2: Theme Validator — validates search themes before MCTS search.

Usage:
    from qsearch.pipeline.theme_validator import ThemeValidator, ValidatedTheme
    validator = ThemeValidator(market_df)
    result = validator.validate(theme)
    if result.passed:
        # proceed with MCTS
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional
import re as _re

import numpy as np
import pandas as pd

from qsearch.lib.expression import parse_expression

from qsearch.core.operators import ALL_OPS as _ALL_CORE
from qsearch.core.constants import GROUP_KEYS

logger = logging.getLogger(__name__)

# Known available operators from grammar — single source of truth: core.operators
# Only canonical names; case-variant aliases (e.g. "Ma", "Std") are normalized
# via OPERATOR_ALIASES before this set is consulted.  LLM hallucination
# aliases (ifelse/mean/std/...) are also resolved upstream, so they don't
# belong here either.  GROUP_KEYS (industry/sector/...) are handled
# separately in _check_operators / repair() because they are arguments
# to indneutralize, not operators.
ALL_KNOWN_OPS = set(_ALL_CORE)

BASE_VARS = {"close", "open", "high", "low", "volume", "amount", "vwap", "returns",
             "adv20", "cap", "market_cap", "shares",
             "pe", "pb", "ps", "roe", "eps_ttm", "revenue", "net_profit",
             "yoy_ni", "np_margin", "gp_margin", "day", "weekday", "month",
             "adv40", "adv60"}


# v3.2 BUG-FIX (BUG #11): forbidden_patterns 通用算子黑名单。
# 这些 token 太常见, 出现在 KB failure prose 中是正常的, 不应被当作
# "用户主动禁用的危险模式" 来匹配, 否则 100% LLM 主题会被误杀.
_GENERIC_FORBIDDEN_TOKENS = frozenset({
    # 通用算子
    "rank", "zscore", "scale", "normalize", "sign", "abs", "negate", "neg",
    "log", "sqrt", "where", "ifelse", "max", "min",
    "ts_mean", "ts_std", "ts_var", "ts_sum", "ts_min", "ts_max",
    "ts_rank", "ts_delta", "ts_corr", "ts_cov", "ts_zscore",
    "decay_linear", "ts_decay_linear", "decay_exp", "ema", "wma", "sma", "macd", "rsi",
    "indneutralize", "group", "group_mean", "group_median",
    "true", "false", "and", "or", "not", "if",
    # 通用字段
    "close", "open", "high", "low", "volume", "amount", "returns", "vwap",
    "industry", "stock_code", "trade_date",
    # All GA operators — prevent ANY operator being blocked by failure prose
    "div", "mul", "sub", "add", "power", "sign_power",
    "ts_argmax", "ts_argmin", "ts_av_diff", "ts_shift",
    "ts_corr", "ts_cov",
    "Skew", "product",
    "tanh", "sigmoid", "exp",
})

# v3.3 BUG-FIX (BUG #11 v2): "failure 描述性后缀"。
# 形如 'pasteurize-unavailable' / 'fn-fail' / 'xxx-rejected' 是失败记录的名字,
# 不是要禁用的算子. 把它们当 forbidden_pattern 会在所有 failure 文件里都匹配.
_FAILURE_DESCRIPTION_SUFFIXES = (
    "-unavailable", "_unavailable", "-fail", "_fail", "-failed", "_failed",
    "-error", "_error", "-rejected", "_rejected", "-broken", "_broken",
    "-deprecated", "_deprecated", "-invalid", "_invalid", "-skip", "_skip",
    "-validation_failed", "_validation_failed", "-llm_rejected", "_llm_rejected",
)

# v3.3 BUG-FIX (BUG #11 v2): "数据列名 slug" — kebab-case 复合 slug
# (如 'rank-neg-ar_yoy-minus-revenue_yoy') 是 seed 文件名, 不是要禁用的算子.
# 特征: 含 2 个以上 '-' 或 '_' 字符.
def _looks_like_seed_filename_slug(pat: str) -> bool:
    n_dash = pat.count("-")
    n_under = pat.count("_")
    return (n_dash + n_under) >= 2 and len(pat) > 12


def _is_specific_failure_token(pat: str) -> bool:
    """判断 forbidden_pattern 是否足够"具体"以做严格 KB 匹配.

    规则:
      - 长度 < 6 → 太短, 总是返回 False (短 token 在 prose 中太常见)
      - 包含 '()' 或 '_' 等"非算子特征" → 算具体 (例如 'pasteurize(', 'russell2000')
      - 在通用算子/字段黑名单里 → 算不具体 (例如 'rank', 'where', 'ts_mean')
      - 否则算具体 (例如 'pasteurize', 'rank_ts_delta')

    v3.3 BUG-FIX (BUG #11 v2): 拒绝"失败描述性后缀"和"seed 文件名 slug"形式的 pattern.
    这两类 pattern 出现在 LLM 输出里通常是误读 failure 文件名得到的, 拿去做严格匹配
    会导致 100% 主题被误杀. 只有"含 () 的函数调用"或"真正非算子的危险 token"
    才进入严格匹配.
    """
    if not pat or not isinstance(pat, str):
        return False
    if len(pat) < 6:
        return False
    # v3.3: 失败描述后缀 → 不算具体 (例如 'pasteurize-unavailable')
    pat_lower = pat.lower()
    if any(pat_lower.endswith(suf) for suf in _FAILURE_DESCRIPTION_SUFFIXES):
        return False
    # v3.3: seed 文件名 slug → 不算具体 (例如 'rank-neg-ar_yoy-minus-revenue_yoy')
    if _looks_like_seed_filename_slug(pat):
        return False
    # 包含函数调用或复合名 → 极可能是具体失败模式
    if "(" in pat or pat.endswith(")"):
        return True
    # 短横线 / 大写 + 数字 / 下划线组合 → 也算具体
    if any(c in pat for c in ("-", "::", ":::")):
        return True
    # 在通用算子/字段黑名单中 → 不算具体
    if pat.lower() in _GENERIC_FORBIDDEN_TOKENS:
        return False
    return True


@dataclass
class ValidatedTheme:
    theme: object = None
    operators_available: bool = True
    conflicts_with_kb: list[str] = field(default_factory=list)
    seed_validity: list[float] = field(default_factory=list)
    """可行性检查结果（1.0=可解析且有非平凡值, 0.0=失败），非 RankIC"""
    passed: bool = False
    has_seeds: bool = True  # v3.0: 区分"通过且有种子"vs"通过但无种子"


class ThemeValidator:
    def __init__(self, market_df: pd.DataFrame, kb_failures: list[str] | None = None):
        self.market_df = market_df
        self.kb_failures = kb_failures or []

    def validate(self, theme, knowledge=None) -> ValidatedTheme:
        from qsearch.pipeline.theme_generator import SearchTheme
        result = ValidatedTheme(theme=theme)

        # v3.8 BUG-FIX (test_smart_pipeline_fixes):
        #   test_theme_passes_with_forbidden_operators feeds a MagicMock
        #   shaped like a SearchTheme (target_operators / seed_hints /
        #   forbidden_patterns attributes set).  Production should accept
        #   anything that quacks like a SearchTheme — i.e. has
        #   ``target_operators``, ``seed_hints``, and ``name`` attributes.
        #   Only pure None / empty containers fail outright.
        if theme is None or not hasattr(theme, "target_operators"):
            result.operators_available = False
            result.passed = False
            result.has_seeds = False
            return result

        result.operators_available = self._check_operators(theme)
        result.conflicts_with_kb = self._check_failures(theme, knowledge)
        result.seed_validity = self._quick_eval_seeds(theme.seed_hints)
        # v3.0: 记录种子是否非空（关键用于区分"通过+无种子"和"通过+有种子"）
        result.has_seeds = bool(theme.seed_hints)

        if not result.operators_available:
            logger.warning(f"Theme '{theme.name}': operators not fully available")
        if result.conflicts_with_kb:
            logger.warning(f"Theme '{theme.name}': conflicts with KB: {result.conflicts_with_kb}")

        # v3.0: passed 要求 ①算子可用 ②无冲突 ③至少一个种子可解析 ④必须有种子
        # Defensive: coerce seed_validity entries to float so MagicMock objects
        # (from test patch leakage) don't crash the comparison with TypeError.
        def _is_valid(v):
            try:
                return float(v) > 0.5
            except (TypeError, ValueError):
                return False
        result.passed = (
            result.operators_available
            and len(result.conflicts_with_kb) == 0
            and result.has_seeds
            and any(_is_valid(v) for v in result.seed_validity)
        )
        return result

    def repair(self, theme, knowledge=None) -> tuple:
        """Try to repair a theme that failed validation.

        Returns (repaired_theme, ValidatedTheme). The repaired theme may have:
        - Invalid operators removed from target_operators
        - Failed seeds removed
        - Forbidden patterns synced with KB failures

        If repair cannot produce a viable theme, the original is returned
        and ValidatedTheme.passed remains False.
        """
        from qsearch.pipeline.theme_generator import SearchTheme
        import copy

        repaired = copy.deepcopy(theme)

        bad_ops = [op for op in repaired.target_operators
                   if op not in BASE_VARS and op not in GROUP_KEYS
                   and op not in ALL_KNOWN_OPS] \
                  if hasattr(repaired, 'target_operators') else []
        if bad_ops:
            repaired.target_operators = [
                op for op in repaired.target_operators
                if op not in bad_ops
            ]
            logger.info(f"Repaired '{theme.name}': removed invalid operators {bad_ops}")

        valid_seeds = []
        invalid_indices = []
        for i, seed in enumerate(repaired.seed_hints):
            try:
                fn = parse_expression(seed)
                fv = fn(self._make_eval_data(rows=240))
                if isinstance(fv, pd.Series):
                    fv = fv.to_numpy(dtype=np.float64, na_value=np.nan)
                finite = np.isfinite(fv)
                if finite.sum() >= 10 and np.std(fv[finite]) > 1e-10:
                    valid_seeds.append(seed)
                else:
                    invalid_indices.append(i)
            except Exception:
                invalid_indices.append(i)

        if invalid_indices:
            repaired.seed_hints = valid_seeds
            logger.info(f"Repaired '{theme.name}': removed {len(invalid_indices)} invalid seeds")

        if knowledge and knowledge.failures:
            for failure in knowledge.failures:
                for seed in list(repaired.seed_hints):
                    if failure.content and re.search(rf'(?<![a-zA-Z0-9_]){re.escape(seed)}(?![a-zA-Z0-9_])', failure.content):
                        repaired.seed_hints.remove(seed)
                        repaired.forbidden_patterns = list(set(
                            repaired.forbidden_patterns + [failure.name]
                        ))

            saturated = set(knowledge.zoo_stats.saturated_families) if hasattr(knowledge.zoo_stats, 'saturated_families') else set()
            remaining_ops = set(repaired.target_operators)
            if remaining_ops and remaining_ops.issubset(saturated):
                logger.info(f"Repaired '{theme.name}': all target operators saturated, flagging for skip")

        # v3.0: 兜底 — 如果 repair 后种子被删光（KB 冲突+无效解析），从 target_operators 重生默认种子
        if not repaired.seed_hints and repaired.target_operators:
            import re as _re
            base_ops = [op for op in repaired.target_operators
                        if op in ("rank", "zscore", "scale", "normalize")]
            content_ops = [op for op in repaired.target_operators
                           if op not in ("rank", "zscore", "scale", "normalize", "indneutralize", "industry")]
            # 取前 3 个算子生成种子
            combined = (content_ops + base_ops)[:3]
            new_seeds = []
            for op in combined:
                if op in ("rank", "zscore", "scale", "normalize"):
                    new_seeds.append(f"{op}(close)")
                else:
                    new_seeds.append(f"rank({op}(close, 20))")
            if new_seeds:
                repaired.seed_hints = new_seeds
                # v3.1: 兜底时清空 forbidden_patterns
                # 原因：旧的 forbidden_patterns 是针对原种子的，新种子不应被牵连
                # （新种子可能含旧 failure 名字作为子串，如 rank(ts_mean(...)) 含 "ts_mean(...)"）
                if repaired.forbidden_patterns:
                    logger.info(f"Repair 兜底: 清空 {len(repaired.forbidden_patterns)} 个 stale forbidden_patterns")
                    repaired.forbidden_patterns = []
                logger.info(f"Repair 兜底: 为 '{theme.name}' 重新生成 {len(new_seeds)} 个默认种子")
                # v3.1: 兜底后用 knowledge=None 重新 validate
                # 原因：避免子串匹配把新种子误判为冲突
                result = self.validate(repaired, knowledge=None)
                return repaired, result

        result = self.validate(repaired, knowledge)
        # v3.1: 兜底修复后仍无有效种子（如基本面主题在 OHLCV-only 池）→ 跳过
        if not result.passed and not result.has_seeds:
            logger.info(f"Repair exhausted for '{theme.name}': no valid seeds — theme skipped")
        return repaired, result

    def _check_operators(self, theme) -> bool:
        for op in theme.target_operators:
            if op in BASE_VARS:
                continue
            if op in GROUP_KEYS:
                # GROUP_KEYS (industry/sector/...) are valid arguments to
                # operators like indneutralize but not operators themselves;
                # skip them here so a theme template like
                # "indneutralize(rank(pe), industry)" doesn't get rejected
                # on the "industry" token.
                continue
            if op not in ALL_KNOWN_OPS:
                logger.warning(f"Operator '{op}' not in grammar")
                return False
        return True

    def _check_failures(self, theme, knowledge=None) -> list[str]:
        conflicts = []

        # 0) target_operators intersecting kb_failures (caller passes slugs, not prose)
        # v3.4 BUG-FIX: 之前用 substring match against content, ts_mean/rank/zscore
        # 这类通用算子在所有 failure 文件的 prose 中都出现, 100% 误杀 (3/3 themes
        # failed in 06-03 log). 解决: ① 跳过 _GENERIC_FORBIDDEN_TOKENS 通用算子
        # (与 forbidden_patterns 检查共享同一份名单, 保持一致性)
        # ② caller 改传 f.name slug 而非 f.content, 减少 prose 误匹配
        # ③ 用 word-boundary 词边界匹配代替子串包含, 避免 'rank' 命中 'ranking'
        for op in getattr(theme, 'target_operators', []):
            if op in _GENERIC_FORBIDDEN_TOKENS:
                continue
            # Only flag operator as KB conflict if it appears in >= 3 failure files.
            # One-off failures (1-2 files) are expected noise; 3+ indicates a genuine
            # systematic issue with this operator across different contexts.
            op_count = sum(1 for f in self.kb_failures if _re.search(rf'\b{_re.escape(op)}\b', f))
            if op_count >= 3:
                conflicts.append(f"operator_in_kb_failures:{op}")

        # 1) forbidden patterns matching known KB failures
        if knowledge and hasattr(theme, "forbidden_patterns"):
            # v3.1: 跳过 saturated_families 名称（由 all_target_operators_saturated 单独检查）
            # family name 如 "cross_sectional" 会匹配到所有 failure 文件，造成误报
            family_names = set()
            if hasattr(knowledge, 'zoo_stats') and hasattr(knowledge.zoo_stats, 'saturated_families'):
                family_names = set(knowledge.zoo_stats.saturated_families or [])
            for pat in theme.forbidden_patterns:
                if pat in family_names:
                    continue
                # v3.2 BUG-FIX (BUG #11): 之前用 \b{pat}\b 词边界匹配 KB failure
                # 内容, 但 LLM 主题的 forbidden_patterns 常含通用算子名 (rank, where,
                # ts_mean 等), 会在所有 failure 文件的 prose 中误匹配, 导致 100% 主题
                # 被 `forbidden_matches_failure:*` 误杀 (5/5 themes failed in 06-03 log).
                # 解决: 跳过"短且通用"的 pattern (任何 < 6 字符或纯算子), 只对包含
                # 真正危险 token (如 'pasteurize(', 'ifelse(', 'russell2000') 的长
                # pattern 做严格匹配.
                if not _is_specific_failure_token(pat):
                    continue
                for failure in knowledge.failures:
                    content = failure.content or ""
                    reason = failure.reason or ""
                    if (_re.search(rf'\b{_re.escape(pat)}\b', content)
                            or _re.search(rf'\b{_re.escape(pat)}\b', reason)):
                        conflicts.append(f"forbidden_matches_failure:{failure.name}")

        # 2) all target operators are saturated families — waste of compute
        if knowledge:
            saturated = set(knowledge.zoo_stats.saturated_families)
            theme_ops = set(theme.target_operators)
            if theme_ops and theme_ops.issubset(saturated):
                conflicts.append("all_target_operators_saturated")

        # 3) seed patterns known to fail
        # Only match seeds that look like real expressions (contain a function call)
        # to avoid false positives from short numeric tokens like "10", "20"
        if knowledge:
            for seed in theme.seed_hints:
                if not re.search(r'[a-zA-Z]{2,}\(', seed):
                    continue
                # Short seeds (< 8 chars, e.g. "10", "20") are too generic —
                # they would match every failure that mentions a number.
                # "rank(close)" (11 chars) is a real expression and should be checked.
                if len(seed) < 8:
                    continue
                for failure in knowledge.failures:
                    if failure.content and re.search(rf'(?<![a-zA-Z0-9_]){re.escape(seed)}(?![a-zA-Z0-9_])', failure.content):
                        conflicts.append(f"seed_matches_failure:{failure.name}")

        # 修复: 同一主题的 KB conflict 列表常因多 seed × 同一 failure 重复。
        # 06-03 log 显示 theme "均值回归增强" 4 条 conflict 中 2 条重复
        # (seed_matches_failure:rejected-2026-06-01 出现 2 次)。
        # 用 dict.fromkeys 保序去重, 不改变判定逻辑。
        if conflicts:
            deduped = list(dict.fromkeys(conflicts))
            logger.info(f"Theme '{theme.name}': KB conflicts detected: {deduped}")
            return deduped
        return conflicts

    def _quick_eval_seeds(self, seed_hints: list[str]) -> list[float]:
        """快速检查种子公式是否可解析并产生非平凡输出。

        注意：返回值是可行性标记（1.0=有效, 0.0=失败），不是 RankIC。
        RankIC 需要在横截面数据上计算，此处仅验证公式可执行。
        """
        if not seed_hints:
            return []
        results = []
        dummy = self._make_eval_data(rows=240)
        for seed in seed_hints[:5]:
            try:
                fn = parse_expression(seed)
                fv = fn(dummy)
                if isinstance(fv, pd.Series):
                    fv = fv.to_numpy(dtype=np.float64, na_value=np.nan)
                finite = np.isfinite(fv)
                n_finite = finite.sum()
                if n_finite < 10:
                    results.append(0.0)
                    continue
                values = fv[finite]
                if np.std(values) < 1e-10:
                    results.append(0.0)
                    continue
                results.append(1.0)
            except Exception:
                results.append(0.0)
        return results

    @staticmethod
    def _make_eval_data(rows: int = 240) -> pd.DataFrame:
        """生成足够行数的合成数据，支持所有 BASE_VARS 字段和 window<=120 的时序算子。"""
        np.random.seed(42)
        t = np.arange(rows, dtype=float)
        close = 100 + 0.05 * t + np.random.randn(rows).cumsum() * 0.5
        noise = np.random.randn(rows) * 0.3
        open_p = close - noise
        high = np.maximum(close, open_p) + np.abs(np.random.randn(rows)) * 0.5
        low = np.minimum(close, open_p) - np.abs(np.random.randn(rows)) * 0.5
        volume = 1_000_000 + np.random.randn(rows) * 100_000
        amount = close * volume
        returns = np.diff(close, prepend=close[0]) / close[0]
        vwap_series = (high + low + close) / 3
        s = pd.Series(volume)
        adv20 = s.rolling(20, min_periods=1).mean().values
        adv40 = s.rolling(40, min_periods=1).mean().values
        adv60 = s.rolling(60, min_periods=1).mean().values
        cap = close * np.random.uniform(5e8, 5e9, rows)
        market_cap = cap
        shares = cap / close
        pe = np.random.uniform(5, 100, rows)
        pb = np.random.uniform(0.5, 10, rows)
        ps = np.random.uniform(0.5, 20, rows)
        roe = np.random.uniform(-0.3, 0.5, rows)
        eps_ttm = np.random.uniform(-2, 10, rows)
        revenue = cap * np.random.uniform(0.1, 3, rows)
        net_profit = revenue * np.random.uniform(-0.2, 0.3, rows)
        yoy_ni = np.random.uniform(-1, 2, rows)
        np_margin = np.random.uniform(-0.2, 0.5, rows)
        gp_margin = np.random.uniform(0.1, 0.8, rows)
        day = np.tile(np.arange(1, 32), (rows + 31) // 32)[:rows]
        weekday = np.tile(np.arange(0, 5), (rows + 4) // 5)[:rows]
        month = np.random.randint(1, 13, rows)
        n_industries = 5
        industry = np.tile([f"industry_{i}" for i in range(n_industries)],
                           (rows + n_industries - 1) // n_industries)[:rows]
        # === 主题字段 (themes_v9) ===
        _u = lambda lo=0, hi=1: np.random.uniform(lo, hi, rows)
        _n = lambda mu=0, sigma=1: np.random.normal(mu, sigma, rows)
        _i = lambda lo, hi: np.random.randint(lo, hi+1, rows).astype(float)
        return pd.DataFrame({
            # 沪深港通
            "hsgt_hold_pct": _u(0, 0.1),
            "hsgt_daily_add_amount": _u(-1e8, 1e8),
            "hsgt_daily_add_shares": _u(-1e6, 1e6),
            "hsgt_daily_value_change": _u(-1e8, 1e8),
            # 大宗交易
            "bts_amount": _u(0, 1e8),
            "bts_discount": _u(-0.15, 0.05),
            "bts_mcap_ratio": _u(0, 0.05),
            # 股东增减持
            "stock_btd_amount": _u(-1e8, 1e8),
            "stock_btd_flag": _i(0, 1),
            # ESG
            "esg_hz_score": _u(0, 100),
            "esg_msci_score": _u(0, 10),
            "esg_msci_governance": _u(0, 10),
            # 关键词热度
            "keyword_total_heat": _u(0, 1e6),
            "keyword_max_heat": _u(0, 5e5),
            "keyword_count": _i(0, 100),
            # SCRD
            "scrd_score": _u(0, 100),
            "scrd_desire_avg_5d": _u(-5, 5),
            "scrd_desire_chg": _u(-2, 2),
            "scrd_inst_pct": _u(0, 1),
            # 商誉
            "goodwill_asset_ratio": _u(0, 0.5),
            "goodwill_change_pct": _u(-0.5, 0.5),
            "goodwill_net_profit_yoy": _u(-5, 5),
            # 分析师预测
            "forecast_positive_ratio": _u(0, 1),
            "forecast_report_count": _i(0, 30),
            "forecast_rating_reduce": _i(0, 5),
            "forecast_rating_sell": _i(0, 3),
            "forecast_rating_neutral": _i(0, 10),
            # 跌停
            "dt_open_times": _i(0, 5),
            "dt_consecutive": _i(0, 3),
            "dt_flag": _i(0, 1),
            "dt_sealing_funds": _u(0, 5e8),
            # 强势股
            "strong_turnover": _u(0, 0.5),
            "strong_vol_ratio": _u(0, 5),
            # 业绩
            "yjbb_roe": _u(-0.3, 0.5),
            # 融资融券
            "rzye": _u(0, 1e9),
            "rzmre": _u(-1e8, 1e8),
            # 其他
            "net_mf_vol": _u(-1e7, 1e7),
            "volume_ratio": _u(0, 5),
            "event_count": _i(0, 10),
            "repurchase_amount": _u(0, 1e8),
            "restricted_circ_pct": _u(0, 0.5),
            "turnover_20d": _u(0, 0.5),
            "holder_number_1q": _i(1000, 100000),
            "trade_count": _i(0, 50),
            "cxg_year_flag": _i(0, 1),
            "zt_bombed_flag": _i(0, 1),
            "ths_cxfl_flag": _i(0, 1),
            "ths_ljqd_flag": _i(0, 1),
            "ipo_first_day_return": _u(-0.5, 5),
            "strong_new_high_flag": _i(0, 1),
            "dt_eps": _u(-2, 2),
            "dt_netprofit_yoy": _u(-5, 5),
            "open": open_p, "high": high, "low": low, "close": close,
            "volume": volume, "amount": amount, "returns": returns,
            "vwap": vwap_series, "adv20": adv20, "adv40": adv40, "adv60": adv60,
            "cap": cap, "market_cap": market_cap, "shares": shares,
            "pe": pe, "pb": pb, "ps": ps,
            "roe": roe, "eps_ttm": eps_ttm,
            "revenue": revenue, "net_profit": net_profit,
            "yoy_ni": yoy_ni, "np_margin": np_margin, "gp_margin": gp_margin,
            "day": day, "weekday": weekday, "month": month,
            "industry": industry,
            # 以下列用于数据提供者真实加载的字段，某些 fallback 种子会引用
            "pct_change": returns,
            "turnover_rate": volume * 0.01 / close,
            "north_net_inflow": np.random.uniform(-5e7, 5e7, rows),
            "big_order_net_pct": np.random.uniform(-0.05, 0.05, rows),
            "mid_order_net_pct": np.random.uniform(-0.03, 0.03, rows),
            "margin_buy_amount": np.random.uniform(0, 1e8, rows),
            "margin_sell_amount": np.random.uniform(0, 1e8, rows),
        })
